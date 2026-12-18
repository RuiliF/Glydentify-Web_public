
from src.state import AgentState
from src.utils.llm_factory import get_llm
from src.tools.genomic_client import fetch_genomic_neighborhood
from langchain_core.messages import SystemMessage, HumanMessage
import json

def supervisor(state: AgentState) -> dict:
    """
    The Supervisor Node (Decision Matrix).
    Evaluates current findings and decides next action.
    """
    print("--- Supervisor: Analyzing State ---")
    
    # 1. Gather Context
    primary_id = state.get("primary_id", "Unknown")
    cazy = state.get("cazy_family", "Unknown")
    conf = state.get("family_confidence", "None")
    
    homologs_a = state.get("tier_a_hits", [])
    homologs_b = state.get("tier_b_hits", [])
    
    # Check if we already did literature or genomic analysis
    # (In a real implementation, we'd track 'steps_taken' in state to avoid loops)
    # For this POC, we check if evidence exists.
    has_evidence = len(state.get("extracted_evidence", [])) > 0
    has_genomic = state.get("genomic_context") is not None
    literature_searched = state.get("literature_searched", False)
    
    # 2. Construct Prompt
    # Summary of findings
    homology_summary = f"{len(homologs_a)} Tier A hits, {len(homologs_b)} Tier B hits."
    if homologs_a:
        top_hit = homologs_a[0]
        homology_summary += f" Top Hit: {top_hit['id']} ({top_hit['identity']}% ID) - {top_hit.get('function', 'Unknown')}."
    
    prompt = f"""You are the Supervisor of a Glycosyltransferase (GT) Annotation Agent.
    
Current Status for Protein {primary_id}:
- Assigned Family: {cazy} ({conf} Confidence)
- Homology: {homology_summary}
- Evidence Extracted: {has_evidence}
- Literature Search Attempted: {literature_searched}
- Genomic Analysis: {has_genomic}

Your Goal: Confidently assign a CAZy family and function.

Decision Matrix:
1. Scenario A: Candidates exist but evidence not extracted.
   -> ACTION: "search_literature" (Perform Triage & Extraction). This is PRIORITY 1 if candidates are present (e.g. from Homology) but 'Extracted Evidence' is empty.
2. Scenario B: High Sequence Homology (>90%) but "Hypothetical/Unknown" function and NO candidates.
   -> ACTION: "search_literature" (Try finding papers).
3. Scenario C: Low Sequence Homology (<30%) or No Consensus.
   -> ACTION: "analyze_structure" (Check Foldseek results more deeply).
4. Scenario D: Ambiguous/Conflicting assignments.
   -> ACTION: "analyze_genomic_context" (Check for 'Guilt by Association' in neighbors).
5. Scenario E: Sufficient Evidence or Exhausted Options.
   -> ACTION: "finalize" (Generate Report).

Restrictions:
- If 'literature_searched' is True, DO NOT choose 'search_literature'. Move to genomic context or finalize.
- If you have already extracted evidence, prefer to "finalize" unless it is insufficient.
- If you have already done genomic analysis, do not repeat it.

Output strictly in JSON: {{ "action": "search_literature" | "analyze_structure" | "analyze_genomic_context" | "finalize", "reasoning": "Brief explanation" }}
"""

    llm = get_llm(state.get("llm_model"))
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        content = response.content.replace("```json", "").replace("```", "").strip()
        decision = json.loads(content)
        
        action = decision.get("action", "finalize")
        reasoning = decision.get("reasoning", "No reasoning provided.")
        
        print(f"Supervisor Decision: {action.upper()}")
        print(f"Reasoning: {reasoning}")
        
        # Handle "Genomic" action directly here since it's a tool call, 
        # OR return next_step to route to a node.
        # Routing design: 
        # search_literature -> route to literature_triage node
        # analyze_structure -> (No dedicated node yet, maybe just log and finalize for POC)
        # analyze_genomic_context -> We can run the tool here and then loop.
        
        if action == "analyze_genomic_context":
            if not has_genomic:
                # Route to the cluster_analysis node (which will fetch if needed)
                return {"next_step": "cluster_analysis"}
            else:
                 print("Genomic analysis already done. Forcing finalize.")
                 action = "finalize"

        return {"next_step": action}
        
    except Exception as e:
        print(f"Supervisor Error: {e}")
        return {"next_step": "finalize"} # Fail safe
