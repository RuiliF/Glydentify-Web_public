from src.state import AgentState
from src.utils.llm_factory import get_llm
from langchain_core.messages import SystemMessage, HumanMessage
import json

def analyze_genomic_context(state: AgentState) -> dict:
    """
    Analyzes the genomic neighborhood using an LLM to infer function (Guilt by Association).
    """
    print("--- Step: Cluster Analysis (Genomic Context) ---")
    
    target_id = state.get("primary_id", "Unknown")
    cazy = state.get("cazy_family", "Unknown")
    neighbors = state.get("genomic_context", [])
    
from src.tools.genomic_client import fetch_genomic_neighborhood
# ...

def analyze_genomic_context(state: AgentState) -> dict:
    """
    Analyzes the genomic neighborhood using an LLM to infer function (Guilt by Association).
    """
    print("--- Step: Cluster Analysis (Genomic Context) ---")
    
    target_id = state.get("primary_id", "Unknown")
    cazy = state.get("cazy_family", "Unknown")
    neighbors = state.get("genomic_context", [])
    
    if not neighbors:
        print("Genomic Context missing. Fetching now...")
        neighbors = fetch_genomic_neighborhood(target_id)
        if not neighbors:
            return {
             "extract_evidence": state.get("extracted_evidence", []), 
             "final_report": state.get("final_report") 
            }
        # Continue with fetched neighbors

    # Format neighbors for prompt
    neighbors_list = "\n".join(neighbors)
    
    system_prompt = f"""You are a glycobiology agent analyzing a biosynthetic gene cluster.
Target: {target_id} (Family: {cazy})

Goal: Infer the likely donor substrate of the TARGET GT based on the metabolic pathway of its neighbors. 
Look for nucleotide-sugar biosynthetic enzymes (e.g., epimerases, dehydratases) or export transporters.

Rules:
1. Identify potential donor biosynthetic enzymes in the list.
2. Identify potential acceptors or transporters.
3. Hypothesize the function of the Target GT based on "Guilt by Association".
4. Output specific predicted donor (e.g. "UDP-GlcNAc", "GDP-Fucose").

Output format (JSON):
{{
  "predicted_donor": "Name of donor",
  "reasoning": "Explanation of the cluster logic."
}}
"""

    user_prompt = f"Neighborhood Genes:\n{neighbors_list}"
    
    llm = get_llm(state.get("llm_model"))
    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])
        
        content = response.content.replace("```json", "").replace("```", "").strip()
        result = json.loads(content)
        
        predicted_donor = result.get("predicted_donor", "Unknown")
        reasoning = result.get("reasoning", "No reasoning provided.")
        
        print(f"Cluster Analysis Result: {predicted_donor}")
        
        # Keep genomic-context output separate from literature evidence.
        # It is an inference/hypothesis and must not be rendered as a paper.
        return {
            "cluster_analysis_result": {
                "predicted_donor": predicted_donor,
                "reasoning": reasoning,
                "method": "Genomic Neighborhood Analysis (Guilt by Association)",
                "neighbors": neighbors,
            }
        }
        
    except Exception as e:
        print(f"Cluster Analysis Failed: {e}")
        return {}
