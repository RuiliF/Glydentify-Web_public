from langgraph.graph import StateGraph, START, END
from src.state import AgentState
from src.nodes.normalization import normalize_input
from src.nodes.taxonomy import assign_family
from src.nodes.homology import retrieve_homologs
from src.nodes.literature import retrieve_publications, triage_literature
from src.nodes.report import generate_report
from src.nodes.cluster_analysis import analyze_genomic_context
from src.nodes.supervisor import supervisor

# Initialize the StateGraph
workflow = StateGraph(AgentState)

# Add Nodes
workflow.add_node("normalization", normalize_input)
workflow.add_node("taxonomy", assign_family)
workflow.add_node("homology", retrieve_homologs)
workflow.add_node("literature_retrieval", retrieve_publications)
workflow.add_node("literature_triage", triage_literature) # Explicit node in flow
workflow.add_node("cluster_analysis", analyze_genomic_context)
workflow.add_node("supervisor", supervisor) # Kept for potential manual routing/loops
workflow.add_node("report", generate_report)

# Add Edges (Linear Flow)
workflow.add_edge(START, "normalization")

def normalization_router(state):
    step = state.get("next_step")
    if step == "blocked": return "end"
    if step == "ask_user": return "end"
    return "taxonomy"

workflow.add_conditional_edges(
    "normalization",
    normalization_router,
    {"end": END, "taxonomy": "taxonomy"}
)

workflow.add_edge("taxonomy", "homology")
workflow.add_edge("homology", "literature_retrieval")
workflow.add_edge("literature_retrieval", "literature_triage") # Chain retrieval to triage

# Conditional Routing after Literature Triage
def literature_or_cluster_router(state: AgentState):
    """Routes the agent based on the success of the Literature Triage."""
    # Check if we successfully extracted biochemical data
    has_evidence = len(state.get("extracted_evidence", [])) > 0
    
    if has_evidence:
        # Success: Move straight to the final report
        return "generate_report" 
    else:
        # Fallback: Trigger Genomic Neighborhood fetching and LLM analysis
        return "fetch_genomic_neighborhood"

workflow.add_conditional_edges(
    "literature_triage",
    literature_or_cluster_router,
    {
        "generate_report": "report",
        "fetch_genomic_neighborhood": "cluster_analysis"
    }
)

# After Cluster Analysis, go to Report
workflow.add_edge("cluster_analysis", "report")

# Supervisor Edges (Disconnected from main flow in this version, or used as fallback?)
# We leave supervisor in graph but logic currently bypasses it for the main pipeline.

workflow.add_edge("report", END)

# Compile
agent = workflow.compile()
