from typing import TypedDict, List, Optional, Any, Dict, Annotated
import operator

class Reference(TypedDict):
    title: str
    doi: Optional[str]
    pmid: Optional[str]
    source: str # "homolog", "direct", "neighbor"
    category: Optional[str] # "High_Yield", "Low_Yield"
    authors: Optional[str]
    journal: Optional[str]
    year: Optional[str]
    found_via: Optional[str]  # e.g. "accession", "gene_organism", "cazy_family", "homolog_Q8N0Z3"

class Homolog(TypedDict):
    id: str
    identity: float
    coverage: float
    tier: str # "A", "B", "C"
    function: Optional[str]
    ec_number: Optional[str]
    donors: Optional[List[str]]
    acceptors: Optional[List[str]]

class ExtractedEvidence(TypedDict):
    validation_version: int
    attribution_scope: str
    identity_quotes: List[str]
    raw_extraction: Dict[str, Any]
    entity_assayed: str
    donors_positive: List[str] # Keeping for backward compat, but mapped from 'donor'
    donors_negative: List[str]
    assay_type: str
    source_paper: str
    acceptors: List[str]
    acceptor_classes: Optional[List[str]]
    acceptor_evidence_type: Optional[str]
    acceptor_confidence: Optional[str]
    kinetics: Optional[str]
    product_validation: Optional[str]

class AgentState(TypedDict):
    # Session
    session_dir: Optional[str]  # Timestamped folder for all artifacts: results/YYYYMMDD_HHMMSS_ID/

    # Input
    input_query: str
    
    # Step 0: Normalization
    canonical_sequence: Optional[str]
    organism: Optional[str]
    primary_id: Optional[str]
    input_type: Optional[str]  # "UniProt", "NCBI", "Sequence", "GeneName"
    sequence_source: Optional[str]  # uniprotkb|uniparc|ncbi|input_sequence|structure_seqres|structure_atom
    
    # Step 1: Context
    metadata: Dict[str, Any] # Now includes taxon_id, lineage, ec_number
    evidence_tags: List[str] # ECO codes
    
    # Step 2: Taxonomy
    cazy_family: Optional[str]
    predicted_fold: Optional[str] # e.g. "GT-A", "GT-B"
    family_confidence: Optional[str] # High/Medium/Low
    taxonomy_evidence: Optional[Dict[str, str]] # e.g. {"Method": "Foldseek", "dbCAN_Score": "0", "Foldseek_Score": "0.3"}
    
    # Step 3: Homology
    tier_a_hits: List[Homolog]
    tier_b_hits: List[Homolog]
    # Search parameters and counts behind the homolog lists above. Must be
    # declared here: LangGraph drops keys a node returns that the state schema
    # does not know about.
    homology_search_scope: dict
    # Why the homolog literature search returned what it did: how many tier-A
    # hits existed, which were searched, and which were skipped for identity.
    homolog_search_scope: dict
    # LLM the caller asked for, validated against the provider-specific llm_factory.get_model_config() catalog.
    # Part of the evidence cache key, so it must be recorded with the report.
    llm_model: str
    # Closest match in the Glydentify training set, for interpreting how much
    # the donor prediction depends on memorised examples.
    training_similarity: dict
    tier_c_hits: List[Homolog]
    identical_accessions: List[str]  # 100% identity — same protein, different accessions
    
    # Step 4: Publications
    relevant_publications: List[Reference]
    homolog_publications: List[Reference]
    
    # Step 5: Evidence
    extracted_evidence: List[ExtractedEvidence]
    
    # Step 6: Report
    final_report: Optional[str]
    report_html_path: Optional[str]
    
    # Step X: Cluster Analysis
    cluster_analysis_result: Optional[Dict[str, Any]]

    # --- Reasoning Loop Fields ---
    messages: Annotated[List[Any], operator.add] # Chat history for Supervisor
    next_step: Optional[str] # Control flow: "literature", "structure", "finalize", etc.
    question_for_user: Optional[str] # If next_step is "ask_user", this holds the question
    
    # Contexts
    genomic_context: Optional[List[Dict[str, Any]]] # Neighbors
    literature_candidates: Optional[List[Dict[str, Any]]] # Papers passing triage
    literature_searched: bool # Preventing infinite loops
    literature_search_mode: Optional[str]  # off|fast|balanced|deep
    max_literature_candidates: Optional[int]
    max_homologs_to_search: Optional[int]
    max_triage_articles: Optional[int]
    max_extracted_papers: Optional[int]
    homolog_min_identity: Optional[float]
    include_cazy_family_sweep: Optional[bool]
    include_tier_b_homologs: Optional[bool]
    full_text_policy: Optional[str]  # never|selective|always

    # Glydentify structural donor prediction
    # Attention scores are written directly into PDB B-factors by annotate.py,
    # not stored in state (they live in the annotated PDB embedded in the report).
    glydentify_predictions: Optional[List[Dict[str, Any]]]

    # When True, report.py runs internal Glydentify inference even when
    # glydentify_predictions is already populated (debug / fallback path).
    force_glydentify_inference: Optional[bool]

    # Sequence audit produced by the strict BLAST mapping step.
    # Present only when the input was a raw sequence.  Carries identity,
    # coverage, and direct/homolog classification so the report can flag
    # imperfect matches rather than silently promoting them to identity.
    sequence_audit: Optional[Dict[str, Any]]

    # Absolute path to the attention-annotated CIF produced by the web frontend.
    # When present, report.py uses this file for the structure viewer and skips
    # the internal annotation step (attention scores already in B-factors).
    web_annotated_cif: Optional[str]
