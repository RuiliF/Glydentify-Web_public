
import os
import sys
import json
from langchain_core.messages import HumanMessage

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.nodes.literature import run_triage_stage, run_extraction_stage
from src.utils.llm_factory import get_llm

def test_extraction_logic():
    print("--- Testing Extraction Logic ---")
    llm = get_llm()
    
    # Test Case 1: High Yield Paper (PMID: 9582303 from User Request)
    title_1 = "A family of human beta3-galactosyltransferases. Characterization of four members of a UDP-galactose:beta-N-acetyl-glucosamine/beta-nacetyl-galactosamine beta-1,3-galactosyltransferase family."
    abstract_1 = """
    We have cloned four new members of the human beta3-galactosyltransferase family. 
    Expression of these genes in insect cells revealed that they catalyze the transfer of galactose 
    from UDP-galactose to beta-N-acetyl-glucosamine (GlcNAc) and beta-N-acetyl-galactosamine (GalNAc).
    """
    
    print(f"\nTesting Triage for: {title_1[:50]}...")
    triage_1 = run_triage_stage(llm, title_1, abstract_1, "beta3-GalT")
    print(f"Decision: {triage_1.get('decision')} (Category: {triage_1.get('category')})")
    
    if triage_1.get('decision') == "PASS":
        print("Testing Extraction...")
        extraction_1 = run_extraction_stage(llm, abstract_1)
        print(json.dumps(extraction_1, indent=2))
        
        # Verify Acceptors
        acceptors = extraction_1.get('acceptors', [])
        print(f"Extracted Acceptors: {acceptors}")
        if any("GlcNAc" in a for a in acceptors) or any("glucosamine" in a.lower() for a in acceptors):
             print("SUCCESS: Acceptor 'GlcNAc' found.")
        else:
             print("FAILURE: Acceptor 'GlcNAc' NOT found.")

    # Test Case 2: Low Yield / Noise Paper (Genome Study)
    title_2 = "The DNA sequence and biological annotation of human chromosome 1."
    abstract_2 = "We present the generated sequence and annotation of human chromosome 1. It contains 3,141 genes including many novel transcripts."
    
    print(f"\nTesting Triage for: {title_2[:50]}...")
    triage_2 = run_triage_stage(llm, title_2, abstract_2, "Unknown Protein")
    print(f"Decision: {triage_2.get('decision')} (Category: {triage_2.get('category')})")
    
    if triage_2.get('decision') == "NOISE" or triage_2.get('category') == "Low_Yield":
        print("SUCCESS: Correctly categorized as Low Yield/Noise.")
    else:
        print("FAILURE: Should be Low Yield/Noise.")

if __name__ == "__main__":
    test_extraction_logic()
