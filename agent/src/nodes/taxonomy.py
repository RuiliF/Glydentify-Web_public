from src.utils.paths import database_path
import os
import subprocess
import shutil
import tempfile
import csv
import requests
from typing import Optional, List, Dict
from src.state import AgentState
from src.tools.dbcan_client import run_local_dbcan
from src.tools.structure_client import download_pdb

# Fold templates: one structure per fold, of which only the catalytic chain A
# is a template. Foldseek searches every chain of every file, and 3RCE also
# holds the seven-residue acceptor peptide (chain B): a TM-score normalised by
# seven residues is near 1 for almost any alignment. 1KWS is a dimer.
TEMPLATES = {
    "GT-A": "1KWS",
    "GT-B": "1JG7",
    "GT-C": "3RCE"
}
TEMPLATE_CHAIN = "A"

DB_TEMPLATE_DIR = database_path("templates")

def prepare_templates():
    """Ensure template PDBs exist."""
    os.makedirs(DB_TEMPLATE_DIR, exist_ok=True)
    for fold, pdb_id in TEMPLATES.items():
        path = os.path.join(DB_TEMPLATE_DIR, f"{pdb_id}.pdb")
        download_pdb(pdb_id, path)

def template_fold(target: str) -> Optional[str]:
    """The fold a Foldseek target names ("1KWS.pdb_A", or "1JG7.pdb" for a
    single-chain file); None for any other chain or file."""
    stem, _, chain = os.path.basename(target).partition(".pdb")
    chain = chain.lstrip("_")
    for fold, pdb_id in TEMPLATES.items():
        if stem.upper() == pdb_id:
            return fold if chain in ("", TEMPLATE_CHAIN) else None
    return None

def run_foldseek_fallback(query_pdb_path: str, work_dir: str = ".") -> Optional[dict]:
    """
    Run foldseek against templates.
    """
    if not query_pdb_path or not os.path.exists(query_pdb_path):
        return None

    prepare_templates()

    # Run foldseek
    out_file = os.path.join(work_dir, "foldseek_result.m8")
    tmp_dir = os.path.join(work_dir, "foldseek_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    cmd = [
        "foldseek", "easy-search",
        query_pdb_path,
        DB_TEMPLATE_DIR,
        out_file,
        tmp_dir,
        "--alignment-type", "1",
        "--exhaustive-search", "1",
        "--cov-mode", "2",
        "-c", "0.5",
        "--format-output", "query,target,fident,alnlen,evalue,bits,qtmscore,ttmscore"
    ]
    
    print(f"Running Foldseek Fallback...")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        
        # Parse result. Fold-level similarity should be chosen by TM-score,
        # not sequence identity; remote GT folds often have low identity.
        best_hit = None
        best_target = None
        best_identity = 0.0
        best_alnlen = None
        best_tm = 0.0
        best_qtm = 0.0
        best_ttm = 0.0
        best_evalue = None
        best_bits = None
        # On 281 AlphaFold models (181 GTs across 50 families, 100 non-GT
        # Rossmann-like, nucleotidyltransferase and membrane proteins), 0.45
        # is the knee: 108/181 right, no wrong-fold calls, 9/100 non-GTs given
        # a fold. At 0.40 that rises to 26/100; at 0.50 it falls only to 8/100
        # for 14 fewer right calls. Most of the rest are sugar
        # nucleotidyltransferases, whose fold really is GT-A-like.
        tm_threshold = 0.45
        
        if os.path.exists(out_file):
            with open(out_file, 'r') as f:
                reader = csv.reader(f, delimiter='\t')
                for row in reader:
                    # row: query, target, fident, alnlen, evalue, bits, qtm, ttm
                    if len(row) < 8:
                        continue
                    target = row[1]
                    fident = float(row[2])
                    alnlen = row[3]
                    evalue = row[4]
                    bits = row[5]
                    qtm = float(row[6])
                    ttm = float(row[7])
                    tm = max(qtm, ttm)
                    
                    print(f"Foldseek Match: {target}, ID: {fident:.2f}, TM-score(q): {qtm:.2f}, TM-score(t): {ttm:.2f}")

                    fold = template_fold(target)
                    if fold and tm > best_tm:
                        best_tm = tm
                        best_qtm = qtm
                        best_ttm = ttm
                        best_identity = fident
                        best_alnlen = alnlen
                        best_evalue = evalue
                        best_bits = bits
                        best_target = target
                        best_hit = fold
                                
            if best_hit and best_tm >= tm_threshold:
                print(f"Selected Best Hit: {best_hit} (TM: {best_tm:.2f}, ID: {best_identity:.2f})")
                return {
                    "hit": best_hit,
                    "score": best_tm,
                    "qtm": best_qtm,
                    "ttm": best_ttm,
                    "fident": best_identity,
                    "target": best_target,
                    "alnlen": best_alnlen,
                    "evalue": best_evalue,
                    "bits": best_bits,
                    "threshold": tm_threshold,
                }
            if best_hit:
                print(f"Foldseek best hit below TM threshold: {best_hit} (TM: {best_tm:.2f} < {tm_threshold})")
                return {
                    "hit": None,
                    "best_hit": best_hit,
                    "score": best_tm,
                    "qtm": best_qtm,
                    "ttm": best_ttm,
                    "fident": best_identity,
                    "target": best_target,
                    "threshold": tm_threshold,
                    "reason": "below_tm_threshold",
                }
                
    except Exception as e:
        print(f"Foldseek failed: {e}")
        
    return None

# Curated family-to-fold map. This is an inference from family membership,
# separate from an accepted structural alignment. See sourced additions below.
GT_MAP = {
    "GT-A": ["GT2","GT6","GT7","GT8","GT12","GT13","GT14","GT15","GT16","GT17","GT21","GT24",
             "GT25","GT27","GT31","GT32","GT34","GT40","GT43","GT45","GT49","GT54","GT55",
             "GT60","GT62","GT64","GT67","GT71","GT75","GT77","GT78","GT81","GT82","GT84","GT88",
             "GT111","GT116"],
    "GT-B": ["GT1","GT10","GT104","GT18","GT19","GT20","GT23","GT28","GT3","GT30","GT35",
             "GT37","GT38","GT4","GT41","GT5","GT52","GT63","GT65","GT68","GT70","GT72",
             "GT80","GT9","GT90","GT99"]
}

# Version and provenance for reviewed additions; legacy entries above have not
# been re-audited here. Never treat these citations as retrieved assay evidence.
GT_FOLD_MAP_VERSION = "2026-11-30"
GT_FOLD_MAP_REFERENCES = {
    "GT71": {
        "fold": "GT-A",
        "basis": "Family inference supported by the experimental Mnt2p GT-A catalytic domain",
        "domain_note": "Mnt2p has an N-terminal GT-A core and a distinct C-terminal domain.",
        "reference": "Hira, Kadooka and Oka (2026), PMID 42849732",
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC13756512/",
    },
}

def infer_fold_from_family(family: str) -> Optional[str]:
    """Check if family maps to GT-A or GT-B."""
    if not family: return None
    # Handle cases like "GT31_1" -> "GT31"
    base_fam = family.split('_')[0]
    
    if base_fam in GT_MAP["GT-A"]: return "GT-A"
    if base_fam in GT_MAP["GT-B"]: return "GT-B"
    return None

def assign_family(state: AgentState) -> dict:
    """
    Step 2: Taxonomy Assignment.
    """
    print("--- Step 2: Taxonomy ---")
    sequence = state.get("canonical_sequence")
    primary_id = (state.get("primary_id") or "unknown").replace(":", "_")

    # 1. Try dbCAN (hmmscan now) when a sequence is available. Foldseek below
    # remains structure-based and must not be blocked by a missing sequence.
    evidence = {}
    cazy_family_result = "Unknown"
    family_confidence = "None"

    out_dir = state.get("session_dir") or os.path.join("results", primary_id)
    os.makedirs(out_dir, exist_ok=True)

    if sequence:
        fasta_path = os.path.join(out_dir, "input.fasta")
        with open(fasta_path, "w") as f:
            f.write(f">query\n{sequence}\n")
        
        dbcan_result = run_local_dbcan(fasta_path)
        
        if dbcan_result and dbcan_result['family'] != "Unknown":
            family = dbcan_result['family']
            evalue = dbcan_result['evalue']
            
            print(f"dbCAN assigned: {family} (E-value: {evalue})")
            evidence["Method"] = "dbCAN (hmmscan)"
            evidence["Family"] = family
            cazy_family_result = family
            family_confidence = "High" if evalue < 1e-10 else "Low"
            evidence["dbCAN_E_Value"] = str(evalue)
            evidence["dbCAN_BitScore"] = str(dbcan_result.get("score", "N/A"))
        else:
            print("dbCAN assigned Unknown/No Hit.")
            evidence["dbCAN_Status"] = "No Significant Hit"
    else:
        print("No sequence available for dbCAN; continuing with structure-based Foldseek if possible.")
        evidence["dbCAN_Status"] = "Skipped: sequence unavailable"
         
    # 2. Fold from the curated family-to-fold map.
    inferred_fold = infer_fold_from_family(cazy_family_result)
    evidence["Inferred_Fold"] = inferred_fold
    if inferred_fold:
        evidence["Family_Fold_Map_Version"] = GT_FOLD_MAP_VERSION
        reference = GT_FOLD_MAP_REFERENCES.get(cazy_family_result.split('_')[0])
        if reference:
            evidence["Family_Fold_Mapping"] = dict(reference)

    # 3. Foldseek against the fold templates, only when the family gives no
    # fold (no dbCAN hit, or a family the map does not cover).
    local_pdb_path = state.get("metadata", {}).get("local_structure_path")

    foldseek_result = None
    if inferred_fold:
        evidence["Foldseek_Status"] = "Skipped: fold assigned from family"
    elif local_pdb_path and os.path.exists(local_pdb_path):
        print(f"Using structure for Foldseek: {local_pdb_path}")
        fold_data = run_foldseek_fallback(local_pdb_path, work_dir=out_dir)
        if fold_data and isinstance(fold_data, dict):
             foldseek_result = fold_data.get('hit')
             if foldseek_result:
                 evidence["Foldseek_Hit"] = foldseek_result
                 evidence["Foldseek_Score"] = str(fold_data.get('score'))
             else:
                 evidence["Foldseek_Status"] = fold_data.get('reason') or 'No accepted hit'
                 evidence["Foldseek_Best_Hit"] = fold_data.get('best_hit')
             evidence["Foldseek_TMScore"] = str(fold_data.get('score'))
             evidence["Foldseek_QTM"] = str(fold_data.get('qtm'))
             evidence["Foldseek_TTM"] = str(fold_data.get('ttm'))
             evidence["Foldseek_Fident"] = str(fold_data.get('fident'))
             evidence["Foldseek_Template"] = str(fold_data.get('target'))
             evidence["Foldseek_Threshold"] = str(fold_data.get('threshold'))

    return {
        "cazy_family": cazy_family_result if cazy_family_result != "Unknown" else None, 
        "predicted_fold": foldseek_result, # Structural Fold
        "family_confidence": family_confidence,
        "taxonomy_evidence": evidence # Contains Inferred_Fold, Scores, etc.
    }
