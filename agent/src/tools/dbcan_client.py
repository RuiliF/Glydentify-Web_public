from src.utils.paths import database_path
import os
import subprocess
import re
from typing import Optional, Dict, List

def run_local_dbcan(sequence_fasta_path: str, dbcan_db_path: str = database_path("dbCAN.hmm")) -> Dict[str, float]:
    """
    Runs HMMER against the dbCAN database and parses the highest-scoring family.
    
    Args:
        sequence_fasta_path: Path to the input FASTA file containing the protein sequence.
        dbcan_db_path: Path to the dbCAN HMM database (binary, pressed).
        
    Returns:
        A dictionary containing the best hit 'family' and its 'evalue'.
        Returns {'family': 'Unknown', 'evalue': 1.0} if no significant hit found.
    """
    out_file = sequence_fasta_path + ".domtblout"
    
    # Run hmmscan
    # Requires HMMER to be installed and dbcan_db_path to be hmmpress-ed
    cmd = [
        "hmmscan", 
        "--domtblout", out_file, 
        "--noali", 
        dbcan_db_path, 
        sequence_fasta_path
    ]
    
    print(f"Running hmmscan: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)
    except subprocess.CalledProcessError as e:
        print(f"hmmscan failed: {e}")
        if os.path.exists(out_file):
            os.remove(out_file)
        return {"family": "Unknown", "evalue": 1.0}
    except FileNotFoundError:
        print("hmmscan not found in PATH.")
        return {"family": "Unknown", "evalue": 1.0}
    
    # Parse the domtblout file
    best_hit = {"family": "Unknown", "evalue": 1.0}
    
    if os.path.exists(out_file):
        with open(out_file, "r") as f:
            for line in f:
                if line.startswith("#"): continue
                parts = line.split()
                if len(parts) < 7: continue
                
                # Column 0: Target Name (Family), Column 6: Full Sequence E-value, Column 7: Bit Score
                family = parts[0].replace(".hmm", "") # e.g., "GT31"
                try:
                    evalue = float(parts[6])
                    score  = float(parts[7])
                except ValueError:
                    continue

                # Keep the best hit (lowest e-value)
                if evalue < best_hit["evalue"]:
                    best_hit = {"family": family, "evalue": evalue, "score": score}
        
        # Cleanup
        os.remove(out_file)

    # Ensure score key exists even when no hit was found
    if "score" not in best_hit:
        best_hit["score"] = 0.0

    return best_hit

def run_local_dbcan_all_hits(sequence_fasta_path: str, dbcan_db_path: str = database_path("dbCAN.hmm"), evalue: float = 0.01) -> List[Dict]:
    """
    Runs HMMER against a dbCAN HMM database and returns all significant hits,
    suitable for populating tier_c homologs in homology retrieval.

    Args:
        sequence_fasta_path: Path to the input FASTA file.
        dbcan_db_path: Path to the HMM database (dbCAN.hmm or dbcan-sub.hmm).
        evalue: Full-sequence E-value threshold.

    Returns:
        List of dicts with keys: family, evalue, score, coverage, db
    """
    out_file = sequence_fasta_path + f".{os.path.basename(dbcan_db_path)}.domtblout"

    cmd = [
        "hmmscan",
        "--domtblout", out_file,
        "--noali",
        "-E", str(evalue),
        "--domE", str(evalue),
        dbcan_db_path,
        sequence_fasta_path
    ]

    print(f"Running hmmscan ({os.path.basename(dbcan_db_path)}): {' '.join(cmd)}")
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)
    except subprocess.CalledProcessError as e:
        print(f"hmmscan failed: {e}")
        if os.path.exists(out_file):
            os.remove(out_file)
        return []
    except FileNotFoundError:
        print("hmmscan not found in PATH.")
        return []

    hits = []
    seen = set()

    if os.path.exists(out_file):
        with open(out_file, "r") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 23:
                    continue

                family = parts[0].replace(".hmm", "")
                try:
                    seq_evalue = float(parts[6])
                    seq_score  = float(parts[7])
                    hmm_from   = int(parts[15])
                    hmm_to     = int(parts[16])
                    hmm_len    = int(parts[2])
                except (ValueError, IndexError):
                    continue

                # Avoid duplicates (one row per domain; keep first occurrence per family)
                if family in seen:
                    continue
                seen.add(family)

                coverage = round((hmm_to - hmm_from + 1) / hmm_len * 100.0, 1) if hmm_len > 0 else 0.0

                hits.append({
                    "family": family,
                    "evalue": seq_evalue,
                    "score": seq_score,
                    "coverage": coverage,
                    "db": os.path.basename(dbcan_db_path)
                })

        os.remove(out_file)

    # Sort by evalue ascending
    hits.sort(key=lambda x: x["evalue"])
    return hits


def clean_fasta_headers_for_gff(fasta_path: str, gff_path: str, out_fasta_path: str):
    """
    Reads a FASTA file and a GFF file.
    Rewrites the FASTA headers to match the IDs found in the GFF file attributes.
    This is critical for running tools like dbCAN (CGCFinder) on Eukaryotic genomes
    where NCBI FASTA headers (e.g. >NP_123.1 Desc [Species]) do not match 
    GFF ID attributes (e.g. ID=gene-XYZ).
    
    This is a compatibility fix helper.
    """
    # 1. Parse GFF to build a map of Protein/Product -> ID? 
    # Or more commonly, for NCBI, the GFF 'protein_id' attribute matches the FASTA accession.
    # We need to map FASTA accession (NP_...) to GFF ID (gene-...).
    
    # Let's try to map: protein_id (in GFF) -> ID (in GFF)
    # Then we rewrite FASTA >protein_id to >ID
    
    mapping = {}
    
    print(f"Parsing GFF: {gff_path}...")
    try:
        with open(gff_path, 'r') as f:
            for line in f:
                if line.startswith("#"): continue
                parts = line.strip().split('\t')
                if len(parts) < 9: continue
                
                attributes = parts[8]
                # Parse attributes key=value;
                attr_dict = {}
                for attr in attributes.split(';'):
                    if '=' in attr:
                        k, v = attr.split('=', 1)
                        attr_dict[k] = v
                
                # We need protein_id linkage
                # Note: CDS features usually have protein_id
                if 'protein_id' in attr_dict and 'ID' in attr_dict:
                     # GFF ID might be 'cds-NP_001.1' or just match, or parents.
                     # The user example:
                     # GFF: ID=gene-B3GALT2;...;protein_id=NP_0012345.1  <-- WAIT, Gene usually doesn't have protein_id. CDS does.
                     # User said: "GFF Attribute: ID=gene-B3GALT2;Name=B3GALT2;protein_id=NP_0012345.1"
                     # Use protein_id as key, ID as value.
                     mapping[attr_dict['protein_id']] = attr_dict['ID']
    except Exception as e:
        print(f"Error reading GFF: {e}")
        return

    print(f"Found {len(mapping)} ID mappings.")
    
    # 2. Rewrite FASTA
    print(f"Rewriting FASTA to: {out_fasta_path}...")
    try:
        with open(fasta_path, 'r') as f_in, open(out_fasta_path, 'w') as f_out:
            for line in f_in:
                if line.startswith(">"):
                    # Header: >NP_0012345.1 Beta-1,3...
                    # Extract accession (first word after >)
                    original_header = line.strip()
                    accession = original_header[1:].split()[0] # NP_0012345.1
                    
                    if accession in mapping:
                        new_id = mapping[accession]
                        # Write new simple header
                        f_out.write(f">{new_id}\n")
                    else:
                        # Fallback: maintain original or warn?
                        # Using original might still fail, but let's keep it safe.
                        f_out.write(line)
                else:
                    f_out.write(line)
    except Exception as e:
        print(f"Error checking FASTA: {e}")

