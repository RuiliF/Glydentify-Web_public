from src.utils.paths import database_path
import os
import json
import subprocess
from typing import Optional, List, Dict

def run_local_blast(query_sequence: str, out_dir: str, db_path: str = database_path("swissprot_db")) -> List[Dict]:
    """
    Runs local BLASTp and returns the top 3 hits as a Python list of dicts.
    """
    if not query_sequence:
        return []
        
    os.makedirs(out_dir, exist_ok=True)
    
    # Write query fasta
    query_fasta = os.path.join(out_dir, "blast_query.fasta")
    with open(query_fasta, "w") as f:
        f.write(f">query\n{query_sequence}\n")
        
    json_out = os.path.join(out_dir, "blast_results.json")
    
    # Command
    # blastp -query ... -db ... -outfmt 15 -max_target_seqs 3 -out ...
    cmd = [
        "blastp",
        "-query", query_fasta,
        "-db", db_path,
        "-evalue", "0.01",
        "-outfmt", "15", # JSON
        "-max_target_seqs", "10",
        "-out", json_out
    ]
    
    print(f"Running BLASTp against {db_path}...")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        
        if os.path.exists(json_out):
            with open(json_out, "r") as f:
                data = json.load(f)
                return parse_blast_json(data)
                
    except subprocess.CalledProcessError as e:
        print(f"BLASTp failed: {e.stderr}")
    except Exception as e:
        print(f"Error running BLASTp: {e}")
        
    return []

def parse_blast_json(blast_data: dict) -> List[Dict]:
    """Parse Single-file JSON (outfmt 15) from BLAST+."""
    hits = []
    
    # Structure: 
    # { "BlastOutput2": [ { "report": { "results": { "search": { "hits": [ ... ] } } } } ] }
    try:
        if "BlastOutput2" in blast_data:
            report = blast_data["BlastOutput2"][0]["report"]
            search_hits = report["results"]["search"].get("hits", [])
            
            for h in search_hits:
                # h keys: num, description=[{title, ...}], len, hsps=[...]
                
                # Title often contains ID like "sp|P12345|GENE_SPECIES Description"
                desc = h["description"][0]
                full_title = desc.get("title", "Unknown")
                
                # Parse ID from title if possible, or use 'id' field?
                # JSON usually has 'id' inside description or top level?
                # Actually 'description' has 'id', 'accession', 'title'.
                
                # Parse ID and Description using user's robust logic for SwissProt
                # Raw title example: "sp|O43825|B3GT2_HUMAN Beta-1,3-galactosyltransferase 2 OS=Homo sapiens OX=9606 GN=B3GALT2 PE=1 SV=1"
                
                # Default values
                hit_id = desc.get("accession") or desc.get("id", "Unknown")
                clean_desc = full_title
                organism = "Unknown Organism"
                
                try:
                    if "sp|" in full_title:
                        # 1. Split ID block from description
                        if " " in full_title:
                            id_block, description = full_title.split(" ", 1)
                        else:
                            id_block = full_title
                            description = "No Description"
                            
                        # 2. Split ID block by pipe
                        # id_parts: ['sp', 'O43825', 'B3GT2_HUMAN']
                        id_parts = id_block.split("|")
                        if len(id_parts) >= 2:
                             hit_id = id_parts[1]
                             
                        # 3. Clean Description (remove OS=...)
                        if "OS=" in description:
                             clean_desc = description.split(" OS=")[0]
                             # Extract Organism
                             # Format: "... OS=Name OX=..." or "... OS=Name GN=..."
                             # Split by OS=, iterate parts?
                             # Simple heuristic: split by OS=, then by "=" to find next tag or end
                             # Just prompt logic: OS=Name OX=...
                             rest = description.split(" OS=")[1]
                             if " OX=" in rest:
                                 organism = rest.split(" OX=")[0]
                             elif " GN=" in rest:
                                 organism = rest.split(" GN=")[0]
                             elif " PE=" in rest:
                                 organism = rest.split(" PE=")[0]
                             elif " SV=" in rest:
                                 organism = rest.split(" SV=")[0]
                             else:
                                 organism = rest # Take all if no other tags
                        else:
                             clean_desc = description
                             
                        # Update title to clean description for Report
                        full_title = clean_desc
                except Exception as parse_e:
                    print(f"Error parsing BLAST title '{full_title}': {parse_e}")
                    
                # Store parsed data
                # HSPS (High Scoring Pairs) - take the best one (first)
                hsp = h["hsps"][0]
                identity = hsp.get("identity", 0)
                align_len = hsp.get("align_len", 1)
                
                # Re-calculate identity percent
                p_ident = (float(identity) / float(align_len)) * 100.0
                
                hits.append({
                    "id": hit_id,
                    "title": full_title, # Clean function description
                    "function": full_title, # Explicit function key
                    "organism": organism,   # Explicit organism key
                    "identity": round(p_ident, 1),
                    "align_len": align_len,
                    "evalue": hsp.get("evalue"),
                    "bit_score": hsp.get("bit_score")
                })
                
    except Exception as e:
        print(f"Error parsing BLAST JSON: {e}")
        
    return hits
