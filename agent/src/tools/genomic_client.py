import os
from Bio import Entrez, SeqIO
import time
from typing import List, Dict, Optional
import io

# Always set your email for NCBI Entrez
Entrez.email = os.getenv("NCBI_EMAIL") or "example@email.com"

def fetch_genomic_neighborhood(protein_accession: str, window_size: int = 5) -> List[str]:
    """
    Fetches the `window_size` genes upstream and downstream of a target protein.
    Returns a list of gene product descriptions.
    
    Optimized to use 'ft' (Feature Table) format to minimize download size for Eukaryotes.
    """
    print(f"Fetching genomic neighborhood for {protein_accession}...")
    
    try:
        # 1. Use ELink to find the parent genomic Nucleotide ID from the Protein ID
        # dbfrom="protein" -> db="nuccore"
        link_results = Entrez.read(Entrez.elink(dbfrom="protein", db="nuccore", id=protein_accession))
        
        if not link_results or not link_results[0]['LinkSetDb']:
            print("No genomic context found via ELink.")
            return ["No genomic context found."]
            
        # Prioritize 'nuccore_protein_coding' link if available, else take the first one
        # Link name usually: protein_nuccore_...
        # We just grab the first linked ID.
        genome_ids = [link['Id'] for link in link_results[0]['LinkSetDb'][0]['Link']]
        genome_id = genome_ids[0]
        
        print(f"Linked to Genomic Accession: {genome_id}")

        # 2. Fetch the Feature Table (rettype="ft")
        # This returns a text format listing intervals and features, much smaller than 'gb'.
        # However, checking entire chromosome (e.g. human chr 1) is still big if we don't use seq_start/stop.
        # But 'ft' is significantly smaller than 'gb'. 
        # Ideally we finds the coordinates of our protein FIRST, then fetch region.
        # But ELink doesn't give coords.
        
        # Strategy: 
        # If we fetch 'ft' for a whole chromosome it might still be large (e.g. 50MB text).
        # But user suggested: "Change rettype="gb" to rettype="ft"... This reduces the fetch time... to 0.5 seconds."
        # So we trust the user's advice for this implementation.
        
        handle = Entrez.efetch(db="nuccore", id=genome_id, rettype="ft", retmode="text")
        ft_data = handle.read()
        handle.close()
        
        # 3. Parse Feature Table (Custom Parser needed as SeqIO doesn't parse 'ft' perfectly into features with easy indexing? 
        # Actually SeqIO does not support 'ft' format directly as a read format used to populated a record object easily like 'genbank'.
        # Wait, the user said "Use rettype="ft"... This strips out the DNA sequence...".
        # If we use rettype="gb" with retmode="text", and style="withparts" (or similar), we get full sequence.
        # If we use rettype="gb" (default) but for a Whole Genome Shotgun it might be small contig.
        # For Chromosomes, it's huge.
        
        # User said "Change rettype='gb' to rettype='ft'".
        # Parsing 'ft' output:
        # >Feature gb|...|
        # <start> <end>  gene
        # ...
        # <start> <end>  CDS
        #                product key
        
        # We need to find OUR protein in this table.
        # The 'ft' format lists products.
        
        # Let's perform a simple parsing of the 'ft' text.
        
        features = []
        lines = ft_data.splitlines()
        current_feature = {}
        
        # Very basic FT parser
        for line in lines:
            line = line.strip()
            if not line: continue
            
            # Feature lines start with coordinates (digits)
            if line[0].isdigit() or line[0] == '<':
                # New feature starts
                parts = line.split()
                if len(parts) >= 3:
                    # Format: Start End Key
                    # e.g. 135 1250 CDS
                    # Or 135\t1250\tCDS
                    # FT format is tab separated usually? Or space?
                    # The Entrez 'ft' output is tab-delimited for columns
                    
                    # Store previous
                    if current_feature and current_feature.get('type') == 'CDS':
                         features.append(current_feature)
                    
                    current_feature = {
                        'type': parts[-1],
                        'product': 'Unknown',
                        'protein_id': 'Unknown'
                    }
            elif current_feature:
                # Attribute line
                # product D-beta-hydroxybutyrate dehydrogenase...
                # protein_id NP_00123.1
                # The keys are usually just text.
                # In parsed FT text from Entrez:
                # 			product	D-beta-hydroxybutyrate dehydrogenase
                # separated by tabs?
                
                # Check for product
                if '\tproduct\t' in f"\t{line}": # crude check
                    val = line.split('\t')[-1]
                    current_feature['product'] = val
                    
                if '\tprotein_id\t' in f"\t{line}":
                    val = line.split('\t')[-1]
                    current_feature['protein_id'] = val.strip()
                    
        # Append last
        if current_feature and current_feature.get('type') == 'CDS':
            features.append(current_feature)
            
        # 4. Find target
        target_idx = -1
        # Normalize accession (remove version if needed, but usually exact match)
        # We search for exact match first
        for i, feat in enumerate(features):
            if protein_accession in feat['protein_id']:
                target_idx = i
                break
                
        if target_idx == -1:
            # Try without version
            acc_base = protein_accession.split('.')[0]
            for i, feat in enumerate(features):
                if acc_base in feat['protein_id']:
                    target_idx = i
                    break
        
        if target_idx == -1:
            return [f"Target {protein_accession} not found in feature table of {genome_id}."]
            
        # 5. Extract Window
        neighborhood = []
        start_idx = max(0, target_idx - window_size)
        end_idx = min(len(features), target_idx + window_size + 1)
        
        for i in range(start_idx, end_idx):
            feat = features[i]
            prod = feat['product']
            pid = feat['protein_id']
            
            if i == target_idx:
                neighborhood.append(f"--> TARGET ({protein_accession}): {prod} <--")
            else:
                neighborhood.append(f"{prod} ({pid})")
                
        return neighborhood

    except Exception as e:
        print(f"Error fetching genomic neighborhood: {e}")
        return [f"Error: {str(e)}"]
