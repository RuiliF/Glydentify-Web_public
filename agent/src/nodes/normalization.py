import os
import shutil
import re
import json
from datetime import datetime
from src.state import AgentState
from src.utils.llm_factory import get_llm
from langchain_core.messages import SystemMessage, HumanMessage
from src.tools.structure_client import acquire_structure, extract_sequence_from_structure
from src.tools.ncbi_client import fetch_ncbi_sequence, fetch_ncbi_metadata, fetch_ncbi_taxonomy
from src.tools.uniprot_client import search_uniprot_by_name, fetch_uniprot_data, fetch_uniparc_sequence, map_sequence_to_uniprot, map_sequence_strict


_UNIPROT_ACC_RE = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$",
    re.IGNORECASE,
)
_NCBI_ACC_RE = re.compile(
    r"^([A-Z]{2}_\d+|[A-Z]{1,3}\d{5,})(\.\d+)?$",
    re.IGNORECASE,
)
_UNIPARC_ACC_RE = re.compile(r"^UPI[A-F0-9]{10,}$", re.IGNORECASE)
_AA_SEQUENCE_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYBXZJUO*\s]+$", re.IGNORECASE)


def deterministic_accession_decision(input_str: str) -> dict | None:
    """Route clear accession IDs without spending an LLM call or risking ask_user."""
    value = str(input_str or "").strip()
    if not value or any(ch.isspace() for ch in value):
        return None

    normalized = value.upper()
    if _UNIPARC_ACC_RE.match(normalized):
        return {
            "type": "UniParc",
            "confidence": 1.0,
            "normalized_id": normalized,
            "extracted_organism": None,
            "action": "fetch_uniparc",
            "question_for_user": None,
            "reasoning": "Deterministic UniParc accession match.",
        }
    if _UNIPROT_ACC_RE.match(normalized):
        return {
            "type": "UniProt",
            "confidence": 1.0,
            "normalized_id": normalized,
            "extracted_organism": None,
            "action": "fetch_uniprot",
            "question_for_user": None,
            "reasoning": "Deterministic UniProt accession match.",
        }
    if _NCBI_ACC_RE.match(normalized):
        return {
            "type": "NCBI",
            "confidence": 1.0,
            "normalized_id": normalized,
            "extracted_organism": None,
            "action": "fetch_ncbi",
            "question_for_user": None,
            "reasoning": "Deterministic NCBI protein accession match.",
        }
    return None




 

def deterministic_sequence_decision(input_str: str) -> dict | None:
    """Route obvious amino-acid sequences without LLM or remote BLAST."""
    value = str(input_str or "").strip()
    clean = re.sub(r"\s+", "", value).upper().replace("*", "")
    if len(clean) < 30 or not _AA_SEQUENCE_RE.match(value):
        return None
    return {
        "type": "Sequence",
        "confidence": 1.0,
        "normalized_id": clean,
        "extracted_organism": None,
        "action": "use_sequence",
        "question_for_user": None,
        "reasoning": "Deterministic amino-acid sequence match.",
    }


def analyze_input_with_llm(input_str: str, messages: list, llm_model: str | None = None) -> dict:
    """
    Use LLM to analyze the input string and determine the best course of action.
    Classifies input into UniProt, NCBI, Sequence, Gene/Protein Name, or Ambiguous.
    """
    llm = get_llm(llm_model)
    history_str = "\n".join([f"{m.type}: {m.content}" for m in messages]) if messages else "None"
    
    prompt = f"""You are a biological data assistant. Analyze the user's input to determine what biological entity they are referring to.

Input: "{input_str}"
Previous Conversation Context:
{history_str}

Your task is to classify the input, extract key details, and recommend an action.

Classification Rules:
1. **UniProt ID**: Looks like "O94766", "P12345", "A0A0...", "MDH_ECOLI". Action: "fetch_uniprot".
2. **NCBI Accession**: Looks like "NP_001.1", "AAA12345", "XP_...". Action: "fetch_ncbi".
3. **Protein Sequence**: Long string of amino acids (ACDEFGHIKLMNPQRSTVWY). Action: "map_sequence".
4. **Gene/Protein Name**: Common names like "Insulin", "B3GAT3", "Hemoglobin A". Action: "search_name".
5. **Ambiguous/Clarafication Needed**: If the input is vague (e.g., "Insulin", "Human protein") or the user is responding to a clarification request, use the context to resolve it. If still ambiguous, Action: "ask_user".
6. **Out of Scope**: If the input is clearly NOT related to biology, proteins, or glycosyltransferases (e.g. "what is the weather", "write python code"), Action: "terminate".

**Extraction**:
- If the input contains a species/organism name (e.g. "Human", "Mouse", "E. coli"), extract it into `extracted_organism`.
- If the input is a name search, extract the clean name into `normalized_id` (e.g. "Human Insulin" -> "Insulin").

Output strictly in JSON:
{{
  "type": "UniProt" | "NCBI" | "Sequence" | "GeneName" | "Ambiguous" | "OutOfScope",
  "confidence": <float 0.0-1.0>,
  "normalized_id": "<cleaned ID/Name>",
  "extracted_organism": "<organism or null>",
  "action": "fetch_uniprot" | "fetch_ncbi" | "map_sequence" | "search_name" | "ask_user" | "terminate",
  "question_for_user": "<Only if action is ask_user: specific question to ask>",
  "reasoning": "Brief explanation"
}}
"""
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        content = response.content.replace("```json", "").replace("```", "").strip()
        decision = json.loads(content)
        return decision
    except Exception as e:
        print(f"Input Analysis LLM Error: {e}")
        # Fallback safe mode
        return {"action": "ask_user", "question_for_user": "I couldn't understand your input. Could you please provide a UniProt ID, Sequence, or specific Protein Name?", "reasoning": "LLM failed to parse input."}

def normalize_input(state: AgentState) -> dict:
    """
    Step 0: Input Normalization.
    """
    print("--- Step 0: Input Normalization ---")
    query = state.get("input_query", "")
    messages = state.get("messages", [])
    
    # After a clarification round, the latest user reply is the effective input (e.g. "O75752").
    # Prefer last human message so the agent sees the user's choice, even if input_query wasn't updated.
    if messages:
        for m in reversed(messages):
            if getattr(m, "type", None) == "human":
                last_content = m.content
                query = last_content if isinstance(last_content, str) else str(last_content)
                break
    
    if not query and not messages:
        return {"error": "No input provided"}
        
    print(f"Analyzing input '{query}' with Agent (History: {len(messages)} msgs)...")
    decision = (
        deterministic_accession_decision(query)
        or deterministic_sequence_decision(query)
        or analyze_input_with_llm(query, messages, llm_model=state.get("llm_model"))
    )
    print(f"Agent Decision: {decision.get('action')} ({decision.get('reasoning')})")
    
    action = decision.get('action')
    normalized_id = decision.get('normalized_id') or query
    organism_filter = decision.get('extracted_organism')

    uniprot_id = None
    sequence = None
    sequence_source = None
    sequence_audit: dict | None = None  # populated only on map_sequence path
    
    if action == 'terminate':
        return {
            "error": f"Terminating: {decision.get('reasoning', 'Input out of scope.')}",
            "next_step": "blocked"
        }
    
    if action == 'ask_user':
        return {
            "next_step": "ask_user",
            "question_for_user": decision.get("question_for_user", "Could you please clarify?")
        }
        
    elif action == 'fetch_uniprot':
        uniprot_id = normalized_id

    elif action == 'fetch_uniparc':
        print(f"Fetching sequence for UniParc ID: {normalized_id}")
        sequence = fetch_uniparc_sequence(normalized_id)
        sequence_source = "uniparc" if sequence else None
        
    elif action == 'fetch_ncbi':
        print(f"Fetching sequence for NCBI ID: {normalized_id}")
        sequence = fetch_ncbi_sequence(normalized_id)
        sequence_source = "ncbi" if sequence else None
        ncbi_meta = fetch_ncbi_metadata([normalized_id]).get(normalized_id, {})
        ncbi_taxid = ncbi_meta.get('taxid')
        ncbi_taxonomy = fetch_ncbi_taxonomy(ncbi_taxid) if ncbi_taxid else {}
        ncbi_organism = ncbi_taxonomy.get('scientific_name') or ncbi_meta.get('organism')
            
    elif action == 'use_sequence':
        sequence = normalized_id
        sequence_source = "input_sequence"
        sequence_audit = {
            "classification": "none",
            "top_hit_accession": None,
            "top_hit_name": None,
            "identity": None,
            "query_coverage": None,
            "subject_coverage": None,
            "query_length": len(sequence),
            "subject_length": None,
            "length_delta": None,
            "evalue": None,
            "alignment_file": None,
        }
        print("Using raw amino-acid sequence without remote BLAST mapping.")

    elif action == 'map_sequence':
        sequence = normalized_id # The prompt might clean it
        sequence_source = "input_sequence"
        if not re.match(r'^[A-Za-z\s]+$', sequence): # heuristic check
             sequence = query
        print("Mapping sequence to UniProt with strict identity/coverage thresholds…")
        blast_result = map_sequence_strict(sequence)
        sequence_audit = blast_result  # carried into state below

        classification = blast_result.get("classification", "none")
        if classification == "direct":
            uniprot_id = blast_result["accession"]
            print(f"Direct identity match: {uniprot_id} "
                  f"({blast_result['identity']}% id, "
                  f"{blast_result['query_coverage']}% q-cov, "
                  f"{blast_result['subject_coverage']}% s-cov)")
        else:
            # Not a direct match — proceed with top-hit accession for context
            # but flag as homolog/similarity evidence in the report.
            top_acc = blast_result.get("top_hit_accession")
            if top_acc and classification == "homolog":
                print(f"Homolog match only: {top_acc} "
                      f"({blast_result['identity']}% id) — "
                      f"treating as homolog context, not direct identity")
                uniprot_id = top_acc  # use for context; report will flag as homolog
            else:
                print(f"No usable BLAST hit (classification={classification!r}). "
                      "Proceeding with sequence-only input.")
        
    elif action == 'search_name':
        print(f"Searching UniProt for: {normalized_id}")
        hits = search_uniprot_by_name(normalized_id)
        
        if not hits:
            return {
                "next_step": "ask_user",
                "question_for_user": f"I couldn't find any UniProt entry for '{normalized_id}'. Could you please check the name or provide an ID?"
            }
            
        if len(hits) > 1 and organism_filter:
            print(f"Applying organism filter: '{organism_filter}'...")
            filtered = [
                h for h in hits 
                if organism_filter.lower() in h['organism'].lower() 
                or 'sapiens' in h['organism'].lower() and 'human' in organism_filter.lower() 
                or 'mus' in h['organism'].lower() and 'mouse' in organism_filter.lower()
            ]
            if filtered:
                print(f"Filtered down to {len(filtered)} candidates matching '{organism_filter}'")
                hits = [filtered[0]] # Auto-select top ranked hit for the specified organism
                print(f"Auto-selecting top candidate: {hits[0]['id']} ({hits[0]['name']})")
        
        if len(hits) == 1:
            hit = hits[0]
            uniprot_id = hit['id']
            print(f"Found unique hit: {uniprot_id} ({hit['name']} - {hit['organism']})")
            
        else:
            # Ambiguous - Ask User
            opts = []
            print(f"Found {len(hits)} candidates for '{normalized_id}'. Asking user to clarify.")
            for hit in hits[:5]: # Limit to 5
                opts.append(f"- {hit['id']}: {hit['name']} ({hit['organism']})")
            
            options_text = "\n".join(opts)
            msg = (
                f"The term '{normalized_id}' is ambiguous. Please specify which protein you mean.\n"
                f"Top candidates:\n{options_text}"
            )
            return {
                "next_step": "ask_user",
                "question_for_user": msg
            }
            
    # Standard Flow continues...
    data = {}
    if uniprot_id:
        print(f"Fetching data for UniProt ID: {uniprot_id}")
        data = fetch_uniprot_data(uniprot_id)

    # For NCBI/UniParc paths, normalized_id holds the accession — use it as primary_id
    effective_primary_id = uniprot_id or (normalized_id if action in {'fetch_ncbi', 'fetch_uniparc'} else None)

    # Extract info
    result = {
        "canonical_sequence": sequence,
        "primary_id": effective_primary_id,
        "organism": None,
        "metadata": {},
        "input_type": decision.get("type"),  # "UniProt", "NCBI", "Sequence", "GeneName"
        "sequence_source": sequence_source,
    }
    
    if data:
        # Parding UniProt JSON
        # Sequence
        if 'sequence' in data:
            result['canonical_sequence'] = data['sequence'].get('value')
            if result['canonical_sequence']:
                result['sequence_source'] = 'uniprotkb'
            
        # Organism
        if 'organism' in data:
            result['organism'] = data['organism'].get('scientificName')
            
        if not result.get('canonical_sequence'):
            upi = (data.get('extraAttributes') or {}).get('uniParcId')
            if upi:
                print(f"UniProtKB sequence missing/inactive; trying UniParc fallback: {upi}")
                upi_sequence = fetch_uniparc_sequence(upi)
                if upi_sequence:
                    result['canonical_sequence'] = upi_sequence
                    result['sequence_source'] = 'uniparc'
                    sequence = upi_sequence
                    sequence_source = 'uniparc'

        # Metadata
        meta = {
            'protein_name': None,
            'gene_name': None,
            'locus_tag': None,
            'synonyms': [],
            'pdb_structure': None,
            'pdb_refs': [],
            'publications': [],
            'protein_existence_level': None,
            'evidence_tags': [],
            'local_structure_path': None, # Absolute path to PDB file
            'structure_source': None, # "RCSB", "AFDB", "ESMFold", "User"
            'sequence_source': result.get('sequence_source'),
            'accession_status': data.get('entryType'),
            'inactive_reason': (data.get('inactiveReason') or {}).get('inactiveReasonType') or data.get('inactiveReasonType'),
            'uniparc_id': (data.get('extraAttributes') or {}).get('uniParcId'),
        }
        
        # Protein Name (Recommended)
        desc = data.get('proteinDescription', {})
        rec = desc.get('recommendedName', {})
        if rec:
            meta['protein_name'] = rec.get('fullName', {}).get('value')
            
        # Gene Name & Locus Tag
        genes = data.get('genes', [])
        if genes:
            gene_obj = genes[0]
            meta['gene_name'] = gene_obj.get('geneName', {}).get('value')
            # Look for ordered locus names
            olns = gene_obj.get('orderedLocusNames', [])
            if olns:
                meta['locus_tag'] = olns[0].get('value')
            
        # PDB
        refs = data.get('uniProtKBCrossReferences', [])

        # Build rich PDB ref list with chain and method info.
        # UniProt properties for each PDB cross-reference include:
        #   Method: "X-ray", "EM", "NMR", ...
        #   Resolution: "1.80 A"
        #   Chains: "A/B=2-312"  (chain letters covering the UniProt sequence range)
        pdb_refs = []
        for r in refs:
            if r['database'] != 'PDB':
                continue
            props = {p['key']: p['value'] for p in r.get('properties', [])}
            chains_raw = props.get('Chains', '')
            chains: list[str] = []
            if chains_raw and '=' in chains_raw:
                chain_part = chains_raw.split('=')[0]
                chains = [c.strip() for c in chain_part.split('/') if c.strip()]
            pdb_refs.append({
                'id': r['id'],
                'chains': chains,
                'method': props.get('Method', ''),
                'resolution': props.get('Resolution', ''),
            })

        # Also check AFDB
        afdb = [r['id'] for r in refs if r['database'] == 'AlphaFoldDB']

        # Store ALL refs for report
        structure_refs = []
        for p in pdb_refs: structure_refs.append(f"PDB:{p['id']}")
        for a in afdb: structure_refs.append(f"AFDB:{a}")
        meta['structure_refs'] = structure_refs
        meta['pdb_refs'] = pdb_refs

        if pdb_refs:
            meta['pdb_structure'] = pdb_refs[0]['id']  # backward compat
        elif afdb:
            meta['pdb_structure'] = f"AFDB:{afdb[0]}"

        # Protein Existence
        if 'proteinExistence' in data:
             meta['protein_existence_level'] = data['proteinExistence']
             
        # Publications
        # Parse 'references' list
        # We want: Title, PMID, DOI, Year, Source="UniProt"
        refs_in = data.get('references', [])
        for r in refs_in:
            cit = r.get('citation', {})
            if cit.get('citationType') == 'journal article':
                # Authors (UniProt authors list is usually strings or dicts)
                auth_list = cit.get('authors', [])
                authors_str = "N/A"
                if auth_list:
                    # Check first item type
                    if isinstance(auth_list[0], str):
                        authors_str = ", ".join(auth_list)
                    elif isinstance(auth_list[0], dict) and 'value' in auth_list[0]:
                        authors_str = ", ".join([a['value'] for a in auth_list])
                    
                    # Truncate for "et al"
                    if len(auth_list) > 2:
                        first = auth_list[0]
                        if isinstance(first, dict): first = first.get('value', 'Unknown')
                        authors_str = f"{first} et al."
                
                pub_entry = {
                    'title': cit.get('title', 'No title'),
                    'pmid': None,
                    'doi': None,
                    'source': "UniProt",
                    'journal': cit.get('journal', 'Unknown Journal'),
                    'authors': authors_str,
                    'year': '????'
                }
                
                # Date
                date = cit.get('publicationDate', '')
                if date:
                    pub_entry['year'] = date.split('-')[0]
                    
                # IDs
                for xref in cit.get('citationCrossReferences', []):
                    if xref['database'] == 'PubMed':
                        pub_entry['pmid'] = xref['id']
                    elif xref['database'] == 'DOI':
                        pub_entry['doi'] = xref['id']
                        
                meta['publications'].append(pub_entry)

        # Evidence Tags (ECO codes)
        # Extracting from comments or features is heavy. 
        # Let's extract any explicit evidenceCode fields from the JSON dump if present in high-level items.
        # For now, we'll placeholder this or extract specific ones if we know where they are.
        # Often inside 'comments' -> 'texts' -> 'evidenceReferences'.
        evidence_tags = set()
        for comment in data.get('comments', []):
            for text in comment.get('texts', []):
                 for ev in text.get('evidenceReferences', []):
                     if 'id' in ev:
                         evidence_tags.add(ev['id'])
        meta['evidence_tags'] = list(evidence_tags)
             
        # Result
        # Add metadata fields
        meta['taxon_id'] = None
        meta['lineage'] = []
        meta['ec_number'] = None
        
        # Taxon & Lineage
        if 'organism' in data:
            meta['taxon_id'] = data['organism'].get('taxonId')
            meta['lineage'] = data['organism'].get('lineage', [])
            
        # EC Number
        # Found in 'proteinDescription.recommendedName.ecNumbers' or 'catalyticActivity' or 'comments'
        # Check recommendedName first
        rec_name = data.get('proteinDescription', {}).get('recommendedName', {})
        if 'ecNumbers' in rec_name:
             ecs = rec_name['ecNumbers']
             if ecs:
                 meta['ec_number'] = ecs[0].get('value')
                 
        # If not in recommendedName, check catalyticActivity comments
        if not meta['ec_number']:
             for comment in data.get('comments', []):
                 if comment['commentType'] == 'CATALYTIC ACTIVITY':
                     reaction = comment.get('reaction', {})
                     ec = reaction.get('ecNumber')
                     if ec:
                         meta['ec_number'] = ec
                         break

        result['metadata'] = meta

    # Fill organism/taxonomy from NCBI when UniProt data was not available
    if not result.get('organism') and action == 'fetch_ncbi':
        result['organism'] = ncbi_organism
        if not result.get('metadata'):
            result['metadata'] = {}
        result['metadata'].setdefault('taxon_id', ncbi_taxonomy.get('taxon_id'))
        result['metadata'].setdefault('lineage', ncbi_taxonomy.get('lineage', []))
        result['metadata'].setdefault('protein_name', ncbi_meta.get('title'))
        result['metadata'].setdefault('gene_name', None)
        result['metadata'].setdefault('locus_tag', None)
        result['metadata'].setdefault('synonyms', [])
        result['metadata'].setdefault('pdb_structure', None)
        result['metadata'].setdefault('pdb_refs', [])
        result['metadata'].setdefault('publications', [])
        result['metadata'].setdefault('protein_existence_level', None)
        result['metadata'].setdefault('evidence_tags', [])
        result['metadata'].setdefault('local_structure_path', None)
        result['metadata'].setdefault('structure_source', None)
        result['metadata'].setdefault('sequence_source', result.get('sequence_source'))
        result['metadata'].setdefault('accession_status', 'NCBI')
        result['metadata'].setdefault('ec_number', None)
        if ncbi_organism:
            print(f"Organism from NCBI taxonomy: {ncbi_organism} (taxid: {ncbi_taxonomy.get('taxon_id')})")

    # Acquire Structure (Step 0)
    # This runs for both UniProt inputs (after fetching meta) and Sequence inputs (metadata might be empty but we have seq)
    # Ensure we use the latest metadata
    current_meta = result.get('metadata', {})
    seq_to_use = result.get('canonical_sequence')
    pid_to_use = result.get('primary_id')

    # Use caller-provided session_dir if given (e.g. from runner.py web subprocess),
    # otherwise create a fresh timestamped directory under results/.
    session_dir = state.get("session_dir")
    if session_dir:
        os.makedirs(session_dir, exist_ok=True)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_id = pid_to_use or normalized_id or query[:20]
        safe_id = re.sub(r'[^\w]', '_', raw_id).strip('_')
        session_dir = os.path.join("results", f"{timestamp}_{safe_id}")
        os.makedirs(session_dir, exist_ok=True)
    result['session_dir'] = session_dir
    print(f"Session directory: {session_dir}")

    # Persist BLAST alignment text and attach path to sequence_audit.
    if sequence_audit and sequence_audit.get("alignment_text"):
        align_path = os.path.join(session_dir, "sequence_alignment.txt")
        try:
            with open(align_path, "w") as _af:
                _af.write(sequence_audit["alignment_text"])
            sequence_audit = {**sequence_audit, "alignment_file": align_path}
        except Exception as _e:
            print(f"Could not save alignment file: {_e}")

    print("--- Step 0: Structure Acquisition ---")
    struct_info = acquire_structure(current_meta, seq_to_use, pid_to_use, output_dir=session_dir)
    
    # Update Metadata with path
    if result['metadata'] is None:
        result['metadata'] = {}
        
    result['metadata']['local_structure_path'] = struct_info['path']
    result['metadata']['structure_source'] = struct_info['source']

    if not result.get('canonical_sequence') and struct_info.get('path'):
        recovered = extract_sequence_from_structure(struct_info['path'])
        if recovered.get('sequence'):
            result['canonical_sequence'] = recovered['sequence']
            result['sequence_source'] = recovered['source']
            result['metadata']['sequence_source'] = recovered['source']
            result['metadata']['sequence_recovery'] = {
                'source': recovered.get('source'),
                'chain_id': recovered.get('chain_id'),
                'length': recovered.get('length'),
                'structure_path': struct_info['path'],
            }
            print(
                f"Recovered sequence from structure {struct_info['path']} "
                f"({recovered.get('source')}, chain {recovered.get('chain_id')}, "
                f"{recovered.get('length')} aa)"
            )

    result['metadata']['sequence_source'] = result.get('sequence_source')
    
    if struct_info['path']:
        print(f"Structure acquired: {struct_info['source']} -> {struct_info['path']}")
    else:
        print("No structure acquired in Step 0.")
        
    # Populate relevant_publications for the State
    # State expects list of References. We retrieved dicts from UniProt.
    # Map them.
    # class Reference(TypedDict):
    #     title: str
    #     doi: Optional[str]
    #     pmid: Optional[str]
    #     source: str
    
    pubs = current_meta.get('publications', [])
    if pubs:
        result['relevant_publications'] = []
        for p in pubs:
            # Carry the bibliographic fields through. Dropping them here used to
            # leave the report's citation line empty, because pub_lookup in
            # report.py is built from relevant_publications rather than from
            # metadata['publications'].
            ref = {
                'title': p.get('title', 'No Title'),
                'doi': p.get('doi'),
                'pmid': p.get('pmid'),
                'source': p.get('source', 'UniProt'),
                'journal': p.get('journal') or '',
                'authors': p.get('authors') or '',
                'year': p.get('year') or '',
            }
            result['relevant_publications'].append(ref)
        print(f"Extracted {len(pubs)} publications from UniProt metadata.")

    if sequence_audit:
        result['sequence_audit'] = sequence_audit

    return result
