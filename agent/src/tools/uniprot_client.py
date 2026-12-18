
import re
import requests
from typing import Optional, Dict
from Bio.Blast import NCBIWWW, NCBIXML

def search_uniprot_by_name(query: str) -> list:
    """
    Search UniProt for a protein name.
    Returns a list of dicts: {'id': accession, 'name': rec_name, 'organism': organism, 'length': len}
    """
    url = "https://rest.uniprot.org/uniprotkb/search"
    params = {
        "query": query,
        "format": "json",
        "size": 20
    }
    try:
        resp = requests.get(url, params=params)
        if resp.status_code == 200:
            results = resp.json().get('results', [])
            hits = []
            for r in results:
                acc = r['primaryAccession']
                # Extract Organism
                org = r.get('organism', {}).get('scientificName', 'Unknown')
                # Extract Name
                rec = r.get('proteinDescription', {}).get('recommendedName', {}).get('fullName', {}).get('value', 'Unknown Potein')
                # Extract Length
                length = r.get('sequence', {}).get('length', 0)
                
                hits.append({
                    'id': acc,
                    'name': rec,
                    'organism': org,
                    'length': length
                })
            return hits
    except Exception as e:
        print(f"Search Error: {e}")
    return []

def fetch_uniprot_batch(accessions: list) -> dict:
    """
    Batch fetch name, organism, EC number and gene names for UniProt accessions.
    Returns dict: {accession: {'name': str, 'organism': str, 'ec_number': str|None,
                               'gene_name': str|None, 'gene_synonyms': list, 'locus_tag': str|None}}
    """
    if not accessions:
        return {}

    results = {}
    chunk_size = 100
    fields = "accession,protein_name,organism_name,ec,gene_names"

    for i in range(0, len(accessions), chunk_size):
        chunk = accessions[i:i + chunk_size]
        try:
            resp = requests.get(
                "https://rest.uniprot.org/uniprotkb/search",
                params={
                    "query": " OR ".join(f"accession:{a}" for a in chunk),
                    "fields": fields,
                    "format": "json",
                    "size": len(chunk),
                },
                timeout=15,
            )
            if not resp.ok:
                continue
            for r in resp.json().get("results", []):
                acc = r.get("primaryAccession")
                if not acc:
                    continue
                desc = r.get("proteinDescription", {})
                rec = desc.get("recommendedName", {})
                name = rec.get("fullName", {}).get("value")
                if not name:
                    sub = desc.get("submittedNames", [{}])
                    name = sub[0].get("fullName", {}).get("value") if sub else None
                ec_list = rec.get("ecNumbers", [])
                ec = ec_list[0].get("value") if ec_list else None
                genes = r.get("genes") or [{}]
                gene = genes[0]
                locus = (gene.get("orderedLocusNames") or gene.get("orfNames") or [{}])[0].get("value")
                results[acc] = {
                    "name": name or "Unknown",
                    "organism": r.get("organism", {}).get("scientificName", "Unknown"),
                    "ec_number": ec,
                    "gene_name": (gene.get("geneName") or {}).get("value"),
                    "gene_synonyms": [s.get("value") for s in gene.get("synonyms") or [] if s.get("value")],
                    "locus_tag": locus,
                }
        except Exception as e:
            print(f"UniProt batch fetch error: {e}")

    return results


def fetch_uniprot_data(uniprot_id: str) -> Optional[Dict]:
    """Fetch full UniProt entry metadata."""
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.json"
    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code == 200:
            return resp.json()
    except Exception as e:
        print(f"Error fetching UniProt data: {e}")
    return None

def fetch_uniparc_sequence(uniparc_id: str) -> Optional[str]:
    """Fetch a UniParc sequence as FASTA and return the amino-acid string."""
    upi = str(uniparc_id or "").strip().upper()
    if not upi.startswith("UPI"):
        return None

    url = f"https://rest.uniprot.org/uniparc/{upi}.fasta"
    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code != 200:
            print(f"UniParc FASTA fetch failed for {upi}: HTTP {resp.status_code}")
            return None
        seq = "".join(
            line.strip()
            for line in resp.text.splitlines()
            if line.strip() and not line.startswith(">")
        )
        seq = re.sub(r"[^A-Za-z]", "", seq).upper()
        return seq or None
    except Exception as e:
        print(f"Error fetching UniParc sequence for {upi}: {e}")
    return None


def map_sequence_to_uniprot(sequence: str) -> Optional[str]:
    """
    Map a raw sequence to a UniProt ID using Remote BLAST (SwissProt).

    Legacy function — blindly accepts the top hit.
    Prefer :func:`map_sequence_strict` for new code.
    """
    result = map_sequence_strict(sequence)
    return result.get("top_hit_accession")


_DIRECT_IDENTITY_THRESHOLD = 98.0
_QUERY_COVERAGE_THRESHOLD = 95.0
_SUBJECT_COVERAGE_THRESHOLD = 95.0


def map_sequence_strict(
    sequence: str,
    identity_threshold: float = _DIRECT_IDENTITY_THRESHOLD,
    query_coverage_threshold: float = _QUERY_COVERAGE_THRESHOLD,
    subject_coverage_threshold: float = _SUBJECT_COVERAGE_THRESHOLD,
) -> dict:
    """
    Map a raw sequence to UniProt via remote BLASTp (SwissProt) and apply
    strict identity and coverage thresholds before accepting a hit as a
    direct identity match.

    Returns
    -------
    dict with keys:
        accession            – UniProt accession (only set when classification=="direct")
        top_hit_accession    – best BLAST hit accession (always set when any hit found)
        top_hit_name         – descriptive name of the top hit
        identity             – identity % of the best HSP
        query_coverage       – query span / query length × 100
        subject_coverage     – subject span / subject length × 100
        alignment_length     – alignment length of the best HSP
        query_length         – length of the input sequence
        subject_length       – length of the top hit sequence
        length_delta         – subject_length − query_length (sign indicates direction)
        evalue               – E-value of the best HSP
        classification       – "direct" | "homolog" | "none"
        alignment_text       – formatted alignment string (for saving to file)
    """
    empty: dict = {
        "accession": None,
        "top_hit_accession": None,
        "top_hit_name": None,
        "identity": None,
        "query_coverage": None,
        "subject_coverage": None,
        "alignment_length": None,
        "query_length": len(sequence),
        "subject_length": None,
        "length_delta": None,
        "evalue": None,
        "classification": "none",
        "alignment_text": None,
    }
    if not sequence:
        return empty

    print("Mapping sequence to UniProt via BLASTp (SwissProt) — this may take a minute…")
    try:
        result_handle = NCBIWWW.qblast("blastp", "swissprot", sequence, hitlist_size=5)
        blast_record = NCBIXML.read(result_handle)
    except Exception as exc:
        print(f"BLASTp failed: {exc}")
        return {**empty, "classification": "none"}

    if not blast_record.alignments:
        print("No BLAST hits found.")
        return {**empty, "classification": "none"}

    query_length: int = blast_record.query_letters or len(sequence)
    alignment = blast_record.alignments[0]
    subject_length: int = alignment.length

    # Use the highest-scoring HSP (first one from BLAST output).
    hsp = alignment.hsps[0]

    identity_pct = round(hsp.identities / hsp.align_length * 100, 1)
    query_span = hsp.query_end - hsp.query_start + 1
    sbjct_span = hsp.sbjct_end - hsp.sbjct_start + 1
    query_coverage = round(query_span / query_length * 100, 1)
    subject_coverage = round(sbjct_span / subject_length * 100, 1)
    length_delta = subject_length - query_length

    # Parse accession from SwissProt title "sp|ACC|ENTRY_NAME Description"
    title = alignment.title
    top_acc: Optional[str] = None
    top_name: str = title
    parts = title.split("|")
    if len(parts) >= 2:
        top_acc = parts[1]
        # Clean name: strip the sp|ACC|ENTRY_NAME prefix
        top_name = title.split(" ", 1)[1] if " " in title else title
        if " OS=" in top_name:
            top_name = top_name.split(" OS=")[0].strip()

    # Classify
    is_direct = (
        identity_pct >= identity_threshold
        and query_coverage >= query_coverage_threshold
        and subject_coverage >= subject_coverage_threshold
    )
    is_homolog = not is_direct and (identity_pct >= 30.0 or hsp.expect < 1e-10)
    classification = "direct" if is_direct else ("homolog" if is_homolog else "none")

    print(
        f"Top BLAST hit: {top_acc} — identity={identity_pct}%, "
        f"q-cov={query_coverage}%, s-cov={subject_coverage}% → {classification}"
    )

    # Build a compact formatted alignment text
    def _wrap_alignment(q_seq: str, midline: str, s_seq: str, q_start: int, s_start: int, width: int = 60) -> list[str]:
        lines = []
        q_pos = q_start
        s_pos = s_start
        for i in range(0, len(q_seq), width):
            q_chunk = q_seq[i : i + width]
            m_chunk = midline[i : i + width]
            s_chunk = s_seq[i : i + width]
            q_end = q_pos + len(q_chunk.replace("-", "")) - 1
            s_end = s_pos + len(s_chunk.replace("-", "")) - 1
            lines.append(f"Query  {q_pos:5d}  {q_chunk}  {q_end}")
            lines.append(f"       {'':5s}  {m_chunk}")
            lines.append(f"Sbjct  {s_pos:5d}  {s_chunk}  {s_end}")
            lines.append("")
            q_pos = q_end + 1
            s_pos = s_end + 1
        return lines

    alignment_lines = [
        f"BLAST alignment: query vs {top_acc} ({top_name})",
        f"Identity: {hsp.identities}/{hsp.align_length} ({identity_pct}%)",
        f"Query coverage: {query_coverage}%  |  Subject coverage: {subject_coverage}%",
        f"E-value: {hsp.expect:.2e}  |  Bit score: {hsp.bits:.1f}",
        "",
    ]
    alignment_lines += _wrap_alignment(
        hsp.query, hsp.match, hsp.sbjct, hsp.query_start, hsp.sbjct_start
    )
    alignment_text = "\n".join(alignment_lines)

    return {
        "accession": top_acc if is_direct else None,
        "top_hit_accession": top_acc,
        "top_hit_name": top_name,
        "identity": identity_pct,
        "query_coverage": query_coverage,
        "subject_coverage": subject_coverage,
        "alignment_length": hsp.align_length,
        "query_length": query_length,
        "subject_length": subject_length,
        "length_delta": length_delta,
        "evalue": hsp.expect,
        "classification": classification,
        "alignment_text": alignment_text,
    }
