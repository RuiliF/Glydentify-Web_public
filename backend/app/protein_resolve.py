"""
Lightweight protein lookup service for the Glydentify web API.

Supports UniProt accessions, NCBI protein accessions, gene/protein names,
and raw amino-acid sequences.  All external calls use stdlib urllib so no
extra dependencies are needed.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_UNIPROT_RE = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$"
)
_NCBI_ACC_RE = re.compile(r"^([A-Z]{2}_\d+|[A-Z]{3}\d{5,})(\.\d+)?$")
_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYX*]+$", re.IGNORECASE)

_TIMEOUT = 15


def _http_get_json(url: str) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": "Glydentify-Web/1.0", "Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        return json.loads(resp.read())


def _http_get_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Glydentify-Web/1.0"})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        return resp.read().decode("utf-8")


def _detect_input_type(query: str) -> str:
    q = query.strip().upper()
    if _UNIPROT_RE.match(q):
        return "UniProt"
    if _NCBI_ACC_RE.match(q):
        return "NCBI"
    clean = re.sub(r"\s+", "", query).upper()
    if _AA_RE.match(clean) and len(clean) >= 20:
        return "Sequence"
    return "GeneName"


def _uniprot_entry_to_entity(entry: dict, input_type: str = "UniProt") -> dict[str, Any]:
    acc = entry.get("primaryAccession", "")
    seq = entry.get("sequence", {}).get("value", "")
    organism = entry.get("organism", {}).get("scientificName", "Unknown")

    desc = entry.get("proteinDescription", {})
    rec = desc.get("recommendedName", {})
    protein_name = rec.get("fullName", {}).get("value") if rec else None
    if not protein_name:
        subs = desc.get("submissionNames", [])
        if subs:
            protein_name = subs[0].get("fullName", {}).get("value")

    genes = entry.get("genes", [])
    gene_name = genes[0].get("geneName", {}).get("value") if genes else None

    structure_available = False
    structure_source = None
    for dbref in entry.get("uniProtKBCrossReferences", []):
        if dbref.get("database") == "AlphaFoldDB":
            structure_available = True
            structure_source = "AlphaFold DB"
            break
    if not structure_available:
        for dbref in entry.get("uniProtKBCrossReferences", []):
            if dbref.get("database") == "PDB":
                structure_available = True
                structure_source = "PDB"
                break

    return {
        "input_type": input_type,
        "primary_id": acc,
        "organism": organism,
        "protein_name": protein_name,
        "gene_name": gene_name,
        "sequence": seq,
        "sequence_length": len(seq),
        "structure_source": structure_source,
        "structure_available": structure_available,
    }


def _fetch_uniprot(accession: str) -> dict[str, Any]:
    url = f"https://rest.uniprot.org/uniprotkb/{urllib.parse.quote(accession)}.json"
    data = _http_get_json(url)
    return _uniprot_entry_to_entity(data, input_type="UniProt")


def _fetch_ncbi(accession: str) -> dict[str, Any]:
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    clean_acc = accession.split(".")[0]

    summary_url = (
        f"{base}/esummary.fcgi?db=protein&id={urllib.parse.quote(clean_acc)}&retmode=json"
    )
    summary_data = _http_get_json(summary_url)

    result_items = [
        v for v in summary_data.get("result", {}).values()
        if isinstance(v, dict) and "uid" in v
    ]
    if not result_items:
        raise ValueError(f"NCBI protein accession not found: {accession}")

    record = result_items[0]
    protein_name = record.get("title", "")
    organism = record.get("organism", "")

    fasta_url = (
        f"{base}/efetch.fcgi?db=protein&id={urllib.parse.quote(clean_acc)}"
        f"&rettype=fasta&retmode=text"
    )
    fasta_text = _http_get_text(fasta_url)
    lines = fasta_text.strip().split("\n")
    sequence = "".join(l for l in lines[1:] if not l.startswith(">"))

    return {
        "input_type": "NCBI",
        "primary_id": accession,
        "organism": organism,
        "protein_name": protein_name,
        "gene_name": None,
        "sequence": sequence,
        "sequence_length": len(sequence),
        "structure_source": None,
        "structure_available": False,
    }


def _search_uniprot_by_name(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    q = urllib.parse.quote(query)
    url = (
        f"https://rest.uniprot.org/uniprotkb/search"
        f"?query={q}&fields=accession,organism_name,protein_name,gene_names,"
        f"sequence,xref_alphafolddb,xref_pdb&format=json&size={max_results}"
    )
    data = _http_get_json(url)
    return [
        _uniprot_entry_to_entity(entry, input_type="GeneName")
        for entry in data.get("results", [])
    ]


def _sequence_hash(seq: str) -> str:
    clean = re.sub(r"\s+", "", seq).upper()
    return hashlib.sha256(clean.encode()).hexdigest()[:16]


def resolve_protein(query: str) -> dict[str, Any]:
    """
    Resolve a protein query to a canonical entity.

    Returns a dict with:
      status: "resolved" | "candidates" | "not_found" | "error"
      resolved_entity: dict or None
      candidates: list of dicts (when status=="candidates")
      sequence_audit: None (populated by Section 2 enhancements)
      warnings: list of str
    """
    q = query.strip()
    if not q:
        return {
            "status": "error",
            "resolved_entity": None,
            "candidates": [],
            "sequence_audit": None,
            "warnings": ["Empty query."],
        }

    input_type = _detect_input_type(q)
    status = "resolved"
    resolved_entity: dict | None = None
    candidates: list[dict] = []
    warnings: list[str] = []

    if input_type == "UniProt":
        try:
            resolved_entity = _fetch_uniprot(q.upper())
        except urllib.error.HTTPError as e:
            if e.code == 400 or e.code == 404:
                status = "not_found"
                warnings.append(f"UniProt accession not found: {q}")
            else:
                status = "error"
                warnings.append(f"UniProt lookup failed: {e}")
        except Exception as e:
            status = "error"
            warnings.append(f"UniProt lookup failed: {e}")

    elif input_type == "NCBI":
        try:
            resolved_entity = _fetch_ncbi(q)
        except Exception as e:
            status = "error"
            warnings.append(f"NCBI lookup failed: {e}")

    elif input_type == "Sequence":
        clean_seq = re.sub(r"\s+", "", q).upper().replace("*", "")
        resolved_entity = {
            "input_type": "Sequence",
            "primary_id": None,
            "organism": None,
            "protein_name": None,
            "gene_name": None,
            "sequence": clean_seq,
            "sequence_length": len(clean_seq),
            "structure_source": None,
            "structure_available": False,
        }
        warnings.append(
            "Raw sequence supplied. Structure and accession lookup are not available. "
            "Evidence will run as sequence-only."
        )

    else:  # GeneName
        try:
            hits = _search_uniprot_by_name(q, max_results=5)
            if not hits:
                status = "not_found"
                warnings.append(f"No UniProt entries found for: {q!r}")
            elif len(hits) == 1:
                resolved_entity = hits[0]
                resolved_entity["input_type"] = "GeneName"
            else:
                status = "candidates"
                candidates = hits
        except Exception as e:
            status = "error"
            warnings.append(f"Gene name search failed: {e}")

    return {
        "status": status,
        "resolved_entity": resolved_entity,
        "candidates": candidates,
        "sequence_audit": None,
        "warnings": warnings,
    }
