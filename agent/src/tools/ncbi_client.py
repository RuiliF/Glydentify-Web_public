import json
import time
from typing import Optional

from Bio import Entrez

Entrez.email = __import__('os').getenv("NCBI_EMAIL") or "example@email.com"


def _esummary_json(db: str, ids: list) -> dict:
    """Call esummary with retmode=json; return the 'result' dict."""
    handle = Entrez.esummary(db=db, id=",".join(str(i) for i in ids), retmode="json")
    data = json.loads(handle.read())
    handle.close()
    return data.get("result", {})


def _esearch_json(db: str, term: str) -> list:
    """Call esearch with retmode=json; return the IdList."""
    handle = Entrez.esearch(db=db, term=term, retmode="json")
    data = json.loads(handle.read())
    handle.close()
    return data.get("esearchresult", {}).get("idlist", [])


def _elink_json(dbfrom: str, db: str, uid: str) -> list:
    """Call elink with retmode=json; return linked IDs."""
    handle = Entrez.elink(dbfrom=dbfrom, db=db, id=uid, retmode="json")
    data = json.loads(handle.read())
    handle.close()
    pmids = []
    for linkset in data.get("linksets", []):
        for lsd in linkset.get("linksetdbs", []):
            if lsd.get("dbto") == db:
                pmids.extend(str(l) for l in lsd.get("links", []))
    return pmids


def _fetch_definition_gp(accession: str) -> Optional[str]:
    """
    Fetch the DEFINITION line from a GenPept flat-file record.
    Used as fallback when esummary Title is empty.
    """
    try:
        handle = Entrez.efetch(db="protein", id=accession, rettype="gp", retmode="text")
        text = handle.read()
        handle.close()
        for line in text.splitlines():
            if line.startswith("DEFINITION"):
                defn = line[len("DEFINITION"):].strip()
                return defn or None
    except Exception:
        pass
    return None


def fetch_ncbi_metadata(accession_ids: list) -> dict:
    """
    Fetch metadata (title, organism, taxid) for a list of NCBI Protein accessions.
    Returns dict: {accession: {'title': str, 'organism': str, 'taxid': str}}
    Falls back to GenPept DEFINITION when esummary title is empty.
    """
    if not accession_ids:
        return {}

    unique_ids = list(set(accession_ids))
    results = {}

    chunk_size = 50
    for i in range(0, len(unique_ids), chunk_size):
        chunk = unique_ids[i:i + chunk_size]
        try:
            print(f"Fetching NCBI metadata for {len(chunk)} IDs...")
            result_data = _esummary_json("protein", chunk)

            for uid in result_data.get("uids", []):
                item = result_data[uid]
                acc_ver = item.get("accessionversion") or item.get("caption") or uid
                title = (item.get("title") or "").strip() or None
                organism = item.get("organism", "Unknown")
                taxid = item.get("taxid")

                entry = {
                    "title": title or "Unknown",
                    "organism": organism,
                    "taxid": str(taxid) if taxid else None,
                    "_needs_definition": title is None,
                }
                results[acc_ver] = entry
                acc_bare = acc_ver.split(".")[0]
                if acc_bare != acc_ver:
                    results[acc_bare] = entry

            time.sleep(0.34)

        except Exception as e:
            print(f"Error fetching NCBI metadata for chunk {chunk}: {e}")

    # Fallback: fetch DEFINITION from GenPept for entries with empty title
    for acc, meta in list(results.items()):
        if meta.pop("_needs_definition", False):
            defn = _fetch_definition_gp(acc)
            if defn:
                meta["title"] = defn
                print(f"  DEFINITION fallback for {acc}: {defn}")
            time.sleep(0.34)

    return results


def fetch_ncbi_gene_names(accession_ids: list) -> dict:
    """Gene name, synonyms and locus tag from GenPept feature qualifiers.

    Esummary has no gene field, and a record title ("hypothetical protein ...")
    is not a gene name. Returns {accession: {'gene_name', 'gene_synonyms', 'locus_tag'}}
    keyed by both versioned and bare accession.
    """
    results: dict = {}
    ids = list(dict.fromkeys(a for a in accession_ids if a))
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        try:
            handle = Entrez.efetch(db="protein", id=",".join(chunk), rettype="gp", retmode="xml")
            records = Entrez.read(handle)
            handle.close()
        except Exception as e:
            print(f"Error fetching GenPept gene names for {len(chunk)} IDs: {e}")
            continue
        for rec in records:
            acc = rec.get("GBSeq_accession-version") or ""
            quals: dict = {}
            for feature in rec.get("GBSeq_feature-table", []):
                if feature.get("GBFeature_key") not in {"gene", "CDS", "Protein"}:
                    continue
                for q in feature.get("GBFeature_quals", []):
                    quals.setdefault(q.get("GBQualifier_name"), []).append(q.get("GBQualifier_value"))
            synonyms = []
            for value in quals.get("gene_synonym", []):
                synonyms += [v.strip() for v in str(value).split(";") if v.strip()]
            entry = {
                "gene_name": (quals.get("gene") or [None])[0],
                "gene_synonyms": list(dict.fromkeys(synonyms)),
                "locus_tag": (quals.get("locus_tag") or [None])[0],
            }
            if acc:
                results[acc] = entry
                results[acc.split(".")[0]] = entry
        time.sleep(0.34)
    return results


def fetch_ncbi_sequence(accession: str) -> Optional[str]:
    """Fetch protein sequence from NCBI in FASTA format."""
    try:
        handle = Entrez.efetch(db="protein", id=accession, rettype="fasta", retmode="text")
        data = handle.read()
        handle.close()
        lines = data.strip().split("\n")
        return "".join(line.strip() for line in lines if not line.startswith(">"))
    except Exception as e:
        print(f"Error fetching NCBI sequence: {e}")
        return None


def fetch_ncbi_taxonomy(taxid: str) -> dict:
    """
    Fetch taxonomy info from NCBI Taxonomy DB.
    Uses XML via Entrez.read — the taxonomy efetch endpoint does not support JSON.
    Returns dict: {'scientific_name': str, 'lineage': list[str], 'taxon_id': str}
    """
    if not taxid:
        return {}
    try:
        handle = Entrez.efetch(db="taxonomy", id=str(taxid), rettype="xml", retmode="xml")
        records = Entrez.read(handle)
        handle.close()
        if not records:
            return {}
        record = records[0]
        lineage = [e["ScientificName"] for e in record.get("LineageEx", [])]
        return {
            "scientific_name": record.get("ScientificName", "Unknown"),
            "lineage": lineage,
            "taxon_id": str(taxid),
        }
    except Exception as e:
        print(f"Error fetching NCBI taxonomy for taxid {taxid}: {e}")
        return {}


def fetch_linked_publications(accession: str) -> list:
    """
    Fetch PubMed articles linked to an NCBI Protein accession.
    Returns list of dicts: {pmid, title, authors, journal, year, source}
    """
    if not accession:
        return []
    try:
        # 1. Protein accession → GI/UID
        id_list = _esearch_json("protein", accession)
        if not id_list:
            return []
        protein_uid = id_list[0]
        time.sleep(0.34)

        # 2. Protein UID → PubMed IDs
        pmids = _elink_json("protein", "pubmed", protein_uid)
        if not pmids:
            return []
        time.sleep(0.34)

        # 3. PubMed summaries
        result_data = _esummary_json("pubmed", pmids)
        pubs = []
        for uid in result_data.get("uids", []):
            s = result_data[uid]
            author_list = s.get("authors", [])
            if author_list:
                first = author_list[0].get("name", "Unknown") if isinstance(author_list[0], dict) else author_list[0]
                authors_str = f"{first} et al." if len(author_list) > 2 else ", ".join(
                    (a.get("name", a) if isinstance(a, dict) else a) for a in author_list
                )
            else:
                authors_str = "et al."

            pub_date = s.get("pubdate", "")
            year = pub_date[:4] if pub_date else None

            pubs.append({
                "pmid": str(uid),
                "title": s.get("title", "Unknown Title"),
                "source": f"NCBI_Homolog({accession})",
                "authors": authors_str,
                "journal": s.get("fulljournalname") or s.get("source", "Unknown"),
                "year": year,
            })

        return pubs

    except Exception as e:
        print(f"Error fetching linked pubs for {accession}: {e}")
        return []
