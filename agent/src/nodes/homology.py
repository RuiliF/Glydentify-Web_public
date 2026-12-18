from src.utils.paths import database_path
import os
import re
from src.state import AgentState
from src.tools.blast_client import run_local_blast
from src.tools.diamond_client import run_diamond_blastp
from src.tools.ncbi_client import fetch_ncbi_gene_names, fetch_ncbi_metadata
from src.tools.uniprot_client import fetch_uniprot_batch

_UNIPROT_RE  = re.compile(r'^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$')
_NCBI_ACC_RE = re.compile(r'^([A-Z]{2}_\d+|[A-Z]{3}\d{5,})(\.\d+)?$')

def _parse_ec(func: str) -> str:
    """Extract EC number from a function string, e.g. '(EC 2.4.1.86)'."""
    m = re.search(r'\(EC\s+([\d\.\-]+)\)', func or "")
    return m.group(1) if m else "N/A"

# CAZy holds many genome-project copies of well-studied proteins. For MNT2 the
# top 112 DIAMOND hits are the same S. cerevisiae protein from different strains
# (95-100% identity), followed by dozens of strain copies of its paralog MNT4.
# Taking the top 20 hits therefore never reached another protein. Fetch a deep
# candidate list and keep the first CAZY_HITS_KEPT *distinct* proteins.
CAZY_CANDIDATES = 500
CAZY_HITS_KEPT = 20
METADATA_BATCH = 50
SAME_PROTEIN_MIN_IDENTITY = 95.0
# Two hits from one species whose identity to the query differs by less than
# this are strain copies of one protein, not two homologs.
COPY_IDENTITY_TOLERANCE = 1.0

def _species(organism) -> str:
    """Genus and species, lower-cased; '' when unknown."""
    # Hybrid names drop the cross sign: "Saccharomyces x bayanus".
    words = [w for w in str(organism or "").replace("[", " ").replace("]", " ").split() if w.lower() not in {"x", "\u00d7"}]
    if len(words) < 2 or words[0].lower() in {"unknown", "n/a", "none"}:
        return ""
    return f"{words[0]} {words[1]}".lower()

_JGI_ID = re.compile(r"^([A-Z][a-z]{4})(?=[A-Z0-9])[A-Za-z0-9]*:\S+$")

def _jgi_matches_species(hit_id: str, species: str) -> bool:
    """JGI MycoCosm genomes are named genus[:3] + species[:2] + strain tag
    ("Sacce1", "SacceM3836"); the hit carries no organism otherwise."""
    m = _JGI_ID.match(str(hit_id or ""))
    parts = species.split()
    return bool(m and len(parts) == 2 and m.group(1).lower() == parts[0][:3] + parts[1][:2])

def _from_species(h: dict, species: str) -> bool:
    if not species:
        return False
    hit_species = _species(h.get("organism"))
    return hit_species == species if hit_species else _jgi_matches_species(h.get("id"), species)

def _same_protein_ids(hits: list, query_organism) -> set:
    """Hits that are the query protein from another strain or assembly.

    Near-identical and from the query's own species: an allele or a re-sequenced
    genome, not an independent homolog. Hits of unknown species are kept.
    """
    species = _species(query_organism)
    return {h["id"] for h in hits
            if h.get("identity", 0) >= SAME_PROTEIN_MIN_IDENTITY and _from_species(h, species)}

def _copy_of(h: dict, kept: list) -> dict | None:
    """The kept hit that `h` is a strain copy of, if any.

    Only genome-project (CAZy) hits are collapsed; SwissProt entries are
    curated as distinct proteins even when they score alike. A copy aligns to
    the query almost exactly as its representative does: same species, the
    same identity within COPY_IDENTITY_TOLERANCE, and a similar alignment length.
    """
    if h.get("source") != "CAZy (DIAMOND)":
        return None
    for k in kept:
        species = _species(k.get("organism"))
        if not species or not _from_species(h, species):
            continue
        if abs(h["identity"] - k["identity"]) >= COPY_IDENTITY_TOLERANCE:
            continue
        a, b = h.get("align_len"), k.get("align_len")
        if a and b and abs(a - b) > 0.05 * max(a, b):
            continue
        return k
    return None

def _enrich(hits: list) -> None:
    """Name, organism and EC from UniProt / NCBI; alignment stats are kept."""
    uniprot_ids = [h["id"] for h in hits if _UNIPROT_RE.match(h["id"])]
    ncbi_ids    = [h["id"] for h in hits if _NCBI_ACC_RE.match(h["id"])]
    uniprot_meta = fetch_uniprot_batch(uniprot_ids) if uniprot_ids else {}
    ncbi_meta    = fetch_ncbi_metadata(ncbi_ids) if ncbi_ids else {}
    for h in hits:
        hid = h["id"]
        m = uniprot_meta.get(hid) or ncbi_meta.get(hid) or ncbi_meta.get(hid.split(".")[0])
        if not m:
            continue
        # UniProt uses "name", NCBI uses "title"
        api_func = m.get("name") or m.get("title")
        if api_func and api_func != "Unknown":
            h["function"] = api_func
        if m.get("organism") and m["organism"] != "Unknown":
            h["organism"] = m["organism"]
        if m.get("ec_number") and h.get("ec_number") in (None, "", "N/A"):
            h["ec_number"] = m["ec_number"]
        for key in ("gene_name", "gene_synonyms", "locus_tag"):
            if m.get(key):
                h[key] = m[key]

# A gene symbol as papers write it: short, one token, and not a systematic
# locus id ("TDEL0B00160", "CAALFM_C305610WA"), which abstracts rarely use.
_GENE_SYMBOL = re.compile(r"^[A-Za-z][A-Za-z0-9-]{1,9}$")

def _gene_symbol(value) -> str:
    name = re.sub(r"\s*\[[^\]]*\]\s*$", "", str(value or "").strip())  # "Mnt2 [Saccharomyces paradoxus]"
    name = re.sub(r"_\d+$", "", name)                                 # "MNT2_2": second copy of MNT2
    if not _GENE_SYMBOL.match(name) or re.search(r"\d{4,}", name):
        return ""
    return name

def _add_gene_names(hits: list) -> None:
    """Give each listed homolog the gene name papers would use for it.

    Curated UniProt gene names first, then GenPept /gene qualifiers, then a
    record whose protein name is itself a symbol ("Mnt2 [Saccharomyces
    paradoxus]"). A descriptive title is never mined for a name: NCBI titles
    such as "alpha-1,2-mannosyltransferase KRE2" can be transferred annotation.
    """
    ncbi_ids = [h["id"] for h in hits if _NCBI_ACC_RE.match(h["id"]) and not h.get("gene_name")]
    genpept = fetch_ncbi_gene_names(ncbi_ids) if ncbi_ids else {}
    for h in hits:
        g = genpept.get(h["id"]) or genpept.get(h["id"].split(".")[0]) or {}
        h["locus_tag"] = h.get("locus_tag") or g.get("locus_tag") or ""
        candidates = [h.get("gene_name"), g.get("gene_name"), h.get("function")]
        h["gene_name"] = next((sym for sym in map(_gene_symbol, candidates) if sym), "")
        synonyms = list(h.get("gene_synonyms") or []) + list(g.get("gene_synonyms") or [])
        h["gene_synonyms"] = [sym for sym in dict.fromkeys(map(_gene_symbol, synonyms))
                              if sym and sym.lower() != h["gene_name"].lower()]

def retrieve_homologs(state: AgentState) -> dict:
    """
    Step 3: Homology Retrieval.
    Sources:
      1. BLASTp vs SwissProt          — curated names; preferred representative
      2. DIAMOND BLASTp vs CAZy.dmnd  — broad CAZy-specific homologs
    Each protein is listed once: copies of the query from other strains are set
    aside, and strain copies of a homolog are collapsed onto one representative.
    """
    print("--- Step 3: Homology Retrieval ---")

    primary_id = (state.get("primary_id") or "unknown").replace(":", "_")
    sequence   = state.get("canonical_sequence")

    if not sequence:
        print("No sequence available for homology search.")
        return {"tier_a_hits": [], "tier_b_hits": []}

    out_dir = state.get("session_dir") or os.path.join("results", primary_id)

    cazy_hits = run_diamond_blastp(
        sequence, out_dir,
        db_path=database_path("CAZy.dmnd"),
        evalue=0.01,
        max_target_seqs=CAZY_CANDIDATES,
    )
    print(f"DIAMOND (CAZy): {len(cazy_hits)} hits")

    sp_hits = run_local_blast(sequence, out_dir, db_path=database_path("swissprot_db"))
    print(f"BLASTp (SwissProt): {len(sp_hits)} hits")

    if not cazy_hits and not sp_hits:
        print("No homologs found from any source.")
        return {"tier_a_hits": [], "tier_b_hits": []}

    seen_ids:      set = set()
    identical_ids: set = set()

    def fresh(hits: list) -> list:
        """Drop repeated ids and 100% copies (cross-references, not homologs)."""
        out = []
        for h in hits:
            if h["id"] in seen_ids:
                continue
            seen_ids.add(h["id"])
            if h["identity"] == 100.0:
                identical_ids.add(h["id"])
                continue
            h["ec_number"] = _parse_ec(h.get("function", ""))
            out.append(h)
        return out

    query_species = _species(state.get("organism"))
    same_protein: set = set()
    copies_collapsed = 0
    kept: list = []

    def consider(h: dict) -> bool:
        nonlocal copies_collapsed
        if h["identity"] >= SAME_PROTEIN_MIN_IDENTITY and _from_species(h, query_species):
            same_protein.add(h["id"])
            return False
        if _copy_of(h, kept):
            copies_collapsed += 1
            return False
        kept.append(h)
        return True

    # SwissProt first, so a curated entry represents its strain copies.
    sp_fresh = fresh(sp_hits)
    for h in sp_fresh:
        h["source"] = "Swiss-Prot (BLASTp)"
        h["reviewed"] = True
    _enrich(sp_fresh)
    for h in sp_fresh:
        consider(h)

    # CAZy in rank order, looked up a batch at a time until enough distinct
    # proteins are found; the organism is needed to recognise copies.
    cazy_fresh = fresh(cazy_hits)
    cazy_kept = 0
    for start in range(0, len(cazy_fresh), METADATA_BATCH):
        batch = cazy_fresh[start:start + METADATA_BATCH]
        _enrich(batch)
        for h in batch:
            if consider(h):
                cazy_kept += 1
            if cazy_kept >= CAZY_HITS_KEPT:
                break
        if cazy_kept >= CAZY_HITS_KEPT:
            break

    kept.sort(key=lambda h: -h["identity"])
    _add_gene_names(kept)
    tier_a = [h for h in kept if h["identity"] >= 40.0]
    tier_b = [h for h in kept if h["identity"] < 40.0]
    print(f"Identical (100%): {len(identical_ids)}  |  Same protein, other strains: {len(same_protein)}  |  "
          f"Strain copies collapsed: {copies_collapsed}  |  Tier A (>=40% id): {len(tier_a)}  |  "
          f"Tier B (<40% id): {len(tier_b)}")

    # How close is this to anything the model was trained on? Recorded as
    # provenance for the donor prediction, not as an accuracy claim.
    try:
        from src.tools.training_similarity import training_set_similarity  # noqa: PLC0415

        # Prefer the fold the caller's model actually used; taxonomy may also
        # have inferred one by this point.
        _fold_hint = (
            state.get("glydentify_fold")
            or (state.get("taxonomy_evidence") or {}).get("Inferred_Fold")
            or state.get("predicted_fold")
            or ""
        )
        _fold_hint = str(_fold_hint).lower().replace("-", "").replace("_", "")
        training_similarity = training_set_similarity(
            sequence, work_dir=out_dir, fold_hint=_fold_hint or None
        )
    except Exception as exc:  # noqa: BLE001 - never fail a run over provenance
        print(f"Training-set similarity unavailable: {exc}")
        training_similarity = {"available": False, "reason": str(exc)}
    if training_similarity.get("available"):
        print(f"Training-set similarity: {training_similarity.get('max_identity')}% "
              f"({training_similarity.get('band')})")

    return {
        "training_similarity": training_similarity,
        # What was actually searched, so the report can say so rather than
        # leaving readers to guess whether an absent homolog means "none exist"
        # or "none in the retrieved set".
        "homology_search_scope": {
            "cazy_db": "CAZy.dmnd",
            "cazy_max_target_seqs": CAZY_CANDIDATES,
            "cazy_hits_kept": cazy_kept,
            "cazy_evalue": 0.01,
            "cazy_hits_returned": len(cazy_hits),
            "swissprot_db": "swissprot_db",
            "swissprot_max_target_seqs": 10,
            "swissprot_evalue": 0.01,
            "swissprot_hits_returned": len(sp_hits),
            "tier_a_min_identity": 40.0,
            "tier_definition": "tier_a: identity >= 40%; tier_b: identity < 40%; no coverage filter applied",
            "identical_excluded": sorted(identical_ids),
            "same_protein_excluded": sorted(same_protein),
            "same_protein_min_identity": SAME_PROTEIN_MIN_IDENTITY,
            "strain_copies_collapsed": copies_collapsed,
            "tier_a_count": len(tier_a),
            "tier_b_count": len(tier_b),
        },
        "tier_a_hits": tier_a,
        "tier_b_hits": tier_b,
        "identical_accessions": list(identical_ids),
        "homolog_publications": [],
    }
