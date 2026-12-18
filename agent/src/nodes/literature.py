
from src.state import AgentState, ExtractedEvidence, Reference
from src.utils.llm_factory import get_llm
from src.tools.literature_client import search_pubmed, get_abstract
from src.tools.pdf_client import fetch_and_extract_full_text
from langchain_core.messages import SystemMessage, HumanMessage
import json
import os
import re
from src.utils.evidence_validation import (known, extraction_context, validate_attribution,
    verified_quotes, supported_donors, gene_aliases, SCHEMA_VERSION)

LITERATURE_SEARCH_PRESETS = {
    "off": {
        "max_candidates": 0,
        "direct_max": 0,
        "gene_max": 0,
        "homolog_max": 0,
        "homolog_results": 0,
        "homolog_min_identity": 100.0,
        "include_cazy": False,
        "include_tier_b": False,
        "fallback_max": 0,
        "max_triage": 0,
        "max_extractions": 0,
        "full_text_policy": "never",
        "enrich_metadata": False,
    },
    "fast": {
        "max_candidates": 10,
        "direct_max": 4,
        "gene_max": 4,
        "homolog_max": 1,
        "homolog_results": 2,
        "homolog_min_identity": 60.0,
        "include_cazy": False,
        "include_tier_b": False,
        "fallback_max": 5,
        "max_triage": 10,
        "max_extractions": 2,
        "full_text_policy": "selective",
        "enrich_metadata": False,
    },
    "balanced": {
        "max_candidates": 20,
        "direct_max": 5,
        "gene_max": 5,
        "homolog_max": 2,
        "homolog_results": 3,
        "homolog_min_identity": 50.0,
        "include_cazy": False,
        "include_tier_b": False,
        "fallback_max": 5,
        "max_triage": 20,
        "max_extractions": 4,
        "full_text_policy": "selective",
        "enrich_metadata": True,
    },
    "deep": {
        "max_candidates": 50,
        "direct_max": 8,
        "gene_max": 8,
        "homolog_max": 5,
        "homolog_results": 5,
        "homolog_min_identity": 35.0,
        "include_cazy": True,
        "include_tier_b": True,
        "fallback_max": 10,
        "max_triage": 50,
        "max_extractions": 8,
        "full_text_policy": "always",
        "enrich_metadata": True,
    },
}

_STRONG_EVIDENCE_TERMS = (
    "donor", "acceptor", "substrate", "activity", "kinetic", "km", "kcat",
    "udp", "gdp", "cmp", "dtdp", "recombinant", "purified", "assay",
    "transferase", "glycosyltransferase", "specificity", "product",
)

_LOW_SIGNAL_TERMS = (
    "genome", "transcriptome", "proteome", "phylogeny", "review",
    "expression atlas", "rna-seq", "microarray", "interactome",
)


def _literature_config(state: AgentState) -> dict:
    mode = (state.get("literature_search_mode") or "fast").lower()
    if mode not in LITERATURE_SEARCH_PRESETS:
        mode = "fast"
    cfg = dict(LITERATURE_SEARCH_PRESETS[mode])
    cfg["mode"] = mode
    for key in (
        "max_candidates", "max_homologs_to_search", "max_triage_articles",
        "max_extracted_papers", "homolog_min_identity",
    ):
        value = state.get("max_literature_candidates") if key == "max_candidates" else state.get(key)
        if value is not None:
            if key == "max_homologs_to_search":
                cfg["homolog_max"] = int(value)
            elif key == "max_triage_articles":
                cfg["max_triage"] = int(value)
            elif key == "max_extracted_papers":
                cfg["max_extractions"] = int(value)
            elif key == "homolog_min_identity":
                cfg["homolog_min_identity"] = float(value)
            else:
                cfg[key] = int(value)
    if state.get("include_cazy_family_sweep") is not None:
        cfg["include_cazy"] = bool(state.get("include_cazy_family_sweep"))
    if state.get("include_tier_b_homologs") is not None:
        cfg["include_tier_b"] = bool(state.get("include_tier_b_homologs"))
    if state.get("full_text_policy"):
        cfg["full_text_policy"] = state.get("full_text_policy")
    return cfg


def _pubmed_organism(organism: str) -> str:
    # Hybrid names drop the cross sign: "Saccharomyces x bayanus".
    parts = [w for w in (organism or "").strip().split() if w.lower() not in {"x", "\u00d7"}]
    return " ".join(parts[:2]) if len(parts) >= 2 else (organism or "")


def _add_unique_article(unique: dict, final_list: list, article: dict, max_candidates: int) -> bool:
    key = article.get("pmid") or article.get("title")
    if key and key not in unique:
        unique[key] = article
        final_list.append(article)
    return len(final_list) >= max_candidates


def _candidate_signal(title: str, abstract: str) -> tuple[bool, bool]:
    text = f"{title} {abstract}".lower()
    strong = any(term in text for term in _STRONG_EVIDENCE_TERMS)
    low = any(term in text for term in _LOW_SIGNAL_TERMS)
    return strong, low


def _has_extracted_specificity(extraction: dict) -> bool:
    return bool(extraction.get("donors_positive") or extraction.get("acceptors") or extraction.get("acceptor_classes"))


_DONOR_TOKEN_RE = re.compile(
    r"\b(?P<nucleotide>UDP|GDP|CMP|CDP|dTDP|TDP)\s*"
    r"(?:[-\u2010-\u2015]?\s*(?:\[[^\]]+\]\s*)?)?"
    r"(?P<sugar>mannose|man|galactose|gal|glucose|glc|glcnac|xylose|xyl|fucose|fuc|rhamnose|rha|neu5ac|sialic\s+acid)\b",
    flags=re.IGNORECASE,
)

_DONOR_SUGAR_NAMES = {
    "mannose": "Mannose",
    "man": "Mannose",
    "galactose": "Galactose",
    "gal": "Galactose",
    "glucose": "Glucose",
    "glc": "Glucose",
    "glcnac": "GlcNAc",
    "xylose": "Xylose",
    "xyl": "Xylose",
    "fucose": "Fucose",
    "fuc": "Fucose",
    "rhamnose": "Rhamnose",
    "rha": "Rhamnose",
    "neu5ac": "Neu5Ac",
    "sialic acid": "Neu5Ac",
}


def _extract_explicit_assay_donors(text: str) -> list[str]:
    """
    Rescue explicit nucleotide-sugar donors from assay/activity sentences.

    This intentionally does not infer donors from enzyme names alone. It only
    fires when the paper states an assay-like context such as catalyzed transfer
    from a donor or an activity assay using an explicit donor substrate.
    """
    if not text:
        return []

    negative_terms = (
        "rather than", "not use", "does not use", "no activity",
        "showed no activity", "failed to", "did not exhibit",
    )
    assay_context_terms = (
        "purified", "immunopurified", "recombinant", "activity",
        "assay", "enzyme source", "reaction",
    )
    pieces = re.split(r"(?<=[.!?])\s+|\n+", text)
    donors: list[str] = []
    seen: set[str] = set()

    for sentence in pieces:
        sentence_l = sentence.lower()
        if any(term in sentence_l for term in negative_terms):
            continue
        for match in _DONOR_TOKEN_RE.finditer(sentence):
            before = sentence_l[max(0, match.start() - 80):match.start()]
            after = sentence_l[match.end():match.end() + 120]
            transfer_from = (
                ("catalyzed" in sentence_l or "catalysed" in sentence_l)
                and "from" in before[-25:]
                and " to " in after[:80]
            )
            donor_assay = (
                ("as donor" in after[:80] or "as a donor" in after[:80])
                and any(term in sentence_l for term in assay_context_terms)
            )
            if not (transfer_from or donor_assay):
                continue

            nucleotide = match.group("nucleotide")
            sugar_key = " ".join(match.group("sugar").lower().split())
            sugar = _DONOR_SUGAR_NAMES.get(sugar_key)
            if not sugar:
                continue
            canonical = f"{nucleotide}-{sugar}"
            key = canonical.lower()
            if key not in seen:
                seen.add(key)
                donors.append(canonical)
    return donors

def _should_fetch_full_text(article: dict, decision: dict, extraction: dict, cfg: dict, title: str, abstract: str) -> bool:
    policy = cfg.get("full_text_policy", "selective")
    if policy == "never":
        return False
    if policy == "always":
        return True
    # Abstract donor/binding mentions and expression hosts cannot establish
    # residue boundaries; still fetch methods for relevant direct candidates.
    found_via = article.get("found_via", "")
    strong, low = _candidate_signal(title, abstract)
    direct_hit = found_via in {"accession", "gene_organism"} or found_via.startswith("alias")
    confidence = float(decision.get("confidence") or 0)
    return strong and not low and (direct_hit or confidence >= 0.75)


_SEARCHABLE_ACCESSION = re.compile(
    r'^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2}'
    r'|[A-Z]{2}_\d+(?:\.\d+)?|[A-Z]{3}\d{5,}(?:\.\d+)?)$')

def _homolog_name_query(hit: dict) -> str:
    """The homolog's gene name(s) in its own species, or '' without a name."""
    names = [hit.get("gene_name")] + list(hit.get("gene_synonyms") or [])
    aliases: list = []
    for name in names:
        for alias in gene_aliases(name, hit.get("organism")):
            if alias.lower() not in {a.lower() for a in aliases}:
                aliases.append(alias)
    organism = _pubmed_organism(known(hit.get("organism")))
    if not aliases or len(organism.split()) < 2:
        return ""
    return "(" + " OR ".join(f'"{a}"[tiab]' for a in aliases) + f') AND "{organism}"[tiab]'

def _homolog_query(hit: dict) -> str:
    """PubMed query for a homolog: its gene name(s) in its own species.

    Papers name a protein by gene and organism; a sequence accession almost
    never appears in a title or abstract, so it is only a cheap addition.
    Returns '' when the homolog has no gene name to search by.
    """
    names = _homolog_name_query(hit)
    hid = hit.get("id") or ""
    if names and _SEARCHABLE_ACCESSION.match(hid):
        return f"({hid}[tiab] OR ({names}))"
    return names

def _is_curated(hit: dict) -> bool:
    """A reviewed Swiss-Prot entry, or one with an assigned EC number: a protein
    someone has characterised, and so the likeliest to have papers of its own."""
    ec = str(hit.get("ec_number") or "").strip()
    return bool(hit.get("reviewed")) or ec not in ("", "N/A", "Unknown")

def _identity(hit: dict) -> float:
    try:
        return float(hit.get("identity") or 0)
    except (TypeError, ValueError):
        return 0.0

def retrieve_publications(state: AgentState) -> dict:
    """
    Step 4: Publication Retrieval.
    Mode-controlled strategy: direct evidence first, then close homologs, with
    optional broad CAZy/Tier-B sweeps only in deep mode or explicit overrides.
    """
    print("--- Literature: Publication Retrieval ---")

    cfg = _literature_config(state)
    print(f"Literature search mode: {cfg['mode']} (max candidates: {cfg['max_candidates']})")

    # Why the homolog literature search produced what it did. Without this an
    # empty homolog section is indistinguishable from one that was never run --
    # in fast mode only one homolog is searched, and only above 60% identity.
    homolog_scope: dict = {
        "mode": cfg["mode"],
        "homolog_max": cfg["homolog_max"],
        "min_identity": cfg["homolog_min_identity"],
        "tier_a_available": 0,
        "searched": [],
        "skipped_below_identity": 0,
        "best_skipped_identity": 0.0,
        "stopped_at_limit": False,
        "stopped_candidate_budget": False,
        "skipped_no_gene_name": 0,
        "order": "curated_first",
    }
    if cfg["mode"] == "off" or cfg["max_candidates"] <= 0:
        existing = state.get("relevant_publications", []) + state.get("homolog_publications", [])
        print(f"Literature search disabled; using {len(existing)} existing publication(s).")
        return {
            "relevant_publications": existing[: cfg.get("max_candidates", len(existing)) or len(existing)],
            "homolog_search_scope": {"mode": cfg["mode"], "searched": [], "disabled": True},
        }

    primary_id = known(state.get("primary_id"))

    meta = state.get("metadata", {})
    locus_tag = meta.get("locus_tag", "")
    gene_name = meta.get("gene_name", "")
    organism = state.get("organism", "")
    org_short = _pubmed_organism(organism)
    cazy_family = state.get("cazy_family", "")

    existing_pubs = state.get("relevant_publications", []) + state.get("homolog_publications", [])
    unique_pubs = {p.get("pmid") or p.get("title"): p for p in existing_pubs if p.get("pmid") or p.get("title")}
    final_list = list(unique_pubs.values())[: cfg["max_candidates"]]

    def add_results(query: str, found_via: str, max_results: int) -> bool:
        if max_results <= 0 or len(final_list) >= cfg["max_candidates"]:
            return True
        print(f"PubMed ({found_via}): {query}")
        for r in search_pubmed(query, max_results=max_results):
            r.setdefault("found_via", found_via)
            if _add_unique_article(unique_pubs, final_list, r, cfg["max_candidates"]):
                return True
        return len(final_list) >= cfg["max_candidates"]

    q1 = f"{primary_id}[tiab]"
    if locus_tag:
        q1 = f"({primary_id}[tiab] OR {locus_tag}[tiab])"
    if primary_id and add_results(q1, "accession", cfg["direct_max"]):
        return {
            "relevant_publications": final_list[: cfg["max_candidates"]],
            "homolog_search_scope": homolog_scope,
        }

    if known(gene_name) and known(org_short):
        aliases = " OR ".join(f'"{name}"[tiab]' for name in gene_aliases(gene_name, organism))
        q2 = f'({aliases}) AND "{org_short}"[tiab]'
        if add_results(q2, "gene_organism", cfg["gene_max"]):
            return {
                "relevant_publications": final_list[: cfg["max_candidates"]],
                "homolog_search_scope": homolog_scope,
            }

    tier_a = state.get("tier_a_hits", []) or []
    searched_homologs = 0
    searched_queries: set = set()
    homolog_scope["tier_a_available"] = len(tier_a)
    # The few homolog searches pay off only on proteins that have papers. The
    # closest hits are often orthologs in sister species that nobody has
    # studied (for MNT2: MNT2 in four other Saccharomyces species), so curated
    # homologs are searched first and the rest after, each group by identity.
    for hit in sorted(tier_a, key=lambda h: (not _is_curated(h), -_identity(h))):
        if searched_homologs >= cfg["homolog_max"]:
            homolog_scope["stopped_at_limit"] = True
            break
        identity = _identity(hit)
        if identity < cfg["homolog_min_identity"]:
            homolog_scope["skipped_below_identity"] += 1
            homolog_scope["best_skipped_identity"] = max(
                homolog_scope["best_skipped_identity"], identity
            )
            continue
        hid = hit.get("id")
        query = _homolog_query(hit) if hid else ""
        # Without a gene name there is nothing papers would call the protein;
        # skip it rather than spend the homolog budget on a search that
        # cannot succeed. Two strain copies with one name are searched once.
        if not query:
            homolog_scope["skipped_no_gene_name"] += 1
            continue
        if _homolog_name_query(hit) in searched_queries:
            continue
        searched_queries.add(_homolog_name_query(hit))
        searched_homologs += 1
        homolog_scope["searched"].append({"id": hid, "identity": identity, "gene_name": hit.get("gene_name"),
                                          "curated": _is_curated(hit)})
        if add_results(query, f"homolog_{hid}", cfg["homolog_results"]):
            homolog_scope["stopped_candidate_budget"] = True
            return {
                "relevant_publications": final_list[: cfg["max_candidates"]],
                "homolog_search_scope": homolog_scope,
            }

    if cfg["include_cazy"] and cazy_family and cazy_family not in ("Unknown", "N/A", ""):
        q3 = f"{cazy_family}[tiab] AND (glycosyltransferase[tiab] OR donor specificity[tiab] OR substrate[tiab])"
        if add_results(q3, "cazy_family", 10):
            return {
                "relevant_publications": final_list[: cfg["max_candidates"]],
                "homolog_search_scope": homolog_scope,
            }

    if cfg["include_tier_b"]:
        tier_b = state.get("tier_b_hits", []) or []
        for hit in tier_b:
            if len(final_list) >= cfg["max_candidates"]:
                break
            if _is_curated(hit):
                hid = hit.get("id")
                query = _homolog_query(hit) if hid else ""
                if query and add_results(query, f"homolog_{hid}", 3):
                    break

    if cfg.get("enrich_metadata"):
        pmids_to_enrich = [
            p.get("pmid") for p in final_list
            if p.get("pmid") and (not p.get("year") or not p.get("authors") or p.get("authors") == "N/A")
        ]
        if pmids_to_enrich:
            print(f"Enriching metadata for {len(pmids_to_enrich)} candidates...")
            enriched_map = {}
            chunk_size = 20
            for i in range(0, len(pmids_to_enrich), chunk_size):
                chunk = pmids_to_enrich[i:i + chunk_size]
                query_enrich = " OR ".join([f"{uid}[uid]" for uid in chunk])
                try:
                    for a in search_pubmed(query_enrich):
                        enriched_map[a["pmid"]] = a
                except Exception as e:
                    print(f"Enrichment error: {e}")
            for i, pub in enumerate(final_list):
                pmid = pub.get("pmid")
                if pmid in enriched_map:
                    rich = enriched_map[pmid]
                    pub["title"] = rich.get("title", pub.get("title"))
                    pub["journal"] = rich.get("journal", pub.get("journal"))
                    pub["year"] = rich.get("year", pub.get("year"))
                    pub["authors"] = rich.get("authors", pub.get("authors"))
                    final_list[i] = pub

    print(f"Total candidates: {len(final_list)}")
    return {
        "relevant_publications": final_list[: cfg["max_candidates"]],
        "homolog_search_scope": homolog_scope,
    }

def triage_literature(state: AgentState) -> dict:
    """
    Step 8: Literature Triage & Extraction.
    Uses mode-controlled limits to keep web runs responsive.
    """
    print("--- Literature: Triage & Extraction ---")

    cfg = _literature_config(state)
    if cfg["mode"] == "off" or cfg["max_triage"] <= 0:
        print("Literature triage disabled by search mode.")
        return {
            "relevant_publications": state.get("relevant_publications", []),
            "extracted_evidence": state.get("extracted_evidence", []),
            "literature_searched": True,
            "next_step": "supervisor",
        }

    candidates = state.get("relevant_publications", [])
    extracted_data = state.get("extracted_evidence", [])

    if not candidates:
        print("No candidates provided in state. Performing fallback search...")
        query_protein = known(state.get("primary_id"))
        meta = state.get("metadata") or {}
        gene, organism = known(meta.get("gene_name")), known(state.get("organism"))
        if query_protein:
            search_query = f"{query_protein}[tiab] AND (donor OR substrate OR kinetics OR activity)"
        elif gene and organism:
            search_query = f'"{gene}"[tiab] AND "{organism}"[orgn]'
        else:
            return {"relevant_publications": [], "extracted_evidence": extracted_data,
                    "literature_searched": True, "next_step": "supervisor"}
        candidates = search_pubmed(search_query, max_results=cfg["fallback_max"])
        for article in candidates:
            article.setdefault("found_via", "target_fallback")
    else:
        print(f"Processing {len(candidates)} existing candidates with mode={cfg['mode']}...")

    for article in candidates:
        article["extraction_status"] = "not_processed_budget"
    candidates = candidates[: cfg["max_triage"]]
    new_evidence = []
    llm = get_llm(state.get("llm_model"))
    query_protein = state.get("primary_id") or state.get("metadata", {}).get("protein_name") or "Unknown"

    for article in candidates:
        if len(new_evidence) >= cfg["max_extractions"]:
            print(f"Stopping literature extraction after {len(new_evidence)} evidence item(s) for mode={cfg['mode']}.")
            break

        pmid = article.get("pmid")
        title = article.get("title", "Untitled")
        if not pmid:
            print(f"Skipping article without PMID: {title[:50]}")
            continue

        abstract = get_abstract(pmid)
        if not abstract or len(abstract) < 50:
            article["extraction_status"] = "abstract_unavailable"
            print(f"Skipping {pmid} (No Abstract)")
            continue

        strong_signal, low_signal = _candidate_signal(title, abstract)
        found_via = article.get("found_via", "")
        if cfg["mode"] == "fast" and low_signal and not strong_signal and found_via not in {"accession", "gene_organism"}:
            print(f"Skipping {pmid} (low-signal candidate in fast mode)")
            article["category"] = "Low_Yield"
            continue

        print(f"Analyzing {pmid}: {title[:50]}...")
        context = extraction_context(state, article)
        decision = run_triage_stage(llm, title, abstract, json.dumps(context))
        article["extraction_status"] = "screened"
        article["triage_decision"] = decision
        cat = decision.get("category", "Irrelevant")
        is_ht = decision.get("is_high_throughput", False)

        if decision.get("decision") == "PASS" and not is_ht:
            print(f" -> PASS (High Yield): {decision.get('reason')}")
            article["category"] = "High_Yield"
            article["abstract"] = abstract

            extraction = run_extraction_stage(llm, abstract, context)
            full_text = None
            if _should_fetch_full_text(article, decision, extraction, cfg, title, abstract):
                print(f" -> Fetching full text for {pmid} ({cfg['full_text_policy']})")
                full_text = fetch_and_extract_full_text(pmid)
                if full_text and len(full_text) > len(abstract):
                    extraction = run_extraction_stage(llm, full_text, context, header=f"{title}. {abstract}")

            article["has_full_text"] = bool(full_text and len(full_text) > len(abstract))
            # Record what this extraction actually read, not just what the
            # publication record says was available.
            extraction["has_full_text"] = article["has_full_text"]
            article["extraction_status"] = "error" if extraction.get("extract_error") else "extracted"
            article["attribution_scope"] = extraction.get("attribution_scope", "unresolved")

            # These fields are often present but empty, so .get(k, default)
            # does not supply the placeholder — test for falsiness instead.
            rich_year = article.get("year") or "????"
            rich_journal = article.get("journal") or "Unknown Journal"
            rich_authors = article.get("authors") or "Authors N/A"
            extraction["source_paper"] = f"{title} ({rich_year}, {rich_journal}, {rich_authors}) [PMID: {pmid}]"
            extraction["pmid"] = str(pmid)
            new_evidence.append(extraction)
        elif decision.get("decision") == "NOISE" or cat == "Low_Yield" or is_ht:
            print(f" -> NOISE (High Throughput / Genome): {decision.get('reason')}")
            article["category"] = "Low_Yield"
        else:
            print(f" -> FAIL: {decision.get('reason')}")
            article["category"] = "Irrelevant"

    all_evidence = extracted_data + new_evidence
    return {
        "relevant_publications": candidates,
        "extracted_evidence": all_evidence,
        "literature_searched": True,
        "next_step": "supervisor",
    }

def run_triage_stage(llm, title, abstract, protein_name):
    """
    Stage 1: Determine if paper has experimental characterization.
    Assigns: "High_Yield" (Enzymatic) or "Low_Yield" (Genome/Interactome) or "Irrelevant".
    """
    prompt = f"""You are a biocuration agent. Analyze the provided scientific abstract regarding the protein {protein_name}.

Goal: Determine if this paper contains experimental characterization of the enzyme's donor/acceptor specificity.

CatDecision Rules:
- **PASS**: If abstract mentions recombinant expression, purified assays, specific kinetics, or specific substrates.
- **PASS** also includes focused gene-disruption/complementation studies with glycan or product analysis. Classify these as genetic evidence, never as purified-enzyme donor assays. Studying several genes is not itself high-throughput noise.
- **NOISE**: If it is a genome sequencing report, comprehensive cDNA project, hORFeome, or interactome study without specific enzymatic characterization.
- **FAIL**: If it is completely unrelated to the protein or biology.

Abstract:
Title: {title}
Body: {abstract}

Output strictly in JSON: {{ 
    "decision": "PASS" (if High_Yield) or "FAIL" (if Irrelevant) or "NOISE" (if Low_Yield), 
    "is_high_throughput": boolean (true if genome/interactome/cDNA study),
    "category": "High_Yield" or "Low_Yield" or "Irrelevant",
    "confidence": 0.0-1.0, 
    "reason": "Brief explanation." 
}}
"""
    _word_to_digit = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    }

    def _fix_numeric(text: str) -> str:
        """Replace word-digits adjacent to decimal points, e.g. '0. nine' -> '0.9'."""
        # Remove spaces between a digit/dot and the next digit/dot  e.g. "0. 9" -> "0.9"
        text = re.sub(r'(\d)\.\s+(\d)', r'\1.\2', text)
        # Replace spelled-out digit words after a decimal point, e.g. "0. nine" -> "0.9"
        def _sub_word(m: re.Match) -> str:
            return m.group(1) + _word_to_digit.get(m.group(2).lower(), m.group(2))
        text = re.sub(
            r'(\d\.\s*)(' + '|'.join(_word_to_digit.keys()) + r')\b',
            _sub_word,
            text,
            flags=re.IGNORECASE,
        )
        return text

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            content = response.content.replace("```json", "").replace("```", "").strip()
            content = _fix_numeric(content)
            try:
                data = json.loads(content)
            except json.JSONDecodeError as e:
                print(f"Triage LLM Error (attempt {attempt + 1}/{max_retries}): {e}")
                print(f" -> Raw response: {repr(content)}")
                # Fallback: extract JSON object via regex
                match = re.search(r'\{.*\}', content, re.DOTALL)
                if match:
                    data = json.loads(_fix_numeric(match.group()))
                else:
                    raise
            return data
        except Exception as e:
            if attempt < max_retries - 1:
                print(f" -> Retrying...")
            else:
                print(f" -> FAIL: LLM Error")
    return {"decision": "FAIL", "category": "Irrelevant", "reason": "LLM Error"}

def _extraction_prompt(text, context=None):
    return f"""System Prompt: GT Biochemical Extraction Agent
You are a rigorous biocuration agent specializing in glycobiology. Your task is to extract highly specific biochemical properties of the glycosyltransferase from the provided scientific text (an abstract, or a full article or part of one).

Query and candidate identity context: {json.dumps(context or {})}
Select ONE experimentally studied protein/gene/construct. For a focused genetic study, name the studied target gene/protein, describe the gene disruption in assay_type, and do not infer a donor assay. Keep all biochemical fields
specific to that entity. If the paper mixes entities or variants and attribution
is uncertain, mark entity_ambiguous=true. A retrieval hit is not identity proof.
Do not infer that a family member, same gene name in another organism, or mutant
is the submitted target. Set entity_relation to target, homolog, or unresolved;
homolog requires an explicit matching entry from the supplied homolog list.
For target attribution, identity_quotes must include a verbatim passage containing
both the protein name and its source organism (or an explicit accession).
Copy consecutive sentences together if necessary. The expression host is not
the source organism. If this link is absent, leave attribution unresolved.
Extract Rules:
0. Quotes must be copied character-for-character from the text below. Do not
   paraphrase, summarise, translate or repair them. If no sentence states the
   fact outright, return [] rather than composing one.
1. Accuracy over completion: If "N/A", use "N/A".
2. Assay Type: Look for brief mentions of the expression system or preparation (e.g., "recombinant expression in insect cells", "purified from liver", "cell lysate").
3. Acceptor specificity: Be precise.
4. Donor must be a chemical substrate name, never a protein or family name.
5. donor_quotes must explicitly support positive use by the selected assayed entity, not a reagent list, negative result, or another enzyme. Genetic disruption and glycan analysis alone do not demonstrate donor usage.
6. Preserve truncations, tags and mutations in construct_details and verbatim construct_quotes. A soluble truncation of the target protein may be target-derived evidence, but its construct must remain attached; do not describe it as a full-length wild-type assay. Mutant-specific altered specificity must remain unresolved for the target.

Output strictly in JSON format: {{ 
  "entity_assayed": "specific protein name as written in source, or Unknown",
  "matched_entity_id": "accession from context, or Unknown",
  "entity_relation": "target|homolog|unresolved",
  "entity_ambiguous": true,
  "identity_quotes": ["verbatim passage identifying the assayed protein, organism and construct"],
  "construct_details": "tested residue range, deletions, tags and mutations, or Unknown",
  "construct_quotes": ["verbatim construct description, or []"],
  "assay_type": "...", 
  "donor": "...", 
  "acceptors_positive": ["specific acceptor substrate(s) used in assays, or []"],
  "acceptor_classes": ["broad biological acceptor class(es), or []"],
  "acceptor_evidence_type": "assay|product_validation|structure_ligand|annotation|inferred|unknown",
  "acceptor_confidence": "high|medium|low|unknown",
  "kinetics": "...", 
  "product_validation": "...",
  "classification": {{ "family": "Extract family or N/A", "fold": "Extract fold or N/A" }},
  "donor_quotes": ["verbatim sentence(s) copied exactly from the text that state the donor, or []"],
  "acceptor_quotes": ["verbatim sentence(s) copied exactly from the text that state the acceptor, or []"]
}}

Use acceptor confidence conservatively:
- high: target-enzyme assay, kinetic measurement, product validation, or structure with acceptor/product ligand.
- medium: explicit biological product/acceptor for the target enzyme but not a direct assay substrate.
- low: annotation or pathway inference only.
- unknown: no acceptor evidence.

Source text: {text}
"""


# The model's context window (prompt + answer, in tokens). Ollama does not
# reject a prompt that is too long: it silently keeps only the last tokens, so
# the instructions, title and abstract at the start are what get lost. Text is
# therefore budgeted here, conservatively, and anything longer is read in parts.
CONTEXT_TOKENS = int(os.getenv("OLLAMA_NUM_CTX", "32768"))
OUTPUT_RESERVE_TOKENS = 4096
CHARS_PER_TOKEN = 3.0          # measured 3.3-3.8 on PMC full texts; rounded down
WINDOW_OVERLAP_CHARS = 1500    # a statement spanning a cut is read whole in one part
_SENTENCE_END = re.compile(r'(?<=[.!?])\s+(?=[A-Z(\[])')


def _text_budget_chars(context=None) -> int:
    overhead = len(_extraction_prompt("", context))
    return int((CONTEXT_TOKENS - OUTPUT_RESERVE_TOKENS) * CHARS_PER_TOKEN) - overhead


def _text_windows(text: str, size: int, overlap: int = WINDOW_OVERLAP_CHARS) -> list:
    """Consecutive windows of whole sentences, each sharing its last `overlap`
    characters with the next, covering every character of `text`."""
    pieces = []
    for sentence in _SENTENCE_END.split(" ".join(str(text).split())):
        pieces += [sentence[i:i + size] for i in range(0, len(sentence), size)] or [""]
    windows, current, length = [], [], 0
    for piece in pieces:
        if current and length + len(piece) + 1 > size:
            windows.append(" ".join(current))
            carry, carry_len = [], 0
            for prior in reversed(current):
                if carry_len + len(prior) + 1 > overlap:
                    break
                carry.insert(0, prior)
                carry_len += len(prior) + 1
            current, length = carry, carry_len
        current.append(piece)
        length += len(piece) + 1
    if current:
        windows.append(" ".join(current))
    return windows


def run_extraction_stage(llm, text, context=None, header=None):
    """
    Stage 2: Extract biochemical properties.

    A text that fits the model's context is read in one call. A longer one is
    read in overlapping parts, each opened with the title and abstract
    (`header`) so the protein's identity is in view, and the parts' findings
    are merged. Nothing is dropped to make a paper fit.
    """
    text = str(text or "")
    budget = _text_budget_chars(context)
    if len(text) <= budget:
        return _extract_once(llm, text, context)
    header = " ".join(str(header or "").split())
    windows = _text_windows(text, max(budget - len(header) - 64, budget // 2))
    print(f" -> Text is {len(text)} chars, over the {budget}-char budget; reading it in {len(windows)} parts")
    parts = []
    for i, window in enumerate(windows, 1):
        lead = f"{header}\n\n[Full text, part {i} of {len(windows)}]\n" if header and i > 1 else ""
        parts.append(_extract_once(llm, lead + window, context))
    return _merge_extractions(parts, text)


def _merge_extractions(parts: list, text: str) -> dict:
    """One paper's findings from several parts of its text.

    Claims are kept only from parts that agree on who was assayed: if one part
    attributes the work to the target and another to a homolog, the paper is
    left unresolved rather than mixing the two.
    """
    ok = [p for p in parts if not p.get("extract_error")]
    if not ok:
        return parts[0]
    claiming = [p for p in ok if p.get("donors_positive") or p.get("acceptors")]
    scopes = {p.get("attribution_scope") for p in claiming} - {"unresolved", None}
    if len(scopes) == 1:
        scope = scopes.pop()
        contributors = [p for p in claiming if p.get("attribution_scope") == scope]
    else:
        scope = "unresolved"
        contributors = claiming or ok

    def union(key, source=contributors):
        return list(dict.fromkeys(v for p in source for v in (p.get(key) or [])))

    def joined(key):
        values = [p.get(key) for p in contributors if p.get(key) not in (None, "", "N/A", "Unknown")]
        return " | ".join(dict.fromkeys(values)) or "N/A"

    first = contributors[0]
    merged = dict(first)
    merged.update({
        "donors_positive": union("donors_positive"),
        "unverified_donors": union("unverified_donors", ok),
        "donor_quotes": union("donor_quotes"),
        "acceptor_quotes": union("acceptor_quotes"),
        "acceptors": union("acceptors"),
        "acceptor_classes": union("acceptor_classes"),
        "identity_quotes": union("identity_quotes"),
        "construct_quotes": union("construct_quotes"),
        "construct_details": joined("construct_details") if union("construct_quotes") else "Unknown",
        "assay_type": joined("assay_type"),
        "kinetics": joined("kinetics"),
        "product_validation": joined("product_validation"),
        "attribution_scope": scope,
        "raw_extraction": {"parts": [p.get("raw_extraction") for p in parts]},
        "source_text": " ".join(text.split())[:4000],
        "source_text_chars": len(text),
        "source_text_truncated": len(" ".join(text.split())) > 4000,
        "parts_read": len(parts),
        "context_overflow": any(p.get("context_overflow") for p in parts),
    })
    return merged


def _extract_once(llm, text, context=None):
    """One extraction call over a text that fits the context budget."""
    prompt = _extraction_prompt(text, context)
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        # Belt and braces: if the budget estimate was ever wrong, say so
        # instead of trusting an answer to a silently truncated prompt.
        used = (getattr(response, "usage_metadata", None) or {}).get("input_tokens") \
            or (getattr(response, "response_metadata", None) or {}).get("prompt_eval_count") or 0
        context_overflow = bool(used and used >= CONTEXT_TOKENS - 8)
        if context_overflow:
            print(f" !! Prompt filled the {CONTEXT_TOKENS}-token context ({used} tokens); the model may not have seen all of it")
        content = response.content.replace("```json", "").replace("```", "").strip()
        data = json.loads(content)
        
        def _as_list(value, separators=(",", " and ")):
            if not value or value == "N/A":
                return []
            if isinstance(value, list):
                return [str(v).strip() for v in value if str(v).strip() and str(v).strip() != "N/A"]
            text_value = str(value)
            for sep in separators:
                text_value = text_value.replace(sep, "|")
            return [v.strip() for v in text_value.split("|") if v.strip() and v.strip() != "N/A"]

        def _as_text(value, default="N/A"):
            if isinstance(value, (list, tuple, set)):
                value = ", ".join(str(v).strip() for v in value if str(v).strip())
            elif isinstance(value, dict):
                value = json.dumps(value, ensure_ascii=False, sort_keys=True)
            cleaned = " ".join(str(value or "").split())
            return cleaned or default

        donors = _as_list(data.get('donors') or data.get('donor'), separators=(" and ", ","))
        acceptors = _as_list(data.get('acceptors_positive') or data.get('acceptors') or data.get('acceptor'))
        acceptor_classes = _as_list(data.get('acceptor_classes'))

        # A quoted sentence is only useful as provenance if it is genuinely in the
        # source, so each one is checked against the text the model was given and
        # anything that is not found verbatim is dropped. Otherwise the quote is
        # just more model output wearing the costume of evidence.
        donor_quotes = verified_quotes(data.get('donor_quotes'), text)
        acceptor_quotes = verified_quotes(data.get('acceptor_quotes'), text)
        accepted_donors = supported_donors(donors, donor_quotes)
        scope, identity_quotes = validate_attribution(data, text, context)

        construct_quotes = verified_quotes(data.get('construct_quotes'), text)
        assay_type = _as_text(data.get('assay_type'))
        if construct_quotes:
            assay_type += " | Tested construct: " + " ".join(construct_quotes)
        result = {
            "construct_details": _as_text(data.get('construct_details')) if construct_quotes else "Unknown",
            "construct_quotes": construct_quotes,
            "extract_error": None,
            "assay_type": assay_type,
            "donor_quotes": donor_quotes,
            "acceptor_quotes": acceptor_quotes,
            # What the model actually read. Capped: a full-text extraction can run
            # to tens of thousands of characters, and this is stored per paper in
            # every artifacts.json. The quotes above are the precise provenance;
            # this is surrounding context.
            "source_text": " ".join(str(text or "").split())[:4000],
            "source_text_chars": len(str(text or "")),
            "source_text_truncated": len(" ".join(str(text or "").split())) > 4000,
            "donors_positive": accepted_donors,
            "raw_extraction": data,
            "unverified_donors": [d for d in donors if d not in accepted_donors],
            "validation_version": SCHEMA_VERSION,
            "attribution_scope": scope,
            "identity_quotes": identity_quotes,
            "attribution_context": context or {},
            "donors_negative": [],
            "acceptors": acceptors if acceptor_quotes else [],
            "acceptor_classes": acceptor_classes if acceptor_quotes else [],
            "acceptor_evidence_type": data.get('acceptor_evidence_type', 'unknown'),
            "acceptor_confidence": data.get('acceptor_confidence', 'unknown'),
            "kinetics": _as_text(data.get('kinetics')),
            "product_validation": _as_text(data.get('product_validation')),
            "entity_assayed": known(data.get("entity_assayed")) or "Unknown",
            "classification": data.get('classification', {}), # New field
            "parts_read": 1,
            "context_overflow": context_overflow,
            # We will embellish pmid later in loop, or pass it in? 
            # The loop sets 'source_paper'. We can't access pmid here unless passed.
            # But the caller loop has it. Let's return only extraction here.
        }
        return result
        
    except Exception as e:
        print(f"Extraction LLM Error: {e}")
        return {
            "extract_error": str(e),
            "donors_positive": [],
            "donors_negative": [],
            "acceptors": [],
            "assay_type": "Unknown",
            "entity_assayed": "Unknown",
            "source_paper": "Unknown"
        }
