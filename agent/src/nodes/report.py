from src.utils.evidence_validation import evidence_scope, SCHEMA_VERSION
from src.state import AgentState

import json
import os
import re as _re
import html
from typing import List, Dict, Any

from src.tools.glydentify import run_glydentify_inference, run_glydentify_annotate
from src.tools.structure_client import acquire_structure


# All prediction consumers must exclude web attention-selection metadata.
# Keep it available as metadata, never as a donor probability column.
PREDICTION_METADATA_KEYS = frozenset({
    "Uniprot", "uniprot", "id", "name", "predicted_donor", "donor",
    "score", "confidence", "attention", "attention_score", "attn", "attn_score",
    "selected_attention_donor", "selected_attention_score",
})


class ReferenceManager:
    def __init__(self, pub_lookup: dict | None = None, evidence_by_pmid: dict | None = None):
        self.refs = []  # list[dict]
        self.lookup = {}  # citation_key -> id
        self.pub_lookup = pub_lookup or {}
        self.evidence_by_pmid = evidence_by_pmid or {}

    @staticmethod
    def _display_value(value: Any, default: str = "N/A") -> str:
        """Render LLM fields safely when a schema-conforming scalar drifts."""
        if isinstance(value, (list, tuple, set)):
            parts = [
                ReferenceManager._display_value(item, default="")
                for item in value
            ]
            return ", ".join(part for part in parts if part) or default
        if isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        cleaned = " ".join(str(value or "").split())
        return cleaned or default

    def add(self, citation: str) -> int:
        if not citation:
            return None
        clean = " ".join(str(citation).strip().split())
        if clean in {"Unknown", "N/A", "NA", "None", "N/A (Genomic Context)"}:
            return None
        if clean.lower().startswith("n/a") or clean.lower().startswith("genomic context"):
            return None

        pmid = None
        if "PMID:" in clean:
            pmid = clean.split("PMID:")[-1].split("]")[0].split(")")[0].strip()
            if pmid:
                pmid = str(pmid)

        key = f"PMID:{pmid}" if pmid else clean
        if key not in self.lookup:
            ref_id = len(self.refs) + 1
            meta = self.pub_lookup.get(pmid, {}) if pmid else {}
            self.refs.append(
                {
                    "id": ref_id,
                    "key": key,
                    "pmid": pmid,
                    "doi": meta.get("doi"),
                    "title": meta.get("title"),
                    "authors": meta.get("authors"),
                    "journal": meta.get("journal"),
                    "year": meta.get("year"),
                    "category": meta.get("category"),
                    "found_via": meta.get("found_via"),
                    "abstract": meta.get("abstract"),
                    "has_full_text": meta.get("has_full_text"),
                    "raw_citation": clean,
                }
            )
            self.lookup[key] = ref_id
        return self.lookup[key]

    @staticmethod
    def _linkify_ref(ref: str) -> str:
        """Embed hyperlinks for PMIDs and DOIs found in a citation string."""
        import re
        # PMID: 12345678
        ref = re.sub(
            r'PMID:\s*(\d+)',
            lambda m: f'<a href="https://pubmed.ncbi.nlm.nih.gov/{m.group(1)}/" target="_blank">PMID: {m.group(1)}</a>',
            ref,
        )
        # DOI: 10.xxxx/... or https://doi.org/...
        ref = re.sub(
            r'(https?://doi\.org/|DOI:\s*)(10\.[^\s,;]+)',
            lambda m: f'<a href="https://doi.org/{m.group(2)}" target="_blank">DOI: {m.group(2)}</a>',
            ref,
        )
        return ref

    def get_bibliography(self, section_num: int = 7) -> list:
        lines = []
        if self.refs:
            lines.append(f"## {section_num}. References")

            def _clean_abstract(txt: str) -> str:
                t = " ".join((txt or "").split())
                low = t.lower()
                # PubMed "abstract" responses sometimes contain author/citation headers.
                if "author information:" in low:
                    t = t[: low.index("author information:")].strip()
                    low = t.lower()
                # Remove leading "1. Journal ... doi: ... " header-like preamble.
                if "doi:" in low:
                    doi_pos = low.find("doi:")
                    dot_pos = t.find(".", doi_pos)
                    if dot_pos != -1 and dot_pos + 1 < len(t):
                        t = t[dot_pos + 1 :].strip()
                return t

            grouped_cards: dict[str, list[str]] = {"donor_acceptor": [], "genomic_context": [], "other": []}

            for ref in self.refs:
                rid = ref["id"]
                pmid = ref.get("pmid")
                doi = ref.get("doi")
                title = ref.get("title") or ref.get("raw_citation") or (f"PMID: {pmid}" if pmid else "")
                authors = ref.get("authors") or ""
                journal = ref.get("journal") or ""
                year = ref.get("year") or ""
                abstract = ref.get("abstract") or ""
                has_full = ref.get("has_full_text")
                if not any([title, pmid, doi, authors, journal, year, abstract]):
                    continue

                if doi:
                    href = f"https://doi.org/{doi.strip().removeprefix('https://doi.org/').removeprefix('http://doi.org/')}"
                elif pmid:
                    href = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                else:
                    href = None

                title_html = (
                    f'<a href="{href}" target="_blank">{title}</a>' if href else html.escape(title)
                )
                meta_bits = " · ".join([b for b in [authors, journal, year] if b])
                meta_html = f'<div style="font-size:0.88em;color:#64748b;margin-top:2px;">{html.escape(meta_bits)}</div>' if meta_bits else ""

                ev_bits = []
                supports_present = False
                if pmid and pmid in self.evidence_by_pmid:
                    for e in self.evidence_by_pmid[pmid]:
                        donors = ", ".join(e.get("donors_positive", []) or []) or "N/A"
                        acceptors = ", ".join(e.get("acceptors", []) or []) or "N/A"
                        assay = self._display_value(e.get("assay_type"))
                        ev_bits.append(
                            "<div class='support-grid'>"
                            "<div class='support-field'><span>Donor</span>"
                            f"<strong>{html.escape(donors)}</strong></div>"
                            "<div class='support-field'><span>Acceptor</span>"
                            f"<strong>{html.escape(acceptors)}</strong></div>"
                            "<div class='support-field support-field-wide'><span>Assay</span>"
                            f"<strong>{html.escape(assay)}</strong></div>"
                            "</div>"
                        )
                        # The sentences the extraction was based on, verified to
                        # appear verbatim in the text the model read. Included so
                        # a reader can check the call rather than trust it.
                        _quotes = [
                            q for q in (
                                (e.get("donor_quotes") or []) + (e.get("acceptor_quotes") or [])
                            ) if q
                        ]
                        if _quotes:
                            _read = "full text" if e.get("has_full_text") else "abstract"
                            _chars = e.get("source_text_chars") or 0
                            _qhtml = "".join(
                                f"<blockquote class='support-quote'>{html.escape(q)}</blockquote>"
                                for q in dict.fromkeys(_quotes)
                            )
                            ev_bits.append(
                                "<details class='support-quotes'>"
                                f"<summary>Supporting text ({len(dict.fromkeys(_quotes))}) "
                                f"— read {_read}, {_chars} chars</summary>"
                                f"{_qhtml}"
                                "</details>"
                            )
                    supports_present = bool(ev_bits)
                ev_html = f"<div class='support-list'>{''.join(ev_bits)}</div>" if ev_bits else ""

                cleaned = _clean_abstract(abstract)
                summary = cleaned.strip()
                if len(summary) > 520:
                    summary = summary[:520].rsplit(" ", 1)[0] + "…"
                summary_html = (
                    f'<div style="margin-top:8px;color:#334155;">{html.escape(summary)}</div>'
                    if summary
                    else ""
                )

                access_icon = "✓" if has_full else "✗"
                access_label = "Full text available" if has_full else "Abstract only"
                access_html = f'<div style="margin-top:8px;font-size:0.85em;color:#64748b;">{access_icon} {access_label}</div>'

                card_html = (
                    f'<div id="ref-{rid}" style="padding:10px 12px;border:1px solid #e2e8f0;'
                    f'border-radius:10px;margin:10px 0;background:#ffffff;">'
                    f'<div style="font-weight:700;">[{rid}] {title_html}</div>'
                    f"{meta_html}"
                    f"{summary_html}"
                    f"{ev_html}"
                    f"{access_html}"
                    f"</div>"
                )

                category = ref.get("category")
                if supports_present:
                    grouped_cards["donor_acceptor"].append(card_html)
                elif category == "Low_Yield":
                    grouped_cards["genomic_context"].append(card_html)
                else:
                    grouped_cards["other"].append(card_html)

            def _add_group(title: str, key: str) -> None:
                cards = grouped_cards.get(key) or []
                if not cards:
                    return
                lines.append(f"### {title}")
                lines.extend(cards)

            _add_group("Donor–Acceptor Info", "donor_acceptor")
            _add_group("High-Throughput / Genomic Context", "genomic_context")
            _add_group("Other", "other")
        return lines



_UNIPROT_RE = _re.compile(
    r'^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$'
)
_NCBI_ACC_RE = _re.compile(r'^([A-Z]{2}_\d+|[A-Z]{3}\d{5,})(\.\d+)?$')  # NP_/XP_/WP_ or AAA12345 style
_PDB_RE = _re.compile(r'^[0-9][A-Za-z0-9]{3}$')
_AF_RE = _re.compile(r'^AF-')

_DONOR_PATTERNS: list[tuple[str, str]] = [
    ("UDP-GalNAc", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:GalNAc|N\s*[-\u2010-\u2015]?\s*acetyl\s*galactosamine|N\s*[-\u2010-\u2015]?\s*acetylgalactosamine)\b"),
    ("UDP-GlcNAc", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:GlcNAc|N\s*[-\u2010-\u2015]?\s*acetyl\s*glucosamine|N\s*[-\u2010-\u2015]?\s*acetylglucosamine)\b"),
    ("UDP-GalA", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:GalA|galacturonic\s+acid)\b"),
    ("UDP-GlcA", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:GlcA|glucuronic\s+acid)\b"),
    ("UDP-Gal", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:Gal|galactose)\b"),
    ("UDP-Glc", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:Glc|glucose)\b"),
    ("UDP-Xyl", r"\bUDP\s*[-\u2010-\u2015]?\s*(?:Xyl|xylose)\b"),
    ("GDP-Man", r"\bGDP\s*[-\u2010-\u2015]?\s*(?:Man|mannose)\b"),
    ("dTDP-Rha", r"\bdTDP\s*[-\u2010-\u2015]?\s*(?:Rha|rhamnose)\b"),
    ("CMP-Neu5Ac", r"\bCMP\s*[-\u2010-\u2015]?\s*(?:Neu5Ac|sialic\s+acid)\b"),
]



_SYNTHETIC_SOURCE_VALUES = {"", "Unknown", "N/A", "NA", "None", "N/A (Genomic Context)"}
_GLYDENTIFY_CHECKPOINT_BY_FOLD = {
    "GT-A": "checkpoints/saprot_unimol/gta/",
    "GT-B": "checkpoints/saprot_unimol/gtb/",
}


def _is_synthetic_context_evidence(e: dict) -> bool:
    entity = str(e.get("entity_assayed") or "").lower()
    source = " ".join(str(e.get("source_paper") or "").strip().split())
    assay = str(e.get("assay_type") or "").lower()
    return (
        "genomic context" in entity
        or "genomic neighborhood" in assay
        or source in _SYNTHETIC_SOURCE_VALUES
        or source.lower().startswith("n/a")
    )


def _cluster_result_from_legacy_evidence(evidence: list[dict]) -> dict | None:
    for e in evidence:
        if not _is_synthetic_context_evidence(e):
            continue
        donors = e.get("donors_positive") or []
        return {
            "predicted_donor": donors[0] if donors else "Unknown",
            "reasoning": e.get("product_validation") or "Legacy genomic-context inference.",
            "method": e.get("assay_type") or "Genomic Neighborhood Analysis (Guilt by Association)",
        }
    return None


def _glydentify_checkpoint_for_fold(fold: str | None) -> str | None:
    if not fold:
        return None
    return _GLYDENTIFY_CHECKPOINT_BY_FOLD.get(str(fold).strip().upper())


def canonicalize_donor_text(text: str) -> list[str]:
    """Return display-friendly donor sugar names found in extracted text."""
    if not text:
        return []

    hits: list[tuple[int, str]] = []
    for canonical, pattern in _DONOR_PATTERNS:
        for match in _re.finditer(pattern, text, flags=_re.IGNORECASE):
            hits.append((match.start(), canonical))

    seen: set[str] = set()
    ordered: list[str] = []
    for _, canonical in sorted(hits, key=lambda item: item[0]):
        if canonical not in seen:
            seen.add(canonical)
            ordered.append(canonical)

    if ordered:
        return ordered

    cleaned = " ".join(str(text).replace("\u2011", "-").split())
    if cleaned and cleaned.lower() not in {"n/a", "none", "unknown", "no_evidence"}:
        return [cleaned]
    return []


def canonicalize_evidence_donors(ev_list: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for evidence in ev_list:
        for raw in evidence.get("donors_positive", []) or []:
            for donor in canonicalize_donor_text(str(raw)):
                seen.setdefault(donor, None)
    return list(seen.keys())


def raw_evidence_donors(ev_list: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for evidence in ev_list:
        for donor in evidence.get("donors_positive", []) or []:
            donor_s = " ".join(str(donor).split())
            if donor_s:
                seen.setdefault(donor_s, None)
    return list(seen.keys())


_ACCEPTOR_PATTERNS: list[tuple[str, str]] = [
    ("H-antigen", r"\b(?:H\s*[-\u2010-\u2015]?\s*antigen|Fuc\s*α?\s*1\s*[-\u2010-\u2015]?\s*2\s*Gal|Fucalpha1\s*[-\u2010-\u2015]?\s*2Gal|ABO\(H\))\b"),
    ("GAG / chondroitin sulfate", r"\b(?:chondroitin|CS\s+oligosaccharide|GAG|glycosaminoglycan)\b"),
    ("GAG / heparan sulfate", r"\b(?:heparan|heparin)\b"),
    ("dolichyl-phosphate-linked glycan", r"\b(?:dolichyl|dolichol|Dol\s*[-\u2010-\u2015]?\s*P|DPM|dolichyl\s*phosphate)\b"),
    ("undecaprenyl-phosphate-linked glycan", r"\b(?:Und\s*[-\u2010-\u2015]?\s*PP|UndPP|undecaprenyl|C55\s*[-\u2010-\u2015]?\s*P)\b"),
    ("poly-LacNAc / lactosamine glycan", r"\b(?:LacNAc|lacto\s*[-\u2010-\u2015]?\s*N\s*[-\u2010-\u2015]?\s*neotetraose|LNnT|poly\s*[-\u2010-\u2015]?\s*N\s*[-\u2010-\u2015]?\s*acetyl\s*[-\u2010-\u2015]?\s*lactosamine)\b"),
    ("LPS / O-antigen", r"\b(?:LPS|lipopolysaccharide|O\s*[-\u2010-\u2015]?\s*antigen)\b"),
    ("capsule / exopolysaccharide", r"\b(?:capsule|capsular|exopolysaccharide|EPS)\b"),
    ("peptidoglycan", r"\bpeptidoglycan\b"),
    ("teichoic acid", r"\bteichoic\s+acid\b"),
    ("N-glycan", r"\b(?:N\s*[-\u2010-\u2015]?\s*glycan|N\s*[-\u2010-\u2015]?\s*linked|S\s*[-\u2010-\u2015]?\s*layer)\b"),
    ("O-glycan", r"\b(?:O\s*[-\u2010-\u2015]?\s*glycan|O\s*[-\u2010-\u2015]?\s*linked)\b"),
    ("glycolipid", r"\bglycolipid\b"),
    ("xylan", r"\bxylan\b"),
    ("pectin", r"\bpectin\b"),
    ("cell-wall polysaccharide", r"\b(?:cell\s*[-\u2010-\u2015]?\s*wall|cellulose|hemicellulose|arabinogalactan)\b"),
    ("glycoprotein", r"\bglycoprotein\b"),
]


def canonicalize_acceptor_text(text: str, allow_freetext: bool = True) -> list[str]:
    """Return display-friendly acceptor names/classes found in extracted text.

    ``allow_freetext`` controls the fallback when no known acceptor pattern
    matches. For text an LLM extracted as an acceptor, echoing it back is
    reasonable. For synthesised context strings it is not: the whole blob would
    be returned as if it were an acceptor name.
    """
    if not text:
        return []

    hits: list[tuple[int, str]] = []
    for canonical, pattern in _ACCEPTOR_PATTERNS:
        for match in _re.finditer(pattern, text, flags=_re.IGNORECASE):
            hits.append((match.start(), canonical))

    seen: set[str] = set()
    ordered: list[str] = []
    for _, canonical in sorted(hits, key=lambda item: item[0]):
        if canonical not in seen:
            seen.add(canonical)
            ordered.append(canonical)

    if ordered:
        return ordered

    if not allow_freetext:
        return []

    cleaned = " ".join(str(text).replace("\u2011", "-").split())
    if cleaned and cleaned.lower() not in {"n/a", "none", "unknown", "no_evidence"}:
        return [cleaned]
    return []


def _canonicalize_acceptor_field(ev_list: list[dict], field: str) -> list[str]:
    seen: dict[str, None] = {}
    for evidence in ev_list:
        for raw in evidence.get(field, []) or []:
            for acceptor in canonicalize_acceptor_text(str(raw)):
                seen.setdefault(acceptor, None)
    return list(seen.keys())


def canonicalize_evidence_acceptors(ev_list: list[dict]) -> list[str]:
    """Specific acceptors that were assayed.

    Deliberately excludes ``acceptor_classes``. Merging the two produced lists
    that looked duplicated, because a class is usually a restatement of a
    member at a coarser level -- e.g. "para-nitrophenyl glycoside" alongside
    "fucose-alpha-p-nitrophenyl (Fuc-alpha-pNp)". Classes are reported
    separately by canonicalize_evidence_acceptor_classes.
    """
    return _canonicalize_acceptor_field(ev_list, "acceptors")


def canonicalize_evidence_acceptor_classes(ev_list: list[dict]) -> list[str]:
    """Acceptor classes, with any that merely restate a specific acceptor dropped."""
    specific = {a.casefold() for a in canonicalize_evidence_acceptors(ev_list)}
    classes = _canonicalize_acceptor_field(ev_list, "acceptor_classes")
    return [c for c in classes if c.casefold() not in specific]


def raw_evidence_acceptors(ev_list: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for evidence in ev_list:
        for acceptor in evidence.get("acceptors", []) or []:
            acceptor_s = " ".join(str(acceptor).split())
            if acceptor_s:
                seen.setdefault(acceptor_s, None)
    return list(seen.keys())


def infer_acceptors_from_context(
    organism: str,
    lineage: str,
    metadata: dict,
    cazy_family: str | None,
) -> tuple[list[str], str]:
    """Infer broad acceptor classes from annotation/context only; always low confidence."""
    context = " ".join(
        str(v or "")
        for v in [
            organism,
            lineage,
            cazy_family,
            metadata.get("protein_name"),
            metadata.get("gene_name"),
            metadata.get("ec_number"),
        ]
    )
    # Pattern matches only. Without this the fallback returned the entire
    # concatenated context -- organism, lineage, family, protein name, EC number
    # -- as a single "acceptor", and its truthiness also suppressed the lineage
    # heuristics below.
    inferred = canonicalize_acceptor_text(context, allow_freetext=False)
    if inferred:
        return inferred, "protein annotation / taxonomy context"

    low = context.lower()
    if any(term in low for term in ["bacteria", "proteobacteria", "firmicutes", "actinobacteria"]):
        return ["cell envelope glycan"], "organism lineage context"
    if any(term in low for term in ["archaea", "euryarchaeota", "crenarchaeota"]):
        return ["S-layer or lipid-linked glycan"], "organism lineage context"
    if any(term in low for term in ["viridiplantae", "streptophyta", "arabidopsis", "plant"]):
        return ["cell-wall polysaccharide"], "organism lineage context"
    if any(term in low for term in ["metazoa", "mammalia", "homo sapiens", "mus musculus"]):
        return ["glycoprotein or glycolipid glycan"], "organism lineage context"
    return [], ""



def _uniprot_link(uid: str) -> str:
    if not uid or uid in ("Unknown", "N/A"):
        return uid
    return f'<a href="https://www.uniprot.org/uniprot/{uid}" target="_blank">{uid}</a>'


def _ncbi_protein_link(acc: str) -> str:
    if not acc or acc in ("Unknown", "N/A"):
        return acc
    return f'<a href="https://www.ncbi.nlm.nih.gov/protein/{acc}" target="_blank">{acc}</a>'


def _protein_link(acc: str) -> str:
    """Auto-detect UniProt vs NCBI accession and return the appropriate link."""
    if not acc or acc in ("Unknown", "N/A"):
        return acc
    if _UNIPROT_RE.match(acc):
        return _uniprot_link(acc)
    if _NCBI_ACC_RE.match(acc):
        return _ncbi_protein_link(acc)
    # Fallback: try UniProt
    return _uniprot_link(acc)


def _homolog_annotation(hit: dict) -> str:
    """Display the database title, without the organism already in its column."""
    annotation = str(hit.get("function") or "").strip()
    organism = hit.get("organism")
    suffix = f" [{organism}]" if organism else ""
    if suffix and annotation.endswith(suffix):
        annotation = annotation[:-len(suffix)].strip()
    return annotation or "Not available"


def _taxon_link(taxon_id) -> str:
    s = str(taxon_id) if taxon_id else ""
    if not s or s == "N/A":
        return s
    return f'<a href="https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id={s}" target="_blank">{s}</a>'


def _structure_ref_link(ref: str) -> str:
    """Link PDB IDs to RCSB and AlphaFold IDs to the EBI viewer."""
    r = ref.strip()
    if _PDB_RE.match(r):
        return f'<a href="https://www.rcsb.org/structure/{r.upper()}" target="_blank">{r}</a>'
    if _AF_RE.match(r):
        uid = r[3:].split("-")[0]  # AF-<UniProtID>-F1 → UniProtID
        return f'<a href="https://alphafold.ebi.ac.uk/entry/{uid}" target="_blank">{r}</a>'
    return r


def _pubmed_link(pmid) -> str:
    s = str(pmid).strip() if pmid else ""
    if not s or s == "N/A":
        return s
    return f'<a href="https://pubmed.ncbi.nlm.nih.gov/{s}/" target="_blank">PMID: {s}</a>'


def _doi_link(doi: str) -> str:
    if not doi or doi == "N/A":
        return doi
    clean = doi.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    return f'<a href="https://doi.org/{clean}" target="_blank">DOI: {clean}</a>'


def _conf_badge(conf_str: str) -> str:
    c = (conf_str or "").lower()
    cls = "badge-high" if c == "high" else "badge-medium" if c == "medium" else "badge-low"
    return f'<span class="badge {cls}">{conf_str or "Unknown"}</span>'


def _get_evidence_level(direct_evidence, homology_evidence_items) -> str:
    if direct_evidence:
        return "Direct Experimental Evidence"
    elif homology_evidence_items:
        return "Homolog-Based Evidence"
    return "Predicted Only"


def generate_report(state: AgentState) -> dict:
    """
    Step 6: Report Generation.
    Goal: Consolidate all evidence into a structured Markdown/HTML report.
    """
    print("--- Step 6: Report Generation ---")

    # --- Extract core state ---
    input_query = state.get("input_query", "N/A")
    primary_id = state.get("primary_id") or "Unknown"
    organism = state.get("organism") or "Unknown"

    meta = state.get("metadata", {})
    taxon_id = meta.get("taxon_id", "N/A")
    lineage = ", ".join(meta.get("lineage", [])) if meta.get("lineage") else "N/A"
    ec_number = meta.get("ec_number", "N/A")
    structure_refs = meta.get("structure_refs", [])
    structure_source = meta.get("structure_source", "Unknown Model")
    local_structure_path = meta.get("local_structure_path")

    cazy = state.get("cazy_family", "Unknown")
    structural_fold = state.get("predicted_fold")
    conf = state.get("family_confidence", "None")
    tax_evidence = state.get("taxonomy_evidence", {})
    inferred_fold = tax_evidence.get("Inferred_Fold")
    # The curated family-to-fold map first; Foldseek only when it gives none.
    display_fold = inferred_fold or structural_fold
    fold_source = "family_mapping" if inferred_fold else "foldseek" if structural_fold else None

    dbcan_e = tax_evidence.get("dbCAN_E_Value", "N/A")
    dbcan_score = tax_evidence.get("dbCAN_BitScore", "N/A")
    fs_score = tax_evidence.get("Foldseek_Score", "N/A")

    tier_a = state.get("tier_a_hits", [])
    tier_b = state.get("tier_b_hits", [])

    raw_evidence_list = state.get("extracted_evidence", []) or []
    publication_audit = {
        str(p.get("pmid")): p for p in state.get("relevant_publications", []) or []
        if p.get("pmid")
    }
    evidence_list = []
    for original in raw_evidence_list:
        if _is_synthetic_context_evidence(original):
            continue
        e = dict(original)
        if "has_full_text" not in e:
            audit = publication_audit.get(str(e.get("pmid")), {})
            e["has_full_text"] = bool(audit.get("has_full_text"))
        evidence_list.append(e)
    cluster_context = state.get("cluster_analysis_result") or _cluster_result_from_legacy_evidence(raw_evidence_list)

    evidence_by_pmid: dict[str, list] = {}
    for e in evidence_list:
        pmid = str(e.get("pmid", "")).strip()
        if pmid:
            evidence_by_pmid.setdefault(pmid, []).append(e)
        else:
            src = e.get("source_paper", "") or ""
            if "PMID:" in src:
                pm = src.split("PMID:")[-1].split("]")[0].split(")")[0].strip()
                if pm:
                    evidence_by_pmid.setdefault(str(pm), []).append(e)

    pub_lookup = {str(p.get("pmid", "")).strip(): p for p in state.get("relevant_publications", []) or [] if p.get("pmid")}
    refs = ReferenceManager(pub_lookup=pub_lookup, evidence_by_pmid=evidence_by_pmid)

    # --- Glydentify structural prediction + attention annotation ---
    # When a structure is available we always run:
    #   1. inference.py  → donor predictions
    #   2. annotate.py   → writes per-residue attention into PDB B-factor column
    # The raw PDB (b-factors = pLDDT / placeholder) is only used when
    # Glydentify itself fails (Docker unavailable, model crash, etc.).
    #
    # If the web frontend already ran Glydentify and supplied predictions via
    # state["glydentify_predictions"], we use those directly and skip the
    # internal Docker-based inference step.
    _web_predictions: List[Dict[str, Any]] | None = state.get("glydentify_predictions") or None
    _force_inference: bool = bool(state.get("force_glydentify_inference", False))
    fold_checkpoint = _glydentify_checkpoint_for_fold(display_fold)
    glydentify_checkpoint = (os.environ.get("GLYDENTIFY_CHECKPOINT") or fold_checkpoint) if fold_checkpoint else None
    glydentify_skip_reason = None
    if not display_fold:
        glydentify_skip_reason = "Skipped: fold is unknown, so the correct Glydentify fold checkpoint cannot be selected."
    elif not fold_checkpoint:
        glydentify_skip_reason = f"Skipped: fold {display_fold} is not supported by the configured Glydentify checkpoints."

    if _web_predictions and glydentify_skip_reason:
        print(f"Ignoring supplied Glydentify predictions: {glydentify_skip_reason}")
    glydentify_summary: List[Dict[str, Any]] | None = _web_predictions if not glydentify_skip_reason else None
    # Skip internal inference when web predictions are present, unless explicitly
    # overridden by force_glydentify_inference (debug/fallback path).
    _skip_inference: bool = bool(glydentify_summary) and not _force_inference

    pdb_for_viewer: str | None = None
    attention_annotated: bool = False
    annotated_pdb_path: str | None = None

    # If the web frontend already produced an attention-annotated CIF, use it
    # directly so the report embeds the correct per-residue attention scores
    # without re-running inference.
    _web_cif: str | None = state.get("web_annotated_cif")
    if _skip_inference and _web_cif and os.path.exists(_web_cif):
        with open(_web_cif) as _f:
            pdb_for_viewer = _f.read()
        attention_annotated = True
        print(f"Using web-supplied attention CIF: {_web_cif}")

    # Glydentify prediction CSV stores donor sugar scores as probabilities (0..1).
    # The UI logic expects "prediction score > 50" in percent terms, so we compare
    # probability*100 > 50 (or keep values >1 as already-percent).
    glydentify_pred_score_threshold_pct = 50.0

    def _glydentify_pred_score_to_pct(v: Any) -> float | None:
        try:
            f = float(v)
        except Exception:
            return None
        return f * 100.0 if f <= 1.0 else f

    if local_structure_path and os.path.exists(local_structure_path) and not _skip_inference and glydentify_checkpoint:
        checkpoint = glydentify_checkpoint
        print(f"Using Glydentify checkpoint for {display_fold}: {checkpoint}")
        try:
            # Step 1: Inference — get donor predictions
            glyd_result = run_glydentify_inference.invoke(
                {
                    "input_dir": os.path.abspath(os.path.dirname(local_structure_path)),
                    "checkpoint": checkpoint,
                    "model_type": "saprot",
                    "batch_size": 6,
                    "plddt_threshold": 70.0,
                    "device": "cuda:0",
                    "parse_only": True,  # generates saprot_sequences CSV from PDB files first
                }
            )
            if isinstance(glyd_result, dict) and "error" not in glyd_result:
                summary = glyd_result.get("summary")
                if isinstance(summary, list):
                    glydentify_summary = summary
            else:
                print(f"Glydentify inference error: {glyd_result.get('error', glyd_result)}")

            # Step 2: Annotate — write attention scores into B-factor column.
            # Requires the highest donor whose prediction score exceeds threshold.
            predicted_donor_for_annot = None
            if glydentify_summary:
                for row in glydentify_summary:
                    _skip = PREDICTION_METADATA_KEYS

                    # If the wrapper exposes a single predicted donor + confidence, prefer it.
                    donor = row.get("predicted_donor") or row.get("donor")
                    s = row.get("score") or row.get("confidence")
                    if donor:
                        pct = _glydentify_pred_score_to_pct(s)
                        if pct is not None and pct > glydentify_pred_score_threshold_pct:
                            predicted_donor_for_annot = donor
                            break

                    # Otherwise, infer from CSV probability columns (one column per donor sugar).
                    prob_cols: Dict[str, float] = {}
                    for k, v in row.items():
                        if k in _skip:
                            continue
                        try:
                            prob_cols[k] = float(v)
                        except Exception:
                            continue

                    donor_candidates: Dict[str, float] = {}
                    for d, score in prob_cols.items():
                        pct = _glydentify_pred_score_to_pct(score)
                        if pct is not None and pct > glydentify_pred_score_threshold_pct:
                            donor_candidates[d] = score

                    if donor_candidates:
                        predicted_donor_for_annot = max(donor_candidates, key=lambda k: donor_candidates[k])
                        break

            if predicted_donor_for_annot:
                print(f"Running attention annotation for donor: {predicted_donor_for_annot}")
                annot_result = run_glydentify_annotate(
                    pdb_path=local_structure_path,
                    checkpoint=checkpoint,
                    target_donor=predicted_donor_for_annot,
                    model_type="saprot",
                    plddt_threshold=70.0,
                    device="cuda:0",
                )
                if isinstance(annot_result, dict) and "annotated_pdb" in annot_result:
                    pdb_for_viewer = annot_result["annotated_pdb"]
                    attention_annotated = True
                    print("Attention annotation succeeded.")
                    # Persist annotated PDB into session directory so the hosted viewer uses it.
                    try:
                        session_dir = state.get("session_dir") or "results"
                        os.makedirs(session_dir, exist_ok=True)
                        annotated_pdb_path = os.path.join(session_dir, "attention_annotated.pdb")

                        def _scale_bfactor_0_1_to_0_100(pdb_txt: str) -> str:
                            out = []
                            for line in pdb_txt.splitlines(True):
                                if line.startswith(("ATOM", "HETATM")) and len(line) >= 66:
                                    bf_str = line[60:66]
                                    try:
                                        bf = float(bf_str)
                                    except Exception:
                                        out.append(line)
                                        continue
                                    if 0.0 <= bf <= 1.0:
                                        bf = bf * 100.0
                                        out.append(f"{line[:60]}{bf:6.2f}{line[66:]}")
                                    else:
                                        out.append(line)
                                else:
                                    out.append(line)
                            return "".join(out)

                        # Mol* "uncertainty" coloring expects 0–100; attention is 0–1, so rescale for visualization.
                        pdb_to_write = _scale_bfactor_0_1_to_0_100(pdb_for_viewer)
                        with open(annotated_pdb_path, "w") as f:
                            f.write(pdb_to_write)
                        meta["annotated_structure_path"] = annotated_pdb_path
                    except Exception as e:
                        print(f"Failed to persist annotated PDB: {e}")
                else:
                    print(f"Annotation failed: {annot_result.get('error', 'Unknown error')}")
            else:
                print("No predicted donor from inference; skipping annotation.")

        except Exception as e:
            print(f"Glydentify integration failed: {e}")

        # Fallback: show raw structure (b-factors = pLDDT / placeholder, not attention)
        if not pdb_for_viewer:
            print("Falling back to raw PDB (no attention scores in B-factor column).")
            with open(local_structure_path, "r") as f:
                pdb_for_viewer = f.read()
    elif local_structure_path and os.path.exists(local_structure_path) and glydentify_skip_reason:
        print(glydentify_skip_reason)
        with open(local_structure_path, "r") as f:
            pdb_for_viewer = f.read()

    # Retrieval provenance and legacy Target placeholders cannot establish
    # the identity of an assayed protein. Keep unresolved extractions visible.
    perfect_homologs = set(state.get("identical_accessions") or [])
    direct_evidence = [e for e in evidence_list if evidence_scope(e) == "direct"]
    homology_evidence_items = [e for e in evidence_list if evidence_scope(e) == "homolog"]
    unresolved_evidence = [e for e in evidence_list if evidence_scope(e) == "unresolved"]

    # --- Pre-compute: executive summary data ---
    predicted_donor = "Unknown"
    predicted_donor_source = ""
    if glydentify_summary:
        for row in glydentify_summary:
            _skip = PREDICTION_METADATA_KEYS

            # Prefer using exposed donor + confidence, if present.
            donor = row.get("predicted_donor") or row.get("donor")
            s = row.get("score") or row.get("confidence")
            if donor:
                pct = _glydentify_pred_score_to_pct(s)
                if pct is not None and pct > glydentify_pred_score_threshold_pct:
                    predicted_donor = donor
                    predicted_donor_source = "Glydentify structural prediction"
                    break

            prob_cols: Dict[str, float] = {}
            for k, v in row.items():
                if k in _skip:
                    continue
                try:
                    prob_cols[k] = float(v)
                except Exception:
                    continue

            donor_candidates: Dict[str, float] = {}
            for d, score in prob_cols.items():
                pct = _glydentify_pred_score_to_pct(score)
                if pct is not None and pct > glydentify_pred_score_threshold_pct:
                    donor_candidates[d] = score

            if donor_candidates:
                predicted_donor = max(donor_candidates, key=lambda k: donor_candidates[k])
                predicted_donor_source = "Glydentify structural prediction"
                break
    if predicted_donor == "Unknown" and direct_evidence:
        for e in direct_evidence:
            pos = e.get('donors_positive', [])
            if pos:
                predicted_donor = pos[0]
                predicted_donor_source = "Direct literature evidence"
                break

    evidence_level = _get_evidence_level(direct_evidence, homology_evidence_items)
    high_yield_count = sum(1 for p in state.get('relevant_publications', []) if p.get('category') == 'High_Yield')
    top_homolog_str = f"{tier_a[0]['id']} ({tier_a[0]['identity']}% identity)" if tier_a else "None found"

    # --- Build Markdown ---
    lines = []
    lines.append(f"# Glydentify Report: {primary_id}\n")
    lines.append(f"**Date Generated**: {os.popen('date').read().strip()}\n")

    # ── Section 1: Input & Protein Information ────────────────────────────────
    input_type = state.get("input_type") or "Unknown"
    protein_name = meta.get("protein_name")
    gene_name = meta.get("gene_name")

    seq_len = len(state.get("canonical_sequence") or "")

    lines.append("## 1. Input & Protein Information")
    lines.append(f"- **Query**: `{input_query}`")
    lines.append(f"- **Input Type**: {input_type}")
    lines.append(f"- **Primary ID**: {_protein_link(primary_id)}")
    if protein_name:
        lines.append(f"- **Protein Name**: {protein_name}")
    if gene_name:
        lines.append(f"- **Gene Name**: {gene_name}")
    if organism and organism != "Unknown":
        taxon_str = f" (Taxon ID: {_taxon_link(taxon_id)})" if taxon_id and taxon_id != "N/A" else ""
        lines.append(f"- **Organism**: {organism}{taxon_str}")
    if lineage and lineage != "N/A":
        lines.append(f"- **Lineage**: {lineage}")
    if ec_number and ec_number != "N/A":
        ec_source = "UniProt" if input_type == "UniProt" else "annotation"
        lines.append(f"- **EC Number**: {ec_number} (Source: {ec_source})")
    lines.append(f"- **Sequence Length**: {seq_len} aa")
    seq_source = state.get("sequence_source") or meta.get("sequence_source")
    if seq_source:
        lines.append(f"- **Sequence Source**: {seq_source}")
    if meta.get("accession_status"):
        lines.append(f"- **Accession Status**: {meta.get('accession_status')}")
    if meta.get("uniparc_id"):
        lines.append(f"- **UniParc Fallback ID**: {meta.get('uniparc_id')}")
    if meta.get("sequence_recovery"):
        rec = meta.get("sequence_recovery") or {}
        lines.append(f"- **Sequence Recovery**: {rec.get('source')} from chain {rec.get('chain_id')} ({rec.get('length')} aa)")
    if perfect_homologs:
        linked = ', '.join(_protein_link(h) for h in perfect_homologs)
        lines.append(f"- **Identical Entries** (same sequence, different accessions): {linked}")
    lines.append("")

    if structure_refs or structure_source:
        lines.append("### Structure")
        lines.append(f"- **Model Used for Analysis**: {structure_source}")
        if structure_refs:
            lines.append("- **Available**: " + ", ".join(_structure_ref_link(r) for r in structure_refs))
        lines.append("")

    if state.get("canonical_sequence"):
        seq = state.get("canonical_sequence")
        seq_escaped = seq.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        lines.append(
            f'<details><summary><b>Sequence ({seq_len} aa)</b></summary>'
            f'<div class="code-wrapper">'
            f'<button class="copy-btn" aria-label="Copy sequence">'
            f'<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2"></rect>'
            f'<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>'
            f'</button>'
            f'<pre class="code-block"><code>{seq_escaped}</code></pre>'
            f'</div>'
            f'</details>\n'
        )
    lines.append("")

    # ── Section 3: Family Classification & Structure ──────────────────────────
    lines.append("## 2. Family Classification & Structure")

    lines.append("### Family Classification")
    lines.append(f"- **Family**: **{cazy}**")
    lines.append(f"- **Confidence**: {_conf_badge(conf)}")
    lines.append(f"- **Source**: dbCAN (E-Value: {dbcan_e}, BitScore: {dbcan_score})")
    lines.append("")

    if glydentify_summary:
        lines.append("### Glydentify Donor Prediction (Saprot)")
        if glydentify_checkpoint:
            lines.append(f"- **Checkpoint**: `{glydentify_checkpoint}`")
        _id_cols = {"Uniprot", "uniprot", "id", "name"}
        for row in glydentify_summary:
            target = next((row[c] for c in _id_cols if c in row), primary_id)

            _skip = PREDICTION_METADATA_KEYS
            prob_cols: Dict[str, float] = {}
            for k, v in row.items():
                if k in _skip:
                    continue
                try:
                    prob_cols[k] = float(v)
                except Exception:
                    continue

            donor_candidates: Dict[str, float] = {}
            for d, score in prob_cols.items():
                pct = _glydentify_pred_score_to_pct(score)
                if pct is not None and pct > glydentify_pred_score_threshold_pct:
                    donor_candidates[d] = score

            selected_list = ""
            if donor_candidates:
                selected_sorted = sorted(donor_candidates.items(), key=lambda kv: kv[1], reverse=True)
                selected_list = ", ".join(
                    f"{donor} ({_glydentify_pred_score_to_pct(score):.2f}%)" for donor, score in selected_sorted
                )
                lines.append(f"- **Target**: {target} — **Attention-eligible donors (> {glydentify_pred_score_threshold_pct:.0f}%)**: {selected_list}")
            else:
                lines.append(
                    f"- **Target**: {target} — No donor sugar exceeds {glydentify_pred_score_threshold_pct:.0f}% prediction score (attention annotation skipped)."
                )

            if prob_cols:
                lines.append("")
                lines.append(f"**Donor sugar prediction scores (Target: {target})**")
                lines.append("")
                lines.append("| Donor sugar | Score (prob) | Score (%) |")
                lines.append("|---|---:|---:|")
                for donor, score in sorted(prob_cols.items(), key=lambda kv: kv[1], reverse=True):
                    pct = _glydentify_pred_score_to_pct(score)
                    sel = " **selected**" if donor in donor_candidates else ""
                    donor_disp = html.escape(str(donor))
                    pct_disp = f"{pct:.2f}%" if pct is not None else "—"
                    lines.append(f"| {donor_disp}{sel} | {score:.4f} | {pct_disp} |")
        lines.append("")
    elif glydentify_skip_reason:
        lines.append("### Glydentify Donor Prediction (Saprot)")
        lines.append(f"- {glydentify_skip_reason}")
        lines.append("")

    # How close the query is to what the model was trained on. This belongs in
    # the report, not only in the UI: it is the caveat a reader needs to weigh
    # the prediction above, and the report is what gets shared.
    _ts = state.get("training_similarity") or {}
    if _ts.get("available"):
        lines.append("### Similarity to Training Data")
        _fold = (_ts.get("fold") or "").upper()
        _scope = f"{_fold} training set" if _fold else "training set (both folds)"
        _search = _ts.get("search") or {}
        if _ts.get("detected") is False or _ts.get("max_identity") is None:
            # Not zero: nothing aligned above the threshold, so identity is
            # undefined. Printing 0% would imply a measurement.
            lines.append(
                f"- **Max identity to {_scope}**: **none detected** "
                f"(no alignment at MMseqs2 sensitivity {_search.get('sensitivity', '5.7')}, "
                f"E-value <= {_search.get('evalue', 0.001)})"
            )
        else:
            lines.append(
                f"- **Max identity to {_scope}**: **{_ts.get('max_identity')}%** "
                f"({_ts.get('band')})"
            )
        _closest = _ts.get("closest") or {}
        if _closest:
            lines.append(
                f"- **Closest training sequence**: {_closest.get('accession')} "
                f"({_closest.get('identity')}% identity, "
                f"{_closest.get('query_coverage')}% query coverage"
                + (f", labelled {_closest.get('donor')}" if _closest.get("donor") else "")
                + ")"
            )
        _by_fold = _ts.get("by_fold") or {}
        if len(_by_fold) > 1:
            _other = ", ".join(
                f"{f.upper()} {v.get('max_identity')}%" for f, v in sorted(_by_fold.items())
            )
            lines.append(f"- **Per fold**: {_other}")
        if _ts.get("fold_note"):
            lines.append(f"- {_ts['fold_note']}")
        lines.append(f"- {_ts.get('interpretation')}")
        lines.append(
            "- _Computed with MMseqs2 against the Glydentify training sequences._"
        )
        lines.append("")
    elif _ts and _ts.get("reason"):
        lines.append("### Similarity to Training Data")
        lines.append(f"- Not available: {_ts['reason']}")
        lines.append("")

    lines.append("### Fold Prediction")
    fold_display = "**Unknown** (Requires de novo structure prediction)"
    if inferred_fold:
        fold_display = f"**{inferred_fold}** (Inferred from Family {cazy} mapping)"
    elif structural_fold:
        fs_template = tax_evidence.get("Foldseek_Template", "N/A")
        fs_tm = tax_evidence.get("Foldseek_TMScore", fs_score)
        fold_display = f"**{structural_fold}** (Foldseek 3D alignment, TM-score: {fs_tm}, Template: {fs_template})"
    lines.append(f"- **Consensus Fold**: {fold_display}")
    lines.append("")

    # ── Section 4: Homology Landscape ─────────────────────────────────────────
    lines.append("## 3. Homology Landscape")

    if tier_a:
        lines.append("### Tier A Homologs (≥40% Identity)\n")
        lines.append("| ID | Organism | Identity% | Query coverage% | EC | Database annotation |")
        lines.append("|---|---|---|---|---|---|")
        for hit in tier_a:
            hid = _protein_link(hit['id'])
            org = hit.get('organism', 'Unknown')
            ident = hit['identity']
            cov = hit.get('query_cover', hit.get('coverage', 'N/A'))
            ec = hit.get('ec_number', 'N/A')
            func = html.escape(_homolog_annotation(hit)).replace('|', '&#124;')
            lines.append(f"| {hid} | {org} | {ident} | {cov} | {ec} | {func} |")
        lines.append("")
    else:
        lines.append("No Tier A homologs found (≥40% identity).\n")

    if tier_b:
        rows = "".join(
            f"<tr><td>{_protein_link(h['id'])}</td><td>{h.get('organism','Unknown')}</td>"
            f"<td>{h['identity']}</td><td>{h.get('query_cover', h.get('coverage', 'N/A'))}</td>"
            f"<td>{h.get('ec_number','N/A')}</td><td>{html.escape(_homolog_annotation(h))}</td></tr>"
            for h in tier_b
        )
        lines.append(
            "<details><summary><b>Tier B Homologs (&lt;40% Identity)</b></summary>"
            "<table><thead><tr><th>ID</th><th>Organism</th><th>Identity%</th>"
            "<th>Query coverage%</th><th>EC</th><th>Database annotation</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
            "</details>\n"
        )

    if tier_a or tier_b:
        lines.append(
            "Database annotations are protein names or record descriptions, which may be "
            "locus identifiers. They do not by themselves establish experimental function.\n"
        )

    # ── Section 5: Evidence Analysis ──────────────────────────────────────────
    lines.append("## 4. Evidence Analysis")

    def _render_evidence_item(e, label_prefix=""):
        source_txt = e.get("source_paper")
        ref_id = refs.add(source_txt)
        citation = f'<a href="#ref-{ref_id}" class="evidence-ref">[{ref_id}]</a>' if ref_id else ""

        donors = ", ".join(e.get("donors_positive", []) or []) or "N/A"
        acceptors = ", ".join(e.get("acceptors", []) or []) or "N/A"
        assay = e.get("assay_type", "N/A") or "N/A"
        kinetics = e.get("kinetics", "N/A") or "N/A"

        cls = e.get("classification", {}) or {}
        family = cls.get("family", "N/A")
        fold = cls.get("fold", "N/A")
        claims = []
        if family and family != "N/A" and len(str(family)) < 15 and " " not in str(family).strip():
            claims.append(f"Family={family}")
        if fold and fold != "N/A":
            claims.append(f"Fold={fold}")

        claims_html = (
            f"<div class='evidence-claims'><span class='evidence-claims-label'>Classification:</span> {html.escape(', '.join(claims))}</div>"
            if claims
            else ""
        )

        return (
            "<div class='evidence-card'>"
            f"<div class='evidence-card-top'>"
            f"<div class='evidence-title'>Evidence {citation}{label_prefix}</div>"
            f"</div>"
            f"<div class='evidence-body'>"
            f"<div class='evidence-field'><div class='evidence-label'>Donor</div><div class='evidence-value'>{html.escape(donors)}</div></div>"
            f"<div class='evidence-field'><div class='evidence-label'>Acceptor</div><div class='evidence-value'>{html.escape(acceptors)}</div></div>"
            f"<div class='evidence-field'><div class='evidence-label'>Assay</div><div class='evidence-value'>{html.escape(str(assay))}</div></div>"
            f"<div class='evidence-field'><div class='evidence-label'>Kinetics</div><div class='evidence-value'>{html.escape(str(kinetics))}</div></div>"
            f"</div>"
            f"{claims_html}"
            "</div>"
        )

    if direct_evidence:
        lines.append("### Direct Experimental Evidence")
        for e in direct_evidence:
            lines.append(_render_evidence_item(e))
    else:
        lines.append("No direct experimental evidence found in analyzed literature.\n")

    if homology_evidence_items:
        lines.append("### Homolog-Based Evidence")
        pub_lookup = {str(p.get('pmid', '')): p for p in state.get('relevant_publications', [])}
        tier_a_ids = {h['id']: h for h in tier_a}
        tier_b_ids = {h['id']: h for h in tier_b}

        for e in homology_evidence_items:
            epmid = str(e.get('pmid', ''))
            if not epmid and 'PMID:' in e.get('source_paper', ''):
                epmid = e['source_paper'].split('PMID:')[-1].split(')')[0].strip()
            source_pub = pub_lookup.get(epmid, {})
            found_via = source_pub.get('found_via', '')

            conf_label = ""
            if found_via.startswith("homolog_"):
                hit_id = found_via[len("homolog_"):]
                if hit_id in tier_a_ids:
                    h = tier_a_ids[hit_id]
                    conf_label = f" — *Close Homolog (Tier A, {h['identity']}% ID)*"
                elif hit_id in tier_b_ids:
                    h = tier_b_ids[hit_id]
                    conf_label = f" — *Distant Homolog (Tier B, {h['identity']}% ID)*"
            lines.append(_render_evidence_item(e, label_prefix=conf_label))
        lines.append("")

    if unresolved_evidence:
        lines.append("### Unresolved literature extractions")
        lines.append("These extractions are retained for source review; they do not establish target or homolog biochemical support.")
        for e in unresolved_evidence:
            lines.append(_render_evidence_item(e, label_prefix=" — Attribution unverified"))

    if cluster_context:
        donor = cluster_context.get("predicted_donor") or "Unknown"
        method = cluster_context.get("method") or "Genomic Neighborhood Analysis (Guilt by Association)"
        reasoning = cluster_context.get("reasoning") or "No reasoning recorded."
        lines.append("### Genomic Context Inference")
        lines.append("This is a hypothesis from neighboring genes, not publication-backed experimental evidence.")
        lines.append(f"- **Predicted donor**: {html.escape(str(donor))}")
        lines.append(f"- **Method**: {html.escape(str(method))}")
        lines.append(f"- **Rationale**: {html.escape(str(reasoning))}")
        lines.append("")

    # ── Section 6: References ──────────────────────────────────────────────────
    lines.extend(refs.get_bibliography(section_num=6))
    lines.append("")

    report_content = "\n".join(lines)

    # --- Save Report ---
    session_dir = state.get("session_dir") or "results"
    os.makedirs(session_dir, exist_ok=True)
    base_filename = f"report_{primary_id.replace(':', '_') if primary_id else 'generated'}"
    report_path_md = os.path.join(session_dir, f"{base_filename}.md")
    report_path_html = os.path.join(session_dir, f"{base_filename}.html")

    with open(report_path_md, "w") as f:
        f.write(report_content)

    import markdown
    html_body = markdown.markdown(report_content, extensions=["tables", "fenced_code", "md_in_html"])

    viewer_block = ""
    if pdb_for_viewer:
        pdb_json = json.dumps(pdb_for_viewer)
        if attention_annotated:
            viewer_caption = (
                "<p style='margin:6px 0 0;font-size:0.85em;color:#555;'>"
                "Color = Glydentify attention score (B-factor column): "
                "<span style='color:#3333cc;'>&#9632;</span> low &rarr; "
                "<span style='color:#33aa33;'>&#9632;</span> mid &rarr; "
                "<span style='color:#cc3333;'>&#9632;</span> high attention"
                "</p>"
            )
        else:
            viewer_caption = (
                "<p style='margin:6px 0 0;font-size:0.85em;color:#888;'>"
                "Color = B-factor (pLDDT / placeholder) — attention annotation unavailable."
                "</p>"
            )
        viewer_block = f"""
<div style="margin-top:40px;">
  <h3 style="margin-bottom:4px;">3D Structure Viewer</h3>
  {viewer_caption}
  <div id="structure-viewer" style="width:100%;height:520px;border:1px solid #e1e4e8;border-radius:4px;margin-top:8px;"></div>
</div>
<script src="https://unpkg.com/ngl@latest/dist/ngl.js"></script>
<script>
  (function () {{
    var pdbData = {pdb_json};
    var stage = new NGL.Stage("structure-viewer", {{ backgroundColor: "white" }});
    stage.loadFile(new Blob([pdbData], {{ type: "text/plain" }}), {{ ext: "pdb" }}).then(function (comp) {{
      comp.addRepresentation("cartoon", {{
        colorScheme: "bfactor",
        colorScale: "RdYlBu",
        colorReverse: true
      }});
      stage.autoView();
    }});
    window.addEventListener("resize", function () {{ stage.handleResize(); }});
  }})();
</script>
"""

    direct_acceptor_chips = canonicalize_evidence_acceptors(direct_evidence)
    homolog_acceptor_chips = canonicalize_evidence_acceptors(homology_evidence_items)
    direct_acceptor_class_chips = canonicalize_evidence_acceptor_classes(direct_evidence)
    homolog_acceptor_class_chips = canonicalize_evidence_acceptor_classes(homology_evidence_items)
    direct_acceptor_raw = raw_evidence_acceptors(direct_evidence)
    homolog_acceptor_raw = raw_evidence_acceptors(homology_evidence_items)
    inferred_acceptor_chips, inferred_acceptor_basis = infer_acceptors_from_context(
        organism=organism,
        lineage=lineage,
        metadata=meta,
        cazy_family=state.get("cazy_family"),
    )
    if direct_acceptor_chips:
        acceptor_evidence_level = "Direct Experimental Evidence"
        acceptor_basis = "direct target literature evidence"
    elif homolog_acceptor_chips:
        acceptor_evidence_level = "Homolog-Based Evidence"
        acceptor_basis = "homolog literature evidence"
    elif inferred_acceptor_chips:
        acceptor_evidence_level = "Inferred from Context"
        acceptor_basis = inferred_acceptor_basis
    else:
        acceptor_evidence_level = "Unknown"
        acceptor_basis = "no acceptor evidence found"

    predicted_donor_score = None
    if glydentify_summary:
        for row in glydentify_summary:
            _skip = PREDICTION_METADATA_KEYS

            prob_cols: Dict[str, float] = {}
            for k, v in row.items():
                if k in _skip:
                    continue
                try:
                    prob_cols[k] = float(v)
                except Exception:
                    continue

            if not prob_cols:
                continue

            qualifying_scores: List[float] = []
            for score in prob_cols.values():
                pct = _glydentify_pred_score_to_pct(score)
                if pct is not None and pct > glydentify_pred_score_threshold_pct:
                    qualifying_scores.append(score)

            if qualifying_scores:
                predicted_donor_score = float(max(qualifying_scores))
                break

    fold_note = "Foldseek 3D alignment" if fold_source == "foldseek" else "Family-to-fold mapping" if fold_source == "family_mapping" else "Not available"
    mapping_reference = tax_evidence.get("Family_Fold_Mapping") or {}
    fold_reference_html = ""
    if fold_source == "family_mapping" and mapping_reference.get("url"):
        fold_reference_html = (
            f'<small><a href="{html.escape(mapping_reference["url"], quote=True)}">'
            f'{html.escape(mapping_reference.get("reference") or "Mapping reference")}</a></small>'
        )
    acceptor_summary = direct_acceptor_chips or homolog_acceptor_chips or inferred_acceptor_chips
    acceptor_summary_label = ", ".join(acceptor_summary) if acceptor_summary else "Unknown"
    acceptor_summary_note = acceptor_evidence_level
    donor_score_label = ""
    if predicted_donor_score is not None:
        try:
            donor_score_label = f" ({_glydentify_pred_score_to_pct(predicted_donor_score):.1f}%)"
        except Exception:
            donor_score_label = ""
    summary_html = f"""
<section class="report-summary">
  <div class="summary-eyebrow">Quick Summary</div>
  <div class="summary-grid">
    <div class="summary-item"><span>Protein ID</span><strong>{_protein_link(primary_id)}</strong></div>
    <div class="summary-item"><span>Organism</span><strong>{html.escape(organism or 'Unknown')}</strong></div>
    <div class="summary-item"><span>CAZy family</span><strong>{html.escape(str(cazy or 'Unknown'))}</strong></div>
    <div class="summary-item"><span>Fold</span><strong>{html.escape(str(display_fold or 'Unknown'))}</strong><small>{html.escape(fold_note)}</small>{fold_reference_html}</div>
    <div class="summary-item"><span>Predicted donor</span><strong>{html.escape(str(predicted_donor or 'Unknown'))}{html.escape(donor_score_label)}</strong></div>
    <div class="summary-item"><span>Acceptor evidence</span><strong>{html.escape(acceptor_summary_label)}</strong><small>{html.escape(acceptor_summary_note)}</small></div>
    <div class="summary-item"><span>Evidence level</span><strong>{html.escape(evidence_level)}</strong></div>
  </div>
</section>
"""

    html_template = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
    body {{
        font-family: -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
        line-height: 1.6;
        color: #24292e;
        max-width: 960px;
        margin: 0 auto;
        padding: 40px;
    }}
    h1, h2, h3 {{ border-bottom: 1px solid #eaecef; padding-bottom: .3em; }}
    code {{ background-color: #f6f8fa; padding: 0.2em 0.4em; border-radius: 3px; }}
    pre {{ background-color: #f6f8fa; padding: 16px; overflow: auto; border-radius: 3px; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 16px; }}
    th, td {{ padding: 6px 13px; border: 1px solid #dfe2e5; }}
    th {{ background-color: #f6f8fa; font-weight: 600; }}
    tr:nth-child(2n) {{ background-color: #f6f8fa; }}
    blockquote {{ border-left: 0.25em solid #dfe2e5; color: #6a737d; padding: 0 1em; margin: 0; }}
    details {{ margin-bottom: 16px; }}
    summary {{ cursor: pointer; font-weight: bold; }}
    .exec-summary {{
        background-color: #f0f7ff;
        border-left: 4px solid #0366d6;
        padding: 12px 20px;
        border-radius: 4px;
        margin-bottom: 24px;
    }}
    .badge {{
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.85em;
        font-weight: bold;
        margin-left: 4px;
    }}
    .badge-high {{ background-color: #d4edda; color: #155724; }}
    .badge-medium {{ background-color: #fff3cd; color: #856404; }}
    .badge-low {{ background-color: #f8d7da; color: #721c24; }}
    .code-wrapper {{
        position: relative;
        background: #0d1117;
        border-radius: 12px;
        overflow: hidden;
        margin-top: 8px;
    }}
    .code-block {{
        margin: 0;
        padding: 18px 56px 18px 18px;
        color: #e6edf3;
        font-family: "SFMono-Regular", Menlo, Consolas, monospace;
        font-size: 13px;
        line-height: 1.5;
        overflow-x: auto;
        white-space: pre-wrap;
        word-break: break-all;
    }}
    .copy-btn {{
        position: absolute;
        top: 10px;
        right: 10px;
        width: 34px;
        height: 34px;
        border: 1px solid #30363d;
        border-radius: 8px;
        background: #161b22;
        display: flex;
        align-items: center;
        justify-content: center;
        cursor: pointer;
        transition: background 0.15s ease, border-color 0.15s ease;
    }}
    .copy-btn:hover {{ background: #21262d; border-color: #8b949e; }}
    .copy-btn svg {{
        width: 17px;
        height: 17px;
        stroke: #c9d1d9;
        fill: none;
        stroke-width: 2;
    }}
    .copy-btn.copied svg {{ stroke: #3fb950; }}
    .report-summary {{
        margin: 0 0 28px;
        border: 1px solid #d8e2ec;
        border-radius: 10px;
        background: #f8fafc;
        overflow: hidden;
    }}
    .summary-eyebrow {{
        padding: 10px 14px;
        border-bottom: 1px solid #d8e2ec;
        color: #465766;
        font-size: 0.78rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    .summary-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 1px;
        background: #d8e2ec;
    }}
    .summary-item {{
        min-width: 0;
        padding: 12px 14px;
        background: #ffffff;
    }}
    .summary-item span {{
        display: block;
        color: #64748b;
        font-size: 0.76rem;
        font-weight: 700;
        margin-bottom: 3px;
    }}
    .summary-item strong {{
        display: block;
        color: #0f172a;
        font-size: 0.94rem;
        overflow-wrap: anywhere;
    }}
    .summary-item small {{
        display: block;
        color: #64748b;
        margin-top: 2px;
    }}
    .evidence-card {{
        border: 1px solid #d8e2ec;
        border-radius: 10px;
        background: #ffffff;
        padding: 14px;
        margin: 12px 0;
    }}
    .evidence-card-top {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 10px;
        margin-bottom: 10px;
    }}
    .evidence-title {{
        color: #0f172a;
        font-size: 0.95rem;
        font-weight: 800;
    }}
    .evidence-ref {{
        color: #2563eb;
        font-weight: 800;
        text-decoration: none;
    }}
    .evidence-body {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 10px;
    }}
    .evidence-field {{
        min-width: 0;
        padding: 9px 10px;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        background: #f8fafc;
    }}
    .evidence-label {{
        color: #64748b;
        font-size: 0.76rem;
        font-weight: 800;
        margin-bottom: 3px;
    }}
    .evidence-value {{
        color: #0f172a;
        font-size: 0.88rem;
        overflow-wrap: anywhere;
    }}
    .evidence-claims {{
        margin-top: 10px;
        color: #475569;
        font-size: 0.84rem;
    }}
    .evidence-claims-label {{
        color: #334155;
        font-weight: 800;
    }}
    .support-list {{
        margin-top: 8px;
        display: grid;
        gap: 8px;
    }}
    .support-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 8px;
    }}
    .support-field {{
        min-width: 0;
        padding: 8px 10px;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        background: #f8fafc;
    }}
    .support-field-wide {{ grid-column: 1 / -1; }}
    .support-field span {{
        display: block;
        color: #64748b;
        font-size: 0.75rem;
        font-weight: 800;
        margin-bottom: 3px;
    }}
    .support-field strong {{
        color: #0f172a;
        font-weight: 500;
        overflow-wrap: anywhere;
    }}
    @media (max-width: 760px) {{
        body {{ padding: 20px; }}
        .summary-grid, .evidence-body, .support-grid {{ grid-template-columns: 1fr; }}
    }}
</style>
</head>
<body>
{summary_html}
{html_body}
{viewer_block}
<script>
  const copyIcon = '<rect x="9" y="9" width="11" height="11" rx="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>';
  const checkIcon = '<path d="M20 6L9 17l-5-5"></path>';
  document.querySelectorAll('.copy-btn').forEach(function(btn) {{
    btn.addEventListener('click', async function() {{
      var code = btn.nextElementSibling.innerText.trim();
      await navigator.clipboard.writeText(code);
      btn.classList.add('copied');
      btn.querySelector('svg').innerHTML = checkIcon;
      setTimeout(function() {{
        btn.classList.remove('copied');
        btn.querySelector('svg').innerHTML = copyIcon;
      }}, 1200);
    }});
  }});
</script>
</body>
</html>
"""

    with open(report_path_html, "w") as f:
        f.write(html_template)

    print(f"Reports saved to:\n- {report_path_md}\n- {report_path_html}")

    # Save conversation history
    messages = state.get("messages", [])
    conv_history = [
        {"role": getattr(m, "type", "unknown"),
         "content": m.content if hasattr(m, "content") else str(m)}
        for m in messages
    ]
    conv_path = os.path.join(session_dir, "conversation_history.json")
    with open(conv_path, "w") as f:
        json.dump(conv_history, f, indent=2)

    # Persist key summary fields for the hosted viewer (host.py)
    predicted_donor_score = None
    if glydentify_summary:
        for row in glydentify_summary:
            _skip = PREDICTION_METADATA_KEYS

            prob_cols: Dict[str, float] = {}
            for k, v in row.items():
                if k in _skip:
                    continue
                try:
                    prob_cols[k] = float(v)
                except Exception:
                    continue

            if not prob_cols:
                continue

            qualifying_scores: List[float] = []
            for score in prob_cols.values():
                pct = _glydentify_pred_score_to_pct(score)
                if pct is not None and pct > glydentify_pred_score_threshold_pct:
                    qualifying_scores.append(score)

            if qualifying_scores:
                predicted_donor_score = float(max(qualifying_scores))
                break

    # Also persist whether we actually ran Glydentify attention annotation,
    # so the hosted viewer can avoid treating unrelated B-factors as "attention".
    glydentify_attention_annotated = attention_annotated

    # Prefetch top homolog structures into the session dir (same acquisition pipeline as query).
    # This avoids depending on AlphaFold DB availability at viewing time.
    homolog_structure_paths: dict[str, str] = {}
    try:
        homolog_dir = os.path.join(session_dir, "homolog_structures")
        os.makedirs(homolog_dir, exist_ok=True)

        for h in (tier_a[:4] if tier_a else []):
            hid = (h.get("id") or "").strip()
            if not hid or hid in homolog_structure_paths:
                continue

            # Homologs: fetch only PDB/AFDB; do not allow ESMFold fallback.
            # Passing an empty/None sequence prevents the ESMFold stage in acquire_structure().
            struct = acquire_structure(metadata={}, sequence="", primary_id=hid, output_dir=homolog_dir)
            if struct.get("path"):
                homolog_structure_paths[hid] = struct["path"]
    except Exception as e:
        print(f"Homolog structure prefetch failed: {e}")

    # Flatten per-donor scores for the hosted viewer.
    # {donor_name: score_pct} sorted descending; only the first row is used.
    _skip_keys = PREDICTION_METADATA_KEYS
    donor_scores: dict[str, float] = {}
    if glydentify_summary:
        for row in glydentify_summary:
            for k, v in row.items():
                if k in _skip_keys:
                    continue
                try:
                    pct = _glydentify_pred_score_to_pct(float(v))
                    if pct is not None:
                        donor_scores[k] = round(pct, 2)
                except Exception:
                    continue
            if donor_scores:
                break

    # Compact literature evidence block for the hosted viewer summary.
    #
    # Bibliographic fields arrive from two places: metadata["publications"]
    # (UniProt, usually complete) and relevant_publications (search results,
    # often missing journal/authors/year). Merge both per PMID and prefer
    # whichever source actually has a value, so the citation line is filled in
    # whenever any source knows it.
    pub_lookup: dict[str, dict] = {}
    _pub_sources = [
        (state.get("metadata") or {}).get("publications") or [],
        state.get("relevant_publications") or [],
    ]
    for _source in _pub_sources:
        for _pub in _source:
            _pmid = str(_pub.get("pmid") or "").strip()
            if not _pmid:
                continue
            _merged = pub_lookup.setdefault(_pmid, {})
            for _field, _value in _pub.items():
                if _value not in (None, "") and _merged.get(_field) in (None, ""):
                    _merged[_field] = _value

    def _compact_paper(pmid: str) -> dict:
        # Titles, authors and journals are rendered as a citation, so they are
        # kept whole; truncating them mid-word produced unusable references.
        p = pub_lookup.get(pmid, {})
        return {
            "pmid":    pmid,
            "title":   p.get("title") or "",
            "year":    str(p.get("year") or ""),
            "authors": p.get("authors") or "",
            "journal": p.get("journal") or "",
            "doi":     p.get("doi") or "",
        }

    tier_hit_by_id = {h["id"]: h for h in (tier_a + tier_b) if h.get("id")}

    def _evidence_pmid(e: dict) -> str:
        pmid = str(e.get("pmid") or "")
        if not pmid and "PMID:" in e.get("source_paper", ""):
            pmid = e["source_paper"].split("PMID:")[-1].split(")")[0].strip()
        return pmid

    def _claim_rows(ev_list: list[dict], scope: str) -> list[dict]:
        rows: list[dict] = []
        for e in ev_list:
            pmid = _evidence_pmid(e)
            source_pub = pub_lookup.get(pmid, {})
            found_via = source_pub.get("found_via", "") or ""
            via_homolog = ""
            identity = ""
            if found_via.startswith("homolog_"):
                via_homolog = found_via[len("homolog_"):]
                hit = tier_hit_by_id.get(via_homolog, {})
                identity = str(hit.get("identity", ""))

            base = {
                "scope": scope,
                "entity_assayed": e.get("entity_assayed") or ("Target" if scope == "direct" else via_homolog),
                "pmid": pmid,
                "title": source_pub.get("title") or "",
                "year": source_pub.get("year") or "",
                "via_homolog": via_homolog,
                "identity": identity,
                "source_paper": e.get("source_paper") or "",
            }
            # The sentences the model quoted, verified verbatim against the text
            # it read. Attached per claim so a reader can check the call rather
            # than take it on trust.
            donor_quotes = [q for q in (e.get("donor_quotes") or []) if q]
            acceptor_quotes = [q for q in (e.get("acceptor_quotes") or []) if q]
            read_context = {
                "construct_details": e.get("construct_details") or "Unknown",
                "construct_quotes": e.get("construct_quotes") or [],
                "source_text": e.get("source_text") or "",
                "source_text_chars": e.get("source_text_chars") or 0,
                "source_text_truncated": bool(e.get("source_text_truncated")),
                "has_full_text": bool(e.get("has_full_text")),
            }
            for raw in e.get("donors_positive", []) or []:
                for donor in canonicalize_donor_text(str(raw)):
                    rows.append({
                        **base,
                        "kind": "donor",
                        "value": donor,
                        "raw": " ".join(str(raw).split()),
                        "quotes": donor_quotes,
                        **read_context,
                    })
            raw_acceptors = list(e.get("acceptors", []) or [])
            raw_acceptors.extend(e.get("acceptor_classes", []) or [])
            for raw in raw_acceptors:
                for acceptor in canonicalize_acceptor_text(str(raw)):
                    rows.append({
                        **base,
                        "kind": "acceptor",
                        "value": acceptor,
                        "raw": " ".join(str(raw).split()),
                        "quotes": acceptor_quotes,
                        **read_context,
                    })
        return rows

    def _unique_donors(ev_list: list[dict]) -> list[str]:
        seen: dict[str, None] = {}
        for e in ev_list:
            for d in (e.get("donors_positive") or []):
                if d:
                    seen[d] = None
        return list(seen.keys())

    direct_pmids_ordered: list[str] = []
    for e in direct_evidence:
        pmid = str(e.get("pmid") or "")
        if not pmid and "PMID:" in e.get("source_paper", ""):
            pmid = e["source_paper"].split("PMID:")[-1].split(")")[0].strip()
        if pmid and pmid not in direct_pmids_ordered:
            direct_pmids_ordered.append(pmid)

    homolog_pmids_ordered: list[str] = []
    homolog_paper_extras: dict[str, dict] = {}
    tier_a_by_id = {h["id"]: h for h in tier_a}
    for e in homology_evidence_items:
        pmid = str(e.get("pmid") or "")
        if not pmid and "PMID:" in e.get("source_paper", ""):
            pmid = e["source_paper"].split("PMID:")[-1].split(")")[0].strip()
        if pmid and pmid not in homolog_pmids_ordered:
            homolog_pmids_ordered.append(pmid)
            src_pub = pub_lookup.get(pmid, {})
            found_via = src_pub.get("found_via", "")
            via_id, via_ident = "", ""
            if found_via.startswith("homolog_"):
                via_id = found_via[len("homolog_"):]
                h_hit = tier_a_by_id.get(via_id, {})
                via_ident = str(h_hit.get("identity", ""))
            homolog_paper_extras[pmid] = {"via_homolog": via_id, "identity": via_ident}

    direct_donor_chips = canonicalize_evidence_donors(direct_evidence)
    homolog_donor_chips = canonicalize_evidence_donors(homology_evidence_items)
    direct_donor_raw = raw_evidence_donors(direct_evidence)
    homolog_donor_raw = raw_evidence_donors(homology_evidence_items)
    direct_claims = _claim_rows(direct_evidence, "direct")
    homolog_claims = _claim_rows(homology_evidence_items, "homolog")
    literature_evidence = {
        "evidence_level":          evidence_level,
        "high_yield_count":        high_yield_count,
        "direct_donors":           direct_donor_chips,
        "homolog_donors":          homolog_donor_chips,
        "direct_donor_chips":      direct_donor_chips,
        "homolog_donor_chips":     homolog_donor_chips,
        "direct_donor_raw":        direct_donor_raw,
        "homolog_donor_raw":       homolog_donor_raw,
        "donor_claims":            [c for c in direct_claims + homolog_claims if c.get("kind") == "donor"],
        "acceptor_claims":         [c for c in direct_claims + homolog_claims if c.get("kind") == "acceptor"],
        "acceptor_evidence_level": acceptor_evidence_level,
        "acceptor_basis":          acceptor_basis,
        # *_acceptors are backward-compatible aliases of the *_chips fields
        # below; consumers should read the *_chips names. Both are emitted so
        # older viewers keep working -- do not render both, or entries appear
        # twice.
        "direct_acceptors":        direct_acceptor_chips,
        "homolog_acceptors":       homolog_acceptor_chips,
        "inferred_acceptors":      inferred_acceptor_chips,
        "direct_acceptor_chips":   direct_acceptor_chips,
        "homolog_acceptor_chips":  homolog_acceptor_chips,
        "inferred_acceptor_chips": inferred_acceptor_chips,
        # Coarser class-level statements, kept apart from the specific
        # acceptors above so the two are not mistaken for duplicates.
        "direct_acceptor_class_chips":  direct_acceptor_class_chips,
        "homolog_acceptor_class_chips": homolog_acceptor_class_chips,
        "direct_acceptor_raw":     direct_acceptor_raw,
        "homolog_acceptor_raw":    homolog_acceptor_raw,
        # Only the first few papers are surfaced; the count of what was
        # considered is recorded in search_scope so the cap is visible.
        "direct_papers": [
            _compact_paper(p) for p in direct_pmids_ordered[:3]
        ],
        "papers_shown_limit": 3,
        "direct_papers_total": len(direct_pmids_ordered),
        "homolog_papers_total": len(homolog_pmids_ordered),
        "homolog_papers": [
            {**_compact_paper(p), **homolog_paper_extras.get(p, {})}
            for p in homolog_pmids_ordered[:3]
        ],
    }

    literature_evidence["unresolved_extractions_count"] = len(unresolved_evidence)

    artifacts = {
        "evidence_validation_version": SCHEMA_VERSION,
        "input_query": input_query,
        "primary_id": primary_id,
        "organism": organism,
        "cazy_family": state.get("cazy_family"),
        "predicted_fold": state.get("predicted_fold"),
        "display_fold": display_fold,
        "fold_source": fold_source,
        "family_confidence": state.get("family_confidence"),
        "canonical_sequence": state.get("canonical_sequence"),
        "sequence_length": len(state.get("canonical_sequence") or ""),
        "sequence_source": state.get("sequence_source") or meta.get("sequence_source"),
        "predicted_donor": predicted_donor,
        "predicted_donor_score": predicted_donor_score,
        "selected_attention_donor": (glydentify_summary or [{}])[0].get("selected_attention_donor"),
        "selected_attention_score": (glydentify_summary or [{}])[0].get("selected_attention_score"),
        "donor_scores": donor_scores,
        "literature_evidence": literature_evidence,
        "unresolved_literature_extractions": unresolved_evidence,
        "literature_candidate_audit": state.get("relevant_publications") or [],
        "glydentify_attention_annotated": glydentify_attention_annotated,
        "glydentify_checkpoint": glydentify_checkpoint,
        "glydentify_skip_reason": glydentify_skip_reason,
        "taxonomy_evidence": state.get("taxonomy_evidence"),
        # Which model produced this report. Recorded so a cached result can
        # state its own provenance rather than being implicitly attributed to
        # whatever model happens to be configured now.
        "llm_model": state.get("llm_model"),
        "training_similarity": state.get("training_similarity"),
        # Breadth of every search that fed this report.
        "search_scope": {
            "homology": state.get("homology_search_scope"),
            "literature_mode": (state.get("literature_search_mode") or "fast"),
            "literature_candidates_considered": len(state.get("relevant_publications") or []),
            "homolog_publications_considered": len(state.get("homolog_publications") or []),
            "homolog_literature": state.get("homolog_search_scope"),
            "papers_shown_limit": 3,
        },
        "metadata": {**meta, "homolog_structure_paths": homolog_structure_paths},
        # Full lists: they are short (top 20 CAZy + top 10 SwissProt), and the
        # web view decides how many to show at once.
        "tier_a_hits": tier_a,
        "tier_b_hits": tier_b,
        "sequence_audit": state.get("sequence_audit"),
        "genomic_context_inference": cluster_context,
    }
    artifacts_path = os.path.join(session_dir, "artifacts.json")
    with open(artifacts_path, "w") as f:
        json.dump(artifacts, f, indent=2, default=str)

    print(f"Artifacts saved to:\n- {conv_path}\n- {artifacts_path}")

    return {
        "final_report": report_content,
        "report_html_path": report_path_html,
        "glydentify_predictions": glydentify_summary,
    }
