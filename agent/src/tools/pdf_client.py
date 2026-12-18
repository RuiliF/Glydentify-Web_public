import os
import re
import time
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

import requests
import fitz  # PyMuPDF

from src.tools.literature_client import HTTP_HEADERS, Entrez, LiteratureClient


def _resolve_doi(doi: str) -> str | None:
    """Resolve DOI to final publisher article URL (follow doi.org redirect)."""
    try:
        r = requests.head(
            f"https://doi.org/{doi}",
            headers=HTTP_HEADERS,
            allow_redirects=True,
            timeout=10,
        )
        return r.url if r.ok else None
    except Exception:
        return None


def _resolve_pmcid(pmid: str) -> str | None:
    """Resolve with NCBI first so Europe PMC outages do not disable PMC HTML."""
    pmcid = LiteratureClient.get_pmcid_via_elink(pmid)
    if pmcid:
        return pmcid
    try:
        resp = requests.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={"query": f"EXT_ID:{pmid} AND SRC:MED", "resultType": "core", "format": "json"},
            timeout=10,
        )
        if resp.ok:
            results = resp.json().get("resultList", {}).get("result", [])
            if results:
                return results[0].get("pmcid")
    except Exception:
        pass
    return None


def _europepmc_direct_pdf(pmid: str) -> bytes | None:
    """
    Europe PMC serves full-text XML directly for OA articles via their PMCID.
    We skip the PMC OA-utils gate — it blocks author-manuscript deposits that
    are still readable via the Europe PMC API.  We just try the endpoint and
    fail gracefully if it returns 404/non-XML.
    """
    pmcid = _resolve_pmcid(pmid)
    if not pmcid:
        return None

    api = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    try:
        r = requests.get(api, headers=HTTP_HEADERS, timeout=15)
        if r.ok and b"<?xml" in r.content[:20]:
            return r.content
    except Exception:
        pass
    return None


def _pmc_full_text(pmid: str) -> str | None:
    """
    Full text of a PMC deposit, including author manuscripts that the OA-utils
    gate calls "not OA". A failure here leaves extraction with the abstract only,
    which can lose the sentence tying the protein to its species, so each
    failure is logged rather than swallowed.
    """
    pmcid = _resolve_pmcid(pmid)
    if not pmcid:
        return None
    return _pmc_efetch_text(pmcid) or _pmc_article_html(pmcid)


def _pmc_efetch_text(pmcid: str) -> str | None:
    """
    JATS XML through NCBI E-utilities, the supported programmatic route. The
    PMC web page intermittently answers scripted requests with a CAPTCHA page;
    E-utilities does not. Some publishers withhold the XML body, in which case
    the web page is still tried.
    """
    reason = "no response"
    for attempt in range(2):
        try:
            time.sleep(0.35 + 2 * attempt)  # NCBI allows 3 requests/s without an API key
            handle = Entrez.efetch(db="pmc", id=pmcid, retmode="xml")
            xml = handle.read()
            handle.close()
        except Exception as exc:  # noqa: BLE001 - network errors are retried
            reason = type(exc).__name__
            continue
        if isinstance(xml, str):
            xml = xml.encode()
        text = _extract_text_from_fulltext_xml(xml) if b"<body" in xml else None
        if text and len(text) > 500:
            print(f"  -> PMC E-utilities XML: extracted {len(text)} chars ({pmcid}).")
            return text
        print(f"  -> PMC E-utilities XML: no article body ({pmcid}).")
        return None
    print(f"  -> PMC E-utilities XML failed: {reason} ({pmcid}).")
    return None


def _pmc_article_html(pmcid: str) -> str | None:
    """Fallback: the PMC article web page, publicly readable even without a PDF."""
    url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
    reason = "no response"
    for attempt in range(3):
        if attempt:
            time.sleep(2 * attempt)
        try:
            r = requests.get(url, headers=HTTP_HEADERS, timeout=30)
        except Exception as exc:  # noqa: BLE001 - network errors are retried
            reason = type(exc).__name__
            continue
        if r.ok:
            if "recaptcha" in r.text[:3000].lower():
                # Retrying only adds load; NCBI wants scripts on E-utilities.
                print(f"  -> PMC article HTML: NCBI served a CAPTCHA page ({pmcid}).")
                return None
            text = _extract_text_from_article_html(r.text)
            if text and len(text) > 500:
                print(f"  -> PMC article HTML: extracted {len(text)} chars ({pmcid}).")
                return text
            print(f"  -> PMC article HTML: page had no article body ({pmcid}).")
            return None
        reason = f"HTTP {r.status_code}"
        if r.status_code not in (429, 500, 502, 503, 504):
            break
    print(f"  -> PMC article HTML failed: {reason} ({pmcid}).")
    return None


def _extract_text_from_fulltext_xml(xml_bytes: bytes) -> str | None:
    """
    Title, abstract and body text from PMC / Europe PMC JATS XML. The model
    reads only this text, and the abstract is often where the protein is named
    together with its species, so it is kept alongside the body (as the article
    HTML page would include it).
    """
    def flatten(elem):
        parts = []
        for e in elem.iter():
            if e.text and e.text.strip():
                parts.append(e.text.strip())
            if e is not elem and e.tail and e.tail.strip():
                parts.append(e.tail.strip())
        return " ".join(parts)

    try:
        root = ET.fromstring(xml_bytes)
        body = root.find(".//body")
        if body is None:
            body = root.find(".//{*}body")
        if body is None:
            sections = [root]
        else:
            front = [root.find(".//article-meta/title-group/article-title"),
                     root.find(".//article-meta/abstract")]
            sections = [s for s in front if s is not None] + [body]
        return " ".join(" ".join(flatten(s) for s in sections).split())
    except Exception:
        return None


def _europepmc_pdf_url(pmid: str) -> str | None:
    """Europe PMC hosts PDFs directly for many OA articles — no publisher involved."""
    url = f"https://europepmc.org/article/MED/{pmid}"
    try:
        r = requests.get(url, headers=HTTP_HEADERS, timeout=10)
        if not r.ok:
            return None
        m = re.search(r'href="(https://europepmc\.org/articles/[^"]+/pdf[^"]*)"', r.text)
        return m.group(1) if m else None
    except Exception:
        return None


# Repository hosts that serve OA PDFs without publisher 403; prefer these over publisher links
OA_PDF_HOSTS = ("ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov", "ebi.ac.uk", "europepmc.org")

# Publisher domains we do not try (they block scripted access)
SKIP_HOSTS = ("onlinelibrary.wiley.com", "sciencedirect.com", "springer.com", "link.springer.com", "nature.com", "oxfordjournals.org", "tandfonline.com", "acs.org", "pubs.acs.org")


def _referer_for(url: str) -> str:
    p = urlparse(url)
    return f"{p.scheme}://{p.netloc}/"


def _host_ok(url: str, allow_publisher: bool = False) -> bool:
    p = urlparse(url)
    netloc = (p.netloc or "").lower()
    if any(skip in netloc for skip in SKIP_HOSTS):
        return False
    if allow_publisher:
        return True
    return any(host in netloc for host in OA_PDF_HOSTS)


def _order_locations(locations):
    """PMC (most reliable) > Unpaywall/SemanticScholar/OpenAlex > Europe PMC repo > Europe PMC publisher (e.g. stale HighWire) > PublisherPage."""
    order = []
    for loc in locations:
        if not loc.get("is_pdf"):
            continue
        url = loc.get("url") or ""
        src = loc.get("source", "")
        if src in ("PMC_OA", "PMC"):
            order.append((0, loc))
        elif src in ("Unpaywall", "SemanticScholar", "OpenAlex"):
            order.append((1, loc))
        elif src == "EuropePMC":
            if _host_ok(url, allow_publisher=False):
                order.append((2, loc))  # repo (NCBI/EBI)
            elif loc.get("is_oa"):
                order.append((3, loc))  # publisher OA (e.g. stale HighWire jbc.org)
            # else skip non-PDF or non-OA
        elif src == "PublisherPage":
            order.append((4, loc))
    order.sort(key=lambda x: x[0])
    return [loc for _, loc in order]


def _download_pdf(url: str, landing_page: str | None = None) -> tuple[bytes | None, str | None]:
    """Download an openly available PDF; return (bytes, None) or (None, reason)."""
    url = url.replace("http://", "https://", 1)
    headers = {**HTTP_HEADERS, "Referer": landing_page or _referer_for(url)}
    try:
        r = requests.get(url, headers=headers, allow_redirects=True, timeout=20)
    except Exception as e:  # noqa: BLE001 - any network failure means "try the next source"
        return None, str(e)
    if r.status_code != 200:
        return None, f"HTTP {r.status_code}"
    if r.content[:4] != b"%PDF":
        return None, f"not PDF — {r.content[:80]!r}"
    return r.content, None


def _extract_text_from_article_html(html: str) -> str | None:
    """
    Strip scripts/styles and extract main article text from HTML.

    No word-count limit is applied here — downstream callers (keyword-window,
    embedding retrieval) do their own filtering to select relevant passages
    before anything reaches the LLM.  Truncating here only hides content.
    """
    if not html or len(html) < 100:
        return None
    html = re.sub(r"<script[^>]*>[\s\S]*?</script>", " ", html, flags=re.I)
    html = re.sub(r"<style[^>]*>[\s\S]*?</style>", " ", html, flags=re.I)
    # Try semantic content tags first (greedy match to capture full body)
    for tag in ("article", "main"):
        m = re.search(rf"<{tag}[\s>][^>]*>([\s\S]*)</{tag}>", html, re.I)
        if m:
            block = m.group(1)
            text = re.sub(r"<[^>]+>", " ", block)
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) > 500:
                return text
    # Fall back to full-page strip
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) > 200 else None


def _fetch_article_text_from_url(url: str) -> str | None:
    """Fetch a publicly readable article page and extract its main text (no PDF needed)."""
    if not url:
        return None
    try:
        r = requests.get(url.replace("http://", "https://", 1), headers=HTTP_HEADERS, timeout=15)
    except Exception:  # noqa: BLE001
        return None
    if not r.ok or "html" not in (r.headers.get("content-type") or "").lower():
        return None
    return _extract_text_from_article_html(r.text)



def _extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str | None:
    try:
        full_text = ""
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            start_page = 1 if len(doc) > 2 else 0
            end_page = len(doc) - 1 if len(doc) > 2 else len(doc)
            for page_num in range(start_page, end_page):
                page = doc.load_page(page_num)
                full_text += page.get_text("text")
        clean_text = full_text.replace("-\n", "").replace("\n", " ")
        return " ".join(clean_text.split())
    except Exception:
        return None


def fetch_and_extract_full_text(pmid: str) -> str | None:
    """
    Get full text by trying repository OA sources (Europe PMC direct, PMC, Unpaywall, etc.).
    Uses resolved DOI landing page and tracks failure reason per URL.
    """
    print(f"  -> Fetching full text for PMID {pmid}...")

    # Source 1: Europe PMC fullTextXML (structured XML, best quality)
    xml_bytes = _europepmc_direct_pdf(pmid)
    if xml_bytes:
        text = _extract_text_from_fulltext_xml(xml_bytes)
        if text:
            print(f"  -> Extracted {len(text)} chars from Europe PMC fullTextXML.")
            return text
    else:
        print("  -> Europe PMC fullTextXML: not available.")

    # Source 2: PMC (E-utilities XML, then the article page) — available for any
    # PMC deposit, including author manuscripts the OA-utils gate calls "not OA".
    pmc_text = _pmc_full_text(pmid)
    if pmc_text:
        return pmc_text

    raw = LiteratureClient.find_full_text_locations(pmid)
    locations = [r.model_dump() if hasattr(r, "model_dump") else r for r in raw]
    to_try = _order_locations(locations)

    # Europe PMC direct-hosted PDF URL (no publisher)
    epmc_pdf = _europepmc_pdf_url(pmid)
    if epmc_pdf:
        doi = next((l.get("doi") for l in locations if l.get("doi")), None)
        to_try.insert(
            0,
            {
                "url": epmc_pdf,
                "source": "EuropePMC-direct",
                "is_pdf": True,
                "doi": doi,
            },
        )

    # Resolve DOI to publisher article URL once (use as landing for all attempts)
    doi = next((l.get("doi") for l in locations if l.get("doi")), None)
    resolved_landing = _resolve_doi(doi) if doi else None

    if not to_try:
        print("  -> No repository OA PDF found. Falling back to abstract.")
        return None

    for loc in to_try:
        url = loc.get("url", "")
        source = loc.get("source", "?")
        pdf_bytes, reason = _download_pdf(url, landing_page=resolved_landing)
        if pdf_bytes is None:
            print(f"  -> {source} failed: {reason} ({url[:60]}...)")
            continue
        text = _extract_text_from_pdf_bytes(pdf_bytes)
        if text:
            print(f"  -> Extracted {len(text)} chars from PDF ({source}).")
            return text

    if resolved_landing:
        print("  -> Trying article HTML (no PDF)...")
        html_text = _fetch_article_text_from_url(resolved_landing)
        if html_text:
            print(f"  -> Extracted {len(html_text)} chars from article HTML.")
            return html_text

    # TODO(paper-upload): when no open copy exists we fall back to the abstract.
    # Planned: list these papers in the report as possibly relevant but not openly
    # available, let the user obtain the PDFs themselves and upload them as a zip,
    # then re-run the evidence analysis on the uploaded full texts.
    print("  -> No openly available full text; using abstract.")
    return None
