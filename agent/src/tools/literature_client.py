
import os
import re
import time
import xml.etree.ElementTree as ET
from typing import List, Optional, Set
from urllib.parse import urljoin, urlparse

import requests
from Bio import Entrez
from pydantic import BaseModel

# Ensure email is set
Entrez.email = os.getenv("NCBI_EMAIL") or "example@email.com"

# Requests identify the tool and its operator's contact address rather than
# posing as a browser; only openly available copies of papers are fetched.
HTTP_HEADERS = {
    "User-Agent": f"Glydentify-Web evidence agent (mailto:{Entrez.email})",
    "Accept": "text/html,application/xhtml+xml,application/pdf,*/*;q=0.9",
    "Accept-Language": "en-US,en;q=0.9",
}


def _pdf_urls_from_doi_page(doi: str) -> List[str]:
    """
    Publisher flow: DOI → article page → site-specific PDF route.
    Use semantic cues (citation_pdf_url, alternate link) then fall back to href patterns.
    """
    out: List[str] = []
    seen: Set[str] = set()
    try:
        r = requests.get(
            f"https://doi.org/{doi}",
            headers=HTTP_HEADERS,
            allow_redirects=True,
            timeout=10,
        )
        if not r.ok:
            return out
        publisher_url = r.url
        r2 = requests.get(publisher_url, headers=HTTP_HEADERS, timeout=10)
        if not r2.ok:
            return out
        html = r2.text

        def add(u: str) -> None:
            if not u or u in seen:
                return
            full = urljoin(publisher_url, u)
            if full not in seen:
                seen.add(full)
                out.append(full)

        # 1. Site-declared PDF URL (article page → PDF route)
        for m in re.finditer(
            r'<meta\s+[^>]*name\s*=\s*["\']citation_pdf_url["\'][^>]*content\s*=\s*["\']([^"\']+)["\']',
            html,
            re.I,
        ):
            add(m.group(1).strip())
        for m in re.finditer(
            r'<meta\s+[^>]*content\s*=\s*["\']([^"\']+)["\'][^>]*name\s*=\s*["\']citation_pdf_url["\']',
            html,
            re.I,
        ):
            add(m.group(1).strip())
        # 2. Alternate PDF link
        for m in re.finditer(
            r'<link\s+[^>]*rel\s*=\s*["\']alternate["\'][^>]*type\s*=\s*["\']application/pdf["\'][^>]*href\s*=\s*["\']([^"\']+)["\']',
            html,
            re.I,
        ):
            add(m.group(1).strip())
        for m in re.finditer(
            r'<link\s+[^>]*href\s*=\s*["\']([^"\']+)["\'][^>]*type\s*=\s*["\']application/pdf["\']',
            html,
            re.I,
        ):
            add(m.group(1).strip())
        # 3. Fallback: direct .pdf hrefs
        for m in re.finditer(r'href\s*=\s*["\']([^"\']*\.pdf[^"\']*)["\']', html, re.I):
            raw = m.group(1).strip()
            if urlparse(urljoin(publisher_url, raw)).path.lower().endswith(".pdf"):
                add(raw)
        # 4. Fallback: link text suggests PDF
        for m in re.finditer(
            r'<a\s+[^>]*href\s*=\s*["\']([^"\']+)["\'][^>]*>[\s\S]*?(?:pdf|full\s*text|download)',
            html,
            re.I,
        ):
            raw = m.group(1).strip()
            joined = urljoin(publisher_url, raw)
            if ".pdf" in joined.lower() or "pdf" in urlparse(joined).path.lower():
                add(raw)
    except Exception:
        pass
    return out


class Article(BaseModel):
    pmid: str
    title: Optional[str] = None
    journal: Optional[str] = None
    year: Optional[str] = None
    authors: Optional[str] = None
    abstract: Optional[str] = None


class FullTextLocation(BaseModel):
    pmid: str
    url: str
    source: str
    is_pdf: bool = True
    doi: Optional[str] = None
    pmcid: Optional[str] = None
    is_oa: bool = False  # Europe PMC availabilityCode OA or site Unpaywall


class LiteratureClient:
    """
    Client for interacting with PubMed via NCBI Entrez.
    Adopts an MCP-style structure where methods return typed Pydantic models.
    """
    
    @staticmethod
    def search_pubmed(query: str, max_results: int = 10) -> List[Article]:
        """
        Search PubMed for articles matching the query.
        Returns a list of Article objects with metadata.
        """
        try:
            print(f"Searching PubMed for: {query}")
            handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results)
            record = Entrez.read(handle)
            handle.close()
            
            ids = record.get("IdList", [])
            if not ids:
                return []
                
            # Fetch summaries
            handle = Entrez.esummary(db="pubmed", id=",".join(ids))
            summaries = Entrez.read(handle)
            handle.close()
            
            articles = []
            # summaries is usually a list of dicts or a Dict with 'DocumentSummarySet' depending on version/retmode
            # Bio.Entrez esummary usually returns a list of dictionaries directly or inside 'uids' list?
            # Let's handle the standard list of dicts return from Bio.Entrez
            
            for s in summaries:
                # PubDate can be '2023 May 15' or '2023'
                pub_date = s.get("PubDate", "")
                year = pub_date[:4] if pub_date else None
                
                # Authors
                author_list = s.get("AuthorList", [])
                authors_str = "et al." # Default
                if author_list:
                    if len(author_list) > 2:
                        authors_str = f"{author_list[0]} et al."
                    else:
                        authors_str = ", ".join(author_list)
                
                articles.append(Article(
                    pmid=str(s.get("Id", "")),
                    title=s.get("Title", ""),
                    journal=s.get("FullJournalName", s.get("Source", "")),
                    year=year,
                    authors=authors_str # We need to update Article model too
                ))
            return articles
            
        except Exception as e:
            print(f"Error searching PubMed: {e}")
            return []

    @staticmethod
    def get_article_abstract(pmid: str) -> Optional[str]:
        """
        Fetch the abstract for a given PMID.
        """
        try:
            handle = Entrez.efetch(db="pubmed", id=pmid, rettype="abstract", retmode="text")
            abstract_text = handle.read()
            handle.close()
            return abstract_text
        except Exception as e:
            print(f"Error fetching abstract for {pmid}: {e}")
            return None

    @staticmethod
    def get_pmcid_via_elink(pmid: str) -> Optional[str]:
        """Resolve PMID to PMCID via NCBI elink (direct NCBI call, no Europe PMC roundtrip)."""
        try:
            time.sleep(0.35)  # respect NCBI 3 req/s limit
            handle = Entrez.elink(dbfrom="pubmed", db="pmc", id=pmid)
            record = Entrez.read(handle)
            handle.close()
            for ls in record[0].get("LinkSetDb", []):
                if ls.get("LinkName") == "pubmed_pmc":
                    links = ls.get("Link", [])
                    if links:
                        return f"PMC{links[0]['Id']}"
        except Exception as e:
            print(f"  elink PMCID lookup failed for {pmid}: {e}")
        return None

    @staticmethod
    def get_pmc_oa_locations(pmcid: str, pmid: str, doi: Optional[str] = None) -> List["FullTextLocation"]:
        """
        Query the PMC OA Web Service for official open-access download links.
        Returns XML and/or PDF URLs from NCBI directly (most reliable OA source).
        """
        locations: List[FullTextLocation] = []
        try:
            resp = requests.get(
                f"https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id={pmcid}",
                timeout=10,
            )
            if not resp.ok:
                return locations
            root = ET.fromstring(resp.text)
            # Check for error element
            if root.find(".//error") is not None:
                return locations
            for link in root.iter("link"):
                href = link.get("href", "")
                fmt = link.get("format", "")
                if not href:
                    continue
                # Convert ftp:// to https:// for programmatic access
                href = href.replace("ftp://", "https://", 1)
                is_pdf = fmt == "pdf"
                locations.append(
                    FullTextLocation(
                        pmid=pmid,
                        url=href,
                        source="PMC_OA",
                        is_pdf=is_pdf,
                        doi=doi,
                        pmcid=pmcid,
                        is_oa=True,
                    )
                )
        except Exception as e:
            print(f"  PMC OA Web Service failed for {pmcid}: {e}")
        return locations

    @staticmethod
    def find_full_text_locations(pmid: str) -> List[FullTextLocation]:
        """
        Discover candidate full-text URLs for a PMID.
        Priority: PMC OA Web Service > Europe PMC repo > Unpaywall > Publisher page.
        PMCID is resolved via NCBI elink first, with Europe PMC as fallback.
        """
        locations: List[FullTextLocation] = []
        seen_urls: Set[str] = set()

        doi: Optional[str] = None
        pmcid: Optional[str] = None

        # 1. Resolve PMCID via NCBI elink (authoritative)
        pmcid = LiteratureClient.get_pmcid_via_elink(pmid)

        # 2. Europe PMC: get DOI and additional full-text URLs
        epmc_url = (
            "https://www.ebi.ac.uk/europepmc/webservices/rest/"
            f"search?query=ext_id:{pmid}&resultType=core&format=json"
        )
        try:
            resp = requests.get(epmc_url, timeout=10)
            if resp.ok:
                results = resp.json().get("resultList", {}).get("result", [])
                if results:
                    first = results[0]
                    doi = first.get("doi")
                    if not pmcid:
                        pmcid = first.get("pmcid")  # fallback if elink missed it

                    ft_list = first.get("fullTextUrlList", {}).get("fullTextUrl", [])
                    for entry in ft_list:
                        url = entry.get("url")
                        if not url or url in seen_urls:
                            continue
                        is_pdf = entry.get("documentStyle") == "pdf"
                        is_oa = (
                            entry.get("availabilityCode") == "OA"
                            or entry.get("site") == "Unpaywall"
                        )
                        locations.append(
                            FullTextLocation(
                                pmid=pmid,
                                url=url,
                                source="EuropePMC",
                                is_pdf=is_pdf,
                                doi=doi,
                                pmcid=pmcid,
                                is_oa=is_oa,
                            )
                        )
                        seen_urls.add(url)
        except Exception:
            pass

        # 3. PMC OA Web Service: official NCBI download links — prepend as highest priority
        if pmcid:
            oa_locs = LiteratureClient.get_pmc_oa_locations(pmcid, pmid, doi)
            new_oa = [loc for loc in oa_locs if loc.url not in seen_urls]
            for loc in new_oa:
                seen_urls.add(loc.url)
            locations = new_oa + locations  # PMC OA first

        # 4. Unpaywall via DOI
        if doi:
            unpaywall_email = os.getenv("UNPAYWALL_EMAIL") or Entrez.email
            if unpaywall_email:
                try:
                    up_resp = requests.get(
                        f"https://api.unpaywall.org/v2/{doi}",
                        params={"email": unpaywall_email},
                        timeout=10,
                    )
                    if up_resp.ok:
                        best = up_resp.json().get("best_oa_location") or {}
                        pdf_url = best.get("url_for_pdf") or best.get("url")
                        if pdf_url and pdf_url not in seen_urls:
                            locations.append(
                                FullTextLocation(
                                    pmid=pmid,
                                    url=pdf_url,
                                    source="Unpaywall",
                                    is_pdf=True,
                                    doi=doi,
                                    pmcid=pmcid,
                                )
                            )
                            seen_urls.add(pdf_url)
                except Exception:
                    pass

        # 5. Publisher page scraping (fragile; last resort)
        if doi:
            for pub_url in _pdf_urls_from_doi_page(doi):
                if pub_url and pub_url not in seen_urls:
                    locations.append(
                        FullTextLocation(
                            pmid=pmid,
                            url=pub_url,
                            source="PublisherPage",
                            is_pdf=True,
                            doi=doi,
                            pmcid=pmcid,
                        )
                    )
                    seen_urls.add(pub_url)

        return locations


# Standalone function accessors for the Agent
def search_pubmed(query: str, max_results: int = 10) -> List[dict]:
    """Agent-friendly wrapper returning dicts."""
    articles = LiteratureClient.search_pubmed(query, max_results)
    return [a.model_dump() for a in articles]


def get_abstract(pmid: str) -> Optional[str]:
    return LiteratureClient.get_article_abstract(pmid)


def get_full_text_locations(pmid: str) -> List[dict]:
    """
    Agent-friendly wrapper that returns candidate full-text URLs
    for a PMID from multiple open-access sources.
    """
    locations = LiteratureClient.find_full_text_locations(pmid)
    return [loc.model_dump() for loc in locations]

