"""Live arXiv lookup for the papers lane (architecture.md §7.5).

This is the *live* path (small, on-demand, ≤1 request per timeline search),
not the corpus builder — the bulk arXiv corpus builder joins later and plugs
into the same schema/indexes. Results conform to the unified corpus schema;
``url`` is the arXiv abstract page (the direct paper link).
"""
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ATOM = {"atom": "http://www.w3.org/2005/Atom"}
_API = "https://export.arxiv.org/api/query"


def _norm_ws(text: str) -> str:
    return " ".join((text or "").split())


def parse_arxiv_atom(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    papers: list[dict] = []
    for entry in root.findall("atom:entry", ATOM):
        abs_url = (entry.findtext("atom:id", default="", namespaces=ATOM) or "").strip()
        m = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?$", abs_url)
        if not m:
            continue
        arxiv_id = m.group(1)
        categories = ", ".join(
            c.get("term", "") for c in entry.findall("atom:category", ATOM) if c.get("term"))
        papers.append({
            "doc_id": f"arxiv:{arxiv_id}",
            "source": "arxiv",
            "source_type": "paper",
            "title": _norm_ws(entry.findtext("atom:title", default="", namespaces=ATOM)),
            "abstract": _norm_ws(entry.findtext("atom:summary", default="", namespaces=ATOM)),
            "first_claim": "",
            "date": (entry.findtext("atom:published", default="", namespaces=ATOM) or "")[:10],
            "labels": categories,
            "url": f"https://arxiv.org/abs/{arxiv_id}",
            "ext_id": arxiv_id,
            "licence": "arXiv metadata; paper licence per arXiv abstract page",
        })
    return papers


def search_arxiv(query: str, max_results: int = 15, timeout: float = 20.0) -> list[dict]:
    words = re.findall(r"[A-Za-z0-9]+", query)[:10]
    if not words:
        return []
    search_query = " OR ".join(f"all:{w}" for w in words)
    params = urllib.parse.urlencode({
        "search_query": search_query, "start": 0,
        "max_results": max_results, "sortBy": "relevance",
    })
    req = urllib.request.Request(
        f"{_API}?{params}",
        headers={"User-Agent": "PriorGraph/0.1 (prior-art explorer)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return parse_arxiv_atom(resp.read().decode("utf-8", errors="ignore"))
