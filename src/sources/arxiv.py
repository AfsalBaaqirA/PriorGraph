"""arXiv source adapter: paged, rate-paced Atom API -> unified paper records.

Follows the arXiv API etiquette: a single sequential connection with at least
``arxiv_min_delay_s`` (default 3s) between requests, relevance-sorted paging,
and backoff retries. Records are normalised by :func:`parse_arxiv_atom` and
carry DOI metadata when arXiv provides it.
"""
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from src.config import CFG, Cfg

NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
              "is", "it", "of", "on", "or", "the", "to", "with"}


def _norm_ws(text: str) -> str:
    return " ".join((text or "").split())


def parse_arxiv_atom(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    papers: list[dict] = []
    for entry in root.findall("atom:entry", NS):
        abs_url = (entry.findtext("atom:id", default="", namespaces=NS) or "").strip()
        if not abs_url:
            continue
        after_abs = abs_url.rstrip("/").split("/abs/", 1)[-1]
        base_id = re.sub(r"v\d+$", "", after_abs)
        if not base_id:
            continue
        categories = ", ".join(
            c.get("term", "") for c in entry.findall("atom:category", NS) if c.get("term"))
        doi = _norm_ws(entry.findtext("arxiv:doi", default="", namespaces=NS)).lower()
        date = ((entry.findtext("atom:published", default="", namespaces=NS)
                 or entry.findtext("atom:updated", default="", namespaces=NS)) or "")[:10]
        papers.append({
            "doc_id": f"arxiv:{base_id}",
            "source": "arxiv",
            "source_type": "paper",
            "title": _norm_ws(entry.findtext("atom:title", default="", namespaces=NS)),
            "abstract": _norm_ws(entry.findtext("atom:summary", default="", namespaces=NS)),
            "first_claim": "",
            "date": date,
            "labels": categories,
            "url": f"https://arxiv.org/abs/{base_id}",
            "ext_id": doi or base_id,
            "licence": "arXiv metadata; paper licence per arXiv abstract page",
        })
    return papers


def search_arxiv(query: str, max_results: int = 15, timeout: float = 20.0,
                 endpoint: str | None = None) -> list[dict]:
    """Legacy single-page relevance search (kept for compatibility)."""
    words = re.findall(r"[A-Za-z0-9]+", query)[:10]
    if not words:
        return []
    search_query = " OR ".join(f"all:{w}" for w in words)
    params = urllib.parse.urlencode({
        "search_query": search_query, "start": 0,
        "max_results": max_results, "sortBy": "relevance",
    })
    req = urllib.request.Request(
        f"{endpoint or CFG.arxiv_endpoint}?{params}",
        headers={"User-Agent": "PriorGraph/0.1 (prior-art explorer)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return parse_arxiv_atom(resp.read().decode("utf-8", errors="ignore"))


def build_search_query(keyword: str, categories: list[str] | None = None) -> str:
    """One arXiv search_query for a keyword phrase (+ optional category filter)."""
    terms = [t for t in re.findall(r"[A-Za-z0-9]+", keyword.lower()) if t not in _STOPWORDS][:5]
    if not terms:
        terms = re.findall(r"[A-Za-z0-9]+", keyword)[:5] or ["paper"]
    term_expr = " AND ".join(f"abs:{t}" for t in terms)
    cats = [c for c in (categories or []) if c]
    if cats:
        cat_expr = "(" + " OR ".join(f"cat:{c}" for c in cats) + ")"
        return f"{term_expr} AND {cat_expr}"
    return term_expr


class ArxivAdapter:
    name = "arxiv"
    source_type = "paper"

    def __init__(self, cfg: Cfg = CFG, opener=None, sleep=time.sleep, clock=time.monotonic):
        self.cfg = cfg
        self._opener = opener or urllib.request.urlopen
        self._sleep = sleep
        self._clock = clock
        self._last_request = 0.0
        self._lock = threading.Lock()
        self.stats: dict = {"pages": 0, "fetched": 0, "kept": 0}

    def _pace(self) -> None:
        with self._lock:
            wait = self.cfg.arxiv_min_delay_s - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
            self._last_request = self._clock()

    def _fetch_page(self, search_query: str, start: int, max_results: int) -> list[dict]:
        params = urllib.parse.urlencode({
            "search_query": search_query, "start": start,
            "max_results": max_results, "sortBy": "relevance",
        })
        url = f"{self.cfg.arxiv_endpoint}?{params}"
        last_exc: Exception | None = None
        for attempt in range(3):
            self._pace()
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "PriorGraph/0.1 (prior-art explorer)"})
                with self._opener(req, timeout=30) as resp:
                    return parse_arxiv_atom(resp.read().decode("utf-8", errors="ignore"))
            except Exception as exc:  # HTTPError / URLError / parse errors: back off, retry
                last_exc = exc
                if attempt < 2:
                    self._sleep(5 * (attempt + 1))
        raise last_exc  # type: ignore[misc]

    def fetch(self, validated_slice) -> list[dict]:
        """Paged fetch per slice keyword; deduped by arXiv ID, capped at max_papers."""
        spec = validated_slice.spec
        records: list[dict] = []
        seen: set[str] = set()
        self.stats = {"pages": 0, "fetched": 0, "kept": 0}
        for keyword in list(spec.keywords)[:4]:
            query = build_search_query(keyword, list(spec.arxiv_categories))
            for page in range(self.cfg.arxiv_max_pages):
                if len(records) >= spec.max_papers:
                    break
                papers = self._fetch_page(query, page * self.cfg.arxiv_page_size,
                                          self.cfg.arxiv_page_size)
                self.stats["pages"] += 1
                self.stats["fetched"] += len(papers)
                if not papers:
                    break
                for p in papers:
                    year = p["date"][:4]
                    if year.isdigit() and not (spec.year_min <= int(year) <= spec.year_max):
                        continue
                    if p["doc_id"] in seen:
                        continue
                    seen.add(p["doc_id"])
                    p["index_text"] = f"{p['title']}. {p['abstract']}".strip()
                    records.append(p)
                    if len(records) >= spec.max_papers:
                        break
                if len(papers) < self.cfg.arxiv_page_size:
                    break
        self.stats["kept"] = len(records)
        return records

    def search_live(self, query_text: str, max_results: int = 15) -> list[dict]:
        """One-page ephemeral search for immediate timeline results (not persisted)."""
        query = build_search_query(query_text)
        papers = self._fetch_page(query, 0, max_results)
        for p in papers:
            p["index_text"] = f"{p['title']}. {p['abstract']}".strip()
        return papers
