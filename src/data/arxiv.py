"""Compatibility shim: arXiv parsing/search now live in src/sources/arxiv.py."""
from src.sources.arxiv import ArxivAdapter, build_search_query, parse_arxiv_atom, search_arxiv

__all__ = ["ArxivAdapter", "build_search_query", "parse_arxiv_atom", "search_arxiv"]
