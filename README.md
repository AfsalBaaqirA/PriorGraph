# PriorGraph — Prior-Art Explorer

Type an invention idea in plain language; get overlapping patents and papers compared
**feature by feature**, with every coverage claim backed by a verbatim quote verified
against the source text. An exploration tool — not legal advice.

## Status

Design stage: the architecture is fully specified, the code is not built yet.
See **[architecture.md](architecture.md)** for the complete technical design —
pipeline walkthrough, retrieval (BM25 + dense + RRF + reranker), the verbatim-quote
critic, the LLM caching/fallback layer, evaluation design, and scaling thresholds.

## How it will work

1. An LLM parses your idea into atomic features and search queries.
2. Hybrid retrieval (BM25 + embeddings, fused with RRF, reranked) finds candidate
   patents and papers in a local, one-technology-slice corpus.
3. A judge labels each feature covered/partial/not covered per document — with quotes.
4. A deterministic critic rejects any quote not found verbatim in the source.
5. A three-section report is produced: possible overlaps (table with verified quotes),
   related work to build on, and open space nothing covers.

Run instructions, corpus building, and evaluation results will be added here as the
implementation lands; no number will be published until the eval harness produces it.
