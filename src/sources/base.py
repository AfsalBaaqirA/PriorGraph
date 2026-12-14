"""Source adapter contract.

Every adapter fetches records for a validated slice and returns unified-schema
dicts (see src/data/hupd.py COLUMNS): doc_id, source, source_type, title,
abstract, first_claim, date, labels, url, ext_id, licence, index_text.
"""
from typing import Any, Protocol


class SourceAdapter(Protocol):
    name: str
    source_type: str  # "patent" | "paper"

    def fetch(self, validated_slice: Any) -> list[dict]:
        ...
