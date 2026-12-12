"""Pydantic contracts between pipeline stages (architecture.md §9)."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Label = Literal["covered", "partial", "not_covered"]
FinalLabel = Literal["covered", "partial", "not_covered", "not_supported"]


class Feature(BaseModel):
    id: str
    text: str = Field(min_length=5)


class Query(BaseModel):
    text: str = Field(min_length=3)
    style: Literal["plain", "synonym", "patent_style"]


class Idea(BaseModel):
    """Parser output (architecture.md §8.1)."""
    title: str
    summary: str
    features: list[Feature] = Field(min_length=3, max_length=6)
    queries: list[Query] = Field(min_length=6, max_length=10)
    cpc_hints: list[str] | None = None


class Candidate(BaseModel):
    """One retrieved document with provenance + retrieval scores."""
    doc_id: str
    source: str
    source_type: Literal["patent", "paper"]
    title: str
    abstract: str
    first_claim: str = ""
    url: str = ""
    date: str = ""
    labels: str = ""
    live: bool = False
    rrf_score: float = 0.0
    rerank_score: float | None = None


class FeatureJudgement(BaseModel):
    feature_id: str
    label: Label
    quote: str | None = None
    field: Literal["title", "abstract", "first_claim"] | None = None

    @field_validator("quote", mode="before")
    @classmethod
    def _strip(cls, v):
        return v.strip() if isinstance(v, str) else v

    @model_validator(mode="after")
    def _quote_required(self):
        if self.label != "not_covered" and not self.quote:
            raise ValueError("quote is required for covered/partial judgements")
        return self


class OverlapJudgement(BaseModel):
    """Judge output for one document: a judgement per feature, in order."""
    doc_id: str
    judgements: list[FeatureJudgement]


class QuoteCheck(BaseModel):
    feature_id: str
    original_label: Label
    final_label: FinalLabel
    quote: str | None
    status: Literal["ok", "no_quote_needed", "failed", "rescued_by_llm"]
    fuzzy_score: float | None = None
    wrong_field: bool = False


class CriticResult(BaseModel):
    doc_id: str
    checks: list[QuoteCheck]


class TableRow(BaseModel):
    """Report section-1 row, built by code from critic-verified checks only."""
    feature_id: str
    feature: str
    doc_id: str
    title: str
    source_type: Literal["patent", "paper"]
    label: Literal["covered", "partial"]
    quote: str
    url: str


class Report(BaseModel):
    possibly_patented_or_published: list[TableRow]
    related_work_markdown: str
    open_space: list[str]
    open_space_markdown: str
    disclaimer: str
    cited_doc_ids: list[str]
