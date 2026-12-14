"""Pydantic contracts between pipeline stages (architecture.md §9)."""
import re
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


_CPC_RE = re.compile(r"^[A-HY]\d{2}[A-Z0-9]*$")


class SliceSpec(BaseModel):
    """LLM-proposed data slice for one idea (validated deterministically before use)."""
    slice_name: str = "custom slice"
    keywords: list[str] = Field(min_length=1, max_length=12)
    cpc_prefixes: list[str] = Field(default_factory=list, max_length=12)
    arxiv_categories: list[str] = Field(default_factory=list, max_length=8)
    year_min: int = Field(default=2013, ge=1991, le=2100)
    year_max: int = Field(default=2018, ge=1991, le=2100)
    countries: list[str] = Field(default_factory=lambda: ["US"], max_length=6)
    max_patents: int = Field(default=5000, ge=10, le=20000)
    max_papers: int = Field(default=2000, ge=10, le=10000)
    sources: list[str] = Field(default_factory=lambda: ["hupd", "arxiv"], max_length=6)

    @field_validator("keywords", mode="before")
    @classmethod
    def _clean_keywords(cls, v):
        if not isinstance(v, list):
            return v
        out, seen = [], set()
        for item in v:
            s = " ".join(str(item).split())[:80]
            if s and s.lower() not in seen:
                seen.add(s.lower()); out.append(s)
        return out

    @field_validator("cpc_prefixes", mode="before")
    @classmethod
    def _clean_cpc(cls, v):
        if not isinstance(v, list):
            return v
        out, seen = [], set()
        for item in v:
            s = re.sub(r"[\s/]", "", str(item)).upper()
            if _CPC_RE.match(s) and s not in seen:
                seen.add(s); out.append(s)
        return out

    @field_validator("arxiv_categories", "countries", "sources", mode="before")
    @classmethod
    def _clean_str_lists(cls, v):
        if not isinstance(v, list):
            return v
        out, seen = [], set()
        for item in v:
            s = str(item).strip()
            if s and s.lower() not in seen:
                seen.add(s.lower()); out.append(s)
        return out

    @field_validator("countries", mode="after")
    @classmethod
    def _upper_countries(cls, v):
        return [c.upper()[:2] for c in v]

    @model_validator(mode="after")
    def _year_order(self):
        if self.year_min > self.year_max:
            raise ValueError("year_min must be <= year_max")
        return self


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
