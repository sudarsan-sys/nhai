"""Canonical data model shared by every stage (the 'Unified Document Model' + facts + findings)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PageKind = Literal["text", "table", "scanned", "drawing", "blank"]
Severity = Literal["Critical", "Major", "Minor", "Advisory"]


class SourceRef(BaseModel):
    """Where a value came from. Every fact and every piece of evidence carries one."""

    doc_id: int
    file: str
    page: int | None = None  # 1-based
    bbox: list[float] | None = None  # x0, y0, x1, y1 in PDF points, UNROTATED page coordinates (PyMuPDF native)
    chapter: str | None = None
    table: str | None = None
    cell: str | None = None

    def label(self) -> str:
        parts = [self.file]
        if self.chapter:
            parts.append(self.chapter)
        if self.page:
            parts.append(f"p.{self.page}")
        if self.table:
            parts.append(self.table)
        return " · ".join(parts)


class Fact(BaseModel):
    """One normalised value extracted from a document."""

    entity_type: str  # e.g. project, tcs_range, structure, pavement_layer
    entity_id: str
    attribute: str
    value: str
    value_num: float | None = None
    unit: str | None = None
    ch_from: int | None = None  # chainage in metres
    ch_to: int | None = None
    source: SourceRef
    method: str  # parser name, "vector", "ocr", "llm:<model>" ...
    confidence: float = 1.0


class Evidence(BaseModel):
    source: SourceRef
    value: str
    note: str | None = None


class Finding(BaseModel):
    """A review observation. Always machine-generated and pending officer review."""

    check_id: str
    severity: Severity
    category: str  # schedule | cross_document | compliance | completeness | arithmetic
    title: str
    description: str
    evidence: list[Evidence] = Field(default_factory=list)
    requirement: str | None = None  # rule / clause relied on
    suggested_action: str
    confidence: float = 1.0
    group: str | None = None  # root-cause key; findings sharing it are merged into one observation
    merged_from: list[str] = Field(default_factory=list)  # titles of the individual observations merged here
    reference_text: str | None = None        # retrieved clause text (quote, context only)
    reference_source: SourceRef | None = None
    reference_score: float | None = None
    observation_text: str | None = None      # officer-style wording (LLM, number-checked) — falls back to title
    status: Literal["pending_review", "accepted", "rejected", "edited"] = "pending_review"
    machine_generated: bool = True
