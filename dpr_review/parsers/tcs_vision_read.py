"""Layer B for TCS sheets: an independent vision read of the whole cross-section.

The vector reader (Layer A) is exact but depends on text positions; the vision model reads the drawing the way
an engineer does (which label belongs to which dimension, which side). Neither decides anything alone:
Layer C (validate/vision_agreement.py) compares them. The model is told to transcribe dimensions only.
"""
from __future__ import annotations

from typing import Literal

import pymupdf
from pydantic import BaseModel

from ..models import Fact, SourceRef
from ..providers.llm import LLMProvider, QuotaExhausted

METHOD = "vision:tcs_sheet"

SideRoadType = Literal["slip_road", "service_road", "connecting_road"]


class SideRoad(BaseModel):
    type: SideRoadType
    side: Literal["LHS", "RHS", "both"]
    width_mm: int


class Layer(BaseModel):
    material: str
    thickness_mm: int


class SheetRead(BaseModel):
    tcs_id: str
    carriageway_width_mm: int | None        # one main carriageway (one direction)
    median_width_mm: int | None             # null if the median is not dimensioned
    paved_shoulder_width_mm: int | None
    side_roads: list[SideRoad]
    main_carriageway_layers: list[Layer]


PROMPT = (
    "This is a highway Typical Cross Section drawing (A3, NHAI project). Read ONLY what is dimensioned or written "
    "on the sheet; do not use the title to infer anything and do not apply engineering knowledge.\n"
    "- tcs_id: the TCS number printed under the section, e.g. 'TCS-8B'.\n"
    "- carriageway_width_mm: width dimension of one main carriageway.\n"
    "- median_width_mm: the dimension of the central median between the two main carriageways (null if there is "
    "no separate median dimension).\n"
    "- paved_shoulder_width_mm: dimension labelled PAVED SHOULDER next to the main carriageway.\n"
    "- side_roads: every slip road / service road / connecting road that has a width dimension, with its side "
    "(LHS = left of the sheet, RHS = right) and the number written on its dimension line.\n"
    "- main_carriageway_layers: pavement layer call-outs of the MAIN carriageway (material and mm).\n"
    "Copy numbers exactly as printed."
)


def parse(doc_id: int, path: str, filename: str, provider: LLMProvider, sheets: dict[int, str],
          dpi: int = 150) -> tuple[list[Fact], dict]:
    stats = {"sheets": len(sheets), "read": 0, "failed": 0}
    if not provider.available:
        return [], {**stats, "pending": len(sheets), "reason": provider.why_unavailable()}
    facts: list[Fact] = []
    with pymupdf.open(path) as doc:
        for page_no, tcs in sheets.items():
            png = doc[page_no - 1].get_pixmap(dpi=dpi).tobytes("png")
            try:
                out = SheetRead.model_validate(provider.generate_json(PROMPT, SheetRead, images=[png]))
            except QuotaExhausted as e:
                stats["stopped"] = str(e)[:200]
                break
            except Exception as e:  # one sheet failing must not stop the rest
                stats["failed"] += 1
                stats.setdefault("errors", []).append(f"p{page_no}: {str(e)[:120]}")
                continue
            stats["read"] += 1
            src = SourceRef(doc_id=doc_id, file=filename, page=page_no, table=f"drawing {tcs} (vision read)")
            method = f"{METHOD}:{provider.last_model}"

            def add(attr, value, num=None, unit=None):
                facts.append(Fact(entity_type="tcs_vision", entity_id=tcs, attribute=attr, value=str(value),
                                  value_num=num, unit=unit, source=src, method=method, confidence=0.85))

            add("tcs_id_read", out.tcs_id.replace(" ", "").upper())
            for attr in ("carriageway_width_mm", "median_width_mm", "paved_shoulder_width_mm"):
                v = getattr(out, attr)
                if v is not None:
                    add(attr, v, v, "mm")
            for sr in out.side_roads:
                add(f"side_road:{sr.type}:{sr.side}", sr.width_mm, sr.width_mm, "mm")
            for layer in out.main_carriageway_layers:
                add(f"layer:{layer.material.upper()}", layer.thickness_mm, layer.thickness_mm, "mm")
    return facts, stats
