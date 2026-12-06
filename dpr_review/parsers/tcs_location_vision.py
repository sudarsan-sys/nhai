"""Layer B (vision) for TCS sheets: the 'TCS LOCATION' table is an embedded raster image, not text.

Only that table image is sent to the vision model (not the whole sheet). The model transcribes rows;
it does not judge anything. Deterministic checks then compare the rows with the TCS Schedule and with
their own arithmetic. Without a provider the step is skipped and reported as pending.
"""
from __future__ import annotations

import pymupdf
from pydantic import BaseModel

from ..models import Fact, SourceRef
from ..normalize.chainage import parse_chainage
from ..providers.llm import LLMProvider, QuotaExhausted

METHOD = "vision:tcs_location"


class LocRow(BaseModel):
    sr_no: int
    from_chainage: str
    to_chainage: str
    length_m: int


class LocTable(BaseModel):
    tcs_id: str
    rows: list[LocRow]
    total_length_m: int | None = None


PROMPT = (
    "This image is the 'TCS LOCATION' table from a highway Typical Cross Section drawing. "
    "Transcribe it exactly. tcs_id is the heading (e.g. 'TCS-8B'). Each row has Sr. No., two chainages "
    "written like 125+830, and a length in metres. total_length_m is the TOTAL LENGTH value if printed, else null. "
    "Copy the numbers exactly as printed; do not correct, compute or add anything."
)


MULTI = (" The table is split into several images, given in reading order; they are consecutive parts of ONE table. "
         "Return all rows from all images in order, and the single TOTAL LENGTH.")


def _table_images(page: pymupdf.Page) -> tuple[list[bytes], list[float]] | None:
    """All raster parts of the location table (long tables are split into several images), in reading
    order, plus the union box. Small images (logos, north arrows) are ignored."""
    parts = []
    for info in page.get_image_info(xrefs=True):
        if info["width"] < 300 or info["height"] < 150 or not info.get("xref"):
            continue
        raw = pymupdf.Rect(info["bbox"])            # unrotated page coordinates (the convention for SourceRef.bbox)
        r = raw * page.rotation_matrix              # display coordinates, only for reading order
        parts.append((round(r.x0 / 20), r.y0, raw, info["xref"]))
    if not parts:
        return None
    parts.sort(key=lambda p: (p[0], p[1]))  # column, then top-to-bottom
    images = []
    for *_, xref in parts:
        pix = pymupdf.Pixmap(page.parent, xref)
        if pix.alpha or pix.n > 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        images.append(pix.tobytes("png"))
    box = parts[0][2]
    for p in parts[1:]:
        box |= p[2]
    return images, [round(v, 1) for v in box]


def parse(doc_id: int, path: str, filename: str, provider: LLMProvider, sheets: dict[int, str]) -> tuple[list[Fact], dict]:
    """sheets: page_no -> TCS id read from vector text (used to label facts and to cross-check the heading)."""
    stats = {"sheets": len(sheets), "read": 0, "pending": 0, "failed": 0}
    if not provider.available:
        stats["pending"] = len(sheets)
        stats["reason"] = provider.why_unavailable()
        return [], stats
    facts: list[Fact] = []
    with pymupdf.open(path) as doc:
        for page_no, tcs in sheets.items():
            got = _table_images(doc[page_no - 1])
            if got is None:
                continue
            images, bbox = got
            prompt = PROMPT if len(images) == 1 else PROMPT + MULTI
            try:
                out = LocTable.model_validate(provider.generate_json(prompt, LocTable, images=images))
            except QuotaExhausted as e:
                stats["stopped"] = str(e)[:200]
                break
            except Exception as e:  # one bad sheet must not stop the others
                stats["failed"] += 1
                stats.setdefault("errors", []).append(f"p{page_no}: {str(e)[:120]}")
                continue
            stats["read"] += 1
            method = f"{METHOD}:{provider.last_model}"
            src = SourceRef(doc_id=doc_id, file=filename, page=page_no, bbox=bbox, table=f"TCS LOCATION table ({tcs})")
            heading = out.tcs_id.replace(" ", "").upper()
            facts.append(Fact(entity_type="tcs_drawing", entity_id=tcs, attribute="location_table_heading",
                              value=heading, source=src, method=method, confidence=0.9))
            for r in out.rows:
                a, b = parse_chainage(r.from_chainage), parse_chainage(r.to_chainage)
                if a is None or b is None:
                    continue
                facts.append(Fact(entity_type="tcs_drawing", entity_id=tcs, attribute="location",
                                  value=f"{r.from_chainage} to {r.to_chainage}", value_num=r.length_m, unit="m",
                                  ch_from=a, ch_to=b, source=src.model_copy(update={"cell": f"Sr. {r.sr_no}"}),
                                  method=method, confidence=0.9))
            if out.total_length_m is not None:
                facts.append(Fact(entity_type="tcs_drawing", entity_id=tcs, attribute="location_total_m",
                                  value=str(out.total_length_m), value_num=out.total_length_m, unit="m",
                                  source=src, method=method, confidence=0.9))
    return facts, stats
