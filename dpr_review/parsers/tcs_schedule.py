"""Parser for the TCS Schedule (chainage range -> typical cross-section type)."""
from __future__ import annotations

import re

import pymupdf

from ..models import Fact, SourceRef
from ..normalize.chainage import fmt, parse_chainage
from ..normalize.units import clean_text

METHOD = "parser:tcs_schedule"
# Text stream gives one cell per line: Sr / From / To / Length / TCS No. / Description
ROW_RE = re.compile(
    r"^(\d{1,4})\n(\d{1,4}\s*\+\s*\d{3})\n(\d{1,4}\s*\+\s*\d{3})\n([\d.,]+)\n(TCS\s*[-–]?\s*\w+)\n([^\n]*)",
    re.MULTILINE,
)


def _row_bbox(page: pymupdf.Page, ch_from: str, ch_to: str) -> list[float] | None:
    """Box covering the From and To cells of the row (both on the same line)."""
    tos = page.search_for(ch_to)
    for f in page.search_for(ch_from):
        for t in tos:
            if abs(f.y0 - t.y0) < 3 and t.x0 > f.x0:
                r = f | t
                return [round(v, 1) for v in (r.x0, r.y0, r.x1, r.y1)]
    return None


def parse(doc_id: int, path: str, filename: str, edit_text=None) -> list[Fact]:
    """`edit_text(page_no, text) -> text` lets the accuracy run inject errors into the text being parsed."""
    facts: list[Fact] = []
    with pymupdf.open(path) as doc:
        for page in doc:
            text = page.get_text()
            if edit_text:
                text = edit_text(page.number + 1, text)
            for m in ROW_RE.finditer(text):
                sr, f_txt, t_txt, length_txt, tcs_txt, desc = m.groups()
                ch_from, ch_to = parse_chainage(f_txt), parse_chainage(t_txt)
                tcs = "TCS-" + re.sub(r"^TCS\s*[-–]?\s*", "", tcs_txt).upper()
                src = SourceRef(doc_id=doc_id, file=filename, page=page.number + 1,
                                bbox=_row_bbox(page, f_txt, t_txt), table="TCS Schedule", cell=f"Sr. {sr}")
                base = dict(entity_type="tcs_range", entity_id=f"row-{int(sr):03d}", ch_from=ch_from, ch_to=ch_to,
                            source=src, method=METHOD)
                length = float(length_txt.replace(",", ""))
                facts += [
                    Fact(attribute="sr_no", value=sr, value_num=int(sr), **base),
                    Fact(attribute="range", value=f"{fmt(ch_from)} to {fmt(ch_to)}", **base),
                    Fact(attribute="length_m", value=length_txt, value_num=length, unit="m", **base),
                    Fact(attribute="tcs_type", value=tcs, **base),
                    Fact(attribute="description", value=clean_text(desc), **base),
                ]
    return facts
