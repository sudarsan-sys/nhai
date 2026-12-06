"""Project-level facts found anywhere in a document's text: design chainage spans, design length, existing length.

Works on page text (blocks joined), because sentences are often split across PDF text blocks, and keeps
*every* distinct statement: a DPR often states the same quantity in several places, and disagreement
between those statements is exactly what we want to catch.
"""
from __future__ import annotations

import json
import re

from ..models import Fact, SourceRef
from ..normalize.chainage import fmt, parse_chainage
from ..normalize.units import clean_text

METHOD = "parser:project_facts"
CH = r"(\d{1,4}\s*\+\s*\d{3})"
KM = r"(\d{1,3}\s?\.\s?\d{1,3})\s*km"

# "Design Ch. 116+670 to Design Ch. 172+900", "Design Chainage km 116+670 to km 172+900"
SPAN_RE = re.compile(rf"design\s+ch(?:ainage)?\.?\s*(?:km\s*)?{CH}\s*(?:to|-|–)\s*(?:design\s+ch(?:ainage)?\.?\s*)?(?:km\s*)?{CH}",
                     re.IGNORECASE)
# table row: From chainage ... To chainage ... length (km) — accepted only if the three are self-consistent
SPAN_ROW_RE = re.compile(rf"{CH}[^+\d]{{0,40}}?{CH}[^\d]{{0,40}}?(\d{{1,3}}\s?\.\s?\d{{3}})(?!\d)")
DESIGN_LEN_RE = re.compile(rf"(?:design\s+length|road\s+length)\b(?:\s+of\s+(?:the\s+)?(?:proposed\s+)?(?:highway\s+)?(?:alignment|road))?"
                           rf"\s*(?:is|=|:)?\s*{KM}", re.IGNORECASE)
DESIGN_LIFE_RE = re.compile(r"pavement\s+shall\s+be\s+designed\s+for\s+(\d{1,2})\s+years?\s+design\s+life", re.IGNORECASE)
EXISTING_LEN_RE = re.compile(rf"(?:total\s+length\s+of\s+the\s+(?:project\s+)?corridor\s+is\s+(?:approximately\s+)?|"
                             rf"existing\s+length\s+of\s+road\s*=?\s*){KM}", re.IGNORECASE)


def _num(s: str) -> float:
    return float(re.sub(r"\s", "", s))


def _page_text(blocks: list) -> tuple[str, list[tuple[int, int, list[float]]]]:
    """Join a page's blocks; return text and (start, end, bbox) per block so matches map back to boxes."""
    parts, spans, pos = [], [], 0
    for b in blocks:
        t = clean_text(b["text"])
        parts.append(t)
        spans.append((pos, pos + len(t), json.loads(b["bbox"]) if b["bbox"] else None))
        pos += len(t) + 1
    return " ".join(parts), spans


def _bbox(spans, start: int, end: int) -> list[float] | None:
    boxes = [bb for s, e, bb in spans if bb and s < end and e > start]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def parse(con, doc_id: int, filename: str) -> list[Fact]:
    pages = con.execute("SELECT page_no, chapter FROM pages WHERE doc_id=? ORDER BY page_no", (doc_id,)).fetchall()
    facts: list[Fact] = []
    seen: set[tuple] = set()

    def add(kind: str, key: tuple, page_no: int, chapter, bbox, how: str, **fields) -> None:
        if (kind, key) in seen:  # same statement repeated (e.g. page headers): keep first occurrence only
            return
        seen.add((kind, key))
        src = SourceRef(doc_id=doc_id, file=filename, page=page_no, bbox=bbox, chapter=chapter, table=how)
        eid = f"{kind}-p{page_no}-{len(seen)}"
        if kind == "span":
            a, b = key
            common = dict(entity_type="project", entity_id=eid, source=src, method=METHOD, ch_from=a, ch_to=b, unit="m")
            facts.append(Fact(attribute="design_ch_from", value=fmt(a), value_num=a, **common))
            facts.append(Fact(attribute="design_ch_to", value=fmt(b), value_num=b, **common))
        else:
            fields.setdefault("unit", "years" if kind == "design_life" else "km")
            facts.append(Fact(entity_type="project", entity_id=eid, source=src, method=METHOD, **fields))

    for p in pages:
        blocks = con.execute("SELECT text, bbox FROM blocks WHERE doc_id=? AND page_no=? ORDER BY block_no",
                             (doc_id, p["page_no"])).fetchall()
        text, spans = _page_text(blocks)
        pn, chap = p["page_no"], p["chapter"]

        for m in SPAN_RE.finditer(text):
            a, b = parse_chainage(m[1]), parse_chainage(m[2])
            if a is not None and b is not None and b > a:
                add("span", (a, b), pn, chap, _bbox(spans, *m.span()), "text")
        for m in SPAN_ROW_RE.finditer(text):
            a, b, length = parse_chainage(m[1]), parse_chainage(m[2]), _num(m[3])
            if a is not None and b is not None and b > a and abs((b - a) / 1000 - length) < 0.0015:
                add("span", (a, b), pn, chap, _bbox(spans, *m.span()), "table row (from / to / length)")
        for m in DESIGN_LEN_RE.finditer(text):
            v = m[1].replace(" ", "")
            add("design_len", (v, pn), pn, chap, _bbox(spans, *m.span()), "text",
                attribute="design_length_km", value=v, value_num=_num(v))
        for m in DESIGN_LIFE_RE.finditer(text):
            add("design_life", (m[1], pn), pn, chap, _bbox(spans, *m.span()), "text",
                attribute="pavement_design_life_years", value=m[1], value_num=float(m[1]))
        for m in EXISTING_LEN_RE.finditer(text):
            v = m[1].replace(" ", "")
            add("existing_len", (v, pn), pn, chap, _bbox(spans, *m.span()), "text",
                attribute="existing_length_km", value=v, value_num=_num(v))
    return facts
