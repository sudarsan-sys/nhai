"""Visible-text helpers.

CAD exports often carry text that is never rendered: blocks from other sheets scaled to zero (font size 0,
all glyphs collapsed onto one point). It is still in the PDF text layer, so naive extraction reads labels that
are not on the drawing. On the CAD-exported TCS set, three sheets carry ~10,400 such spans each. Everything that
reads text for validation must go through these helpers.
"""
from __future__ import annotations

import pymupdf

MIN_FONT_PT = 1.0
MIN_EXTENT_PT = 0.5


def span_visible(span: dict) -> bool:
    x0, y0, x1, y1 = span["bbox"]
    return span.get("size", 0) >= MIN_FONT_PT and (x1 - x0) >= MIN_EXTENT_PT and (y1 - y0) >= MIN_EXTENT_PT


def word_visible(w) -> bool:
    """For page.get_text('words') tuples: zero-size text yields a degenerate box."""
    return (w[2] - w[0]) >= MIN_EXTENT_PT and (w[3] - w[1]) >= MIN_EXTENT_PT


def visible_words(page: pymupdf.Page) -> list:
    return [w for w in page.get_text("words") if word_visible(w)]


def visible_blocks(page: pymupdf.Page) -> list[tuple[tuple[float, float, float, float], str, int]]:
    """[(bbox, text, block_no)] built only from rendered spans; lines separated by newlines."""
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        lines, box = [], None
        for line in b["lines"]:
            spans = [s for s in line["spans"] if span_visible(s)]
            inked = [s for s in spans if s["text"].strip()]
            if not inked:
                continue
            # a space is often a span of its own: dropping it would glue words ("2.9.2Vehicle")
            lines.append("".join(s["text"] for s in spans))
            for s in inked:
                r = pymupdf.Rect(s["bbox"])
                box = r if box is None else box | r
        if lines:
            out.append(((box.x0, box.y0, box.x1, box.y1), "\n".join(lines), b["number"]))
    return out


def visible_text(page: pymupdf.Page) -> str:
    return "".join(t + "\n" for _, t, _ in visible_blocks(page))


def hidden_span_count(page: pymupdf.Page) -> int:
    return sum(1 for s in page.get_texttrace() if not span_visible({"bbox": s["bbox"], "size": s["size"]}))
