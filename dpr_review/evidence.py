"""Evidence crops: a cut-out of the source page with the cited value outlined in red.

Locating: the stored box (SourceRef.bbox, unrotated page coordinates) is used when it is tight. When it is
coarse (a whole table) or absent (drawing facts), distinctive tokens from the evidence value — chainages,
dimensions, quoted words — are searched for inside the box / on the page, so the outline lands on the
actual cell or label. Annotations are drawn on a throw-away copy of the PDF; the source is never modified.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pymupdf

from . import config
from .models import Evidence

OUT_DIR = config.STORAGE_DIR / "report" / "evidence"
TOKEN_RES = [
    re.compile(r"\b\d{1,3}\+\d{3}\b"),                     # chainage
    re.compile(r"\b\d+\.\d+\s*(?:km|m)\b", re.I),          # 12.345 km / 5.50 m
    re.compile(r"\b\d{3,5}\b"),                            # dimension in mm / count / length
]
MAX_HITS = 6


def _tokens(value: str) -> list[str]:
    out = []
    if m := re.search(r"\b(WITHOUT|NIL|NOT)\b", value, re.I):  # the word that carries a negation is the evidence
        out.append(m[1])
    head = value.split(":", 1)[0] if ":" in value else ""
    for phrase in head.split("/"):          # "PUP / Pedestrian Underpass: 12" -> row labels to look for
        phrase = phrase.strip()
        if phrase and not re.fullmatch(r"[\d+.\s–-]+", phrase) and len(phrase) <= 40:
            out.append(phrase)
    for rx in TOKEN_RES:
        for m in rx.findall(value):
            t = re.sub(r"\s*(km|m)$", "", m, flags=re.I).strip()
            if t not in out:
                out.append(t)
    return out


def _rare_word(page: pymupdf.Page, value: str, base) -> list[pymupdf.Rect]:
    """Fallback for long text (titles): the rarest longer word of the value on the page (ties: longest word)."""
    best = None
    for w in dict.fromkeys(re.findall(r"[A-Za-z]{5,}", value)):
        hits = page.search_for(w, clip=base) if base else page.search_for(w)
        if hits and (best is None or (len(hits), -len(w)) < (len(best[1]), -len(best[0]))):
            best = (w, hits)
    return best[1][:MAX_HITS] if best and len(best[1]) <= 2 else []


def locate(page: pymupdf.Page, value: str, bbox: list[float] | None) -> list[pymupdf.Rect]:
    base = pymupdf.Rect(bbox) if bbox else None
    page_area = abs(page.rect)
    tight = base is not None and abs(base) < 0.04 * page_area
    if tight:
        return [base]
    for tok in _tokens(value):
        hits = page.search_for(tok, clip=base) if base else page.search_for(tok)
        if not hits:
            continue
        if base is not None and abs(base) > 4 * abs(hits[0]) and page.rotation == 0:
            # inside a table: outline the whole row the token sits on
            h = hits[0]
            return [pymupdf.Rect(base.x0, h.y0 - 1, base.x1, h.y1 + 1)]
        return hits[:MAX_HITS]
    if hits := _rare_word(page, value, base):
        return hits
    return [base] if base else []


def crop(stored_path: str, ev: Evidence, dpi: int = 130, margin: float = 70) -> Path | None:
    src = ev.source
    if not src.page:
        return None
    key = hashlib.sha256(f"{stored_path}|{src.page}|{src.bbox}|{ev.value}|{dpi}".encode()).hexdigest()[:20]
    out = OUT_DIR / f"{key}.png"
    if out.exists():
        return out
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(stored_path) as doc:  # throw-away handle: annotations are never saved
        page = doc[src.page - 1]
        rects = locate(page, ev.value, src.bbox)
        if rects:
            for r in rects:
                a = page.add_rect_annot(r + (-2, -2, 2, 2))
                a.set_colors(stroke=(0.86, 0.15, 0.15))
                a.set_border(width=1.8)
                a.update()
            u = rects[0]
            for r in rects[1:]:
                u |= r
            disp = u * page.rotation_matrix
            clip = pymupdf.Rect(disp.x0 - margin, disp.y0 - margin, disp.x1 + margin, disp.y1 + margin)
            if clip.width < 420:   # keep enough context around small targets
                cx = (clip.x0 + clip.x1) / 2
                clip.x0, clip.x1 = cx - 210, cx + 210
            if clip.height < 160:
                cy = (clip.y0 + clip.y1) / 2
                clip.y0, clip.y1 = cy - 80, cy + 80
            clip &= page.rect
        else:
            clip = page.rect   # nothing locatable: show the whole page, no outline
            dpi = 70
        page.get_pixmap(dpi=dpi, clip=clip).save(out)
    return out


def crops_for(con, evidence: list[Evidence], limit: int = 4) -> list[tuple[Evidence, Path]]:
    paths = {r["id"]: r["stored_path"] for r in con.execute("SELECT id, stored_path FROM documents")}
    out = []
    for ev in evidence[:limit]:
        sp = paths.get(ev.source.doc_id)
        if sp and (p := crop(sp, ev)):
            out.append((ev, p))
    return out
