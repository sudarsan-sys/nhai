"""Stages 3–4 – PDF lane: page profile + routing, text blocks with positions, tables, chapters, boilerplate.

Page extraction is CPU-bound (table detection), so pages are processed in parallel worker processes
in chunks; only the main process writes to SQLite.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pymupdf

from .. import db
from ..ingest.router import classify, profile_page
from .visible import visible_blocks, visible_words

HEADER_BAND, FOOTER_BAND = 0.12, 0.08  # fraction of page height treated as header / footer zone
CHUNK_PAGES = 12
PARALLEL_MIN_PAGES = 24
MAX_WORKERS = int(os.getenv("DPR_MAX_WORKERS", "6"))


def _toc_chapters(doc: pymupdf.Document) -> list[tuple[int, str]]:
    """(start_page, title) from bookmarks, ignoring junk entries such as merged-file names."""
    out = []
    for level, title, page in doc.get_toc():
        title = " ".join(title.split())
        if page < 1 or not title or title.lower().endswith(".pdf") or len(title) > 120:
            continue
        out.append((page, title))
    out.sort(key=lambda t: t[0])
    return out


def _chapter_for(page_no: int, chapters: list[tuple[int, str]]) -> str | None:
    current = None
    for start, title in chapters:
        if start <= page_no:
            current = title
        else:
            break
    return current


def _norm_boiler(text: str) -> str:
    return re.sub(r"\d+", "#", " ".join(text.split()).lower())[:200]


def table_rows(table, words) -> list[list[str]]:
    """Rebuild cell text from positioned words (PyMuPDF's own cell text drops spaces and dots),
    then drop columns that are empty in every row (thin shading/border artefacts)."""
    rows: list[list[str | None]] = []
    for row in table.rows:
        out_row = []
        for cell in row.cells:
            if cell is None:
                out_row.append(None)
                continue
            x0, y0, x1, y1 = cell
            inside = [w for w in words if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1]
            inside.sort(key=lambda w: (w[5], w[6], w[7]))  # block, line, word order
            out_row.append(" ".join(w[4] for w in inside))
        rows.append(out_row)
    if not rows:
        return []
    keep = [c for c in range(max(len(r) for r in rows)) if any(c < len(r) and r[c] for r in rows)]
    return [[(r[c] or "") if c < len(r) else "" for c in keep] for r in rows]


def _extract_range(path: str, start: int, end: int) -> list[dict]:
    """Worker: extract pages [start, end). Returns plain dicts (picklable)."""
    out = []
    with pymupdf.open(path) as doc:
        for i in range(start, end):
            page = doc[i]
            prof = profile_page(page)
            tables = []
            if prof.word_count >= 20 and prof.vector_paths < 3000:  # skip table finder on drawings/scans
                try:
                    tables = page.find_tables().tables
                except Exception:  # table finder can fail on odd pages; text is still kept
                    tables = []
            prof = classify(prof, has_tables=bool(tables))
            words = visible_words(page) if tables else []
            out.append({
                "profile": prof.__dict__,
                "height": page.rect.height,
                "blocks": visible_blocks(page),  # rendered text only (CAD exports hide zero-size text)
                "tables": [{"bbox": list(t.bbox), "rows": table_rows(t, words)} for t in tables],
            })
    return out


def _extract_all(path: str, n_pages: int) -> list[dict]:
    if n_pages < PARALLEL_MIN_PAGES:
        return _extract_range(path, 0, n_pages)
    # find_tables runs an ONNX layout model per process; more than ~6 copies exhausts memory on 16 GB
    workers = max(1, min(MAX_WORKERS, (os.cpu_count() or 2) - 1))
    size = max(CHUNK_PAGES, -(-n_pages // (workers * 2)))
    chunks = [(s, min(s + size, n_pages)) for s in range(0, n_pages, size)]
    for n in dict.fromkeys((workers, min(workers, 2))):
        try:
            with ProcessPoolExecutor(max_workers=n) as pool:
                parts = pool.map(_extract_range, [path] * len(chunks), [s for s, _ in chunks], [e for _, e in chunks])
                return [p for part in parts for p in part]
        except (BrokenProcessPool, MemoryError):  # a worker was killed, usually for lack of memory
            print(f"extraction with {n} worker(s) failed (low memory?); retrying with fewer", file=sys.stderr)
    return _extract_range(path, 0, n_pages)  # slowest, but one process only


def process_pdf(con, doc_id: int, path: str) -> dict:
    with pymupdf.open(path) as doc:
        chapters = _toc_chapters(doc)
        meta = {k: v for k, v in (doc.metadata or {}).items() if v}
        n_pages = len(doc)
    meta["bookmarks"] = len(chapters)
    pages = _extract_all(path, n_pages)

    db.delete_document_data(con, doc_id)
    kinds: Counter = Counter()
    block_rows = []
    zone_counts: Counter = Counter()
    n_tables = 0
    for pg in pages:
        prof = pg["profile"]
        page_no = prof["page_no"]
        kinds[prof["kind"]] += 1
        con.execute(
            "INSERT INTO pages (doc_id, page_no, kind, width_mm, height_mm, word_count, vector_paths, image_count,"
            " chapter, needs_ocr, ocr_status) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (doc_id, page_no, prof["kind"], prof["width_mm"], prof["height_mm"], prof["word_count"],
             prof["vector_paths"], prof["image_count"], _chapter_for(page_no, chapters), int(prof["needs_ocr"]),
             "pending" if prof["needs_ocr"] else None),
        )
        h = pg["height"]
        check_zone = prof["kind"] in ("text", "table")  # drawings repeat labels on every sheet; that is content
        page_keys = set()
        for (x0, y0, x1, y1), text, block_no in pg["blocks"]:
            zone = "head" if y1 <= h * HEADER_BAND else "foot" if y0 >= h * (1 - FOOTER_BAND) else None
            key = (zone, _norm_boiler(text)) if zone and check_zone else None
            if key:
                page_keys.add(key)
            block_rows.append((page_no, block_no, [round(v, 1) for v in (x0, y0, x1, y1)], text.strip(), key))
        zone_counts.update(page_keys)  # count pages, not occurrences
        for t_no, t in enumerate(pg["tables"], 1):
            rows = t["rows"]
            n_tables += 1
            con.execute(
                "INSERT INTO tables_ (doc_id, page_no, table_no, bbox, n_rows, n_cols, rows) VALUES (?,?,?,?,?,?,?)",
                (doc_id, page_no, t_no, json.dumps([round(v, 1) for v in t["bbox"]]), len(rows),
                 len(rows[0]) if rows else 0, json.dumps(rows, ensure_ascii=False)),
            )

    # Repeated header/footer text is flagged, not deleted: it can still be evidence.
    threshold = max(3, int(0.3 * n_pages))
    boiler = {k for k, c in zone_counts.items() if c >= threshold}
    con.executemany(
        "INSERT INTO blocks (doc_id, page_no, block_no, bbox, text, is_boilerplate) VALUES (?,?,?,?,?,?)",
        [(doc_id, p, b, json.dumps(bb), t, int(k in boiler)) for p, b, bb, t, k in block_rows],
    )
    con.execute("UPDATE documents SET page_count=?, metadata=?, status='extracted' WHERE id=?",
                (n_pages, json.dumps(meta, default=str), doc_id))
    summary = {"pages": n_pages, "kinds": dict(kinds), "blocks": len(block_rows), "tables": n_tables,
               "boilerplate_patterns": len(boiler), "needs_ocr": kinds.get("scanned", 0)}
    db.audit(con, "extract.pdf", {"doc_id": doc_id, **summary})
    return summary
