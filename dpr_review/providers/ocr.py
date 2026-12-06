"""OCR chain for pages flagged `needs_ocr`: Tesseract (if installed) -> vision LLM (if available) -> stay pending.

Nothing here is required at ingest time: scanned pages are only flagged, and `python -m dpr_review ocr`
processes them whenever an engine becomes available.
"""
from __future__ import annotations

import json
import shutil

import pymupdf
from pydantic import BaseModel

from .. import db
from .llm import LLMProvider, QuotaExhausted, get_provider


class OcrBlock(BaseModel):
    text: str


class OcrPage(BaseModel):
    blocks: list[OcrBlock]


OCR_PROMPT = (
    "Transcribe all text on this scanned engineering document page exactly as printed. "
    "Return one block per paragraph, table row or label, in reading order. Do not add, infer or summarise anything."
)


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def engines(provider: LLMProvider | None = None) -> dict[str, str]:
    provider = provider or get_provider()
    return {
        "tesseract": "available" if tesseract_available() else "not installed",
        f"vision:{provider.name}": "available" if provider.available else provider.why_unavailable(),
    }


def run_pending(con, provider: LLMProvider | None = None, limit: int | None = None, retry_failed: bool = False) -> dict:
    provider = provider or get_provider()
    if retry_failed:
        con.execute("UPDATE pages SET ocr_status='pending' WHERE needs_ocr=1 AND ocr_status='failed'")
        con.commit()
    use_tess, use_llm = tesseract_available(), provider.available
    pending = con.execute(
        "SELECT p.doc_id, p.page_no, d.stored_path FROM pages p JOIN documents d ON d.id=p.doc_id "
        "WHERE p.needs_ocr=1 AND p.ocr_status='pending' ORDER BY p.doc_id, p.page_no"
    ).fetchall()
    if limit:
        pending = pending[:limit]
    if not (use_tess or use_llm):
        return {"pending": len(pending), "done": 0, "reason": "no OCR engine available", "engines": engines(provider)}

    done = failed = 0
    for r in pending:
        try:
            with pymupdf.open(r["stored_path"]) as doc:
                page = doc[r["page_no"] - 1]
                if use_tess:
                    tp = page.get_textpage_ocr(dpi=300, full=True)
                    blocks = [(b[:4], b[4]) for b in page.get_text("blocks", textpage=tp) if b[4].strip()]
                    method = "ocr:tesseract"
                else:
                    png = page.get_pixmap(dpi=200).tobytes("png")
                    out = provider.generate_json(OCR_PROMPT, OcrPage, images=[png])
                    blocks = [(None, b["text"]) for b in out["blocks"] if b["text"].strip()]
                    method = f"ocr:{provider.name}:{provider.last_model}"
            con.executemany(
                "INSERT INTO blocks (doc_id, page_no, block_no, bbox, text, source) VALUES (?,?,?,?,?,?)",
                [(r["doc_id"], r["page_no"], 1000 + i, json.dumps(bb) if bb else None, t.strip(), method)
                 for i, (bb, t) in enumerate(blocks)],
            )
            con.execute("UPDATE pages SET ocr_status=? WHERE doc_id=? AND page_no=?", (method, r["doc_id"], r["page_no"]))
            done += 1
        except QuotaExhausted as e:  # nothing more can be done today: the rest stay pending, not failed
            con.commit()
            return {"pending": len(pending), "done": done, "failed": failed, "stopped": str(e)[:200]}
        except Exception as e:  # keep going; failed pages stay visible for retry
            con.execute("UPDATE pages SET ocr_status='failed' WHERE doc_id=? AND page_no=?", (r["doc_id"], r["page_no"]))
            db.audit(con, "ocr.failed", {"doc_id": r["doc_id"], "page": r["page_no"], "error": str(e)[:300]})
            failed += 1
        con.commit()
    return {"pending": len(pending), "done": done, "failed": failed}
