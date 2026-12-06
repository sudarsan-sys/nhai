"""Stage 2 – per-page routing. A DPR PDF mixes prose, tables, scans and CAD drawings, so we route page by page."""
from __future__ import annotations

from dataclasses import dataclass

MM_PER_PT = 25.4 / 72

MIN_WORDS_TEXT = 50          # below this a page has no usable text layer
DRAWING_MIN_PATHS = 3000     # CAD exports have thousands of vector paths per sheet
DRAWING_MIN_SIDE_MM = 400    # A3 and larger


@dataclass
class PageProfile:
    page_no: int
    width_mm: float
    height_mm: float
    word_count: int
    vector_paths: int
    image_count: int
    image_coverage: float  # fraction of the page area covered by images
    kind: str = "text"
    needs_ocr: bool = False


def profile_page(page) -> PageProfile:
    rect = page.rect
    words = [w for w in page.get_text("words") if (w[2] - w[0]) >= 0.5 and (w[3] - w[1]) >= 0.5]  # rendered only
    area = max(rect.width * rect.height, 1)
    covered = 0.0
    for info in page.get_image_info():
        x0, y0, x1, y1 = info["bbox"]
        covered += max(0, x1 - x0) * max(0, y1 - y0)
    return PageProfile(
        page_no=page.number + 1,
        width_mm=round(rect.width * MM_PER_PT, 1),
        height_mm=round(rect.height * MM_PER_PT, 1),
        word_count=len(words),
        vector_paths=len(page.get_cdrawings()) if hasattr(page, "get_cdrawings") else len(page.get_drawings()),
        image_count=len(page.get_images()),
        image_coverage=min(covered / area, 1.0),
    )


def classify(p: PageProfile, has_tables: bool | None = None) -> PageProfile:
    big_sheet = max(p.width_mm, p.height_mm) >= DRAWING_MIN_SIDE_MM
    if p.word_count < MIN_WORDS_TEXT and p.image_count and p.image_coverage > 0.3:
        p.kind, p.needs_ocr = "scanned", True
    elif p.vector_paths >= DRAWING_MIN_PATHS and (big_sheet or p.word_count < 600):
        p.kind = "drawing"
    elif p.word_count < 5 and not p.image_count:
        p.kind = "blank"
    elif p.word_count < MIN_WORDS_TEXT and p.image_count:
        p.kind = "scanned"
        p.needs_ocr = True
    elif has_tables:
        p.kind = "table"
    else:
        p.kind = "text"
    return p
