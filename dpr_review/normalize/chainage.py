"""Chainage normaliser. All chainages are stored as integer metres (km 116+670 -> 116670)."""
from __future__ import annotations

import re

# 116+670, 116 + 670, Km 116+670.5 ; not part of a longer number
PLUS_RE = re.compile(r"(?<![\d.+])(\d{1,4})\s*\+\s*(\d{3})(?:\.\d+)?(?!\d)")
# Km 116.670 / Ch. 116.67 / chainage 116.670 (decimal km needs an explicit prefix, else it's just a number)
KM_DEC_RE = re.compile(r"\b(?:km|ch\.?|chainage)\s*[:.]?\s*(\d{1,4})\.(\d{1,3})(?!\d)", re.IGNORECASE)


def parse_chainage(text: str) -> int | None:
    """First chainage in `text`, in metres, or None."""
    found = find_chainages(text)
    return found[0][0] if found else None


def find_chainages(text: str) -> list[tuple[int, tuple[int, int]]]:
    """All chainages in `text` as (metres, (start, end) span), in order of appearance."""
    hits = [(int(m[1]) * 1000 + int(m[2]), m.span()) for m in PLUS_RE.finditer(text)]
    for m in KM_DEC_RE.finditer(text):
        if not any(s <= m.start() < e for _, (s, e) in hits):
            hits.append((int(m[1]) * 1000 + int(m[2].ljust(3, "0")), m.span()))
    return sorted(hits, key=lambda h: h[1][0])


def fmt(metres: int) -> str:
    """116670 -> '116+670'."""
    return f"{metres // 1000}+{metres % 1000:03d}"
