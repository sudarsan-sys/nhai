"""Number and unit normalisation (Indian digit grouping, PDF spacing artefacts, length units)."""
from __future__ import annotations

import re

_TO_METRES = {"mm": 0.001, "cm": 0.01, "m": 1.0, "metre": 1.0, "meter": 1.0, "km": 1000.0}
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\s*\.\s*\d+)?")


def parse_number(text: str) -> float | None:
    """'1,00,000.50' -> 100000.5 ; '3 .0' -> 3.0 (PDF spacing artefact) ; returns None if no number."""
    if text is None:
        return None
    m = _NUM_RE.search(str(text))
    if not m:
        return None
    raw = re.sub(r"\s+", "", m.group()).replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None


def to_metres(value: float, unit: str) -> float:
    unit = unit.strip().lower().rstrip("s")
    if unit not in _TO_METRES:
        raise ValueError(f"unknown length unit: {unit}")
    return value * _TO_METRES[unit]


def parse_length(text: str) -> float | None:
    """'7000 mm' -> 7.0 ; '1.5 m' -> 1.5 ; '56.228 km' -> 56228.0 (metres)."""
    m = re.search(r"([-+]?\d[\d,]*(?:\.\d+)?)\s*(mm|cm|km|metres?|meters?|m)\b", text, re.IGNORECASE)
    if not m:
        return None
    return to_metres(float(m.group(1).replace(",", "")), m.group(2))


def clean_text(text: str) -> str:
    """Collapse whitespace and fix common PDF artefacts ('3 .0m' -> '3.0m', '≤' kept)."""
    text = text.replace(" ", " ").replace("�", "-")
    text = re.sub(r"(\d)\s+\.\s*(\d)", r"\1.\2", text)
    return " ".join(text.split())
