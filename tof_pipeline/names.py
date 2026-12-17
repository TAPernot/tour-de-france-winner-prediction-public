"""Name normalisation, used to join riders across sources.

ProCyclingStats writes "POGAČAR Tadej", TidyTuesday writes "Pogačar Tadej" and
the winners table writes "Tadej Pogačar". Sorting the accent-free lowercase
tokens gives the same key for all three: "pogacar-tadej".
"""
from __future__ import annotations

import re
import unicodedata


def ascii_fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in text if not unicodedata.combining(c))


def name_key(name) -> str | None:
    if name is None or (isinstance(name, float) and name != name):
        return None
    tokens = re.split(r"[^a-z0-9]+", ascii_fold(name).lower())
    tokens = sorted(t for t in tokens if t)
    return "-".join(tokens) or None
