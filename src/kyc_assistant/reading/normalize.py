"""Normalisation of names and free text, shared by the KYC rules and the evaluation."""

from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

_SPECIAL = str.maketrans(
    {
        "Ə": "E",
        "ə": "e",
        "ı": "i",
        "ß": "ss",
        "Ø": "O",
        "ø": "o",
        "Æ": "AE",
        "æ": "ae",
        "Œ": "OE",
        "œ": "oe",
        "Ł": "L",
        "ł": "l",
        "Đ": "D",
        "đ": "d",
        "Þ": "TH",
        "þ": "th",
        "Ħ": "H",
        "ħ": "h",
    }
)
TITLES = {"M", "MR", "MME", "MLLE", "MRS", "MS", "MONSIEUR", "MADAME", "MADEMOISELLE", "MISS", "DR", "MM"}


def strip_accents(text: str) -> str:
    text = text.translate(_SPECIAL)
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def norm_text(text: str | None) -> str:
    """Upper case, no accents, punctuation as spaces, single spaces."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9]", " ", strip_accents(str(text)).upper())).strip()


def name_tokens(text: str | None) -> list[str]:
    return [t for t in norm_text(text).split() if t not in TITLES]


def _token_found(token: str, others: list[str], threshold: float) -> bool:
    return any(token == o or (len(token) > 3 and fuzz.ratio(token, o) >= threshold) for o in others)


def names_match(
    surname: str | None, given_names: str | None, other: str | None, threshold: float = 80
) -> bool:
    """Is ``other`` (a full name as printed elsewhere) the person of the identity document?

    Every surname token of three letters or more must be found in ``other``, and at least one
    given name. Tokens may differ by a few characters (OCR errors), and the order is free
    ("DUPONT Marie", "MME MARIE DUPONT").
    """
    others = name_tokens(other)
    surnames = [t for t in name_tokens(surname) if len(t) >= 3] or name_tokens(surname)
    givens = name_tokens(given_names)
    if not others or not surnames:
        return False
    if not all(_token_found(t, others, threshold) for t in surnames):
        return False
    return not givens or any(_token_found(t, others, threshold) for t in givens)
