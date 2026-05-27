from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])\s*|\n+")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize whitespace and common full-width punctuation artifacts."""
    if text is None:
        return ""
    text = str(text)
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def split_sentences(text: str, min_chars: int = 6, max_chars: int = 220) -> list[str]:
    """Split Chinese disclosure text into sentence-like fragments.

    Very long fragments are cut by commas and length windows. Very short
    fragments are dropped by default because they are usually headers/noise.
    """
    text = normalize_text(text)
    if not text:
        return []

    raw_parts = [p.strip() for p in _SENT_SPLIT_RE.split(text) if p.strip()]
    sentences: list[str] = []

    for part in raw_parts:
        if len(part) <= max_chars:
            if len(part) >= min_chars:
                sentences.append(part)
            continue

        comma_parts = re.split(r"(?<=[，,、])", part)
        buf = ""
        for piece in comma_parts:
            if len(buf) + len(piece) <= max_chars:
                buf += piece
            else:
                if len(buf) >= min_chars:
                    sentences.append(buf.strip())
                buf = piece
        if len(buf) >= min_chars:
            sentences.append(buf.strip())

    return sentences


def load_green_dictionary(path: str | Path) -> list[str]:
    terms: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            term = normalize_text(line)
            if term and not term.startswith("#"):
                terms.append(term)
    return sorted(set(terms), key=len, reverse=True)


def count_dictionary_hits(text: str, terms: list[str]) -> int:
    text = normalize_text(text)
    return sum(1 for term in terms if term and term in text)


def green_theme_screen(text: str, terms: list[str], min_hits: int = 2) -> bool:
    """Return True when a sentence has enough green-theme dictionary hits."""
    return count_dictionary_hits(text, terms) >= min_hits


def build_candidate_sentences(
    df: pd.DataFrame,
    text_col: str,
    terms: list[str],
    firm_col: str = "firm_id",
    year_col: str = "year",
    min_hits: int = 2,
) -> pd.DataFrame:
    """Generate screened candidate sentences from a disclosure-level dataframe."""
    rows: list[dict] = []

    for _, row in df.iterrows():
        firm_id = row.get(firm_col)
        year = row.get(year_col)
        doc_id = row.get("doc_id", f"{firm_id}_{year}")
        for sent_id, sent in enumerate(split_sentences(row.get(text_col, ""))):
            hits = count_dictionary_hits(sent, terms)
            if hits >= min_hits:
                rows.append({
                    "firm_id": firm_id,
                    "year": year,
                    "doc_id": doc_id,
                    "sent_id": sent_id,
                    "text": sent,
                    "green_term_hits": hits,
                })

    return pd.DataFrame(rows)
