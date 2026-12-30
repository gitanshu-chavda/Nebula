"""Evidence extraction helpers linking parsed values to verbatim source text and page."""

from __future__ import annotations

import re
from typing import Optional

from src.extraction.pdf_reader import PageTextPayload
from src.schemas import FieldEvidence


def _snippet_around(line: str, max_len: int = 180) -> str:
    cleaned = re.sub(r"\s+", " ", line).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def find_evidence_for_span(
    pages: list[PageTextPayload],
    raw_snippet: Optional[str],
    *,
    fallback_query: Optional[str] = None,
) -> FieldEvidence:
    """Locate the 1-indexed page and trimmed verbatim source line supporting a field."""
    if not pages:
        return FieldEvidence(source_text=_snippet_around(raw_snippet) if raw_snippet else None, page=None)

    queries: list[str] = []
    if raw_snippet and raw_snippet.strip():
        queries.append(raw_snippet.strip())
    if fallback_query and fallback_query.strip():
        queries.append(fallback_query.strip())

    # Exact substring match (case-insensitive)
    for query in queries:
        q_norm = re.sub(r"\s+", " ", query).lower()
        for page_payload in pages:
            for raw_line in page_payload.text.splitlines():
                line_norm = re.sub(r"\s+", " ", raw_line).strip().lower()
                if not line_norm:
                    continue
                if q_norm in line_norm:
                    return FieldEvidence(
                        source_text=_snippet_around(raw_line),
                        page=page_payload.page,
                    )

    # Token-overlap fallback (handles normalized dates like 2026-12-22 vs "22 December 2026")
    for query in queries:
        tokens = [t for t in re.findall(r"[A-Za-z0-9]{2,}", query.lower())]
        if not tokens:
            continue
        best_score = 0.0
        best_ev: Optional[FieldEvidence] = None
        for page_payload in pages:
            for raw_line in page_payload.text.splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                line_lower = stripped.lower()
                hits = sum(1 for tok in tokens if tok in line_lower)
                score = hits / len(tokens)
                if score > best_score and score >= 0.5:
                    best_score = score
                    best_ev = FieldEvidence(source_text=_snippet_around(stripped), page=page_payload.page)
        if best_ev is not None:
            return best_ev

    if raw_snippet and raw_snippet.strip():
        return FieldEvidence(source_text=_snippet_around(raw_snippet), page=pages[0].page)
    return FieldEvidence(source_text=None, page=None)


def build_date_probe(iso_date: str) -> list[str]:
    """Generate short tokens to match an ISO date back to printed formats (e.g. '22 Dec 2026')."""
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", iso_date)
    if not m:
        return [iso_date]
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    month_abbrs = (
        "", "jan", "feb", "mar", "apr", "may", "jun",
        "jul", "aug", "sep", "oct", "nov", "dec",
    )
    mon = month_abbrs[month] if 1 <= month <= 12 else ""
    return [
        iso_date,
        f"{day:02d}/{month:02d}/{year}",
        f"{day}/{month}/{year}",
        f"{day:02d}-{month:02d}-{year}",
        f"{day}-{month}-{year}",
        f"{day:02d}.{month:02d}.{year}",
        f"{day} {mon} {year}",
        f"{mon} {day}",
        f"{day:02d}/{month:02d}/{str(year)[2:]}",
    ]


def find_evidence_for_date(
    pages: list[PageTextPayload],
    raw_snippet: Optional[str],
    iso_date: Optional[str],
) -> FieldEvidence:
    """Locate source line & page for a normalized ISO date."""
    if raw_snippet:
        ev = find_evidence_for_span(pages, raw_snippet)
        if ev.source_text:
            return ev
    if iso_date:
        for probe in build_date_probe(iso_date):
            for page_payload in pages:
                for line in page_payload.text.splitlines():
                    if probe in line.lower():
                        return FieldEvidence(source_text=_snippet_around(line), page=page_payload.page)
    return FieldEvidence(source_text=raw_snippet, page=pages[0].page if (raw_snippet and pages) else None)
