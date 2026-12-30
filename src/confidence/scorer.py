"""Measurable 4-signal confidence scoring for extracted notice fields.

Formula (documented & explainable):
    confidence(field) = 0.0                                          if field is null/empty
    confidence(field) = clamp([0.05, 0.99],
                          0.35 * ocr_confidence
                        + 0.20 * format_match
                        + 0.30 * multi_pass_agreement
                        + 0.15 * input_quality)                    otherwise

Note: Confidence is NOT proof of correctness. A crystal-clear document with a wrong
total can score > 0.95 and still fail independent validation.
"""

from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from src.config import (
    CONFIDENCE_FORMULA_DOC,
    CONFIDENCE_WEIGHT_AGREEMENT,
    CONFIDENCE_WEIGHT_FORMAT,
    CONFIDENCE_WEIGHT_OCR,
    CONFIDENCE_WEIGHT_QUALITY,
    MULTIPASS_FUZZY_THRESHOLD,
    UNCERTAIN_CONFIDENCE_THRESHOLD,
)
from src.schemas import (
    CORE_FIELD_NAMES,
    FieldEvidence,
    ImageQualityMetrics,
    NoticeFields,
    SignalBreakdown,
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NOTICE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 /\-_.:&]{1,50}$")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-]{7,15}\d)")
_URL_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
_TIME_RE = re.compile(
    r"^\d{1,2}:\d{2}\s*(?:AM|PM)?(?:\s*-\s*\d{1,2}:\d{2}\s*(?:AM|PM))?$",
    re.IGNORECASE,
)


@dataclass
class ConfidenceResult:
    """Per-field confidence scores, signal breakdowns, and uncertain-field flags."""

    scores: dict[str, float]
    details: dict[str, SignalBreakdown]
    uncertain_fields: list[str]
    overall_confidence: float


def _is_empty(val: Any) -> bool:
    return val is None or val == "" or val == []


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _value_to_probe_text(value: Any) -> str:
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if hasattr(item, "date"):
                parts.append(str(item.date))
            elif hasattr(item, "label") and hasattr(item, "amount"):
                parts.append(f"{item.label} {item.amount}")
            else:
                parts.append(str(item))
        return " ".join(parts)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _normalize_for_agreement(field_name: str, value: Any) -> str:
    if _is_empty(value):
        return ""
    if field_name in {"notice_id", "references_notice_id"}:
        return re.sub(r"\s+", "", str(value)).upper().strip(".,;:")
    if field_name in {"total_fee"}:
        return f"{float(value):.2f}"
    if field_name in {"issue_date", "event_date", "deadline_date", "category", "document_language"}:
        return str(value).strip().lower()
    if isinstance(value, list):
        norm_items: list[str] = []
        for item in value:
            if hasattr(item, "date"):
                norm_items.append(f"{item.date}:{(item.label or '').strip().lower()}")
            elif hasattr(item, "amount"):
                norm_items.append(f"{item.label.strip().lower()}:{float(item.amount):.2f}")
            else:
                norm_items.append(re.sub(r"\s+", " ", str(item).strip().lower()))
        return " | ".join(sorted(norm_items))
    return re.sub(r"\s+", " ", str(value).strip().lower())


def compute_ocr_signal(
    field_name: str,
    value: Any,
    evidence: Optional[FieldEvidence],
    *,
    ocr_avg_confidence: Optional[float],
    word_confidences: Optional[dict[str, float]],
) -> float:
    """Signal 1: OCR recognition confidence (lowers when ANY key token scores low)."""
    if ocr_avg_confidence is None:
        return 1.0  # Digital text / embedded PDF text

    if not word_confidences:
        return _clamp(ocr_avg_confidence)

    # Prefer tokens from the extracted value itself; fallback to evidence snippet
    probe = _value_to_probe_text(value)
    tokens = [t.lower().strip(".,;:()[]{}") for t in re.split(r"\s+", probe) if t.strip()]
    matched = [word_confidences[t] for t in tokens if t in word_confidences]

    if not matched and evidence and evidence.source_text:
        ev_tokens = [t.lower().strip(".,;:()[]{}") for t in re.split(r"\s+", evidence.source_text) if t.strip()]
        matched = [word_confidences[t] for t in ev_tokens if t in word_confidences]

    if not matched:
        return _clamp(ocr_avg_confidence)

    min_conf = min(matched)
    avg_conf = sum(matched) / len(matched)
    # Weight minimum strongly so a single badly-read key word pulls confidence down
    return round(_clamp(0.55 * min_conf + 0.45 * avg_conf), 4)


def compute_format_signal(field_name: str, value: Any) -> float:
    """Signal 2: Regex, type, calendar, and sanity format check for the field."""
    if _is_empty(value):
        return 0.0

    if field_name in {"issue_date", "event_date", "deadline_date"}:
        s = str(value).strip()
        if not _ISO_DATE_RE.match(s):
            return 0.1
        try:
            dt = datetime.strptime(s, "%Y-%m-%d")
        except ValueError:
            return 0.0
        return 1.0 if 2000 <= dt.year <= 2035 else 0.55

    if field_name == "all_dates":
        dates = list(value)
        valid = 0
        for d in dates:
            if _ISO_DATE_RE.match(str(d)):
                try:
                    datetime.strptime(str(d), "%Y-%m-%d")
                    valid += 1
                except ValueError:
                    pass
        return round(valid / max(1, len(dates)), 4)

    if field_name == "deadlines":
        items = list(value)
        valid = 0
        for item in items:
            d = str(item.date if hasattr(item, "date") else item.get("date", ""))
            if _ISO_DATE_RE.match(d):
                try:
                    datetime.strptime(d, "%Y-%m-%d")
                    valid += 1
                except ValueError:
                    pass
        return round(valid / max(1, len(items)), 4)

    if field_name in {"notice_id", "references_notice_id"}:
        s = str(value).strip()
        if _NOTICE_ID_RE.match(s) and re.search(r"\d", s):
            return 1.0
        if _NOTICE_ID_RE.match(s):
            return 0.70
        return 0.25

    if field_name == "contact_info":
        s = str(value)
        has_email = bool(_EMAIL_RE.search(s))
        has_phone = bool(_PHONE_RE.search(s))
        return 1.0 if (has_email or has_phone) else 0.30

    if field_name == "reference_urls":
        urls = [str(u) for u in value]
        valid = sum(1 for u in urls if _URL_RE.match(u))
        return round(valid / max(1, len(urls)), 4)

    if field_name == "event_time":
        return 1.0 if _TIME_RE.match(str(value).strip()) else 0.65

    if field_name == "total_fee":
        try:
            amt = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(amt):
            return 0.0
        return 1.0 if amt >= 0 else 0.25

    if field_name == "fee_items":
        items = list(value)
        good = sum(
            1
            for item in items
            if math.isfinite(float(item.amount if hasattr(item, "amount") else item["amount"]))
            and float(item.amount if hasattr(item, "amount") else item["amount"]) >= 0
        )
        return round(good / max(1, len(items)), 4)

    if field_name == "document_language":
        return 0.95 if value in {"en", "hi", "hi+en"} else 0.2

    if field_name == "category":
        return 0.95 if value != "general" else 0.60

    if field_name in {"title", "issuing_department", "venue", "target_audience"}:
        s = str(value).strip()
        alpha = sum(1 for ch in s if ch.isalpha())
        if len(s) < 3:
            return 0.35
        return 1.0 if (alpha / max(1, len(s))) >= 0.55 else 0.50

    return 0.90


def compute_agreement_signal(
    field_name: str,
    primary_value: Any,
    baseline_fields: Optional[NoticeFields],
) -> float:
    """Signal 3: Agreement between preprocessed pass and baseline pass."""
    if baseline_fields is None:
        return 0.50  # Single-pass fallback: neutral (never falsely claim 1.0)

    baseline_value = getattr(baseline_fields, field_name)
    if _is_empty(baseline_value):
        # Baseline missed it, preprocessed recovered it -> partial agreement
        return 0.40

    if field_name in {"notice_id", "references_notice_id", "issue_date", "event_date", "deadline_date", "total_fee", "category", "document_language"}:
        return 1.0 if _normalize_for_agreement(field_name, primary_value) == _normalize_for_agreement(field_name, baseline_value) else 0.15

    norm_a = _normalize_for_agreement(field_name, primary_value)
    norm_b = _normalize_for_agreement(field_name, baseline_value)
    if not norm_a or not norm_b:
        return 0.40
    ratio = difflib.SequenceMatcher(None, norm_a, norm_b).ratio()
    if ratio >= MULTIPASS_FUZZY_THRESHOLD:
        return 1.0
    return round(_clamp(ratio), 4)


def compute_quality_signal(
    input_quality: Optional[ImageQualityMetrics],
    page_quality: Optional[ImageQualityMetrics] = None,
) -> float:
    """Signal 4: Measured OpenCV input quality (1.0 for digital text/embedded PDF)."""
    chosen = page_quality or input_quality
    if chosen is None:
        return 1.0
    return round(_clamp(chosen.quality_score), 4)


def score_notice_confidence(
    fields: NoticeFields,
    evidence: dict[str, FieldEvidence],
    *,
    ocr_avg_confidence: Optional[float] = None,
    word_confidences: Optional[dict[str, float]] = None,
    baseline_fields: Optional[NoticeFields] = None,
    input_quality: Optional[ImageQualityMetrics] = None,
    page_qualities: Optional[dict[int, ImageQualityMetrics]] = None,
    uncertain_threshold: float = UNCERTAIN_CONFIDENCE_THRESHOLD,
) -> ConfidenceResult:
    """Compute documented 4-signal confidence scores and flag uncertain fields."""
    scores: dict[str, float] = {}
    details: dict[str, SignalBreakdown] = {}
    uncertain_fields: list[str] = []

    for name in CORE_FIELD_NAMES:
        val = getattr(fields, name)
        if _is_empty(val):
            scores[name] = 0.0
            details[name] = SignalBreakdown(
                ocr=0.0,
                format=0.0,
                agreement=0.0,
                quality=0.0,
                formula=CONFIDENCE_FORMULA_DOC,
                is_uncertain=False,
            )
            continue

        ev = evidence.get(name)
        pg_q = page_qualities.get(ev.page) if (ev and ev.page and page_qualities) else None

        s_ocr = compute_ocr_signal(
            name,
            val,
            ev,
            ocr_avg_confidence=ocr_avg_confidence,
            word_confidences=word_confidences,
        )
        s_fmt = compute_format_signal(name, val)
        s_agree = compute_agreement_signal(name, val, baseline_fields)
        s_qual = compute_quality_signal(input_quality, pg_q)

        combined = (
            CONFIDENCE_WEIGHT_OCR * s_ocr
            + CONFIDENCE_WEIGHT_FORMAT * s_fmt
            + CONFIDENCE_WEIGHT_AGREEMENT * s_agree
            + CONFIDENCE_WEIGHT_QUALITY * s_qual
        )
        final_score = round(_clamp(combined, 0.05, 0.99), 3)
        is_uncertain = final_score < uncertain_threshold

        scores[name] = final_score
        details[name] = SignalBreakdown(
            ocr=round(s_ocr, 3),
            format=round(s_fmt, 3),
            agreement=round(s_agree, 3),
            quality=round(s_qual, 3),
            formula=CONFIDENCE_FORMULA_DOC,
            is_uncertain=is_uncertain,
        )
        if is_uncertain:
            uncertain_fields.append(name)

    populated_scores = [v for v in scores.values() if v > 0.0]
    overall = round(sum(populated_scores) / len(populated_scores), 3) if populated_scores else 0.0

    return ConfidenceResult(
        scores=scores,
        details=details,
        uncertain_fields=uncertain_fields,
        overall_confidence=overall,
    )
