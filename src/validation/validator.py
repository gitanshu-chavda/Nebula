"""Independent Pydantic schema and domain-rule validation for extracted notices."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Union

from pydantic import ValidationError

from src.schemas import NoticeFields, ValidationReport

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-]{7,15}\d)")
_NOTICE_ID_CHARS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 /\-_.:]{1,50}$")


def _parse_iso(date_str: str) -> datetime | None:
    if not _ISO_DATE_RE.match(date_str):
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return None


def validate_notice(fields: Union[NoticeFields, dict[str, object]]) -> ValidationReport:
    """Validate structured notice fields against schema and independent domain rules."""
    errors: list[str] = []
    warnings: list[str] = []

    if isinstance(fields, NoticeFields):
        record = fields
    else:
        try:
            record = NoticeFields.model_validate(fields)
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(part) for part in err.get("loc", ()))
                errors.append(f"schema:{loc}: {err.get('msg', 'invalid value')}")
            return ValidationReport(is_valid=False, errors=errors, warnings=warnings)

    # Hard rule: ISO date format & calendar validity
    parsed_dates: dict[str, datetime] = {}
    for date_field in ("issue_date", "event_date", "deadline_date"):
        raw = getattr(record, date_field)
        if raw is None:
            continue
        parsed = _parse_iso(raw)
        if parsed is None:
            errors.append(f"{date_field}: '{raw}' is not a valid ISO YYYY-MM-DD date")
        else:
            if not (2000 <= parsed.year <= 2035):
                warnings.append(f"{date_field}: year {parsed.year} is outside expected range (2000-2035)")
            parsed_dates[date_field] = parsed

    parsed_all: list[datetime] = []
    for d in record.all_dates:
        p = _parse_iso(d)
        if p is None:
            errors.append(f"all_dates: '{d}' is not a valid ISO YYYY-MM-DD date")
        else:
            parsed_all.append(p)

    for entry in record.deadlines:
        if _parse_iso(entry.date) is None:
            errors.append(f"deadlines: '{entry.date}' is not a valid ISO YYYY-MM-DD date")

    # Cross-field chronological checks (warnings for Week 2 human-review routing)
    issue_dt = parsed_dates.get("issue_date")
    event_dt = parsed_dates.get("event_date")
    deadline_dt = parsed_dates.get("deadline_date")

    if issue_dt and deadline_dt and deadline_dt < issue_dt:
        warnings.append(
            f"chronology: deadline_date ({record.deadline_date}) is earlier than issue_date ({record.issue_date})"
        )
    if deadline_dt and event_dt and deadline_dt > event_dt:
        warnings.append(
            f"chronology: deadline_date ({record.deadline_date}) is later than event_date ({record.event_date})"
        )
    if issue_dt and event_dt and event_dt < issue_dt:
        warnings.append(
            f"chronology: event_date ({record.event_date}) is earlier than issue_date ({record.issue_date})"
        )

    # Real-world anomaly check (catches typos like printed 2025-12-09 alongside 2027 dates)
    if issue_dt and parsed_all:
        other_dates = sorted(dt for dt in parsed_all if dt != issue_dt)
        if other_dates:
            median_other = other_dates[len(other_dates) // 2]
            gap_days = (median_other - issue_dt).days
            if gap_days > 180:
                warnings.append(
                    f"consistency: issue_date ({record.issue_date}) is {gap_days} days earlier than other notice dates "
                    f"(median {median_other.strftime('%Y-%m-%d')}); verify for printed year typo"
                )

    # Core identifier / readability checks
    if not record.notice_id:
        warnings.append("missing: notice_id could not be extracted")
    elif not _NOTICE_ID_CHARS_RE.match(record.notice_id):
        warnings.append(f"format: notice_id '{record.notice_id}' looks unusual")

    if not record.title:
        warnings.append("missing: title could not be extracted")

    if not record.issue_date:
        warnings.append("missing: issue_date could not be extracted")

    # Corrigendum consistency check (sets up Week 2 conflict detection)
    if record.category == "corrigendum" and not record.references_notice_id:
        warnings.append(
            "consistency: notice is classified as 'corrigendum' but references_notice_id is missing"
        )
    if (
        record.references_notice_id
        and record.notice_id
        and record.references_notice_id.lower() == record.notice_id.lower()
    ):
        errors.append("consistency: references_notice_id must not equal notice_id")

    # Contact info sanity
    if record.contact_info:
        has_email = bool(_EMAIL_RE.search(record.contact_info))
        has_phone = bool(_PHONE_RE.search(record.contact_info))
        if not (has_email or has_phone):
            warnings.append(
                f"format: contact_info '{record.contact_info}' contains no recognizable email or phone"
            )

    # Bilingual OCR notice warning
    if record.document_language in ("hi", "hi+en"):
        warnings.append(
            f"ocr: document contains Hindi script ({record.document_language}); ensure Tesseract 'hin' traineddata is used for full accuracy"
        )

    return ValidationReport(
        is_valid=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
    )
