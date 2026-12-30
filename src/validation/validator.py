"""Independent code- and rule-based validation engine for structured notices.

Never uses an extraction model to grade itself. Reports rule IDs, `status`
("PASSED" | "FAILED" | "WARNING"), failed/warning/passed rules, and human-readable
messages separately from confidence scores.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Optional, Union

from pydantic import ValidationError

from src.schemas import REQUIRED_FIELD_NAMES, NoticeFields, ValidationReport, ValidationStatus

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-]{7,15}\d)")
_NOTICE_ID_CHARS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 /\-_.:&]{1,50}$")
_ACAD_YEAR_RE = re.compile(r"\b(20\d{2})\s*[-/]\s*(\d{2}|\d{4})\b")

# Documented catalog of validation rules (referenced in README & review)
VALIDATION_RULE_CATALOG: tuple[tuple[str, str, str], ...] = (
    ("schema_valid", "FAILED", "All extracted fields match the Pydantic v2 NoticeFields schema"),
    ("required_fields_present", "FAILED", "Required fields (notice_id, title, issue_date) are non-null"),
    ("valid_iso_dates", "FAILED", "All extracted date values are valid ISO YYYY-MM-DD calendar dates"),
    ("non_negative_amounts", "FAILED", "Fee line items and total_fee are finite, non-negative numbers"),
    ("total_matches_fee_sum", "FAILED", "total_fee equals the sum of individual fee_items within 0.01"),
    ("issue_before_deadline", "FAILED", "deadline_date is not earlier than issue_date"),
    ("issue_before_event", "FAILED", "event_date is not earlier than issue_date"),
    ("no_self_reference", "FAILED", "references_notice_id does not equal notice_id"),
    ("deadline_before_event", "WARNING", "deadline_date is not later than event_date"),
    ("date_year_bounds", "WARNING", "Extracted dates fall within expected window (2000-2035)"),
    ("academic_year_consistency", "WARNING", "issue_date matches academic year stated in notice_id (if present)"),
    ("date_outlier_year_typo", "WARNING", "No suspicious >180-day gap between issue_date and other notice dates"),
    ("corrigendum_has_reference", "WARNING", "Corrigendum notices include references_notice_id"),
    ("valid_notice_id_format", "WARNING", "notice_id contains expected identifier characters/length"),
    ("valid_contact_format", "WARNING", "contact_info includes a recognizable email or phone number"),
    ("bilingual_ocr_warning", "WARNING", "Hindi script requires Tesseract 'hin' traineddata for full accuracy"),
)


def _parse_iso(date_str: str) -> Optional[datetime]:
    if not _ISO_DATE_RE.match(date_str):
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return None


def _fmt_amt(val: float) -> str:
    return f"{int(val):,}" if float(val).is_integer() else f"{val:,.2f}"


def validate_notice(
    fields: Union[NoticeFields, dict[str, object]],
    *,
    null_reasons: Optional[dict[str, str]] = None,
    hin_traineddata_available: bool = False,
) -> ValidationReport:
    """Validate structured notice fields against schema and independent domain rules."""
    failed_rules: list[str] = []
    warning_rules: list[str] = []
    passed_rules: list[str] = []
    messages: dict[str, str] = {}
    errors: list[str] = []
    warnings: list[str] = []

    def _fail(rule_id: str, msg: str) -> None:
        if rule_id not in failed_rules:
            failed_rules.append(rule_id)
        messages[rule_id] = msg
        errors.append(msg)

    def _warn(rule_id: str, msg: str) -> None:
        if rule_id not in warning_rules:
            warning_rules.append(rule_id)
        messages[rule_id] = msg
        warnings.append(msg)

    def _pass(rule_id: str) -> None:
        if rule_id not in passed_rules and rule_id not in failed_rules and rule_id not in warning_rules:
            passed_rules.append(rule_id)

    # 1. Schema validation
    if isinstance(fields, NoticeFields):
        record = fields
        _pass("schema_valid")
    else:
        try:
            record = NoticeFields.model_validate(fields)
            _pass("schema_valid")
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(part) for part in err.get('loc', ()))}: {err.get('msg', 'invalid value')}"
                for err in exc.errors()
            )
            _fail("schema_valid", f"Schema validation failed: {details}")
            return ValidationReport(
                status="FAILED",
                failed_rules=failed_rules,
                warning_rules=warning_rules,
                passed_rules=passed_rules,
                messages=messages,
                errors=errors,
                warnings=warnings,
            )

    # 2. Required fields present (strict Week 2 PDF behavior)
    missing_req = [req for req in REQUIRED_FIELD_NAMES if not getattr(record, req)]
    if missing_req:
        reason_bits = []
        for req in missing_req:
            reason = (null_reasons or {}).get(req)
            reason_bits.append(f"{req} ({reason})" if reason else req)
        _fail("required_fields_present", f"Missing required field(s): {', '.join(reason_bits)}")
    else:
        _pass("required_fields_present")

    # 3. ISO date format & calendar validity + year bounds
    parsed_dates: dict[str, datetime] = {}
    bad_dates: list[str] = []
    out_of_bounds_dates: list[str] = []

    for date_field in ("issue_date", "event_date", "deadline_date"):
        raw = getattr(record, date_field)
        if raw is None:
            continue
        parsed = _parse_iso(raw)
        if parsed is None:
            bad_dates.append(f"{date_field}='{raw}'")
        else:
            parsed_dates[date_field] = parsed
            if not (2000 <= parsed.year <= 2035):
                out_of_bounds_dates.append(f"{date_field}={parsed.year}")

    parsed_all: list[datetime] = []
    for d in record.all_dates:
        p = _parse_iso(d)
        if p is None:
            bad_dates.append(f"all_dates='{d}'")
        else:
            parsed_all.append(p)

    for entry in record.deadlines:
        if _parse_iso(entry.date) is None:
            bad_dates.append(f"deadlines='{entry.date}'")

    if bad_dates:
        _fail("valid_iso_dates", f"Invalid ISO YYYY-MM-DD date(s): {', '.join(bad_dates)}")
    else:
        _pass("valid_iso_dates")

    if out_of_bounds_dates:
        _warn(
            "date_year_bounds",
            f"Date year outside expected range (2000-2035): {', '.join(out_of_bounds_dates)}",
        )
    else:
        _pass("date_year_bounds")

    # 4. Non-negative numeric fee amounts
    neg_amounts: list[str] = []
    for item in record.fee_items:
        if not math.isfinite(item.amount) or item.amount < 0:
            neg_amounts.append(f"{item.label}={item.amount}")
    if record.total_fee is not None and (not math.isfinite(record.total_fee) or record.total_fee < 0):
        neg_amounts.append(f"total_fee={record.total_fee}")

    if neg_amounts:
        _fail("non_negative_amounts", f"Invalid or negative fee amount(s): {', '.join(neg_amounts)}")
    else:
        _pass("non_negative_amounts")

    # 5. Mathematical rule: total_fee equals sum of individual fee_items
    if record.fee_items and record.total_fee is not None:
        fee_sum = round(sum(item.amount for item in record.fee_items), 2)
        if abs(record.total_fee - fee_sum) > 0.01:
            _fail(
                "total_matches_fee_sum",
                f"Total {_fmt_amt(record.total_fee)} does not match fee sum {_fmt_amt(fee_sum)}",
            )
        else:
            _pass("total_matches_fee_sum")

    # 6. Logical chronology checks
    issue_dt = parsed_dates.get("issue_date")
    event_dt = parsed_dates.get("event_date")
    deadline_dt = parsed_dates.get("deadline_date")

    if issue_dt and deadline_dt:
        if deadline_dt < issue_dt:
            _fail(
                "issue_before_deadline",
                f"Due/deadline date ({record.deadline_date}) is earlier than issue date ({record.issue_date})",
            )
        else:
            _pass("issue_before_deadline")

    if issue_dt and event_dt:
        if event_dt < issue_dt:
            _fail(
                "issue_before_event",
                f"Event date ({record.event_date}) is earlier than issue date ({record.issue_date})",
            )
        else:
            _pass("issue_before_event")

    if deadline_dt and event_dt:
        if deadline_dt > event_dt:
            _warn(
                "deadline_before_event",
                f"Deadline date ({record.deadline_date}) is later than event date ({record.event_date})",
            )
        else:
            _pass("deadline_before_event")

    # 7. Academic year consistency (e.g. Hostel Section/2325/2026-27 vs issue_date year)
    if issue_dt and record.notice_id:
        ay_match = _ACAD_YEAR_RE.search(record.notice_id)
        if ay_match:
            start_yr = int(ay_match.group(1))
            end_raw = ay_match.group(2)
            end_yr = int(end_raw) if len(end_raw) == 4 else (start_yr // 100) * 100 + int(end_raw)
            if not (start_yr - 1 <= issue_dt.year <= end_yr + 1):
                _warn(
                    "academic_year_consistency",
                    f"issue_date year ({issue_dt.year}) conflicts with academic year {start_yr}-{end_yr} in notice_id",
                )
            else:
                _pass("academic_year_consistency")

    # 8. Real-world anomaly check: >180-day gap indicates possible printed year typo
    if issue_dt and parsed_all:
        other_dates = sorted(dt for dt in parsed_all if dt != issue_dt)
        if other_dates:
            median_other = other_dates[len(other_dates) // 2]
            gap_days = (median_other - issue_dt).days
            if gap_days > 180:
                _warn(
                    "date_outlier_year_typo",
                    f"issue_date ({record.issue_date}) is {gap_days} days earlier than other notice dates "
                    f"(median {median_other.strftime('%Y-%m-%d')}); verify for printed year typo",
                )
            else:
                _pass("date_outlier_year_typo")

    # 9. Corrigendum & self-reference logic
    if record.references_notice_id and record.notice_id:
        if record.references_notice_id.strip().lower() == record.notice_id.strip().lower():
            _fail(
                "no_self_reference",
                f"references_notice_id ({record.references_notice_id}) must not equal notice_id",
            )
        else:
            _pass("no_self_reference")

    if record.category == "corrigendum" and not record.references_notice_id:
        _warn(
            "corrigendum_has_reference",
            "Notice is classified as 'corrigendum' but references_notice_id is missing",
        )
    elif record.category == "corrigendum":
        _pass("corrigendum_has_reference")

    # 10. Format checks
    if record.notice_id:
        if not _NOTICE_ID_CHARS_RE.match(record.notice_id):
            _warn("valid_notice_id_format", f"notice_id '{record.notice_id}' has unusual characters or length")
        else:
            _pass("valid_notice_id_format")

    if record.contact_info:
        has_email = bool(_EMAIL_RE.search(record.contact_info))
        has_phone = bool(_PHONE_RE.search(record.contact_info))
        if not (has_email or has_phone):
            _warn(
                "valid_contact_format",
                f"contact_info '{record.contact_info}' contains no recognizable email or phone",
            )
        else:
            _pass("valid_contact_format")

    # 11. Bilingual OCR warning
    if record.document_language in ("hi", "hi+en") and not hin_traineddata_available:
        _warn(
            "bilingual_ocr_warning",
            f"Document contains Hindi script ({record.document_language}); install Tesseract 'hin' traineddata for full accuracy",
        )

    status: ValidationStatus
    if failed_rules:
        status = "FAILED"
    elif warning_rules:
        status = "WARNING"
    else:
        status = "PASSED"

    return ValidationReport(
        status=status,
        failed_rules=failed_rules,
        warning_rules=warning_rules,
        passed_rules=passed_rules,
        messages=messages,
        errors=errors,
        warnings=warnings,
    )
