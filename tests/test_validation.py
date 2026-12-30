"""Unit tests for Pydantic schema and domain-rule validation."""

from __future__ import annotations

from src.schemas import NoticeFields
from src.validation.validator import validate_notice


def test_validate_notice_accepts_consistent_record() -> None:
    record = NoticeFields(
        notice_id="ACAD/2026/012",
        title="Workshop on Embedded Systems",
        issuing_department="Academic Section",
        issue_date="2026-12-01",
        deadline_date="2026-12-10",
        event_date="2026-12-15",
        category="event",
        contact_info="academic@demo-univ.edu",
    )
    report = validate_notice(record)
    assert report.is_valid is True
    assert report.errors == []
    assert report.warnings == []


def test_validate_notice_flags_bad_date_and_self_reference() -> None:
    report = validate_notice(
        {
            "notice_id": "EXAM/2026/01",
            "references_notice_id": "EXAM/2026/01",
            "issue_date": "12-12-2026",
            "title": "Bad date test",
        }
    )
    assert report.is_valid is False
    assert any("issue_date" in e for e in report.errors)
    assert any("references_notice_id" in e for e in report.errors)


def test_validate_notice_warns_on_chronology_and_missing_corrigendum_ref() -> None:
    record = NoticeFields(
        notice_id="ACAD/2026/099",
        title="Revised Notice",
        issue_date="2026-12-15",
        deadline_date="2026-12-10",
        event_date="2026-12-08",
        category="corrigendum",
        references_notice_id=None,
    )
    report = validate_notice(record)
    assert report.is_valid is True
    assert any("chronology" in w for w in report.warnings)
    assert any("corrigendum" in w for w in report.warnings)


def test_validate_notice_warns_on_suspected_year_typo_and_hindi_ocr() -> None:
    record = NoticeFields(
        notice_id="Hostel Section/2280/2026-27",
        title="Mess Advance Fee Notice",
        issue_date="2025-12-09",
        event_date="2027-01-04",
        deadline_date="2027-01-20",
        all_dates=["2025-12-09", "2027-01-04", "2027-01-20", "2027-01-31", "2027-02-15"],
        document_language="hi+en",
    )
    report = validate_notice(record)
    assert report.is_valid is True
    assert any("year typo" in w for w in report.warnings)
    assert any("Hindi script" in w for w in report.warnings)
