"""Unit tests for the independent Week 2 validation engine."""

from __future__ import annotations

from src.schemas import FeeItem, NoticeFields
from src.validation.validator import validate_notice


def test_validate_notice_passes_consistent_record_and_fees() -> None:
    record = NoticeFields(
        notice_id="ACAD/2026/012",
        title="Workshop on Embedded Systems",
        issuing_department="Academic Section",
        issue_date="2026-12-01",
        deadline_date="2026-12-10",
        event_date="2026-12-15",
        category="event",
        contact_info="academic@demo-univ.edu",
        fee_items=[
            FeeItem(label="Tuition Fee", amount=8000),
            FeeItem(label="Lab Fee", amount=1000),
            FeeItem(label="Library Fee", amount=1000),
        ],
        total_fee=10000,
    )
    report = validate_notice(record)
    assert report.status == "PASSED"
    assert report.is_valid is True
    assert report.failed_rules == []
    assert "total_matches_fee_sum" in report.passed_rules


def test_validate_notice_fails_fee_sum_mismatch_and_negative_amount() -> None:
    mismatch = NoticeFields(
        notice_id="FEE/2026/01",
        title="Fee Notice",
        issue_date="2026-12-01",
        fee_items=[FeeItem(label="Tuition Fee", amount=8000), FeeItem(label="Lab Fee", amount=2000)],
        total_fee=9500,
    )
    r1 = validate_notice(mismatch)
    assert r1.status == "FAILED"
    assert "total_matches_fee_sum" in r1.failed_rules
    assert "9,500" in r1.messages["total_matches_fee_sum"]

    neg = NoticeFields(
        notice_id="FEE/2026/02",
        title="Bad Fee Notice",
        issue_date="2026-12-01",
        fee_items=[FeeItem(label="Lab Fee", amount=-500)],
        total_fee=-500,
    )
    r2 = validate_notice(neg)
    assert r2.status == "FAILED"
    assert "non_negative_amounts" in r2.failed_rules


def test_validate_notice_fails_missing_required_fields() -> None:
    report = validate_notice(
        NoticeFields(title="Only Title"),
        null_reasons={"notice_id": "blank_or_cutoff", "issue_date": "not_present"},
    )
    assert report.status == "FAILED"
    assert "required_fields_present" in report.failed_rules
    assert "notice_id (blank_or_cutoff)" in report.messages["required_fields_present"]


def test_validate_notice_fails_bad_date_chronology_and_self_reference() -> None:
    report = validate_notice(
        {
            "notice_id": "EXAM/2026/01",
            "references_notice_id": "EXAM/2026/01",
            "issue_date": "12-12-2026",
            "title": "Bad date test",
        }
    )
    assert report.status == "FAILED"
    assert "valid_iso_dates" in report.failed_rules
    assert "no_self_reference" in report.failed_rules

    chrono = NoticeFields(
        notice_id="ACAD/2026/099",
        title="Revised Notice",
        issue_date="2026-12-15",
        deadline_date="2026-12-10",
        event_date="2026-12-08",
        category="corrigendum",
        references_notice_id=None,
    )
    r_chr = validate_notice(chrono)
    assert r_chr.status == "FAILED"
    assert "issue_before_deadline" in r_chr.failed_rules
    assert "issue_before_event" in r_chr.failed_rules
    assert "corrigendum_has_reference" in r_chr.warning_rules


def test_validate_notice_warns_on_year_typo_and_hindi_ocr() -> None:
    record = NoticeFields(
        notice_id="Hostel Section/2280/2026-27",
        title="Mess Advance Fee Notice",
        issue_date="2025-12-09",
        event_date="2027-01-04",
        deadline_date="2027-01-20",
        all_dates=["2025-12-09", "2027-01-04", "2027-01-20", "2027-01-31", "2027-02-15"],
        document_language="hi+en",
    )
    report = validate_notice(record, hin_traineddata_available=False)
    assert report.status == "WARNING"
    assert report.is_valid is True
    assert "date_outlier_year_typo" in report.warning_rules
    assert "bilingual_ocr_warning" in report.warning_rules
