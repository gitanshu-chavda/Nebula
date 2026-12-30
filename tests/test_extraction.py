"""Unit tests for date parsing, regex field extraction, evidence, fees, and null reasons."""

from __future__ import annotations

from src.extraction.field_parser import parse_date_to_iso, parse_notice_full


def test_parse_date_to_iso_supports_multiple_formats() -> None:
    assert parse_date_to_iso("2026-12-18") == "2026-12-18"
    assert parse_date_to_iso("18/12/2026") == "2026-12-18"
    assert parse_date_to_iso("18-12-26") == "2026-12-18"
    assert parse_date_to_iso("18th December, 2026") == "2026-12-18"
    assert parse_date_to_iso("Dec 18, 2026") == "2026-12-18"
    assert parse_date_to_iso("31/02/2026") is None
    assert parse_date_to_iso("no date here") is None


def test_parse_notice_full_corrigendum_with_evidence() -> None:
    text = """
    Examination Cell
    Notice No: EXAM/2026/045
    Date: 12th December, 2026
    Corrigendum to: EXAM/2026/039
    Subject: Revised End-Semester Practical Schedule
    For: B.Tech 3rd Year (CSE)
    Event Date: 22/12/2026
    Time: 10:00 am to 1:00 pm
    Venue: Lab Complex 2, Room 204
    Last Date to Register: 18-12-2026
    Action Items:
    - Bring institute ID card
    - Submit printed lab record
    Contact: examcell@demo-univ.edu | +91-98765-43210
    """
    parsed = parse_notice_full(text)
    fields = parsed.fields

    assert fields.notice_id == "EXAM/2026/045"
    assert fields.references_notice_id == "EXAM/2026/039"
    assert fields.issuing_department == "Examination Cell"
    assert fields.title == "Revised End-Semester Practical Schedule"
    assert fields.issue_date == "2026-12-12"
    assert fields.event_date == "2026-12-22"
    assert fields.deadline_date == "2026-12-18"
    assert fields.event_time == "10:00 AM - 1:00 PM"
    assert fields.venue == "Lab Complex 2, Room 204"
    assert fields.target_audience == "B.Tech 3rd Year (CSE)"
    assert fields.category == "corrigendum"
    assert fields.contact_info == "examcell@demo-univ.edu | +91-98765-43210"
    assert fields.action_items == ["Bring institute ID card", "Submit printed lab record"]
    assert fields.document_language == "en"
    assert set(fields.all_dates) == {"2026-12-12", "2026-12-18", "2026-12-22"}

    # Evidence captured with 1-indexed page numbers
    assert parsed.evidence["notice_id"].page == 1
    assert "EXAM/2026/045" in (parsed.evidence["notice_id"].source_text or "")
    assert parsed.evidence["venue"].page == 1
    assert "Lab Complex 2" in (parsed.evidence["venue"].source_text or "")


def test_parse_notice_full_missing_and_blank_null_reasons() -> None:
    text = """
    Notice No:
    Date: 31/02/2026
    Holiday Notification
    The institute will remain closed on account of Winter Festival.
    """
    parsed = parse_notice_full(text)
    assert parsed.fields.notice_id is None
    assert parsed.null_reasons["notice_id"] == "blank_or_cutoff"
    assert parsed.fields.issue_date is None
    assert parsed.null_reasons["issue_date"] == "invalid_format"
    assert parsed.fields.venue is None
    assert parsed.null_reasons["venue"] == "not_present"


def test_parse_notice_full_abstains_on_unreadable_ocr() -> None:
    text = "Notice No: ACAD/2026/99\nSubject: Clear Subject\nDate: 15/12/2026"
    parsed = parse_notice_full(
        text,
        ocr_avg_confidence=0.20,
        word_confidences={"acad/2026/99": 0.12, "notice": 0.18, "no:": 0.15},
    )
    assert parsed.fields.notice_id is None
    assert parsed.null_reasons["notice_id"] == "unreadable_ocr"


def test_parse_notice_full_detects_ambiguous_venues() -> None:
    text = (
        "Notice No: EVT/2026/10\n"
        "Date: 2026-12-01\n"
        "Subject: Guest Lecture\n"
        "Venue: Hall A\n"
        "Venue: Hall B\n"
    )
    parsed = parse_notice_full(text)
    assert parsed.fields.venue is None
    assert parsed.null_reasons["venue"] == "ambiguous"
    assert len(parsed.ambiguous_candidates["venue"]) == 2
