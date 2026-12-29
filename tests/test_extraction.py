"""Unit tests for date parsing, regex field extraction, and confidence scoring."""

from __future__ import annotations

from src.extraction.field_parser import parse_date_to_iso, parse_notice_fields
from src.schemas import CORE_FIELD_NAMES


def test_parse_date_to_iso_supports_multiple_formats() -> None:
    assert parse_date_to_iso("2026-12-18") == "2026-12-18"
    assert parse_date_to_iso("18/12/2026") == "2026-12-18"
    assert parse_date_to_iso("18-12-26") == "2026-12-18"
    assert parse_date_to_iso("18th December, 2026") == "2026-12-18"
    assert parse_date_to_iso("Dec 18, 2026") == "2026-12-18"
    assert parse_date_to_iso("31/02/2026") is None
    assert parse_date_to_iso("no date here") is None


def test_parse_notice_fields_full_corrigendum() -> None:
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
    fields, conf = parse_notice_fields(text)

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

    assert set(conf.keys()) == set(CORE_FIELD_NAMES)
    assert all(0.0 <= conf[k] <= 0.99 for k in CORE_FIELD_NAMES)
    assert conf["notice_id"] > 0.0
    assert conf["document_language"] > 0.0


def test_parse_notice_fields_missing_optional_fields_score_zero() -> None:
    text = """
    Holiday Notification
    Date: 2026-12-20
    The institute will remain closed on account of Winter Festival.
    """
    fields, conf = parse_notice_fields(text)

    assert fields.category == "holiday"
    assert fields.issue_date == "2026-12-20"
    assert fields.venue is None
    assert fields.deadline_date is None
    assert fields.references_notice_id is None
    assert fields.action_items == []
    assert conf["venue"] == 0.0
    assert conf["deadline_date"] == 0.0
    assert conf["action_items"] == 0.0


def test_ocr_confidence_scales_field_confidence() -> None:
    text = "Notice No: ACAD/2026/09\nSubject: Orientation Session\nDate: 10/12/2026"
    _, conf_digital = parse_notice_fields(text, ocr_avg_confidence=None)
    _, conf_ocr = parse_notice_fields(
        text,
        ocr_avg_confidence=0.60,
        word_confidences={"acad/2026/09": 0.50, "orientation": 0.65, "session": 0.55},
    )
    assert conf_ocr["notice_id"] < conf_digital["notice_id"]
    assert conf_ocr["title"] < conf_digital["title"]
