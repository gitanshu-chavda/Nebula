"""Unit tests for Streamlit UI helper utilities."""

from __future__ import annotations

import json
from pathlib import Path

from src.ui_helpers import (
    confidence_tier,
    format_deadlines_text,
    format_fee_items_text,
    format_field_value,
    load_label_file,
    parse_deadlines_text,
    parse_fee_items_text,
    parse_lines_input,
    render_document_preview,
    save_label_file,
)


def test_confidence_tier_thresholds() -> None:
    assert confidence_tier(0.0, False) == "empty"
    assert confidence_tier(0.95, False) == "empty"
    assert confidence_tier(0.85, True) == "high"
    assert confidence_tier(0.65, True) == "medium"
    assert confidence_tier(0.30, True) == "low"


def test_format_field_value_variants() -> None:
    assert format_field_value(None) == "—"
    assert format_field_value([]) == "—"
    assert format_field_value("Hostel Section") == "Hostel Section"
    assert format_field_value([{"date": "2027-01-20", "label": "Without fine"}]) == "2027-01-20 (Without fine)"
    assert format_field_value(["A", "B"]) == "A • B"


def test_parse_and_format_deadlines_text() -> None:
    raw = "2027-01-20 | Without fine\n2027-01-31 | With fine of Rs. 1000/-\n2027-02-15\n"
    parsed, err = parse_deadlines_text(raw)
    assert err is None
    assert len(parsed) == 3
    assert parsed[0] == {"date": "2027-01-20", "label": "Without fine"}
    assert parsed[2] == {"date": "2027-02-15", "label": None}
    assert "2027-01-20 | Without fine" in format_deadlines_text(parsed)

    bad, bad_err = parse_deadlines_text("2027-13-40 | Broken date")
    assert bad == []
    assert bad_err is not None


def test_parse_lines_input_strips_blanks() -> None:
    assert parse_lines_input("  Item 1 \n\n  Item 2\n   ") == ["Item 1", "Item 2"]


def test_parse_and_format_fee_items_text() -> None:
    raw = "Tuition Fee | Rs. 8,000\nLab Fee | 1000\n"
    parsed, err = parse_fee_items_text(raw)
    assert err is None
    assert len(parsed) == 2
    assert parsed[0]["amount"] == 8000.0
    assert "Tuition Fee | 8000.0" in format_fee_items_text(parsed)

    bad, bad_err = parse_fee_items_text("Broken line without pipe")
    assert bad == []
    assert bad_err is not None


def test_save_and_load_label_file_validates_schema(tmp_path: Path) -> None:
    label_path = tmp_path / "sample.json"
    ok, msg = save_label_file(
        label_path,
        {"verified_by_human": True, "notes": "Checked manually"},
        {
            "notice_id": "E/1870",
            "title": "Circular",
            "issue_date": "2026-10-23",
            "category": "holiday",
            "all_dates": ["2026-10-23"],
            "document_language": "hi+en",
        },
    )
    assert ok is True
    assert "verified" in msg.lower()
    loaded = load_label_file(label_path)
    assert loaded["_meta"]["verified_by_human"] is True
    assert loaded["fields"]["notice_id"] == "E/1870"

    bad_ok, bad_msg = save_label_file(
        label_path,
        {"verified_by_human": False},
        {"issue_date": "23-10-2026"},
    )
    assert bad_ok is False
    assert "YYYY-MM-DD" in bad_msg


def test_render_document_preview_text_and_missing(tmp_path: Path) -> None:
    txt = tmp_path / "sample.txt"
    txt.write_text("Notice Preview", encoding="utf-8")
    kind, content = render_document_preview(txt)
    assert kind == "text"
    assert content == "Notice Preview"

    m_kind, _ = render_document_preview(tmp_path / "nope.pdf")
    assert m_kind == "error"
