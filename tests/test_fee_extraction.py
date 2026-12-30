"""Unit tests for optional fee line-item and total extraction."""

from __future__ import annotations

from src.extraction.field_parser import parse_notice_full


def test_extracts_fee_items_and_total_without_guessing() -> None:
    text = (
        "Hostel Section\n"
        "Notice No: FEE/2026/10\n"
        "Date: 2026-12-01\n"
        "Subject: Hostel Fee Notice\n"
        "Tuition Fee: ₹8,000\n"
        "Lab Fee: Rs. 1,000\n"
        "Library Fee: INR 1,000\n"
        "Total: ₹9,500\n"
    )
    parsed = parse_notice_full(text)
    assert len(parsed.fields.fee_items) == 3
    assert sum(item.amount for item in parsed.fields.fee_items) == 10000.0
    assert parsed.fields.total_fee == 9500.0
    assert "9,500" in (parsed.evidence["total_fee"].source_text or "")


def test_does_not_invent_missing_total_fee() -> None:
    text = (
        "Notice No: FEE/2026/11\n"
        "Date: 2026-12-01\n"
        "Subject: Partial Fee Notice\n"
        "Tuition Fee: Rs. 8,000\n"
        "Total:\n"
    )
    parsed = parse_notice_full(text)
    assert len(parsed.fields.fee_items) == 1
    assert parsed.fields.total_fee is None
    assert parsed.null_reasons["total_fee"] == "blank_or_cutoff"


def test_extracts_negative_fee_so_validator_catches_it() -> None:
    text = (
        "Notice No: FEE/2026/12\n"
        "Date: 2026-12-01\n"
        "Subject: Negative Fee Notice\n"
        "Tuition Fee: Rs. 5,000\n"
        "Lab Fee: -Rs. 500\n"
        "Total: Rs. 4,500\n"
    )
    parsed = parse_notice_full(text)
    amounts = [item.amount for item in parsed.fields.fee_items]
    assert -500.0 in amounts
