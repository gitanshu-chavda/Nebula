"""Unit tests for evaluation scoring rules (baseline vs. preprocessed parity)."""

from __future__ import annotations

from src.evaluation.evaluator import compare_field, compare_record, format_report_table


def test_compare_field_handles_null_missing_hallucination_and_exact() -> None:
    assert compare_field("venue", None, None).outcome == "match_null"
    assert compare_field("venue", None, "Hall A").correct is False
    assert compare_field("venue", None, "Hall A").outcome == "hallucinated"
    assert compare_field("venue", "Hall A", None).correct is False
    assert compare_field("venue", "Hall A", None).outcome == "missing"

    assert compare_field("notice_id", "ACAD/2026/01", "acad/2026/01").correct is True
    assert compare_field("issue_date", "2026-12-10", "2026-12-11").correct is False
    assert compare_field("title", "Mid Sem Exam Notice", "Mid-Sem Exam Notice").correct is True


def test_compare_field_list_action_items() -> None:
    ok = compare_field(
        "action_items",
        ["Bring student ID card", "Submit receipt"],
        ["submit receipt", "bring student id card"],
    )
    assert ok.correct is True

    bad = compare_field("action_items", ["Bring student ID card"], [])
    assert bad.correct is False
    assert bad.outcome == "missing"


def test_compare_record_counts_pipeline_failure_as_all_errors() -> None:
    expected = {"notice_id": "ACAD/2026/01", "title": "Test", "action_items": []}
    result = compare_record(expected, {}, pipeline_failed=True)
    assert result["correct_fields"] == 0
    assert result["exact_record_match"] is False
    assert all(f["outcome"] == "error" for f in result["fields"])


def test_format_report_table_contains_expected_sections() -> None:
    dummy = {
        "baseline": {
            "sample_count": 2,
            "pipeline_failures": 0,
            "overall_field_accuracy": 0.5,
            "exact_record_accuracy": 0.0,
            "avg_similarity": 0.5,
            "by_tier": {"clean": {"field_accuracy": 1.0}, "noisy": {"field_accuracy": 0.0}},
            "by_field": {k: {"accuracy": 0.5} for k in ("notice_id", "title")},
        },
        "preprocessed": {
            "sample_count": 2,
            "pipeline_failures": 0,
            "overall_field_accuracy": 0.8,
            "exact_record_accuracy": 0.5,
            "avg_similarity": 0.8,
            "by_tier": {"clean": {"field_accuracy": 1.0}, "noisy": {"field_accuracy": 0.6}},
            "by_field": {k: {"accuracy": 0.8} for k in ("notice_id", "title")},
        },
        "delta": {
            "overall_field_accuracy": 0.3,
            "exact_record_accuracy": 0.5,
            "by_tier": {"clean": 0.0, "noisy": 0.6},
            "by_field": {k: 0.3 for k in ("notice_id", "title")},
        },
    }
    text = format_report_table(dummy)
    assert "Overall Field Accuracy" in text
    assert "+30.0%" in text
