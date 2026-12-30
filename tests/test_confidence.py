"""Unit tests for Nebula Week 2 4-signal confidence scoring."""

from __future__ import annotations

from src.confidence.scorer import score_notice_confidence
from src.schemas import FieldEvidence, ImageQualityMetrics, NoticeFields


def test_high_confidence_when_all_four_signals_strong() -> None:
    fields = NoticeFields(notice_id="ACAD/2026/01", title="Fee Notice", issue_date="2026-12-01", total_fee=9500.0)
    ev = {k: FieldEvidence(source_text=f"{k}: val", page=1) for k in ("notice_id", "title", "issue_date", "total_fee")}
    res = score_notice_confidence(
        fields,
        ev,
        ocr_avg_confidence=None,
        baseline_fields=fields,
        input_quality=None,
    )
    assert res.scores["total_fee"] >= 0.95
    assert res.scores["notice_id"] >= 0.95
    assert res.scores["venue"] == 0.0
    assert res.uncertain_fields == []


def test_low_ocr_and_poor_quality_flag_uncertain() -> None:
    fields = NoticeFields(notice_id="ACAD/2026/01", title="Blurred Notice", issue_date="2026-12-01")
    ev = {"notice_id": FieldEvidence(source_text="Notice No: ACAD/2026/01", page=1)}
    bad_q = ImageQualityMetrics(blur_score=18.0, skew_deg=11.0, contrast_score=18.0, width_px=600, quality_score=0.20, flags=["blurry", "skewed"])
    res = score_notice_confidence(
        fields,
        ev,
        ocr_avg_confidence=0.42,
        word_confidences={"acad/2026/01": 0.30},
        baseline_fields=NoticeFields(notice_id="ACAD/2026/99", title="Blurred Notice", issue_date="2026-12-01"),
        input_quality=bad_q,
    )
    assert res.scores["notice_id"] < 0.70
    assert "notice_id" in res.uncertain_fields
    assert res.details["notice_id"].agreement < 0.5
    assert res.details["notice_id"].quality == 0.20


def test_single_pass_fallback_does_not_claim_full_agreement() -> None:
    fields = NoticeFields(notice_id="ACAD/2026/01")
    res = score_notice_confidence(fields, {}, baseline_fields=None)
    assert res.details["notice_id"].agreement == 0.5
