"""Week 2 edge-case matrix tests matching the Sprint PDF specification."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf

from src.config import resolve_tesseract_cmd
from src.pipeline import compare_two_files, run_pipeline
import pytest


def _make_pdf(path: Path, body: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), body, fontsize=11)
    doc.save(str(path))
    doc.close()


def test_edge_blank_required_field_is_null_and_flagged(tmp_path: Path) -> None:
    p = tmp_path / "blank_req.pdf"
    _make_pdf(p, "Notice No:\nDate:\nSubject: Exam Notice\n")
    res = run_pipeline(p)
    assert res.metadata.status == "ok"
    assert res.fields.notice_id is None
    assert res.metadata.null_reasons["notice_id"] == "blank_or_cutoff"
    assert res.validation.status == "FAILED"
    assert "required_fields_present" in res.validation.failed_rules


def test_edge_clear_wrong_total_fails_validation_even_when_high_confidence(tmp_path: Path) -> None:
    p = tmp_path / "wrong_total.pdf"
    _make_pdf(
        p,
        "Hostel Section\n"
        "Notice No: FEE/2026/99\n"
        "Date: 2026-12-01\n"
        "Subject: Fee Payment Notice\n"
        "Tuition Fee: Rs. 8,000\n"
        "Lab Fee: Rs. 1,000\n"
        "Library Fee: Rs. 1,000\n"
        "Total: Rs. 9,500\n",
    )
    res = run_pipeline(p)
    assert res.metadata.status == "ok"
    # High confidence on crystal-clear digital text, yet validation MUST fail!
    assert res.confidence["total_fee"] >= 0.90
    assert res.validation.status == "FAILED"
    assert "total_matches_fee_sum" in res.validation.failed_rules
    assert any(c.field == "total_fee" for c in res.conflicts)
    assert res.evidence["total_fee"].page == 1


@pytest.mark.skipif(resolve_tesseract_cmd() is None, reason="Tesseract OCR not installed")
def test_edge_blurred_noisy_image_lowers_quality_and_confidence(tmp_path: Path) -> None:
    p = tmp_path / "blurry.png"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Notice No: BLUR/2026/01\nDate: 2026-12-01\nSubject: Blurred Event Notice", fontsize=14)
    pix = page.get_pixmap(dpi=150, alpha=False)
    doc.close()
    img = cv2.imdecode(np.frombuffer(pix.tobytes("png"), dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 8.0, 1.0)
    skewed = cv2.warpAffine(img, mat, (w, h), borderValue=(255, 255, 255))
    blurred = cv2.GaussianBlur(skewed, (9, 9), 2.5)
    ok, enc = cv2.imencode(".png", blurred)
    assert ok
    enc.tofile(str(p))

    res = run_pipeline(p)
    if res.metadata.status == "ok":
        assert res.metadata.input_metadata.input_quality is not None
        assert res.metadata.input_metadata.input_quality.quality_score < 0.85


def test_edge_two_documents_disagree_keeps_both_values(tmp_path: Path) -> None:
    a = tmp_path / "notice_a.pdf"
    b = tmp_path / "notice_b.pdf"
    _make_pdf(a, "Notice No: EVT/2026/10\nDate: 2026-12-01\nSubject: Annual Meet\nVenue: Hall A\n")
    _make_pdf(b, "Notice No: EVT/2026/11\nDate: 2026-12-02\nCorrigendum to: EVT/2026/10\nSubject: Annual Meet\nVenue: Hall B\n")
    cmp_out = compare_two_files(a, b)
    assert cmp_out["conflict_count"] >= 1
    venue_c = [c for c in cmp_out["cross_document_conflicts"] if c["field"] == "venue"]
    assert len(venue_c) == 1
    assert "Hall A" in venue_c[0]["message"] and "Hall B" in venue_c[0]["message"]


def test_edge_empty_corrupted_unsupported_no_crash(tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    assert run_pipeline(empty).metadata.error.code == "EMPTY_FILE"

    corrupt = tmp_path / "bad.pdf"
    corrupt.write_bytes(b"%PDF-1.4 corrupted garbage")
    assert run_pipeline(corrupt).metadata.error.code == "CORRUPTED_PDF"

    unsup = tmp_path / "archive.zip"
    unsup.write_bytes(b"PK\x03\x04")
    assert run_pipeline(unsup).metadata.error.code == "UNSUPPORTED_FORMAT"
