"""End-to-end integration tests for the Nebula Week 2 pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from src.config import resolve_tesseract_cmd
from src.evaluation.evaluator import evaluate_dataset
from src.pipeline import main, run_batch_analysis, run_pipeline


def _write_sample_pdf(path: Path, body: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), body, fontsize=12)
    doc.save(str(path))
    doc.close()


def test_pipeline_end_to_end_text_notice(tmp_path: Path) -> None:
    notice = tmp_path / "notice.txt"
    notice.write_text(
        "Academic Section\n"
        "Notice No: ACAD/2026/007\n"
        "Date: 15/12/2026\n"
        "Subject: Examina-\ntion Form Submission\n"
        "Last Date: 20 December 2026\n"
        "Venue: Admin Block\n"
        "Contact: academic@demo-univ.edu\n",
        encoding="utf-8",
    )

    artifact_dir = tmp_path / "artifacts"
    res = run_pipeline(notice, preprocess=True, save_preprocessed=True, artifact_dir=artifact_dir)
    assert res.metadata.status == "ok"
    assert res.fields.notice_id == "ACAD/2026/007"
    assert res.fields.title == "Examination Form Submission"
    assert res.fields.issue_date == "2026-12-15"
    assert res.fields.deadline_date == "2026-12-20"
    assert res.validation.status == "PASSED"
    assert len(res.metadata.input_metadata.preprocessed_artifact_paths) == 1
    assert set(res.model_dump().keys()) == {"fields", "confidence", "validation", "conflicts", "evidence", "metadata"}
    assert res.evidence["notice_id"].page == 1

    raw_res = run_pipeline(notice, preprocess=False, multi_pass=False)
    assert raw_res.metadata.status == "ok"
    assert raw_res.fields.title != "Examination Form Submission"


def test_pipeline_end_to_end_embedded_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    _write_sample_pdf(
        pdf_path,
        "Examination Cell\n"
        "Notice No: EXAM/2026/101\n"
        "Date: 2026-12-10\n"
        "Subject: Mid Semester Seating Plan\n"
        "Event Date: 2026-12-21\n"
        "Time: 09:30 AM - 11:30 AM\n"
        "Venue: Seminar Hall B\n",
    )
    res = run_pipeline(pdf_path, preprocess=True)
    assert res.metadata.status == "ok"
    assert res.metadata.input_metadata.extraction_method == "pymupdf_text"
    assert res.fields.notice_id == "EXAM/2026/101"
    assert res.fields.event_date == "2026-12-21"
    assert res.fields.venue == "Seminar Hall B"
    assert res.confidence["notice_id"] >= 0.90


def test_pipeline_handles_missing_empty_corrupt_and_unsupported(tmp_path: Path) -> None:
    missing = run_pipeline(tmp_path / "does_not_exist.pdf")
    assert missing.metadata.status == "error"
    assert missing.metadata.error is not None and missing.metadata.error.code == "FILE_NOT_FOUND"

    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    empty_res = run_pipeline(empty)
    assert empty_res.metadata.status == "error"
    assert empty_res.metadata.error is not None and empty_res.metadata.error.code == "EMPTY_FILE"

    ws = tmp_path / "spaces.txt"
    ws.write_text("   \n\t  ", encoding="utf-8")
    ws_res = run_pipeline(ws)
    assert ws_res.metadata.status == "error"
    assert ws_res.metadata.error is not None and ws_res.metadata.error.code == "EMPTY_CONTENT"

    corrupt_pdf = tmp_path / "broken.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4 NOT A REAL PDF CONTENT")
    pdf_res = run_pipeline(corrupt_pdf)
    assert pdf_res.metadata.status == "error"
    assert pdf_res.metadata.error is not None and pdf_res.metadata.error.code == "CORRUPTED_PDF"

    unsupported = tmp_path / "archive.zip"
    unsupported.write_bytes(b"PK\x03\x04dummy")
    unsup_res = run_pipeline(unsupported)
    assert unsup_res.metadata.status == "error"
    assert unsup_res.metadata.error is not None and unsup_res.metadata.error.code == "UNSUPPORTED_FORMAT"


def test_pipeline_cli_single_file_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    notice = tmp_path / "cli.txt"
    notice.write_text("Notice No: GEN/2026/01\nDate: 12/12/2026\nSubject: Campus Notice\n", encoding="utf-8")
    out_json = tmp_path / "out.json"
    code = main(["--input", str(notice), "--output", str(out_json)])
    assert code == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["metadata"]["status"] == "ok"
    assert {"fields", "confidence", "validation", "conflicts", "evidence"}.issubset(captured.keys())
    assert out_json.is_file()


def test_pipeline_batch_auto_grouping(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text(
        "Notice No: EVT/2026/1\nDate: 2026-12-01\nSubject: Tech Talk\nVenue: Hall A\n",
        encoding="utf-8",
    )
    (tmp_path / "b.txt").write_text(
        "Notice No: EVT/2026/2\nDate: 2026-12-02\nCorrigendum to: EVT/2026/1\nSubject: Tech Talk\nVenue: Hall B\n",
        encoding="utf-8",
    )
    (tmp_path / "c.txt").write_text(
        "Notice No: HOL/2026/9\nDate: 2026-12-03\nSubject: Winter Vacation\n",
        encoding="utf-8",
    )
    out = run_batch_analysis(tmp_path)
    assert out["document_count"] == 3
    assert out["group_count"] == 2
    assert out["conflict_count"] == 1


def test_evaluator_shows_preprocessing_gain_on_noisy_text(tmp_path: Path) -> None:
    raw_file = tmp_path / "noisy.txt"
    raw_file.write_text(
        "Academic Section\n"
        "Notice No: ACAD/2026/055\n"
        "Date: 10/12/2026\n"
        "Subject: Certi\ufb01cate  Veri\ufb01ca-\ntion Drive\n"
        "Venue: Main Hall\n",
        encoding="utf-8",
    )
    label_file = tmp_path / "noisy_label.json"
    label_file.write_text(
        json.dumps(
            {
                "fields": {
                    "notice_id": "ACAD/2026/055",
                    "title": "Certificate Verification Drive",
                    "issuing_department": "Academic Section",
                    "issue_date": "2026-12-10",
                    "event_date": None,
                    "event_time": None,
                    "venue": "Main Hall",
                    "deadline_date": None,
                    "target_audience": None,
                    "category": "general",
                    "secondary_categories": [],
                    "references_notice_id": None,
                    "contact_info": None,
                    "reference_urls": [],
                    "document_language": "en",
                    "all_dates": ["2026-12-10"],
                    "venues": ["Main Hall"],
                    "deadlines": [],
                    "action_items": [],
                    "fee_items": [],
                    "total_fee": None,
                }
            }
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "id": "noisy_01",
                        "tier": "noisy",
                        "input_path": str(raw_file),
                        "label_path": str(label_file),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    report_path = tmp_path / "eval_summary.json"
    report = evaluate_dataset(manifest, report_path=report_path)
    assert report_path.is_file()
    assert (tmp_path / "high_confidence_errors.json").is_file()
    assert report["preprocessed"]["overall_field_accuracy"] >= report["baseline"]["overall_field_accuracy"]
    assert report["delta"]["by_field"]["title"] > 0


@pytest.mark.skipif(resolve_tesseract_cmd() is None, reason="Tesseract OCR binary not installed yet")
def test_pipeline_ocr_image_when_tesseract_installed(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    canvas = np.full((500, 1200, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "Notice No: OCR/2026/01", (60, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)
    cv2.putText(canvas, "Date: 2026-12-15", (60, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)
    cv2.putText(canvas, "Subject: OCR Test Notice", (60, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)
    img_path = tmp_path / "ocr_notice.png"
    cv2.imwrite(str(img_path), canvas)

    res = run_pipeline(img_path, preprocess=True)
    assert res.metadata.status == "ok"
    assert res.metadata.input_metadata.extraction_method == "tesseract_ocr"
    assert res.metadata.input_metadata.ocr_avg_confidence is not None
