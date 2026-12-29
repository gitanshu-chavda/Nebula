"""Unit tests for text and image preprocessing modules."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing.cleaner import preprocess_image_file, preprocess_text
from src.preprocessing.image_cleaner import clean_image, estimate_skew_angle, rotate_image
from src.preprocessing.text_cleaner import clean_text


def test_clean_text_fixes_ligatures_hyphen_wraps_and_spacing() -> None:
    raw = "Of\ufb01cial   Notice\r\nExamina-\ntion   schedule  :\trevised   \u2014   please  read .\n\n\n\n•  Bring ID"
    cleaned = clean_text(raw)
    assert "Official Notice" in cleaned
    assert "Examination schedule:" in cleaned
    assert " - " in cleaned
    assert "- Bring ID" in cleaned
    assert "\n\n\n" not in cleaned


def test_clean_text_is_idempotent() -> None:
    sample = "Notice No: ACAD/2026/01\nSubject: Mid-Sem Schedule\nDate: 15/12/2026"
    once = clean_text(sample)
    twice = clean_text(once)
    assert once == twice


def test_clean_image_handles_shadow_and_skew() -> None:
    canvas = np.full((600, 1200, 3), 245, dtype=np.uint8)
    for idx, line in enumerate(
        [
            "Notice No: ACAD/2026/042",
            "Subject: End Semester Exam Update",
            "Date: 10 December 2026",
            "Venue: Main Auditorium Block A",
            "Deadline: 18 December 2026",
        ]
    ):
        cv2.putText(canvas, line, (80, 110 + idx * 90), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (25, 25, 25), 3)

    skewed = rotate_image(canvas, 6.0)
    # Apply uneven horizontal lighting gradient
    grad = np.linspace(1.0, 0.55, skewed.shape[1], dtype=np.float32)[None, :, None]
    shadowed = np.clip(skewed.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    result = clean_image(shadowed, enable_deskew=True, enable_threshold=True)
    assert result.image.ndim == 2
    assert set(np.unique(result.image)).issubset({0, 255})
    assert result.shadow_normalized is True
    assert abs(result.skew_angle_deg) > 1.0


def test_preprocess_preserves_original_file(tmp_path: Path) -> None:
    img = np.full((400, 900, 3), 255, dtype=np.uint8)
    cv2.putText(img, "NOTICE TEST", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4)
    src = tmp_path / "original.png"
    cv2.imwrite(str(src), img)
    before_hash = hashlib.sha256(src.read_bytes()).hexdigest()

    artifact = tmp_path / "artifacts" / "cleaned.png"
    res = preprocess_image_file(src, save_path=artifact)
    after_hash = hashlib.sha256(src.read_bytes()).hexdigest()

    assert before_hash == after_hash
    assert artifact.is_file()
    assert res.processed_shape[1] >= 1400


def test_preprocess_text_saves_artifact(tmp_path: Path) -> None:
    out = tmp_path / "cleaned.txt"
    cleaned = preprocess_text("Line  one\n\n\n\nLine\ufb02ow", save_path=out)
    assert out.is_file()
    assert out.read_text(encoding="utf-8") == cleaned
    assert "Lineflow" in cleaned


def test_estimate_skew_angle_near_zero_for_straight_text() -> None:
    img = np.full((500, 1100), 255, dtype=np.uint8)
    for y in (120, 220, 320):
        cv2.putText(img, "Straight notice text line for test", (60, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3)
    assert abs(estimate_skew_angle(img)) < 1.5
