"""Tesseract OCR wrapper returning text and word-level confidence scores."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytesseract
from pytesseract import Output

from src.config import OCR_LANG, resolve_tesseract_cmd


class TesseractNotFoundError(RuntimeError):
    """Raised when Tesseract OCR binary is required but not installed/configured."""


@dataclass
class OcrResult:
    """OCR text reconstructed line-by-line plus confidence diagnostics."""

    text: str
    avg_confidence: float
    word_confidences: dict[str, float] = field(default_factory=dict)


def ensure_tesseract_configured() -> str:
    """Configure pytesseract binary path or raise an actionable setup error."""
    cmd = resolve_tesseract_cmd()
    if not cmd:
        raise TesseractNotFoundError(
            "Tesseract OCR executable not found. Install it on Windows via "
            "`winget install UB-Mannheim.TesseractOCR` (or download from "
            "https://github.com/UB-Mannheim/tesseract/wiki) and optionally set "
            "TESSERACT_CMD in your .env file."
        )
    pytesseract.pytesseract.tesseract_cmd = cmd
    return cmd


def run_ocr(image: np.ndarray, *, lang: str = OCR_LANG, psm: int = 6) -> OcrResult:
    """Run Tesseract OCR on an OpenCV grayscale/BGR image and reconstruct lines."""
    ensure_tesseract_configured()
    config = f"--oem 3 --psm {psm}"
    data = pytesseract.image_to_data(image, lang=lang, config=config, output_type=Output.DICT)

    lines: dict[tuple[int, int, int], list[str]] = {}
    confidences: list[float] = []
    word_conf_map: dict[str, list[float]] = {}

    n = len(data.get("text", []))
    for i in range(n):
        word = (data["text"][i] or "").strip()
        if not word:
            continue
        raw_conf = data["conf"][i]
        try:
            conf_val = float(raw_conf)
        except (TypeError, ValueError):
            continue
        if conf_val < 0:
            continue

        norm_conf = max(0.0, min(1.0, conf_val / 100.0))
        confidences.append(norm_conf)
        key = word.lower().strip(".,;:()[]{}")
        if key:
            word_conf_map.setdefault(key, []).append(norm_conf)

        line_key = (
            int(data["block_num"][i]),
            int(data["par_num"][i]),
            int(data["line_num"][i]),
        )
        lines.setdefault(line_key, []).append(word)

    ordered_keys = sorted(lines.keys())
    reconstructed_lines: list[str] = []
    prev_block_par: tuple[int, int] | None = None
    for key in ordered_keys:
        block_par = (key[0], key[1])
        if prev_block_par is not None and block_par != prev_block_par:
            reconstructed_lines.append("")
        reconstructed_lines.append(" ".join(lines[key]))
        prev_block_par = block_par

    avg_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0
    collapsed_word_conf = {
        word: round(sum(vals) / len(vals), 4) for word, vals in word_conf_map.items()
    }
    return OcrResult(
        text="\n".join(reconstructed_lines).strip(),
        avg_confidence=avg_conf,
        word_confidences=collapsed_word_conf,
    )
