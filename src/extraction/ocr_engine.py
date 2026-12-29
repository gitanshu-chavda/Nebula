"""Tesseract OCR wrapper with OSD rotation detection and confidence-guided selection."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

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
    word_count: int = 0
    selected_variant: str = "default"
    rotation_applied_deg: int = 0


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


def get_available_langs() -> list[str]:
    """Return installed Tesseract language codes (empty list on failure)."""
    try:
        ensure_tesseract_configured()
        return list(pytesseract.get_languages(config=""))
    except Exception:
        return []


def resolve_ocr_lang(requested: Optional[str] = None) -> str:
    """Resolve requested OCR language, automatically enabling hin+eng if installed."""
    lang = (requested or OCR_LANG).strip()
    available = set(get_available_langs())
    if not available:
        return lang
    if lang == "eng" and "hin" in available and "eng" in available:
        return "eng+hin"
    # Validate compound lang requests gracefully
    parts = [p for p in lang.split("+") if p in available]
    return "+".join(parts) if parts else ("eng" if "eng" in available else lang)


def detect_coarse_rotation_cw(image: np.ndarray, *, min_conf: float = 1.5) -> int:
    """Detect 90/180/270 degree clockwise rotation needed to make text upright."""
    try:
        ensure_tesseract_configured()
        osd = pytesseract.image_to_osd(image, config="--psm 0")
    except Exception:
        return 0

    rot_match = re.search(r"Rotate:\s*(\d+)", osd)
    conf_match = re.search(r"Orientation confidence:\s*([0-9.]+)", osd)
    if not rot_match or not conf_match:
        return 0
    rotate_deg = int(rot_match.group(1)) % 360
    conf = float(conf_match.group(1))
    if rotate_deg in (90, 180, 270) and conf >= min_conf:
        return rotate_deg
    return 0


def run_ocr(image: np.ndarray, *, lang: Optional[str] = None, psm: int = 6) -> OcrResult:
    """Run Tesseract OCR on an OpenCV grayscale/BGR image and reconstruct lines."""
    ensure_tesseract_configured()
    resolved_lang = resolve_ocr_lang(lang)
    config = f"--oem 3 --psm {psm}"
    data = pytesseract.image_to_data(image, lang=resolved_lang, config=config, output_type=Output.DICT)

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
        word_count=len(confidences),
    )


def _rank_ocr(result: OcrResult) -> float:
    """Rank OCR candidates rewarding high confidence AND meaningful text coverage."""
    if not result.text.strip() or result.word_count == 0:
        return 0.0
    alpha_tokens = re.findall(r"[A-Za-z\u0900-\u097F]{3,}", result.text)
    coverage = math.sqrt(max(1, min(len(alpha_tokens), 400)))
    return result.avg_confidence * coverage


def run_ocr_best_of(
    candidates: list[tuple[str, np.ndarray]],
    *,
    lang: Optional[str] = None,
    early_exit_conf: float = 0.88,
    early_exit_words: int = 40,
) -> OcrResult:
    """Evaluate preprocessed OCR candidates and keep the highest-quality read."""
    if not candidates:
        raise ValueError("No OCR image candidates provided.")

    best_result: Optional[OcrResult] = None
    best_rank = -1.0

    for variant_name, img in candidates:
        res = run_ocr(img, lang=lang)
        res.selected_variant = variant_name
        rank = _rank_ocr(res)
        if rank > best_rank:
            best_rank = rank
            best_result = res
        if res.avg_confidence >= early_exit_conf and res.word_count >= early_exit_words:
            break

    assert best_result is not None
    return best_result
