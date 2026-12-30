"""PDF text reader using PyMuPDF with automatic OCR fallback and page-level provenance."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pymupdf

from src.config import OCR_DPI, OCR_MIN_TEXT_CHARS
from src.extraction.ocr_engine import detect_coarse_rotation_cw, run_ocr, run_ocr_best_of
from src.preprocessing.cleaner import preprocess_image_array, preprocess_text
from src.preprocessing.image_cleaner import (
    combine_image_quality,
    measure_image_quality,
    pil_or_bytes_to_cv2,
    rotate_right_angle,
    save_image_cv2,
)
from src.schemas import ImageQualityMetrics


class CorruptedPdfError(ValueError):
    """Raised when a PDF cannot be opened or decoded."""


@dataclass
class PageTextPayload:
    """Text and diagnostics for a single 1-indexed document page."""

    page: int
    text: str
    used_ocr: bool = False
    ocr_avg_confidence: Optional[float] = None
    word_confidences: dict[str, float] = field(default_factory=dict)
    image_quality: Optional[ImageQualityMetrics] = None


@dataclass
class PdfReadResult:
    """Extracted text and provenance across all PDF pages."""

    text: str
    page_count: int
    extraction_method: str  # "pymupdf_text", "tesseract_ocr", or "hybrid_pymupdf_ocr"
    ocr_avg_confidence: Optional[float] = None
    word_confidences: dict[str, float] = field(default_factory=dict)
    artifact_paths: list[str] = field(default_factory=list)
    pages: list[PageTextPayload] = field(default_factory=list)
    input_quality: Optional[ImageQualityMetrics] = None


def _run_preprocessed_ocr(img, save_path: Optional[Path] = None):
    """Apply coarse OSD rotation then pick higher-confidence grayscale vs. binarized OCR."""
    rot_cw = detect_coarse_rotation_cw(img)
    oriented = rotate_right_angle(img, rot_cw) if rot_cw else img

    gray_clean = preprocess_image_array(oriented, enable_deskew=True, enable_threshold=False)
    bin_clean = preprocess_image_array(oriented, enable_deskew=True, enable_threshold=True)

    best = run_ocr_best_of(
        [
            ("gray_deskew", gray_clean.image),
            ("binarized_deskew", bin_clean.image),
        ]
    )
    best.rotation_applied_deg = rot_cw
    if save_path is not None:
        winner_img = gray_clean.image if best.selected_variant == "gray_deskew" else bin_clean.image
        save_image_cv2(winner_img, save_path)
    return best


def read_pdf(
    pdf_path: Path,
    *,
    preprocess: bool = True,
    artifact_dir: Optional[Path] = None,
    dpi: int = OCR_DPI,
    min_text_chars: int = OCR_MIN_TEXT_CHARS,
) -> PdfReadResult:
    """Extract text from a PDF, routing sparse/scanned pages to Tesseract OCR."""
    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:  # pragma: no cover - PyMuPDF raises multiple error types
        raise CorruptedPdfError(f"Could not open PDF '{pdf_path.name}': {exc}") from exc

    try:
        page_count = len(doc)
        if page_count == 0:
            raise CorruptedPdfError(f"PDF '{pdf_path.name}' contains zero pages.")

        page_payloads: list[PageTextPayload] = []
        used_embedded = False
        used_ocr = False
        ocr_confs: list[float] = []
        merged_word_confs: dict[str, list[float]] = {}
        quality_list: list[ImageQualityMetrics] = []
        artifacts: list[str] = []

        for page_index in range(page_count):
            page_num = page_index + 1
            page = doc[page_index]
            embedded = (page.get_text("text") or "").strip()

            if len(embedded) >= min_text_chars:
                used_embedded = True
                if preprocess:
                    save_txt = (
                        artifact_dir / f"{pdf_path.stem}_p{page_num}.txt"
                        if artifact_dir is not None
                        else None
                    )
                    cleaned = preprocess_text(embedded, save_path=save_txt)
                    if save_txt is not None:
                        artifacts.append(str(save_txt))
                    text = cleaned
                else:
                    text = embedded

                page_payloads.append(
                    PageTextPayload(
                        page=page_num,
                        text=text,
                        used_ocr=False,
                        ocr_avg_confidence=None,
                    )
                )
            else:
                used_ocr = True
                pixmap = page.get_pixmap(dpi=dpi, alpha=False)
                img = pil_or_bytes_to_cv2(pixmap.tobytes("png"))
                raw_quality = measure_image_quality(img)
                quality_list.append(raw_quality)

                if preprocess:
                    save_img = (
                        artifact_dir / f"{pdf_path.stem}_p{page_num}.png"
                        if artifact_dir is not None
                        else None
                    )
                    ocr_res = _run_preprocessed_ocr(img, save_path=save_img)
                    if save_img is not None:
                        artifacts.append(str(save_img))
                else:
                    ocr_res = run_ocr(img)

                ocr_confs.append(ocr_res.avg_confidence)
                for word, conf in ocr_res.word_confidences.items():
                    merged_word_confs.setdefault(word, []).append(conf)

                text = preprocess_text(ocr_res.text) if preprocess else ocr_res.text
                page_payloads.append(
                    PageTextPayload(
                        page=page_num,
                        text=text,
                        used_ocr=True,
                        ocr_avg_confidence=ocr_res.avg_confidence,
                        word_confidences=dict(ocr_res.word_confidences),
                        image_quality=raw_quality,
                    )
                )

        if used_embedded and used_ocr:
            method = "hybrid_pymupdf_ocr"
        elif used_ocr:
            method = "tesseract_ocr"
        else:
            method = "pymupdf_text"

        avg_ocr = round(sum(ocr_confs) / len(ocr_confs), 4) if ocr_confs else None
        final_word_confs = {
            w: round(sum(vs) / len(vs), 4) for w, vs in merged_word_confs.items()
        }

        return PdfReadResult(
            text="\n\n".join(p.text for p in page_payloads if p.text).strip(),
            page_count=page_count,
            extraction_method=method,
            ocr_avg_confidence=avg_ocr,
            word_confidences=final_word_confs,
            artifact_paths=artifacts,
            pages=page_payloads,
            input_quality=combine_image_quality(quality_list),
        )
    finally:
        doc.close()
