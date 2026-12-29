"""Modular extraction dispatcher supporting text, PDF, and image notices.

Additional input types (e.g. audio, DOCX) can be added by registering a handler
in `EXTRACTORS` without modifying the pipeline runner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from src.config import classify_extension
from src.extraction.field_parser import parse_notice_fields
from src.extraction.ocr_engine import run_ocr
from src.extraction.pdf_reader import read_pdf
from src.preprocessing.cleaner import preprocess_image_file, preprocess_text
from src.preprocessing.image_cleaner import load_image_cv2
from src.schemas import NoticeFields


@dataclass
class RawExtractionPayload:
    """Text plus provenance emitted by any format-specific reader."""

    text: str
    extraction_method: str
    page_count: int = 1
    ocr_avg_confidence: Optional[float] = None
    word_confidences: dict[str, float] = field(default_factory=dict)
    artifact_paths: list[str] = field(default_factory=list)


@dataclass
class ExtractionResult:
    """Structured fields, confidence scores, and source metadata."""

    fields: NoticeFields
    field_confidence: dict[str, float]
    overall_confidence: float
    extraction_method: str
    page_count: int
    ocr_avg_confidence: Optional[float]
    raw_text: str
    artifact_paths: list[str] = field(default_factory=list)


ReaderFn = Callable[..., RawExtractionPayload]


def _read_text_file(
    file_path: Path,
    *,
    preprocess: bool = True,
    artifact_dir: Optional[Path] = None,
) -> RawExtractionPayload:
    raw_bytes = file_path.read_bytes()
    if not raw_bytes.strip():
        raise ValueError(f"Empty text file: {file_path.name}")

    try:
        content = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        content = raw_bytes.decode("latin-1", errors="replace")

    if not content.strip():
        raise ValueError(f"Whitespace-only text file: {file_path.name}")

    artifacts: list[str] = []
    if preprocess:
        save_txt = artifact_dir / f"{file_path.stem}.txt" if artifact_dir is not None else None
        content = preprocess_text(content, save_path=save_txt)
        if save_txt is not None:
            artifacts.append(str(save_txt))

    return RawExtractionPayload(
        text=content,
        extraction_method="text_direct",
        page_count=1,
        ocr_avg_confidence=None,
        artifact_paths=artifacts,
    )


def _read_pdf_file(
    file_path: Path,
    *,
    preprocess: bool = True,
    artifact_dir: Optional[Path] = None,
) -> RawExtractionPayload:
    pdf_res = read_pdf(file_path, preprocess=preprocess, artifact_dir=artifact_dir)
    if not pdf_res.text.strip():
        raise ValueError(f"No readable text extracted from PDF: {file_path.name}")
    return RawExtractionPayload(
        text=pdf_res.text,
        extraction_method=pdf_res.extraction_method,
        page_count=pdf_res.page_count,
        ocr_avg_confidence=pdf_res.ocr_avg_confidence,
        word_confidences=pdf_res.word_confidences,
        artifact_paths=pdf_res.artifact_paths,
    )


def _read_image_file(
    file_path: Path,
    *,
    preprocess: bool = True,
    artifact_dir: Optional[Path] = None,
) -> RawExtractionPayload:
    artifacts: list[str] = []
    if preprocess:
        save_img = artifact_dir / f"{file_path.stem}.png" if artifact_dir is not None else None
        clean_res = preprocess_image_file(file_path, save_path=save_img)
        ocr_input = clean_res.image
        if save_img is not None:
            artifacts.append(str(save_img))
    else:
        ocr_input = load_image_cv2(file_path)

    ocr_res = run_ocr(ocr_input)
    text = preprocess_text(ocr_res.text) if preprocess else ocr_res.text
    if not text.strip():
        raise ValueError(f"No readable text detected by OCR in image: {file_path.name}")

    return RawExtractionPayload(
        text=text,
        extraction_method="tesseract_ocr",
        page_count=1,
        ocr_avg_confidence=ocr_res.avg_confidence,
        word_confidences=ocr_res.word_confidences,
        artifact_paths=artifacts,
    )


EXTRACTORS: dict[str, ReaderFn] = {
    "text": _read_text_file,
    "pdf": _read_pdf_file,
    "image": _read_image_file,
}


def compute_overall_confidence(field_confidence: dict[str, float]) -> float:
    """Average confidence across populated (non-zero) fields, or 0.0 if none."""
    non_zero = [score for score in field_confidence.values() if score > 0.0]
    if not non_zero:
        return 0.0
    return round(sum(non_zero) / len(non_zero), 3)


def extract_from_file(
    file_path: Path,
    *,
    preprocess: bool = True,
    artifact_dir: Optional[Path] = None,
) -> ExtractionResult:
    """Dispatch extraction by file type and parse structured NoticeFields."""
    input_type = classify_extension(file_path)
    reader = EXTRACTORS.get(input_type)
    if reader is None:
        raise ValueError(f"Unsupported file extension: '{file_path.suffix}'")

    payload = reader(file_path, preprocess=preprocess, artifact_dir=artifact_dir)
    fields, field_confidence = parse_notice_fields(
        payload.text,
        ocr_avg_confidence=payload.ocr_avg_confidence,
        word_confidences=payload.word_confidences,
    )
    overall_conf = compute_overall_confidence(field_confidence)

    return ExtractionResult(
        fields=fields,
        field_confidence=field_confidence,
        overall_confidence=overall_conf,
        extraction_method=payload.extraction_method,
        page_count=payload.page_count,
        ocr_avg_confidence=payload.ocr_avg_confidence,
        raw_text=payload.text,
        artifact_paths=payload.artifact_paths,
    )
