"""Modular extraction dispatcher supporting text, PDF, and image notices."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from src.config import classify_extension
from src.extraction.field_parser import ParsedNoticeOutput, parse_notice_full
from src.extraction.ocr_engine import run_ocr
from src.extraction.pdf_reader import PageTextPayload, _run_preprocessed_ocr, read_pdf
from src.preprocessing.cleaner import preprocess_text
from src.preprocessing.image_cleaner import load_image_cv2, measure_image_quality
from src.schemas import FieldEvidence, ImageQualityMetrics, NoticeFields


@dataclass
class RawExtractionPayload:
    """Text plus page-level provenance emitted by any format-specific reader."""

    text: str
    extraction_method: str
    page_count: int = 1
    ocr_avg_confidence: Optional[float] = None
    word_confidences: dict[str, float] = field(default_factory=dict)
    artifact_paths: list[str] = field(default_factory=list)
    pages: list[PageTextPayload] = field(default_factory=list)
    input_quality: Optional[ImageQualityMetrics] = None


@dataclass
class ExtractionResult:
    """Parsed structured fields, evidence, null reasons, and source diagnostics."""

    fields: NoticeFields
    evidence: dict[str, FieldEvidence]
    null_reasons: dict[str, str]
    ambiguous_candidates: dict[str, list[dict[str, object]]]
    extraction_method: str
    page_count: int
    ocr_avg_confidence: Optional[float]
    word_confidences: dict[str, float]
    raw_text: str
    pages: list[PageTextPayload] = field(default_factory=list)
    input_quality: Optional[ImageQualityMetrics] = None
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

    page_payload = PageTextPayload(page=1, text=content, used_ocr=False)
    return RawExtractionPayload(
        text=content,
        extraction_method="text_direct",
        page_count=1,
        ocr_avg_confidence=None,
        artifact_paths=artifacts,
        pages=[page_payload],
        input_quality=None,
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
        pages=pdf_res.pages,
        input_quality=pdf_res.input_quality,
    )


def _read_image_file(
    file_path: Path,
    *,
    preprocess: bool = True,
    artifact_dir: Optional[Path] = None,
) -> RawExtractionPayload:
    raw_img = load_image_cv2(file_path)
    raw_quality = measure_image_quality(raw_img)
    artifacts: list[str] = []

    if preprocess:
        save_img = artifact_dir / f"{file_path.stem}.png" if artifact_dir is not None else None
        ocr_res = _run_preprocessed_ocr(raw_img, save_path=save_img)
        if save_img is not None:
            artifacts.append(str(save_img))
    else:
        ocr_res = run_ocr(raw_img)

    text = preprocess_text(ocr_res.text) if preprocess else ocr_res.text
    if not text.strip():
        raise ValueError(f"No readable text detected by OCR in image: {file_path.name}")

    page_payload = PageTextPayload(
        page=1,
        text=text,
        used_ocr=True,
        ocr_avg_confidence=ocr_res.avg_confidence,
        word_confidences=dict(ocr_res.word_confidences),
        image_quality=raw_quality,
    )
    return RawExtractionPayload(
        text=text,
        extraction_method="tesseract_ocr",
        page_count=1,
        ocr_avg_confidence=ocr_res.avg_confidence,
        word_confidences=ocr_res.word_confidences,
        artifact_paths=artifacts,
        pages=[page_payload],
        input_quality=raw_quality,
    )


EXTRACTORS: dict[str, ReaderFn] = {
    "text": _read_text_file,
    "pdf": _read_pdf_file,
    "image": _read_image_file,
}


def extract_from_file(
    file_path: Path,
    *,
    preprocess: bool = True,
    artifact_dir: Optional[Path] = None,
) -> ExtractionResult:
    """Dispatch extraction by file type and parse structured NoticeFields + evidence."""
    input_type = classify_extension(file_path)
    reader = EXTRACTORS.get(input_type)
    if reader is None:
        raise ValueError(f"Unsupported file extension: '{file_path.suffix}'")

    payload = reader(file_path, preprocess=preprocess, artifact_dir=artifact_dir)
    parsed: ParsedNoticeOutput = parse_notice_full(
        payload.text,
        pages=payload.pages,
        ocr_avg_confidence=payload.ocr_avg_confidence,
        word_confidences=payload.word_confidences,
    )

    return ExtractionResult(
        fields=parsed.fields,
        evidence=parsed.evidence,
        null_reasons=parsed.null_reasons,
        ambiguous_candidates=parsed.ambiguous_candidates,
        extraction_method=payload.extraction_method,
        page_count=payload.page_count,
        ocr_avg_confidence=payload.ocr_avg_confidence,
        word_confidences=payload.word_confidences,
        raw_text=payload.text,
        pages=payload.pages,
        input_quality=payload.input_quality,
        artifact_paths=payload.artifact_paths,
    )
