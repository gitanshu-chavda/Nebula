"""Executable end-to-end Nebula Week 1 pipeline.

Usage:
    python -m src.pipeline --input path/to/notice.pdf --save-preprocessed
    python -m src.pipeline --input path/to/notice.png --no-preprocess
    python -m src.pipeline --eval
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional

from src.config import (
    MANIFEST_PATH,
    PREPROCESSED_ARTIFACTS_DIR,
    REPORTS_DIR,
    classify_extension,
)
from src.evaluation.evaluator import evaluate_dataset, format_report_table
from src.extraction.extractor import extract_from_file
from src.extraction.ocr_engine import TesseractNotFoundError
from src.extraction.pdf_reader import CorruptedPdfError
from src.schemas import InputMetadata, PipelineError, PipelineResult
from src.validation.validator import validate_notice


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _error_result(meta: InputMetadata, code: str, message: str) -> PipelineResult:
    return PipelineResult(
        input_metadata=meta,
        status="error",
        error=PipelineError(code=code, message=message),
    )


def run_pipeline(
    input_path: Path | str,
    *,
    preprocess: bool = True,
    save_preprocessed: bool = False,
    artifact_dir: Optional[Path] = None,
) -> PipelineResult:
    """Process one notice file end-to-end without modifying the original file."""
    path = Path(input_path)
    file_type = classify_extension(path)
    meta = InputMetadata(
        file_path=str(path),
        file_name=path.name,
        file_type=file_type,
        preprocessed=preprocess,
    )

    if not path.exists():
        return _error_result(meta, "FILE_NOT_FOUND", f"Input file does not exist: {path}")
    if not path.is_file():
        return _error_result(meta, "NOT_A_FILE", f"Input path is not a regular file: {path}")

    size_bytes = path.stat().st_size
    meta.size_bytes = size_bytes
    if size_bytes == 0:
        return _error_result(meta, "EMPTY_FILE", f"Input file is empty (0 bytes): {path.name}")

    meta.sha256 = _sha256(path)

    if file_type == "unsupported":
        return _error_result(
            meta,
            "UNSUPPORTED_FORMAT",
            f"Unsupported file format '{path.suffix}'. Supported: .pdf, .txt, .png, .jpg, .jpeg, .tif, .tiff, .bmp, .webp",
        )

    target_artifact_dir: Optional[Path] = None
    if save_preprocessed and preprocess:
        target_artifact_dir = artifact_dir or PREPROCESSED_ARTIFACTS_DIR

    try:
        extraction = extract_from_file(
            path,
            preprocess=preprocess,
            artifact_dir=target_artifact_dir,
        )
    except TesseractNotFoundError as exc:
        return _error_result(meta, "TESSERACT_NOT_FOUND", str(exc))
    except CorruptedPdfError as exc:
        return _error_result(meta, "CORRUPTED_PDF", str(exc))
    except ValueError as exc:
        msg = str(exc)
        code = "EMPTY_CONTENT" if "empty" in msg.lower() or "whitespace" in msg.lower() else "CORRUPTED_INPUT"
        return _error_result(meta, code, msg)
    except Exception as exc:  # pragma: no cover - defensive fallback
        return _error_result(meta, "EXTRACTION_FAILED", f"{type(exc).__name__}: {exc}")

    validation = validate_notice(extraction.fields)

    meta.extraction_method = extraction.extraction_method
    meta.page_count = extraction.page_count
    meta.ocr_avg_confidence = extraction.ocr_avg_confidence
    meta.preprocessed_artifact_paths = extraction.artifact_paths

    preview = extraction.raw_text[:400] if extraction.raw_text else None
    return PipelineResult(
        input_metadata=meta,
        fields=extraction.fields,
        field_confidence=extraction.field_confidence,
        overall_confidence=extraction.overall_confidence,
        validation=validation,
        status="ok",
        error=None,
        raw_text_preview=preview,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Nebula Week 1 — Official Notice Core Extraction Pipeline"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input", type=Path, help="Path to a single notice file (.pdf, .txt, image)")
    mode.add_argument("--eval", action="store_true", help="Evaluate baseline vs. preprocessed on dataset manifest")

    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="Disable preprocessing (baseline mode) for single-file runs",
    )
    parser.add_argument(
        "--save-preprocessed",
        action="store_true",
        help="Save cleaned artifact(s) under artifacts/preprocessed/ for inspection",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save output JSON")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH, help="Manifest path for --eval mode")
    parser.add_argument(
        "--report",
        type=Path,
        default=REPORTS_DIR / "eval_summary.json",
        help="Report output path for --eval mode",
    )
    args = parser.parse_args(argv)

    if args.eval:
        try:
            report = evaluate_dataset(
                args.manifest,
                report_path=args.report,
                save_preprocessed=args.save_preprocessed,
            )
        except Exception as exc:
            print(json.dumps({"status": "error", "error": {"code": "EVAL_FAILED", "message": str(exc)}}, indent=2))
            return 1
        print(format_report_table(report))
        print(f"\nSaved full JSON report to: {args.report}")
        return 0

    result = run_pipeline(
        args.input,
        preprocess=not args.no_preprocess,
        save_preprocessed=args.save_preprocessed,
    )
    payload = result.model_dump_json(indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload)
    return 0 if result.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
