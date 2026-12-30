"""Executable end-to-end Nebula Week 2 pipeline.

Usage:
    python -m src.pipeline --input path/to/notice.pdf --save-preprocessed
    python -m src.pipeline --input path/to/notice.png --no-preprocess
    python -m src.pipeline --compare notice_a.pdf notice_b.pdf
    python -m src.pipeline --batch data/manifest.json
    python -m src.pipeline --eval --save-preprocessed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Optional

from src.confidence.scorer import score_notice_confidence
from src.config import (
    MANIFEST_PATH,
    PREPROCESSED_ARTIFACTS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    SUPPORTED_EXTENSIONS,
    classify_extension,
)
from src.conflicts.detector import (
    detect_cross_attempt_conflicts,
    detect_cross_document_conflicts,
    detect_intra_document_conflicts,
    group_related_documents,
)
from src.extraction.extractor import ExtractionResult, extract_from_file
from src.extraction.ocr_engine import TesseractNotFoundError, get_available_langs
from src.extraction.pdf_reader import CorruptedPdfError
from src.schemas import (
    ImageQualityMetrics,
    InputMetadata,
    PipelineError,
    PipelineMetadata,
    PipelineResult,
    ValidationReport,
)
from src.validation.validator import validate_notice


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _error_result(meta: InputMetadata, code: str, message: str) -> PipelineResult:
    return PipelineResult(
        validation=ValidationReport(
            status="FAILED",
            failed_rules=["pipeline_input"],
            messages={"pipeline_input": message},
            errors=[message],
        ),
        metadata=PipelineMetadata(
            status="error",
            error=PipelineError(code=code, message=message),
            input_metadata=meta,
        ),
    )


def _check_hin_available() -> bool:
    try:
        return "hin" in get_available_langs()
    except Exception:
        return False


def run_pipeline(
    input_path: Path | str,
    *,
    preprocess: bool = True,
    multi_pass: bool = True,
    save_preprocessed: bool = False,
    artifact_dir: Optional[Path] = None,
) -> PipelineResult:
    """Process one notice end-to-end without modifying the original raw file."""
    path = Path(input_path)
    file_type = classify_extension(path)
    meta = InputMetadata(
        file_path=str(path),
        file_name=path.name,
        file_type=file_type,
        preprocessed=preprocess,
        multi_pass_enabled=bool(preprocess and multi_pass),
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
        primary: ExtractionResult = extract_from_file(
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

    # Optional second full baseline pass for multi-pass agreement & cross-attempt conflict detection
    baseline: Optional[ExtractionResult] = None
    if preprocess and multi_pass:
        try:
            baseline = extract_from_file(path, preprocess=False, artifact_dir=None)
            meta.baseline_extraction_method = baseline.extraction_method
        except Exception:
            # Do not crash if the unprocessed pass cannot read a noisy image; treat as single-pass
            baseline = None
            meta.multi_pass_enabled = False

    page_qualities: dict[int, ImageQualityMetrics] = {
        p.page: p.image_quality for p in primary.pages if p.image_quality is not None
    }

    conf_res = score_notice_confidence(
        primary.fields,
        primary.evidence,
        ocr_avg_confidence=primary.ocr_avg_confidence,
        word_confidences=primary.word_confidences,
        baseline_fields=baseline.fields if baseline else None,
        input_quality=primary.input_quality,
        page_qualities=page_qualities or None,
    )

    hin_available = _check_hin_available() if primary.fields.document_language in ("hi", "hi+en") else False
    validation = validate_notice(
        primary.fields,
        null_reasons=primary.null_reasons,
        hin_traineddata_available=hin_available,
    )

    conflicts = detect_intra_document_conflicts(
        primary.fields,
        primary.evidence,
        validation,
        ambiguous_candidates=primary.ambiguous_candidates,
    )
    if baseline is not None:
        conflicts.extend(
            detect_cross_attempt_conflicts(
                baseline.fields,
                primary.fields,
                baseline.evidence,
                primary.evidence,
            )
        )

    meta.extraction_method = primary.extraction_method
    meta.page_count = primary.page_count
    meta.ocr_avg_confidence = primary.ocr_avg_confidence
    meta.input_quality = primary.input_quality
    meta.preprocessed_artifact_paths = primary.artifact_paths

    preview = primary.raw_text[:400] if primary.raw_text else None
    return PipelineResult(
        fields=primary.fields,
        confidence=conf_res.scores,
        validation=validation,
        conflicts=conflicts,
        evidence=primary.evidence,
        metadata=PipelineMetadata(
            status="ok",
            error=None,
            overall_confidence=conf_res.overall_confidence,
            null_reasons=primary.null_reasons,
            uncertain_fields=conf_res.uncertain_fields,
            confidence_details=conf_res.details,
            input_metadata=meta,
            raw_text_preview=preview,
        ),
    )


def compare_two_files(
    path_a: Path | str,
    path_b: Path | str,
    *,
    preprocess: bool = True,
    multi_pass: bool = True,
) -> dict[str, Any]:
    """Run the pipeline on two notices and detect cross-document conflicts."""
    res_a = run_pipeline(path_a, preprocess=preprocess, multi_pass=multi_pass)
    res_b = run_pipeline(path_b, preprocess=preprocess, multi_pass=multi_pass)
    cross_conflicts = detect_cross_document_conflicts([res_a, res_b], force_compare_all=True)
    return {
        "documents": [res_a.model_dump(), res_b.model_dump()],
        "cross_document_conflicts": [c.model_dump() for c in cross_conflicts],
        "conflict_count": len(cross_conflicts),
    }


def _collect_batch_paths(target: Path) -> list[Path]:
    if target.is_file() and target.suffix.lower() == ".json":
        payload = json.loads(target.read_text(encoding="utf-8"))
        paths: list[Path] = []
        for entry in payload.get("samples", []):
            raw_p = Path(entry["input_path"])
            resolved = raw_p if raw_p.is_absolute() else (PROJECT_ROOT / raw_p)
            paths.append(resolved)
        return paths
    if target.is_dir():
        return sorted(
            p for p in target.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    raise ValueError(f"Batch target must be a manifest JSON file or directory: {target}")


def run_batch_analysis(
    target: Path | str,
    *,
    preprocess: bool = True,
    multi_pass: bool = True,
) -> dict[str, Any]:
    """Process a batch of notices, auto-group related documents, and flag cross-doc conflicts."""
    paths = _collect_batch_paths(Path(target))
    results = [run_pipeline(p, preprocess=preprocess, multi_pass=multi_pass) for p in paths]
    groups = group_related_documents(results)
    cross_conflicts = detect_cross_document_conflicts(results, force_compare_all=False)

    return {
        "document_count": len(results),
        "group_count": len(groups),
        "groups": [
            [
                {
                    "file_name": r.metadata.input_metadata.file_name,
                    "notice_id": r.fields.notice_id,
                    "references_notice_id": r.fields.references_notice_id,
                    "title": r.fields.title,
                    "validation_status": r.validation.status,
                }
                for r in grp
            ]
            for grp in groups
        ],
        "cross_document_conflicts": [c.model_dump() for c in cross_conflicts],
        "conflict_count": len(cross_conflicts),
        "results": [r.model_dump() for r in results],
    }


def _write_if_requested(payload_text: str, output_path: Optional[Path]) -> None:
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload_text, encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Nebula Week 2 — Intelligence and Verification Engine"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input", type=Path, help="Path to a single notice file (.pdf, .txt, image)")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("FILE_A", "FILE_B"), help="Compare two notices for cross-document conflicts")
    mode.add_argument("--batch", type=Path, help="Directory or manifest.json for batch auto-grouped conflict detection")
    mode.add_argument("--eval", action="store_true", help="Evaluate baseline vs. preprocessed + Week 2 verification audit")

    parser.add_argument("--no-preprocess", action="store_true", help="Disable preprocessing (baseline mode)")
    parser.add_argument("--single-pass", action="store_true", help="Skip baseline comparison pass (faster debug mode)")
    parser.add_argument("--save-preprocessed", action="store_true", help="Save cleaned artifacts under artifacts/preprocessed/")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save output JSON")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH, help="Manifest path for --eval mode")
    parser.add_argument("--report", type=Path, default=REPORTS_DIR / "eval_summary.json", help="Report path for --eval mode")
    args = parser.parse_args(argv)

    if args.eval:
        from src.evaluation.evaluator import evaluate_dataset, format_report_table

        try:
            report = evaluate_dataset(
                args.manifest,
                report_path=args.report,
                save_preprocessed=args.save_preprocessed,
            )
        except Exception as exc:
            print(json.dumps({"metadata": {"status": "error", "error": {"code": "EVAL_FAILED", "message": str(exc)}}}, indent=2))
            return 1
        print(format_report_table(report))
        print(f"\nSaved full JSON report to: {args.report}")
        return 0

    if args.compare:
        comparison = compare_two_files(
            args.compare[0],
            args.compare[1],
            preprocess=not args.no_preprocess,
            multi_pass=not args.single_pass,
        )
        payload = json.dumps(comparison, indent=2)
        _write_if_requested(payload, args.output)
        print(payload)
        return 0

    if args.batch:
        try:
            batch_out = run_batch_analysis(
                args.batch,
                preprocess=not args.no_preprocess,
                multi_pass=not args.single_pass,
            )
        except Exception as exc:
            print(json.dumps({"metadata": {"status": "error", "error": {"code": "BATCH_FAILED", "message": str(exc)}}}, indent=2))
            return 1
        payload = json.dumps(batch_out, indent=2)
        _write_if_requested(payload, args.output)
        print(payload)
        return 0

    result = run_pipeline(
        args.input,
        preprocess=not args.no_preprocess,
        multi_pass=not args.single_pass,
        save_preprocessed=args.save_preprocessed,
    )
    payload = result.model_dump_json(indent=2)
    _write_if_requested(payload, args.output)
    print(payload)
    return 0 if result.metadata.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
