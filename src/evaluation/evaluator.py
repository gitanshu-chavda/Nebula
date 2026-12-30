"""Automated Week 2 evaluation comparing baseline vs. preprocessed + verification audit.

Both baseline (preprocess=False) and preprocessed (preprocess=True) runs use the
exact same labelled samples and identical field comparison rules. Missing values,
wrong values, hallucinations, and pipeline failures always count as errors.

Also produces the Week 2 verification audit:
- High-confidence wrong-output audit (wrong fields with confidence >= threshold)
- Validation catch rate on deliberate failure samples
- Intra-doc / cross-attempt conflict detection rate
- Cross-document conflict pair recall (for manifest entries sharing `pair_id`)
- Confidence calibration summary (correct vs. wrong mean confidence)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from src.config import MANIFEST_PATH, PROJECT_ROOT, REPORTS_DIR, UNCERTAIN_CONFIDENCE_THRESHOLD
from src.conflicts.detector import detect_cross_document_conflicts
from src.schemas import CORE_FIELD_NAMES

EXACT_MATCH_FIELDS = frozenset(
    {
        "notice_id",
        "references_notice_id",
        "issue_date",
        "event_date",
        "deadline_date",
        "category",
        "document_language",
    }
)
NUMERIC_FIELDS = frozenset({"total_fee"})
FUZZY_TEXT_FIELDS = frozenset(
    {
        "title",
        "issuing_department",
        "venue",
        "target_audience",
        "event_time",
        "contact_info",
    }
)
EXACT_SET_FIELDS = frozenset({"all_dates", "secondary_categories", "reference_urls"})
LIST_FIELDS = frozenset({"action_items", "venues", "deadlines", "fee_items"})

FUZZY_PASS_THRESHOLD = 0.80
LIST_PASS_THRESHOLD = 0.80


@dataclass
class FieldScore:
    """Comparison outcome for one field on one sample."""

    field: str
    expected: Any
    predicted: Any
    correct: bool
    similarity: float
    outcome: str  # "match", "match_null", "missing", "wrong", "hallucinated", "error"


def normalize_text(value: str) -> str:
    """Lowercase, strip punctuation edges, and collapse whitespace for comparison."""
    text = value.lower().strip()
    text = re.sub(r"[\s\-–]+", " ", text)
    text = re.sub(r"[,.;:()\[\]{}\"'`]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_id(value: str) -> str:
    """Canonicalize notice IDs (case-insensitive, trim surrounding spaces/punct)."""
    text = value.upper().strip().strip(".,;:")
    return re.sub(r"\s+", "", text)


def _token_f1(expected: str, predicted: str) -> float:
    exp_tokens = normalize_text(expected).split()
    pred_tokens = normalize_text(predicted).split()
    if not exp_tokens and not pred_tokens:
        return 1.0
    if not exp_tokens or not pred_tokens:
        return 0.0
    exp_counts: dict[str, int] = defaultdict(int)
    pred_counts: dict[str, int] = defaultdict(int)
    for t in exp_tokens:
        exp_counts[t] += 1
    for t in pred_tokens:
        pred_counts[t] += 1
    overlap = sum(min(exp_counts[t], pred_counts[t]) for t in exp_counts)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(exp_tokens)
    return (2 * precision * recall) / (precision + recall)


def _list_f1(expected_items: list[str], predicted_items: list[str]) -> float:
    if not expected_items and not predicted_items:
        return 1.0
    if not expected_items or not predicted_items:
        return 0.0

    remaining_pred = list(predicted_items)
    matched = 0.0
    for exp in expected_items:
        best_idx = -1
        best_sim = 0.0
        for idx, pred in enumerate(remaining_pred):
            sim = _token_f1(exp, pred)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        if best_idx >= 0 and best_sim >= 0.70:
            matched += best_sim
            remaining_pred.pop(best_idx)

    precision = matched / len(predicted_items)
    recall = matched / len(expected_items)
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def _fee_item_key(item: Any) -> tuple[str, float]:
    if isinstance(item, dict):
        return (normalize_text(str(item.get("label", ""))), round(float(item.get("amount", 0.0)), 2))
    return (normalize_text(str(getattr(item, "label", ""))), round(float(getattr(item, "amount", 0.0)), 2))


def compare_field(field_name: str, expected: Any, predicted: Any, *, pipeline_failed: bool = False) -> FieldScore:
    """Compare one expected vs. predicted field using deterministic rules."""
    if pipeline_failed:
        return FieldScore(field_name, expected, predicted, False, 0.0, "error")

    # Numeric field (e.g. total_fee)
    if field_name in NUMERIC_FIELDS:
        if expected is None and predicted is None:
            return FieldScore(field_name, None, None, True, 1.0, "match_null")
        if expected is not None and predicted is None:
            return FieldScore(field_name, expected, None, False, 0.0, "missing")
        if expected is None and predicted is not None:
            return FieldScore(field_name, None, predicted, False, 0.0, "hallucinated")
        try:
            ok = abs(float(expected) - float(predicted)) <= 0.01
        except (TypeError, ValueError):
            ok = False
        return FieldScore(field_name, expected, predicted, ok, 1.0 if ok else 0.0, "match" if ok else "wrong")

    # Exact-set fields
    if field_name in EXACT_SET_FIELDS:
        exp_set = {str(x).strip().lower().rstrip("/") for x in (expected or []) if str(x).strip()}
        pred_set = {str(x).strip().lower().rstrip("/") for x in (predicted or []) if str(x).strip()}
        if not exp_set and not pred_set:
            return FieldScore(field_name, sorted(exp_set), sorted(pred_set), True, 1.0, "match_null")
        if exp_set and not pred_set:
            return FieldScore(field_name, sorted(exp_set), sorted(pred_set), False, 0.0, "missing")
        if not exp_set and pred_set:
            return FieldScore(field_name, sorted(exp_set), sorted(pred_set), False, 0.0, "hallucinated")
        overlap = len(exp_set & pred_set)
        precision = overlap / len(pred_set)
        recall = overlap / len(exp_set)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        ok = f1 >= LIST_PASS_THRESHOLD
        return FieldScore(field_name, sorted(exp_set), sorted(pred_set), ok, round(f1, 4), "match" if ok else "wrong")

    # List fields
    if field_name in LIST_FIELDS:
        if field_name == "fee_items":
            exp_fees = {_fee_item_key(x) for x in (expected or []) if x}
            pred_fees = {_fee_item_key(x) for x in (predicted or []) if x}
            if not exp_fees and not pred_fees:
                return FieldScore(field_name, [], [], True, 1.0, "match_null")
            if exp_fees and not pred_fees:
                return FieldScore(field_name, list(exp_fees), [], False, 0.0, "missing")
            if not exp_fees and pred_fees:
                return FieldScore(field_name, [], list(pred_fees), False, 0.0, "hallucinated")
            overlap = len(exp_fees & pred_fees)
            precision = overlap / len(pred_fees)
            recall = overlap / len(exp_fees)
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
            ok = f1 >= LIST_PASS_THRESHOLD
            return FieldScore(field_name, sorted(exp_fees), sorted(pred_fees), ok, round(f1, 4), "match" if ok else "wrong")

        if field_name == "deadlines":
            exp_dates = {
                (x["date"] if isinstance(x, dict) else getattr(x, "date", str(x))).strip()
                for x in (expected or [])
                if x
            }
            pred_dates = {
                (x["date"] if isinstance(x, dict) else getattr(x, "date", str(x))).strip()
                for x in (predicted or [])
                if x
            }
            if not exp_dates and not pred_dates:
                return FieldScore(field_name, [], [], True, 1.0, "match_null")
            if exp_dates and not pred_dates:
                return FieldScore(field_name, sorted(exp_dates), [], False, 0.0, "missing")
            if not exp_dates and pred_dates:
                return FieldScore(field_name, [], sorted(pred_dates), False, 0.0, "hallucinated")
            overlap = len(exp_dates & pred_dates)
            precision = overlap / len(pred_dates)
            recall = overlap / len(exp_dates)
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
            ok = f1 >= LIST_PASS_THRESHOLD
            return FieldScore(field_name, sorted(exp_dates), sorted(pred_dates), ok, round(f1, 4), "match" if ok else "wrong")

        exp_list = [str(x).strip() for x in (expected or []) if str(x).strip()]
        pred_list = [str(x).strip() for x in (predicted or []) if str(x).strip()]
        if not exp_list and not pred_list:
            return FieldScore(field_name, exp_list, pred_list, True, 1.0, "match_null")
        if exp_list and not pred_list:
            return FieldScore(field_name, exp_list, pred_list, False, 0.0, "missing")
        if not exp_list and pred_list:
            return FieldScore(field_name, exp_list, pred_list, False, 0.0, "hallucinated")
        sim = round(_list_f1(exp_list, pred_list), 4)
        ok = sim >= LIST_PASS_THRESHOLD
        return FieldScore(field_name, exp_list, pred_list, ok, sim, "match" if ok else "wrong")

    exp_str = str(expected).strip() if expected is not None and str(expected).strip() else None
    pred_str = str(predicted).strip() if predicted is not None and str(predicted).strip() else None

    if exp_str is None and pred_str is None:
        return FieldScore(field_name, None, None, True, 1.0, "match_null")
    if exp_str is not None and pred_str is None:
        return FieldScore(field_name, exp_str, None, False, 0.0, "missing")
    if exp_str is None and pred_str is not None:
        return FieldScore(field_name, None, pred_str, False, 0.0, "hallucinated")

    assert exp_str is not None and pred_str is not None

    if field_name in EXACT_MATCH_FIELDS:
        if field_name in ("notice_id", "references_notice_id"):
            ok = normalize_id(exp_str) == normalize_id(pred_str)
        else:
            ok = exp_str.strip().lower() == pred_str.strip().lower()
        return FieldScore(field_name, exp_str, pred_str, ok, 1.0 if ok else 0.0, "match" if ok else "wrong")

    sim = round(_token_f1(exp_str, pred_str), 4)
    ok = normalize_text(exp_str) == normalize_text(pred_str) or sim >= FUZZY_PASS_THRESHOLD
    return FieldScore(field_name, exp_str, pred_str, ok, sim, "match" if ok else "wrong")


def compare_record(
    expected_fields: dict[str, Any],
    predicted_fields: dict[str, Any],
    *,
    pipeline_failed: bool = False,
) -> dict[str, Any]:
    """Score all 21 finalized fields for one sample."""
    scores: list[FieldScore] = []
    for name in CORE_FIELD_NAMES:
        scores.append(
            compare_field(
                name,
                expected_fields.get(name),
                predicted_fields.get(name) if not pipeline_failed else None,
                pipeline_failed=pipeline_failed,
            )
        )
    correct_count = sum(1 for s in scores if s.correct)
    total_count = len(scores)
    return {
        "correct_fields": correct_count,
        "total_fields": total_count,
        "field_accuracy": round(correct_count / total_count, 4) if total_count else 0.0,
        "exact_record_match": correct_count == total_count,
        "avg_similarity": round(sum(s.similarity for s in scores) / total_count, 4) if total_count else 0.0,
        "fields": [asdict(s) for s in scores],
    }


def _resolve_manifest_path(raw: str, base_dir: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (base_dir / path)


def _aggregate_run(sample_results: list[dict[str, Any]]) -> dict[str, Any]:
    total_samples = len(sample_results)
    if total_samples == 0:
        return {
            "sample_count": 0,
            "pipeline_failures": 0,
            "overall_field_accuracy": 0.0,
            "exact_record_accuracy": 0.0,
            "avg_similarity": 0.0,
            "by_tier": {},
            "by_field": {},
        }

    total_fields = sum(r["comparison"]["total_fields"] for r in sample_results)
    total_correct = sum(r["comparison"]["correct_fields"] for r in sample_results)
    exact_matches = sum(1 for r in sample_results if r["comparison"]["exact_record_match"])
    pipeline_failures = sum(1 for r in sample_results if r["status"] != "ok")
    avg_sim = sum(r["comparison"]["avg_similarity"] for r in sample_results) / total_samples

    tier_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    field_buckets: dict[str, list[bool]] = defaultdict(list)
    field_outcomes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for r in sample_results:
        tier_buckets[r["tier"]].append(r)
        for f in r["comparison"]["fields"]:
            field_buckets[f["field"]].append(bool(f["correct"]))
            field_outcomes[f["field"]][f["outcome"]] += 1

    by_tier = {}
    for tier, items in sorted(tier_buckets.items()):
        tf = sum(x["comparison"]["total_fields"] for x in items)
        tc = sum(x["comparison"]["correct_fields"] for x in items)
        ex = sum(1 for x in items if x["comparison"]["exact_record_match"])
        by_tier[tier] = {
            "sample_count": len(items),
            "field_accuracy": round(tc / tf, 4) if tf else 0.0,
            "exact_record_accuracy": round(ex / len(items), 4) if items else 0.0,
            "pipeline_failures": sum(1 for x in items if x["status"] != "ok"),
        }

    by_field = {}
    for field_name in CORE_FIELD_NAMES:
        hits = field_buckets[field_name]
        by_field[field_name] = {
            "accuracy": round(sum(hits) / len(hits), 4) if hits else 0.0,
            "outcomes": dict(field_outcomes[field_name]),
        }

    return {
        "sample_count": total_samples,
        "pipeline_failures": pipeline_failures,
        "overall_field_accuracy": round(total_correct / total_fields, 4) if total_fields else 0.0,
        "exact_record_accuracy": round(exact_matches / total_samples, 4),
        "avg_similarity": round(avg_sim, 4),
        "by_tier": by_tier,
        "by_field": by_field,
    }


def _build_week2_audit(
    preprocessed_runs: list[dict[str, Any]],
    pair_groups: dict[str, list[Any]],
    *,
    confidence_threshold: float = UNCERTAIN_CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Audit high-confidence wrong outputs, validation catch rates, and conflict recall."""
    high_conf_wrong: list[dict[str, Any]] = []
    correct_confs: list[float] = []
    wrong_confs: list[float] = []

    val_expected_fail = 0
    val_caught_fail = 0
    conflict_expected = 0
    conflict_caught = 0

    for run in preprocessed_runs:
        field_confs = run.get("field_confidence", {})
        val_status = run.get("validation_status", "FAILED")
        failed_rules = run.get("failed_rules", [])
        conflicts = run.get("conflicts", [])

        for f in run["comparison"]["fields"]:
            fname = f["field"]
            conf = float(field_confs.get(fname, 0.0))
            if f["predicted"] is not None and f["predicted"] != [] and f["predicted"] != "":
                if f["correct"]:
                    correct_confs.append(conf)
                else:
                    wrong_confs.append(conf)
                    if conf >= confidence_threshold:
                        high_conf_wrong.append(
                            {
                                "sample_id": run["id"],
                                "tier": run["tier"],
                                "field": fname,
                                "expected": f["expected"],
                                "predicted": f["predicted"],
                                "outcome": f["outcome"],
                                "confidence": conf,
                                "validation_status": val_status,
                                "failed_rules": failed_rules,
                            }
                        )

        if run.get("expected_validation_status") == "FAILED":
            val_expected_fail += 1
            if val_status == "FAILED":
                val_caught_fail += 1

        if run.get("expected_conflicts_present") is True:
            conflict_expected += 1
            if len(conflicts) > 0:
                conflict_caught += 1

    # Cross-document pair recall
    pair_results: list[dict[str, Any]] = []
    pairs_caught = 0
    for pair_id, docs in sorted(pair_groups.items()):
        if len(docs) < 2:
            continue
        found = detect_cross_document_conflicts(docs, force_compare_all=False)
        caught = len(found) > 0
        if caught:
            pairs_caught += 1
        pair_results.append(
            {
                "pair_id": pair_id,
                "documents": [d.metadata.input_metadata.file_name for d in docs],
                "conflict_count": len(found),
                "caught": caught,
                "messages": [c.message for c in found],
            }
        )

    return {
        "confidence_threshold": confidence_threshold,
        "high_confidence_wrong_count": len(high_conf_wrong),
        "high_confidence_wrong_outputs": high_conf_wrong,
        "calibration": {
            "avg_confidence_correct": round(sum(correct_confs) / len(correct_confs), 4) if correct_confs else 0.0,
            "avg_confidence_wrong": round(sum(wrong_confs) / len(wrong_confs), 4) if wrong_confs else 0.0,
            "correct_populated_count": len(correct_confs),
            "wrong_populated_count": len(wrong_confs),
        },
        "validation_catch_rate": {
            "caught": val_caught_fail,
            "expected": val_expected_fail,
            "rate": round(val_caught_fail / val_expected_fail, 4) if val_expected_fail else None,
        },
        "intra_conflict_catch_rate": {
            "caught": conflict_caught,
            "expected": conflict_expected,
            "rate": round(conflict_caught / conflict_expected, 4) if conflict_expected else None,
        },
        "cross_document_pairs": {
            "caught": pairs_caught,
            "total": len(pair_results),
            "rate": round(pairs_caught / len(pair_results), 4) if pair_results else None,
            "details": pair_results,
        },
    }


def evaluate_dataset(
    manifest_path: Path = MANIFEST_PATH,
    *,
    report_path: Optional[Path] = REPORTS_DIR / "eval_summary.json",
    save_preprocessed: bool = False,
) -> dict[str, Any]:
    """Evaluate baseline vs. preprocessed pipeline + Week 2 verification audit."""
    from src.pipeline import run_pipeline

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Add labelled notices and generate manifest.json first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = manifest.get("samples", [])
    if not samples:
        raise ValueError(f"Manifest {manifest_path} contains no samples.")

    baseline_runs: list[dict[str, Any]] = []
    preprocessed_runs: list[dict[str, Any]] = []
    pair_groups: dict[str, list[Any]] = defaultdict(list)

    for entry in samples:
        sample_id = entry["id"]
        tier = entry.get("tier", "unspecified")
        input_path = _resolve_manifest_path(entry["input_path"], PROJECT_ROOT)
        label_path = _resolve_manifest_path(entry["label_path"], PROJECT_ROOT)

        expected = json.loads(label_path.read_text(encoding="utf-8"))
        if isinstance(expected, dict) and "fields" in expected and isinstance(expected["fields"], dict):
            expected_fields = expected["fields"]
            label_meta = expected.get("_meta", {})
        else:
            expected_fields = expected
            label_meta = {}

        pair_id = entry.get("pair_id") or label_meta.get("pair_id")

        for preprocess_flag, collector in ((False, baseline_runs), (True, preprocessed_runs)):
            res = run_pipeline(
                input_path,
                preprocess=preprocess_flag,
                multi_pass=preprocess_flag,
                save_preprocessed=save_preprocessed and preprocess_flag,
            )
            if preprocess_flag and pair_id:
                pair_groups[str(pair_id)].append(res)

            failed = res.metadata.status != "ok"
            comparison = compare_record(
                expected_fields,
                res.fields.model_dump() if not failed else {},
                pipeline_failed=failed,
            )
            collector.append(
                {
                    "id": sample_id,
                    "tier": tier,
                    "input_path": str(input_path),
                    "status": res.metadata.status,
                    "error": res.metadata.error.model_dump() if res.metadata.error else None,
                    "extraction_method": res.metadata.input_metadata.extraction_method,
                    "overall_confidence": res.metadata.overall_confidence,
                    "field_confidence": res.confidence,
                    "validation_status": res.validation.status,
                    "failed_rules": res.validation.failed_rules,
                    "uncertain_fields": res.metadata.uncertain_fields,
                    "null_reasons": res.metadata.null_reasons,
                    "conflicts": [c.model_dump() for c in res.conflicts],
                    "expected_validation_status": label_meta.get("expected_validation_status"),
                    "expected_failed_rules": label_meta.get("expected_failed_rules"),
                    "expected_conflicts_present": label_meta.get("expected_conflicts_present"),
                    "comparison": comparison,
                }
            )

    baseline_summary = _aggregate_run(baseline_runs)
    preprocessed_summary = _aggregate_run(preprocessed_runs)
    week2_audit = _build_week2_audit(preprocessed_runs, pair_groups)

    field_delta = round(
        preprocessed_summary["overall_field_accuracy"] - baseline_summary["overall_field_accuracy"],
        4,
    )
    record_delta = round(
        preprocessed_summary["exact_record_accuracy"] - baseline_summary["exact_record_accuracy"],
        4,
    )

    tier_deltas = {}
    for tier in sorted(set(baseline_summary["by_tier"]) | set(preprocessed_summary["by_tier"])):
        b_acc = baseline_summary["by_tier"].get(tier, {}).get("field_accuracy", 0.0)
        p_acc = preprocessed_summary["by_tier"].get(tier, {}).get("field_accuracy", 0.0)
        tier_deltas[tier] = round(p_acc - b_acc, 4)

    field_deltas = {
        name: round(
            preprocessed_summary["by_field"][name]["accuracy"]
            - baseline_summary["by_field"][name]["accuracy"],
            4,
        )
        for name in CORE_FIELD_NAMES
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(manifest_path),
        "comparison_rules": {
            "exact_match_fields": sorted(EXACT_MATCH_FIELDS),
            "numeric_fields": sorted(NUMERIC_FIELDS),
            "fuzzy_text_fields": sorted(FUZZY_TEXT_FIELDS),
            "exact_set_fields": sorted(EXACT_SET_FIELDS),
            "fuzzy_pass_threshold": FUZZY_PASS_THRESHOLD,
            "list_fields": sorted(LIST_FIELDS),
            "list_pass_threshold": LIST_PASS_THRESHOLD,
        },
        "baseline": baseline_summary,
        "preprocessed": preprocessed_summary,
        "delta": {
            "overall_field_accuracy": field_delta,
            "exact_record_accuracy": record_delta,
            "by_tier": tier_deltas,
            "by_field": field_deltas,
        },
        "week2_audit": week2_audit,
        "samples": {
            "baseline": baseline_runs,
            "preprocessed": preprocessed_runs,
        },
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        hc_path = report_path.parent / "high_confidence_errors.json"
        hc_path.write_text(json.dumps(week2_audit, indent=2), encoding="utf-8")

    return report


def format_report_table(report: dict[str, Any]) -> str:
    """Render a crisp console summary comparing baseline vs. preprocessed + Week 2 audit."""
    b = report["baseline"]
    p = report["preprocessed"]
    d = report["delta"]

    lines = [
        "=== Nebula Week 2 Evaluation Summary ===",
        f"Samples evaluated: {p['sample_count']}  (failures: baseline={b['pipeline_failures']}, preprocessed={p['pipeline_failures']})",
        "",
        f"{'Metric':<28} {'Baseline':>10} {'Preproc':>10} {'Delta':>10}",
        "-" * 60,
        f"{'Overall Field Accuracy':<28} {b['overall_field_accuracy']*100:>9.1f}% {p['overall_field_accuracy']*100:>9.1f}% {d['overall_field_accuracy']*100:>+9.1f}%",
        f"{'Exact Record Accuracy':<28} {b['exact_record_accuracy']*100:>9.1f}% {p['exact_record_accuracy']*100:>9.1f}% {d['exact_record_accuracy']*100:>+9.1f}%",
        f"{'Average Similarity':<28} {b['avg_similarity']*100:>9.1f}% {p['avg_similarity']*100:>9.1f}% {(p['avg_similarity']-b['avg_similarity'])*100:>+9.1f}%",
        "",
        "By Difficulty Tier (field accuracy):",
        f"{'Tier':<28} {'Baseline':>10} {'Preproc':>10} {'Delta':>10}",
        "-" * 60,
    ]
    for tier in sorted(set(b["by_tier"]) | set(p["by_tier"])):
        bt = b["by_tier"].get(tier, {}).get("field_accuracy", 0.0)
        pt = p["by_tier"].get(tier, {}).get("field_accuracy", 0.0)
        dt = d["by_tier"].get(tier, 0.0)
        lines.append(f"{tier:<28} {bt*100:>9.1f}% {pt*100:>9.1f}% {dt*100:>+9.1f}%")

    lines.extend(
        [
            "",
            "By Field (accuracy):",
            f"{'Field':<28} {'Baseline':>10} {'Preproc':>10} {'Delta':>10}",
            "-" * 60,
        ]
    )
    for field_name in CORE_FIELD_NAMES:
        bf = b["by_field"].get(field_name, {}).get("accuracy", 0.0)
        pf = p["by_field"].get(field_name, {}).get("accuracy", 0.0)
        df = d["by_field"].get(field_name, 0.0)
        lines.append(f"{field_name:<28} {bf*100:>9.1f}% {pf*100:>9.1f}% {df*100:>+9.1f}%")

    audit = report.get("week2_audit")
    if audit:
        vc = audit.get("validation_catch_rate", {})
        ic = audit.get("intra_conflict_catch_rate", {})
        cp = audit.get("cross_document_pairs", {})
        cal = audit.get("calibration", {})
        lines.extend(
            [
                "",
                "=== Week 2 Verification Audit ===",
                f"High-confidence wrong outputs (>= {audit['confidence_threshold']:.2f}): {audit['high_confidence_wrong_count']}",
                f"Calibration: avg_conf(correct)={cal.get('avg_confidence_correct', 0.0):.3f}, avg_conf(wrong)={cal.get('avg_confidence_wrong', 0.0):.3f}",
                f"Validation catch rate (expected FAILED): {vc.get('caught', 0)}/{vc.get('expected', 0)}",
                f"Intra/attempt conflict catch rate:       {ic.get('caught', 0)}/{ic.get('expected', 0)}",
                f"Cross-document conflict pairs caught:    {cp.get('caught', 0)}/{cp.get('total', 0)}",
            ]
        )

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate baseline vs. preprocessed Nebula pipeline.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH, help="Path to data/manifest.json")
    parser.add_argument(
        "--report",
        type=Path,
        default=REPORTS_DIR / "eval_summary.json",
        help="Where to write the JSON evaluation report",
    )
    parser.add_argument(
        "--save-preprocessed",
        action="store_true",
        help="Save cleaned debug artifacts under artifacts/preprocessed/",
    )
    args = parser.parse_args()

    report = evaluate_dataset(
        args.manifest,
        report_path=args.report,
        save_preprocessed=args.save_preprocessed,
    )
    print(format_report_table(report))
    print(f"\nSaved full JSON report to: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
