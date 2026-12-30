"""Conflict detection across fields (intra-document), passes (cross-attempt), and documents.

Every detected conflict preserves ALL conflicting values, explains the disagreement
in plain language, and links back to verbatim source text and page numbers.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Optional

from src.config import CROSS_DOC_TITLE_SIMILARITY
from src.schemas import ConflictItem, FieldEvidence, NoticeFields, PipelineResult, ValidationReport

_CROSS_ATTEMPT_FIELDS: tuple[str, ...] = (
    "notice_id",
    "references_notice_id",
    "issue_date",
    "event_date",
    "deadline_date",
    "event_time",
    "venue",
    "total_fee",
)

_CROSS_DOC_FIELDS: tuple[str, ...] = (
    "event_date",
    "event_time",
    "deadline_date",
    "venue",
    "total_fee",
    "target_audience",
)


def _norm_id(value: Optional[str]) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", "", value).upper().strip(".,;:")


def _norm_val(field_name: str, value: Any) -> str:
    if value is None or value == "" or value == []:
        return ""
    if field_name in {"notice_id", "references_notice_id"}:
        return _norm_id(str(value))
    if field_name == "total_fee":
        try:
            return f"{float(value):.2f}"
        except (TypeError, ValueError):
            return str(value)
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _ev_dict(source: str, ev: Optional[FieldEvidence], file_name: Optional[str] = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "source": source,
        "source_text": ev.source_text if ev else None,
        "page": ev.page if ev else None,
    }
    if file_name:
        out["file_name"] = file_name
    return out


def _fmt_num(val: float) -> str:
    return f"{int(val):,}" if float(val).is_integer() else f"{val:,.2f}"


def detect_intra_document_conflicts(
    fields: NoticeFields,
    evidence: dict[str, FieldEvidence],
    validation: ValidationReport,
    ambiguous_candidates: Optional[dict[str, list[dict[str, object]]]] = None,
) -> list[ConflictItem]:
    """Detect contradictions inside a single extracted notice."""
    conflicts: list[ConflictItem] = []

    # 1. Fee sum mismatch
    if "total_matches_fee_sum" in validation.failed_rules and fields.total_fee is not None:
        fee_sum = round(sum(item.amount for item in fields.fee_items), 2)
        ev_list = [_ev_dict("total_fee", evidence.get("total_fee"))]
        if evidence.get("fee_items"):
            ev_list.append(_ev_dict("fee_items", evidence.get("fee_items")))
        conflicts.append(
            ConflictItem(
                type="intra_document",
                field="total_fee",
                message=f"Total {_fmt_num(fields.total_fee)} does not match the sum of individual fees ({_fmt_num(fee_sum)}).",
                values={"total_fee": fields.total_fee, "computed_fee_sum": fee_sum},
                evidence=ev_list,
            )
        )

    # 2. Chronological contradictions
    if "issue_before_deadline" in validation.failed_rules:
        conflicts.append(
            ConflictItem(
                type="intra_document",
                field="deadline_date",
                message=f"Deadline date ({fields.deadline_date}) is earlier than issue date ({fields.issue_date}).",
                values={"issue_date": fields.issue_date, "deadline_date": fields.deadline_date},
                evidence=[
                    _ev_dict("issue_date", evidence.get("issue_date")),
                    _ev_dict("deadline_date", evidence.get("deadline_date")),
                ],
            )
        )

    if "issue_before_event" in validation.failed_rules:
        conflicts.append(
            ConflictItem(
                type="intra_document",
                field="event_date",
                message=f"Event date ({fields.event_date}) is earlier than issue date ({fields.issue_date}).",
                values={"issue_date": fields.issue_date, "event_date": fields.event_date},
                evidence=[
                    _ev_dict("issue_date", evidence.get("issue_date")),
                    _ev_dict("event_date", evidence.get("event_date")),
                ],
            )
        )

    if "deadline_before_event" in validation.warning_rules:
        conflicts.append(
            ConflictItem(
                type="intra_document",
                field="deadline_date",
                message=f"Deadline date ({fields.deadline_date}) is later than event date ({fields.event_date}).",
                values={"deadline_date": fields.deadline_date, "event_date": fields.event_date},
                evidence=[
                    _ev_dict("deadline_date", evidence.get("deadline_date")),
                    _ev_dict("event_date", evidence.get("event_date")),
                ],
            )
        )

    # 3. Self-reference contradiction
    if "no_self_reference" in validation.failed_rules:
        conflicts.append(
            ConflictItem(
                type="intra_document",
                field="references_notice_id",
                message=f"Notice references itself ({fields.notice_id}).",
                values={"notice_id": fields.notice_id, "references_notice_id": fields.references_notice_id},
                evidence=[
                    _ev_dict("notice_id", evidence.get("notice_id")),
                    _ev_dict("references_notice_id", evidence.get("references_notice_id")),
                ],
            )
        )

    # 4. Suspected year-typo outlier
    if "date_outlier_year_typo" in validation.warning_rules:
        conflicts.append(
            ConflictItem(
                type="intra_document",
                field="issue_date",
                message=validation.messages.get(
                    "date_outlier_year_typo",
                    f"issue_date ({fields.issue_date}) is far earlier than other notice dates.",
                ),
                values={"issue_date": fields.issue_date, "all_dates": fields.all_dates},
                evidence=[_ev_dict("issue_date", evidence.get("issue_date"))],
            )
        )

    # 5. Multiple contradictory explicit values inside the same document
    for field_name, cands in (ambiguous_candidates or {}).items():
        if len(cands) < 2:
            continue
        distinct_vals = list(dict.fromkeys(str(c["value"]) for c in cands))
        if len(distinct_vals) < 2:
            continue
        conflicts.append(
            ConflictItem(
                type="intra_document",
                field=field_name,
                message=f"Multiple conflicting values found for {field_name}: {' vs '.join(distinct_vals)}.",
                values={f"candidate_{i+1}": c["value"] for i, c in enumerate(cands)},
                evidence=[
                    {
                        "source": f"candidate_{i+1}",
                        "source_text": c.get("source_text"),
                        "page": c.get("page"),
                    }
                    for i, c in enumerate(cands)
                ],
            )
        )

    return conflicts


def detect_cross_attempt_conflicts(
    baseline_fields: Optional[NoticeFields],
    preprocessed_fields: NoticeFields,
    baseline_evidence: Optional[dict[str, FieldEvidence]],
    preprocessed_evidence: dict[str, FieldEvidence],
) -> list[ConflictItem]:
    """Compare baseline vs preprocessed extraction passes and preserve disagreements."""
    if baseline_fields is None:
        return []

    conflicts: list[ConflictItem] = []
    for name in _CROSS_ATTEMPT_FIELDS:
        base_val = getattr(baseline_fields, name)
        prep_val = getattr(preprocessed_fields, name)
        if base_val is None or prep_val is None:
            continue
        if _norm_val(name, base_val) != _norm_val(name, prep_val):
            conflicts.append(
                ConflictItem(
                    type="cross_attempt",
                    field=name,
                    message=f"{name} read as '{base_val}' (baseline) and '{prep_val}' (preprocessed).",
                    values={"baseline": base_val, "preprocessed": prep_val},
                    evidence=[
                        _ev_dict("baseline", (baseline_evidence or {}).get(name)),
                        _ev_dict("preprocessed", preprocessed_evidence.get(name)),
                    ],
                )
            )
    return conflicts


def _titles_related(title_a: Optional[str], title_b: Optional[str]) -> bool:
    if not title_a or not title_b:
        return False
    na = re.sub(r"\b(?:revised|corrigendum|updated|addendum|notice|circular)\b", "", title_a.lower())
    nb = re.sub(r"\b(?:revised|corrigendum|updated|addendum|notice|circular)\b", "", title_b.lower())
    na = re.sub(r"\s+", " ", na).strip()
    nb = re.sub(r"\s+", " ", nb).strip()
    if len(na) < 6 or len(nb) < 6:
        return False
    return difflib.SequenceMatcher(None, na, nb).ratio() >= CROSS_DOC_TITLE_SIMILARITY


def are_documents_related(doc_a: PipelineResult, doc_b: PipelineResult) -> tuple[bool, str]:
    """Determine if two notices refer to the same event/circular."""
    id_a = _norm_id(doc_a.fields.notice_id)
    id_b = _norm_id(doc_b.fields.notice_id)
    ref_a = _norm_id(doc_a.fields.references_notice_id)
    ref_b = _norm_id(doc_b.fields.references_notice_id)

    if ref_b and id_a and ref_b == id_a:
        return True, f"references_notice_id ({doc_b.fields.references_notice_id} -> {doc_a.fields.notice_id})"
    if ref_a and id_b and ref_a == id_b:
        return True, f"references_notice_id ({doc_a.fields.references_notice_id} -> {doc_b.fields.notice_id})"
    if id_a and id_b and id_a == id_b:
        return True, f"shared notice_id ({doc_a.fields.notice_id})"
    if _titles_related(doc_a.fields.title, doc_b.fields.title):
        return True, f"similar title ('{doc_a.fields.title}' ~ '{doc_b.fields.title}')"
    return False, ""


def group_related_documents(results: list[PipelineResult]) -> list[list[PipelineResult]]:
    """Cluster related notices via connected components on ID/reference/title links."""
    n = len(results)
    if n == 0:
        return []
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            related, _ = are_documents_related(results[i], results[j])
            if related:
                union(i, j)

    groups: dict[int, list[PipelineResult]] = {}
    for idx, res in enumerate(results):
        groups.setdefault(find(idx), []).append(res)
    return list(groups.values())


def detect_cross_document_conflicts(
    results: list[PipelineResult],
    *,
    force_compare_all: bool = False,
) -> list[ConflictItem]:
    """Compare related notices (or any pair when `force_compare_all=True`) for conflicts."""
    conflicts: list[ConflictItem] = []
    n = len(results)

    for i in range(n):
        for j in range(i + 1, n):
            doc_a, doc_b = results[i], results[j]
            if doc_a.metadata.status != "ok" or doc_b.metadata.status != "ok":
                continue

            related, reason = are_documents_related(doc_a, doc_b)
            if not force_compare_all and not related:
                continue

            name_a = doc_a.metadata.input_metadata.file_name
            name_b = doc_b.metadata.input_metadata.file_name
            link_note = f" [{reason}]" if reason else ""

            for field_name in _CROSS_DOC_FIELDS:
                val_a = getattr(doc_a.fields, field_name)
                val_b = getattr(doc_b.fields, field_name)
                if val_a is None or val_b is None:
                    continue
                if _norm_val(field_name, val_a) != _norm_val(field_name, val_b):
                    conflicts.append(
                        ConflictItem(
                            type="cross_document",
                            field=field_name,
                            message=(
                                f"{field_name} differs between {name_a} and {name_b}: "
                                f"'{val_a}' vs '{val_b}'{link_note}."
                            ),
                            values={name_a: val_a, name_b: val_b},
                            evidence=[
                                _ev_dict(name_a, doc_a.evidence.get(field_name), file_name=name_a),
                                _ev_dict(name_b, doc_b.evidence.get(field_name), file_name=name_b),
                            ],
                        )
                    )
    return conflicts
