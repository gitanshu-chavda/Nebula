"""Unit tests for intra-document, cross-attempt, and cross-document conflict detection."""

from __future__ import annotations

from src.conflicts.detector import (
    detect_cross_attempt_conflicts,
    detect_cross_document_conflicts,
    detect_intra_document_conflicts,
    group_related_documents,
)
from src.schemas import (
    FeeItem,
    FieldEvidence,
    InputMetadata,
    NoticeFields,
    PipelineMetadata,
    PipelineResult,
)
from src.validation.validator import validate_notice


def _make_result(name: str, fields: NoticeFields, evidence: dict[str, FieldEvidence]) -> PipelineResult:
    return PipelineResult(
        fields=fields,
        evidence=evidence,
        validation=validate_notice(fields),
        metadata=PipelineMetadata(
            status="ok",
            input_metadata=InputMetadata(file_path=name, file_name=name, file_type="pdf"),
        ),
    )


def test_intra_document_fee_mismatch_and_ambiguous_venue() -> None:
    fields = NoticeFields(
        notice_id="FEE/2026/01",
        title="Fee Notice",
        issue_date="2026-12-01",
        fee_items=[FeeItem(label="Tuition", amount=8000), FeeItem(label="Lab", amount=2000)],
        total_fee=9500,
    )
    val = validate_notice(fields)
    ev = {"total_fee": FieldEvidence(source_text="Total: Rs. 9,500", page=1)}
    amb = {
        "venue": [
            {"value": "Hall A", "source_text": "Venue: Hall A", "page": 1},
            {"value": "Hall B", "source_text": "Venue: Hall B", "page": 2},
        ]
    }
    conflicts = detect_intra_document_conflicts(fields, ev, val, ambiguous_candidates=amb)
    assert any(c.field == "total_fee" and "9,500" in c.message for c in conflicts)
    assert any(c.field == "venue" and "Hall A" in c.message and "Hall B" in c.message for c in conflicts)


def test_cross_attempt_preserves_both_values() -> None:
    base = NoticeFields(notice_id="2026-A14")
    prep = NoticeFields(notice_id="2026-A74")
    conflicts = detect_cross_attempt_conflicts(
        base,
        prep,
        {"notice_id": FieldEvidence(source_text="ID: 2026-A14", page=1)},
        {"notice_id": FieldEvidence(source_text="ID: 2026-A74", page=1)},
    )
    assert len(conflicts) == 1
    assert conflicts[0].type == "cross_attempt"
    assert conflicts[0].values == {"baseline": "2026-A14", "preprocessed": "2026-A74"}
    assert "2026-A14" in conflicts[0].message and "2026-A74" in conflicts[0].message


def test_cross_document_grouping_and_conflicts() -> None:
    doc_a = _make_result(
        "orig.pdf",
        NoticeFields(notice_id="EVT/2026/100", title="AI Safety Seminar", issue_date="2026-12-01", venue="Hall A", event_date="2026-12-20"),
        {"venue": FieldEvidence(source_text="Venue: Hall A", page=1)},
    )
    doc_b = _make_result(
        "corr.pdf",
        NoticeFields(notice_id="EVT/2026/105", references_notice_id="EVT/2026/100", title="Corrigendum - AI Safety Seminar", issue_date="2026-12-05", venue="Hall B", event_date="2026-12-22"),
        {"venue": FieldEvidence(source_text="Venue: Hall B", page=1)},
    )
    unrelated = _make_result(
        "holiday.pdf",
        NoticeFields(notice_id="HOL/2026/01", title="Winter Holiday", issue_date="2026-12-01", venue="Campus"),
        {},
    )
    groups = group_related_documents([doc_a, doc_b, unrelated])
    assert len(groups) == 2

    conflicts = detect_cross_document_conflicts([doc_a, doc_b, unrelated])
    fields_flagged = {c.field for c in conflicts}
    assert "venue" in fields_flagged
    assert "event_date" in fields_flagged
