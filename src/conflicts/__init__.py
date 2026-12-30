"""Nebula Week 2 conflict detection package."""

from src.conflicts.detector import (
    detect_cross_attempt_conflicts,
    detect_cross_document_conflicts,
    detect_intra_document_conflicts,
    group_related_documents,
)

__all__ = [
    "detect_cross_attempt_conflicts",
    "detect_cross_document_conflicts",
    "detect_intra_document_conflicts",
    "group_related_documents",
]
