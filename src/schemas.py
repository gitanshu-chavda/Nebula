"""Pydantic v2 schemas defining Nebula's Week 2 structured notice & verification output."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import CONFIDENCE_FORMULA_DOC

NoticeCategory = Literal[
    "exam",
    "event",
    "deadline",
    "holiday",
    "academic",
    "corrigendum",
    "general",
]

DocumentLanguage = Literal["en", "hi", "hi+en", "unknown"]

ValidationStatus = Literal["PASSED", "FAILED", "WARNING"]

ConflictType = Literal["intra_document", "cross_attempt", "cross_document"]

NullReasonCode = Literal[
    "not_present",
    "ambiguous",
    "unreadable_ocr",
    "invalid_format",
    "blank_or_cutoff",
]

NOTICE_CATEGORIES: tuple[str, ...] = (
    "exam",
    "event",
    "deadline",
    "holiday",
    "academic",
    "corrigendum",
    "general",
)

REQUIRED_FIELD_NAMES: tuple[str, ...] = (
    "notice_id",
    "title",
    "issue_date",
)

CORE_FIELD_NAMES: tuple[str, ...] = (
    "notice_id",
    "title",
    "issuing_department",
    "issue_date",
    "event_date",
    "event_time",
    "venue",
    "venues",
    "deadline_date",
    "deadlines",
    "all_dates",
    "target_audience",
    "category",
    "secondary_categories",
    "references_notice_id",
    "contact_info",
    "reference_urls",
    "document_language",
    "action_items",
    "fee_items",
    "total_fee",
)


class DeadlineItem(BaseModel):
    """Structured deadline tier (e.g., regular vs. late-fine window)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    date: str = Field(description="ISO date YYYY-MM-DD")
    label: Optional[str] = None


class FeeItem(BaseModel):
    """Structured numeric fee line item for independent mathematical validation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    label: str
    amount: float
    raw_text: Optional[str] = None


class NoticeFields(BaseModel):
    """Structured 21-field schema for official notices (19 Week 1 fields + optional fees)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    notice_id: Optional[str] = None
    title: Optional[str] = None
    issuing_department: Optional[str] = None
    issue_date: Optional[str] = Field(default=None, description="ISO date YYYY-MM-DD")
    event_date: Optional[str] = Field(default=None, description="ISO date YYYY-MM-DD")
    event_time: Optional[str] = None
    venue: Optional[str] = None
    venues: list[str] = Field(default_factory=list)
    deadline_date: Optional[str] = Field(default=None, description="ISO date YYYY-MM-DD")
    deadlines: list[DeadlineItem] = Field(default_factory=list)
    all_dates: list[str] = Field(default_factory=list, description="All unique ISO dates mentioned in notice")
    target_audience: Optional[str] = None
    category: Optional[NoticeCategory] = None
    secondary_categories: list[NoticeCategory] = Field(default_factory=list)
    references_notice_id: Optional[str] = None
    contact_info: Optional[str] = None
    reference_urls: list[str] = Field(default_factory=list)
    document_language: DocumentLanguage = "unknown"
    action_items: list[str] = Field(default_factory=list)
    fee_items: list[FeeItem] = Field(default_factory=list)
    total_fee: Optional[float] = None

    @field_validator(
        "notice_id",
        "title",
        "issuing_department",
        "issue_date",
        "event_date",
        "event_time",
        "venue",
        "deadline_date",
        "target_audience",
        "references_notice_id",
        "contact_info",
        mode="before",
    )
    @classmethod
    def _empty_string_to_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        return value

    @field_validator("action_items", "venues", "all_dates", "reference_urls", mode="before")
    @classmethod
    def _clean_str_list(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            seen: set[str] = set()
            result: list[str] = []
            for item in value:
                s = str(item).strip()
                if s and s not in seen:
                    result.append(s)
                    seen.add(s)
            return result
        raise ValueError("Expected a list of strings")

    @field_validator("secondary_categories", mode="before")
    @classmethod
    def _clean_secondary_categories(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            seen: set[str] = set()
            out: list[str] = []
            for item in value:
                s = str(item).strip().lower()
                if s and s not in seen:
                    out.append(s)
                    seen.add(s)
            return out
        raise ValueError("secondary_categories must be a list")

    @field_validator("deadlines", "fee_items", mode="before")
    @classmethod
    def _clean_model_lists(cls, value: object) -> list[object]:
        if value is None:
            return []
        return list(value) if isinstance(value, list) else value


class FieldEvidence(BaseModel):
    """Verbatim source text and 1-indexed page supporting an extracted value."""

    source_text: Optional[str] = None
    page: Optional[int] = None


class SignalBreakdown(BaseModel):
    """Per-signal transparency for a field's confidence score."""

    ocr: float = 0.0
    format: float = 0.0
    agreement: float = 0.0
    quality: float = 0.0
    formula: str = CONFIDENCE_FORMULA_DOC
    is_uncertain: bool = False


class ConflictItem(BaseModel):
    """Detected disagreement between fields, passes, or documents with linked evidence."""

    type: ConflictType
    field: str
    message: str
    values: dict[str, Any] = Field(default_factory=dict)
    evidence: list[dict[str, Any]] = Field(default_factory=list)


class ImageQualityMetrics(BaseModel):
    """Measurable OpenCV image quality diagnostics for scanned/photo inputs."""

    blur_score: float = 0.0
    skew_deg: float = 0.0
    contrast_score: float = 0.0
    width_px: int = 0
    height_px: int = 0
    quality_score: float = 1.0
    flags: list[str] = Field(default_factory=list)


class InputMetadata(BaseModel):
    """Provenance and processing metadata for a single pipeline execution."""

    file_path: str
    file_name: str
    file_type: str
    sha256: Optional[str] = None
    size_bytes: Optional[int] = None
    preprocessed: bool = False
    extraction_method: Optional[str] = None
    baseline_extraction_method: Optional[str] = None
    multi_pass_enabled: bool = False
    page_count: Optional[int] = None
    ocr_avg_confidence: Optional[float] = None
    input_quality: Optional[ImageQualityMetrics] = None
    preprocessed_artifact_paths: list[str] = Field(default_factory=list)


class ValidationReport(BaseModel):
    """Independent rule-based validation summary (code only, never self-grading)."""

    status: ValidationStatus = "FAILED"
    failed_rules: list[str] = Field(default_factory=list)
    warning_rules: list[str] = Field(default_factory=list)
    passed_rules: list[str] = Field(default_factory=list)
    messages: dict[str, str] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """True when no hard validation rule failed."""
        return self.status != "FAILED"


class PipelineError(BaseModel):
    """Structured error object returned when input cannot be processed."""

    code: str
    message: str


class PipelineMetadata(BaseModel):
    """Operational and diagnostic metadata grouped cleanly under top-level `metadata`."""

    status: Literal["ok", "error"] = "ok"
    error: Optional[PipelineError] = None
    overall_confidence: float = 0.0
    null_reasons: dict[str, str] = Field(default_factory=dict)
    uncertain_fields: list[str] = Field(default_factory=list)
    confidence_details: dict[str, SignalBreakdown] = Field(default_factory=dict)
    input_metadata: InputMetadata
    raw_text_preview: Optional[str] = None


class PipelineResult(BaseModel):
    """Strict Week 2 JSON envelope: 5 core keys + grouped `metadata`."""

    fields: NoticeFields = Field(default_factory=NoticeFields)
    confidence: dict[str, float] = Field(default_factory=dict)
    validation: ValidationReport = Field(default_factory=ValidationReport)
    conflicts: list[ConflictItem] = Field(default_factory=list)
    evidence: dict[str, FieldEvidence] = Field(default_factory=dict)
    metadata: PipelineMetadata
