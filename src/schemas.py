"""Pydantic v2 schemas defining Nebula's structured notice output."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

NoticeCategory = Literal[
    "exam",
    "event",
    "deadline",
    "holiday",
    "academic",
    "corrigendum",
    "general",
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

CORE_FIELD_NAMES: tuple[str, ...] = (
    "notice_id",
    "title",
    "issuing_department",
    "issue_date",
    "event_date",
    "event_time",
    "venue",
    "deadline_date",
    "target_audience",
    "category",
    "references_notice_id",
    "contact_info",
    "action_items",
)


class NoticeFields(BaseModel):
    """Finalized 13-field structured schema for official notices and updates."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    notice_id: Optional[str] = None
    title: Optional[str] = None
    issuing_department: Optional[str] = None
    issue_date: Optional[str] = Field(default=None, description="ISO date YYYY-MM-DD")
    event_date: Optional[str] = Field(default=None, description="ISO date YYYY-MM-DD")
    event_time: Optional[str] = None
    venue: Optional[str] = None
    deadline_date: Optional[str] = Field(default=None, description="ISO date YYYY-MM-DD")
    target_audience: Optional[str] = None
    category: Optional[NoticeCategory] = None
    references_notice_id: Optional[str] = None
    contact_info: Optional[str] = None
    action_items: list[str] = Field(default_factory=list)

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

    @field_validator("action_items", mode="before")
    @classmethod
    def _clean_action_items(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        raise ValueError("action_items must be a list of strings")


class InputMetadata(BaseModel):
    """Provenance and processing metadata for a single pipeline execution."""

    file_path: str
    file_name: str
    file_type: str
    sha256: Optional[str] = None
    size_bytes: Optional[int] = None
    preprocessed: bool = False
    extraction_method: Optional[str] = None
    page_count: Optional[int] = None
    ocr_avg_confidence: Optional[float] = None
    preprocessed_artifact_paths: list[str] = Field(default_factory=list)


class ValidationReport(BaseModel):
    """Independent schema and domain-rule validation summary."""

    is_valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class PipelineError(BaseModel):
    """Structured error object returned when input cannot be processed."""

    code: str
    message: str


class PipelineResult(BaseModel):
    """Top-level JSON envelope returned by the Nebula Week 1 pipeline."""

    input_metadata: InputMetadata
    fields: NoticeFields = Field(default_factory=NoticeFields)
    field_confidence: dict[str, float] = Field(default_factory=dict)
    overall_confidence: float = 0.0
    validation: ValidationReport = Field(default_factory=lambda: ValidationReport(is_valid=False))
    status: Literal["ok", "error"] = "ok"
    error: Optional[PipelineError] = None
    raw_text_preview: Optional[str] = None
