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

DocumentLanguage = Literal["en", "hi", "hi+en", "unknown"]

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
)


class DeadlineItem(BaseModel):
    """Structured deadline tier (e.g., regular vs. late-fine window)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    date: str = Field(description="ISO date YYYY-MM-DD")
    label: Optional[str] = None


class NoticeFields(BaseModel):
    """Finalized 19-field structured schema for official notices and updates."""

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

    @field_validator("deadlines", mode="before")
    @classmethod
    def _clean_deadlines(cls, value: object) -> list[object]:
        if value is None:
            return []
        return list(value) if isinstance(value, list) else value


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
