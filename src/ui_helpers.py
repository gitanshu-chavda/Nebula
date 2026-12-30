"""Reusable, framework-light helpers for the Nebula Streamlit UI."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pymupdf
from pydantic import ValidationError

from src.config import MANIFEST_PATH, PROJECT_ROOT, classify_extension
from src.schemas import CORE_FIELD_NAMES, DeadlineItem, NoticeFields


def load_manifest_samples(manifest_path: Path = MANIFEST_PATH) -> list[dict[str, Any]]:
    """Load sample entries from data/manifest.json (empty list if missing)."""
    if not manifest_path.is_file():
        return []
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return list(payload.get("samples", []))


def resolve_project_path(raw_path: str) -> Path:
    """Resolve a manifest-relative path against PROJECT_ROOT."""
    path = Path(raw_path)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def render_document_preview(path: Path, *, max_pages: int = 2, dpi: int = 150) -> tuple[str, Any]:
    """Return ('image', list[bytes]) for PDFs/images, ('text', str) for TXT, or ('error', msg)."""
    if not path.is_file():
        return "error", f"File not found: {path}"

    kind = classify_extension(path)
    if kind == "text":
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="latin-1", errors="replace")
        return "text", text

    if kind == "image":
        return "image", [path.read_bytes()]

    if kind == "pdf":
        try:
            doc = pymupdf.open(str(path))
            try:
                images: list[bytes] = []
                for idx in range(min(len(doc), max_pages)):
                    pix = doc[idx].get_pixmap(dpi=dpi, alpha=False)
                    images.append(pix.tobytes("png"))
                return "image", images
            finally:
                doc.close()
        except Exception as exc:
            return "error", f"Could not render PDF preview: {exc}"

    return "error", f"Preview unavailable for unsupported extension '{path.suffix}'."


def confidence_tier(score: float, has_value: bool) -> str:
    """Map confidence score to UI badge tier: empty | high | medium | low."""
    if not has_value or score <= 0.0:
        return "empty"
    if score >= 0.80:
        return "high"
    if score >= 0.50:
        return "medium"
    return "low"


def format_field_value(value: Any) -> str:
    """Human-readable display formatting for structured NoticeFields values."""
    if value is None or value == "" or value == []:
        return "—"
    if isinstance(value, list):
        if not value:
            return "—"
        formatted: list[str] = []
        for item in value:
            if isinstance(item, dict) and "date" in item:
                label = f" ({item['label']})" if item.get("label") else ""
                formatted.append(f"{item['date']}{label}")
            elif isinstance(item, dict) and "label" in item and "amount" in item:
                formatted.append(f"{item['label']}: {item['amount']:g}")
            else:
                formatted.append(str(item))
        return " • ".join(formatted)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def parse_fee_items_text(raw: str) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Parse 'Label | amount' lines into validated FeeItem dicts."""
    items: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if "|" not in stripped:
            return [], f"Fee items line {line_no}: expected 'Label | amount'."
        label_part, amt_part = stripped.split("|", 1)
        label = label_part.strip()
        amt_str = amt_part.strip().replace(",", "").replace("₹", "").replace("Rs.", "").strip()
        if not label:
            return [], f"Fee items line {line_no}: label cannot be empty."
        try:
            amt = float(amt_str)
        except ValueError:
            return [], f"Fee items line {line_no}: '{amt_part.strip()}' is not a valid number."
        items.append({"label": label, "amount": amt, "raw_text": stripped})
    return items, None


def format_fee_items_text(fee_items: list[Any]) -> str:
    """Format fee item dicts/models as 'Label | amount' lines for editing."""
    lines: list[str] = []
    for entry in fee_items or []:
        if isinstance(entry, dict):
            label = str(entry.get("label", "")).strip()
            amount = entry.get("amount")
        else:
            label = str(getattr(entry, "label", "")).strip()
            amount = getattr(entry, "amount", None)
        if label and amount is not None:
            lines.append(f"{label} | {amount}")
    return "\n".join(lines)


def parse_lines_input(raw: str) -> list[str]:
    """Convert textarea lines into a stripped, de-empty list of strings."""
    return [line.strip() for line in raw.splitlines() if line.strip()]


def parse_deadlines_text(raw: str) -> tuple[list[dict[str, Optional[str]]], Optional[str]]:
    """Parse 'YYYY-MM-DD | label' lines into validated DeadlineItem dicts."""
    items: list[dict[str, Optional[str]]] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if "|" in stripped:
            date_part, label_part = stripped.split("|", 1)
            date_str = date_part.strip()
            label_str: Optional[str] = label_part.strip() or None
        else:
            date_str = stripped
            label_str = None
        try:
            datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            return [], f"Deadlines line {line_no}: '{date_str}' is not a valid YYYY-MM-DD date."
        items.append(DeadlineItem(date=date_str, label=label_str).model_dump())
    return items, None


def format_deadlines_text(deadlines: list[Any]) -> str:
    """Format deadline dicts/models as 'YYYY-MM-DD | label' lines for editing."""
    lines: list[str] = []
    for entry in deadlines or []:
        if isinstance(entry, dict):
            date_str = str(entry.get("date", "")).strip()
            label = entry.get("label")
        else:
            date_str = str(getattr(entry, "date", "")).strip()
            label = getattr(entry, "label", None)
        if date_str:
            lines.append(f"{date_str} | {label}" if label else date_str)
    return "\n".join(lines)


def load_label_file(label_path: Path) -> dict[str, Any]:
    """Load label JSON ensuring `_meta` and `fields` dicts always exist."""
    if not label_path.is_file():
        empty_fields: dict[str, Any] = {name: None for name in CORE_FIELD_NAMES}
        empty_fields["action_items"] = []
        empty_fields["venues"] = []
        empty_fields["deadlines"] = []
        empty_fields["all_dates"] = []
        empty_fields["secondary_categories"] = []
        empty_fields["reference_urls"] = []
        empty_fields["document_language"] = "unknown"
        empty_fields["fee_items"] = []
        empty_fields["total_fee"] = None
        return {"_meta": {"verified_by_human": False, "notes": ""}, "fields": empty_fields}

    raw = json.loads(label_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "fields" in raw and isinstance(raw["fields"], dict):
        meta = dict(raw.get("_meta", {}))
        fields = dict(raw["fields"])
    else:
        meta = {"verified_by_human": False, "notes": ""}
        fields = dict(raw) if isinstance(raw, dict) else {}

    meta.setdefault("verified_by_human", False)
    meta.setdefault("notes", "")
    return {"_meta": meta, "fields": fields}


def save_label_file(
    label_path: Path,
    meta: dict[str, Any],
    raw_fields: dict[str, Any],
) -> tuple[bool, str]:
    """Validate edited fields with Pydantic NoticeFields and write JSON safely."""
    for date_key in ("issue_date", "event_date", "deadline_date"):
        val = raw_fields.get(date_key)
        if val is not None and str(val).strip():
            try:
                datetime.strptime(str(val).strip(), "%Y-%m-%d")
            except ValueError:
                return False, f"{date_key}: '{val}' must be a valid ISO date (YYYY-MM-DD)."

    for d_val in raw_fields.get("all_dates", []):
        try:
            datetime.strptime(str(d_val).strip(), "%Y-%m-%d")
        except ValueError:
            return False, f"all_dates: '{d_val}' must be a valid ISO date (YYYY-MM-DD)."

    try:
        validated = NoticeFields.model_validate(raw_fields)
    except ValidationError as exc:
        msg = "; ".join(f"{'.'.join(str(p) for p in e.get('loc', ()))}: {e.get('msg')}" for e in exc.errors())
        return False, f"Schema validation failed: {msg}"

    payload = {
        "_meta": meta,
        "fields": validated.model_dump(),
    }
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return True, f"Saved verified label to {label_path.name}" if meta.get("verified_by_human") else f"Saved draft label to {label_path.name}"
