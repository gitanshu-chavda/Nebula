"""Rule- and regex-based field parser for official notices with confidence scores."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from src.schemas import CORE_FIELD_NAMES, NoticeFields

_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b"),
    re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\b"),
    re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9}),?\s+(\d{4})\b"),
    re.compile(r"\b([A-Za-z]{3,9})\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b"),
)

_NOTICE_ID_RE = re.compile(
    r"(?im)^[ \t]*(?:notice|circular|memo|notification|letter|office\s+order)\s*"
    r"(?:no\.?|number|id|#)?\s*[:\-]?\s*([A-Z0-9][A-Z0-9/\-_.]{3,40})\b"
)
_REF_ID_RE = re.compile(
    r"(?im)(?:corrigendum\s+to|in\s+continuation\s+of|supersedes?|amends?|ref(?:erence)?(?:\s+no\.?)?|earlier\s+notice)\s*"
    r"[:\-]?\s*(?:notice\s*(?:no\.?)?\s*)?([A-Z0-9][A-Z0-9/\-_.]{3,40})\b"
)
_TITLE_LABEL_RE = re.compile(r"(?im)^[ \t]*(?:subject|sub|title|regarding)\s*[:\-]\s*(.+)$")
_DEPT_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:issued\s+by|department|issuing\s+department|office\s+of|section|cell|from)\s*[:\-]\s*(.+)$"
)
_ISSUE_DATE_RE = re.compile(
    r"(?im)^[ \t]*(?:issue\s+date|date\s+of\s+issue|dated?|published\s+on)\s*[:\-]?\s*(.+)$"
)
_EVENT_DATE_RE = re.compile(
    r"(?im)^[ \t]*(?:event\s+date|exam\s+date|revised\s+date|new\s+date|scheduled\s+(?:date|on)|date\s+of\s+(?:event|exam(?:ination)?))\s*[:\-]?\s*(.+)$"
)
_DEADLINE_RE = re.compile(
    r"(?im)^[ \t]*(?:deadline(?:\s+date)?|last\s+date(?:\s+(?:to|for)\s+[^:\n]{1,35})?|due\s+date|submit\s+by|submission\s+deadline)\s*[:\-]?\s*(.+)$"
)
_TIME_LABEL_RE = re.compile(r"(?im)^[ \t]*(?:time|timings?|schedule\s+time|slot)\s*[:\-]\s*(.+)$")
_TIME_INLINE_RE = re.compile(
    r"\b(\d{1,2}[:.]\d{2}\s*(?:AM|PM|am|pm)?\s*(?:[-–]|to)\s*\d{1,2}[:.]\d{2}\s*(?:AM|PM|am|pm)|\d{1,2}[:.]\d{2}\s*(?:AM|PM|am|pm))\b"
)
_VENUE_LABEL_RE = re.compile(r"(?im)^[ \t]*(?:venue|location|place|room(?:\s+no\.?)?|hall|revised\s+venue)\s*[:\-]\s*(.+)$")
_AUDIENCE_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:target\s+audience|audience|eligible(?:\s+students)?|participants?|for\s+students|for|to)\s*[:\-]\s*(.+)$"
)
_CONTACT_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:contact(?:\s+info|\s+details)?|for\s+queries|enquir(?:y|ies)|helpdesk)\s*[:\-]\s*(.+)$"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+91[\s\-]?)?[6-9]\d{4}[\s\-]?\d{5}\b|\b0\d{2,4}[\s\-]\d{6,8}\b")
_DEPT_HINT_RE = re.compile(
    r"\b(?:department|section|cell|office|committee|dean|registrar|controller|academic|examination|hostel|placement|training|library|administration)\b",
    re.IGNORECASE,
)
_ACTION_HEADER_RE = re.compile(
    r"(?im)^[ \t]*(?:action\s+items?|required\s+documents?|documents?\s+required|instructions?|checklist|students?\s+are\s+required\s+to)\s*[:\-]?[ \t]*(.*)$"
)
_LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-*•]|\d+[.)]|[a-zA-Z][.)])\s+(.+)$")


def parse_date_to_iso(text: str) -> Optional[str]:
    """Extract and normalize the first valid calendar date in `text` to YYYY-MM-DD."""
    if not text:
        return None

    # Pattern 1: YYYY-MM-DD / YYYY/MM/DD
    match = _DATE_PATTERNS[0].search(text)
    if match:
        y, m, d = int(match.group(1)), int(match.group(2)), int(match.group(3))
        return _safe_iso(y, m, d)

    # Pattern 2: DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY
    match = _DATE_PATTERNS[1].search(text)
    if match:
        d, m, y = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if y < 100:
            y += 2000
        return _safe_iso(y, m, d)

    # Pattern 3: 18th December, 2026
    match = _DATE_PATTERNS[2].search(text)
    if match:
        d, mon_str, y = int(match.group(1)), match.group(2).lower(), int(match.group(3))
        m = _MONTH_MAP.get(mon_str)
        if m:
            return _safe_iso(y, m, d)

    # Pattern 4: December 18, 2026
    match = _DATE_PATTERNS[3].search(text)
    if match:
        mon_str, d, y = match.group(1).lower(), int(match.group(2)), int(match.group(3))
        m = _MONTH_MAP.get(mon_str)
        if m:
            return _safe_iso(y, m, d)

    return None


def _safe_iso(year: int, month: int, day: int) -> Optional[str]:
    try:
        return datetime(year, month, day).strftime("%Y-%m-%d")
    except ValueError:
        return None


def _normalize_time(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw).strip().rstrip(".;")
    cleaned = re.sub(r"(\d{1,2})\.(\d{2})", r"\1:\2", cleaned)
    cleaned = re.sub(r"\b(am|pm)\b", lambda m: m.group(1).upper(), cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*(?:to|–|-)\s*", " - ", cleaned)
    return cleaned


def _strip_inline_trailing_metadata(line: str) -> str:
    """Trim trailing 'Date: ...' fragments often glued to header lines in OCR."""
    return re.split(r"\s{2,}(?:date|dated|notice\s+no\.?|ref)\s*[:\-]", line, flags=re.IGNORECASE)[0].strip()


def _field_ocr_confidence(
    value: Optional[str],
    word_confidences: Optional[dict[str, float]],
    base_ocr_conf: Optional[float],
) -> float:
    """Estimate OCR reliability for an extracted field value."""
    if base_ocr_conf is None:
        return 1.0  # Digital/embedded text source
    if not value or not word_confidences:
        return max(0.2, min(0.99, base_ocr_conf))
    tokens = [t.lower().strip(".,;:()[]{}") for t in re.split(r"\s+", value) if t.strip()]
    matched = [word_confidences[t] for t in tokens if t in word_confidences]
    if matched:
        return sum(matched) / len(matched)
    return max(0.2, min(0.99, base_ocr_conf))


def _score(
    value: object,
    match_strength: float,
    source_quality: float,
) -> float:
    if value is None or value == [] or value == "":
        return 0.0
    return round(max(0.05, min(0.99, match_strength * source_quality)), 3)


def _extract_action_items(text: str) -> tuple[list[str], float]:
    lines = text.split("\n")
    items: list[str] = []
    in_section = False
    match_strength = 0.0

    for line in lines:
        stripped = line.strip()
        header_match = _ACTION_HEADER_RE.match(stripped)
        if header_match:
            in_section = True
            match_strength = 0.92
            inline_rest = header_match.group(1).strip()
            if inline_rest:
                for part in re.split(r"[;]", inline_rest):
                    part = part.strip(" -*•.")
                    if len(part) >= 3:
                        items.append(part)
            continue

        if in_section:
            if not stripped:
                if items:
                    break
                continue
            if re.match(r"^(?:contact|for\s+queries|issued\s+by|sd/-|signature|registrar|dean|head\s+of|note:)", stripped, re.IGNORECASE):
                break
            list_match = _LIST_ITEM_RE.match(stripped)
            if list_match:
                items.append(list_match.group(1).strip().rstrip("."))
            elif items and len(stripped) < 120 and ":" not in stripped[:20]:
                # Continuation of bullet item or unbulleted action line
                if re.match(r"^[a-z]", stripped):
                    items[-1] = f"{items[-1]} {stripped}".strip()
                else:
                    items.append(stripped.rstrip("."))
            elif not items and ":" not in stripped[:20]:
                items.append(stripped.rstrip("."))
            else:
                break

    # Deduplicate while preserving order
    deduped: list[str] = []
    seen: set[str] = set()
    for item in items:
        key = item.lower()
        if item and key not in seen:
            deduped.append(item)
            seen.add(key)
    return deduped, match_strength


def _classify_category(text: str, title: Optional[str], references_notice_id: Optional[str]) -> tuple[str, float]:
    combined = f"{title or ''}\n{text}".lower()
    if references_notice_id or any(
        kw in combined for kw in ("corrigendum", "addendum", "supersedes", "amended", "rescheduled", "revised notice", "in continuation of")
    ):
        return "corrigendum", 0.92
    if any(kw in combined for kw in ("holiday", "closed", "vacation", "festival leave")):
        return "holiday", 0.90
    if any(kw in combined for kw in ("exam", "examination", "mid-sem", "end-sem", "viva", "practical test", "seating arrangement")):
        return "exam", 0.90
    if any(kw in combined for kw in ("deadline", "last date", "submission", "registration closes", "due date")):
        return "deadline", 0.86
    if any(kw in combined for kw in ("seminar", "workshop", "hackathon", "guest lecture", "convocation", "orientation", "symposium", "event")):
        return "event", 0.86
    if any(kw in combined for kw in ("timetable", "course", "semester", "attendance", "registration", "academic", "curriculum", "scholarship")):
        return "academic", 0.80
    return "general", 0.55


def parse_notice_fields(
    text: str,
    *,
    ocr_avg_confidence: Optional[float] = None,
    word_confidences: Optional[dict[str, float]] = None,
) -> tuple[NoticeFields, dict[str, float]]:
    """Parse structured NoticeFields and per-field confidence scores from notice text."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    raw_values: dict[str, object] = {name: None for name in CORE_FIELD_NAMES}
    raw_values["action_items"] = []
    strengths: dict[str, float] = {name: 0.0 for name in CORE_FIELD_NAMES}

    # 1. notice_id
    m = _NOTICE_ID_RE.search(text)
    if m:
        raw_values["notice_id"] = m.group(1).strip(".,;:")
        strengths["notice_id"] = 0.95

    # 2. references_notice_id (avoid matching notice_id itself)
    for ref_match in _REF_ID_RE.finditer(text):
        candidate = ref_match.group(1).strip(".,;:")
        if candidate and candidate != raw_values["notice_id"]:
            raw_values["references_notice_id"] = candidate
            strengths["references_notice_id"] = 0.92
            break

    # 3. issuing_department
    m = _DEPT_LABEL_RE.search(text)
    if m:
        raw_values["issuing_department"] = _strip_inline_trailing_metadata(m.group(1))
        strengths["issuing_department"] = 0.92
    else:
        for line in lines[:5]:
            if _DEPT_HINT_RE.search(line) and not re.match(r"^(?:subject|notice\s+no|ref|date)\b", line, re.IGNORECASE):
                raw_values["issuing_department"] = line.strip(" -:")
                strengths["issuing_department"] = 0.72
                break

    # 4. title
    m = _TITLE_LABEL_RE.search(text)
    if m:
        raw_values["title"] = m.group(1).strip()
        strengths["title"] = 0.94
    else:
        for line in lines[:6]:
            if re.match(r"^(?:notice\s+no|ref|date|dated|issued\s+by|department|office\s+of)\b", line, re.IGNORECASE):
                continue
            if raw_values["issuing_department"] and line == raw_values["issuing_department"]:
                continue
            if line.upper() in {"NOTICE", "CIRCULAR", "MEMO", "CORRIGENDUM", "NOTIFICATION"}:
                continue
            if 5 <= len(line) <= 140:
                raw_values["title"] = line.strip()
                strengths["title"] = 0.65
                break

    # 5. issue_date
    m = _ISSUE_DATE_RE.search(text)
    if m:
        iso = parse_date_to_iso(m.group(1))
        if iso:
            raw_values["issue_date"] = iso
            strengths["issue_date"] = 0.95

    # 6. event_date
    m = _EVENT_DATE_RE.search(text)
    if m:
        iso = parse_date_to_iso(m.group(1))
        if iso:
            raw_values["event_date"] = iso
            strengths["event_date"] = 0.94

    # 7. deadline_date
    m = _DEADLINE_RE.search(text)
    if m:
        iso = parse_date_to_iso(m.group(1))
        if iso:
            raw_values["deadline_date"] = iso
            strengths["deadline_date"] = 0.94

    # 8. event_time
    m = _TIME_LABEL_RE.search(text)
    if m:
        raw_values["event_time"] = _normalize_time(m.group(1))
        strengths["event_time"] = 0.93
    else:
        inline_time = _TIME_INLINE_RE.search(text)
        if inline_time:
            raw_values["event_time"] = _normalize_time(inline_time.group(1))
            strengths["event_time"] = 0.72

    # 9. venue
    m = _VENUE_LABEL_RE.search(text)
    if m:
        raw_values["venue"] = m.group(1).strip().rstrip(".")
        strengths["venue"] = 0.93

    # 10. target_audience
    m = _AUDIENCE_LABEL_RE.search(text)
    if m:
        raw_values["target_audience"] = m.group(1).strip().rstrip(".")
        strengths["target_audience"] = 0.90

    # 11. contact_info
    m = _CONTACT_LABEL_RE.search(text)
    if m:
        raw_values["contact_info"] = m.group(1).strip().rstrip(".")
        strengths["contact_info"] = 0.93
    else:
        emails = _EMAIL_RE.findall(text)
        phones = _PHONE_RE.findall(text)
        parts = list(dict.fromkeys(emails + phones))
        if parts:
            raw_values["contact_info"] = " | ".join(parts)
            strengths["contact_info"] = 0.78

    # 12. action_items
    action_items, action_strength = _extract_action_items(text)
    raw_values["action_items"] = action_items
    strengths["action_items"] = action_strength if action_items else 0.0

    # 13. category
    category, cat_strength = _classify_category(
        text,
        title=raw_values["title"] if isinstance(raw_values["title"], str) else None,
        references_notice_id=(
            raw_values["references_notice_id"]
            if isinstance(raw_values["references_notice_id"], str)
            else None
        ),
    )
    raw_values["category"] = category
    strengths["category"] = cat_strength

    fields = NoticeFields(**raw_values)

    confidence: dict[str, float] = {}
    for name in CORE_FIELD_NAMES:
        val = getattr(fields, name)
        probe_text = " ".join(val) if isinstance(val, list) else (str(val) if val is not None else None)
        src_q = _field_ocr_confidence(probe_text, word_confidences, ocr_avg_confidence)
        confidence[name] = _score(val, strengths[name], src_q)

    return fields, confidence
