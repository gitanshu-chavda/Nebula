"""Rule- and regex-based field parser for official notices with evidence & null reasons.

Confidence scoring is intentionally separated into `src/confidence/scorer.py` so each
stage can be tested independently.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from src.config import UNREADABLE_OCR_THRESHOLD
from src.extraction.evidence import find_evidence_for_date, find_evidence_for_span
from src.extraction.pdf_reader import PageTextPayload
from src.schemas import (
    CORE_FIELD_NAMES,
    DeadlineItem,
    DocumentLanguage,
    FeeItem,
    FieldEvidence,
    NoticeCategory,
    NoticeFields,
)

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
    re.compile(r"\b(\d{1,2})(?:st|nd|rd|th|[\"'\u00b0\u00ae\u2122*])?\s+([A-Za-z]{3,9}),?\s+(\d{4})\b"),
    re.compile(r"\b([A-Za-z]{3,9})\s+(\d{1,2})(?:st|nd|rd|th|[\"'\u00b0\u00ae\u2122*])?,?\s+(\d{4})\b"),
)

# Handles "Notice No: ACAD/2026/042", "No: Hostel Section/ 2325 /2026-27", "No.E/ 1870"
_NOTICE_ID_RE = re.compile(
    r"(?im)^[ \t]*(?:(?:notice|circular|memo|notification|letter|office\s+order)\s*(?:no\.?|number|id|#)\b|no\.?\b)"
    r"[ \t]*[:\-]?[ \t]*([A-Za-z][A-Za-z0-9 &]*?(?:/[ \t]*[A-Za-z0-9\-_.]+){1,4}|[A-Z0-9][A-Z0-9/\-_.]{3,40})"
)
_NOTICE_ID_LABEL_ONLY_RE = re.compile(
    r"(?im)^[ \t]*(?:(?:notice|circular|memo|notification|letter|office\s+order)\s*(?:no\.?|number|id|#)|no\.)[ \t]*[:\-]?[ \t]*(?:_+|\.\.\.+|\-*)?[ \t]*$"
)
_REF_ID_RE = re.compile(
    r"(?im)(?:corrigendum\s+to|in\s+continuation\s+of|supersedes?|amends?|vide\s+circular\s*(?:no\.?)?|ref(?:erence)?(?:\s+no\.?)?|earlier\s+notice)\s*"
    r"[:\-]?[ \t]*(?:notice\s*(?:no\.?)?\s*|circular\s*(?:no\.?)?\s*)?([A-Za-z0-9]+(?:\s*/\s*[A-Za-z0-9\-_.]+){1,4}|[A-Z0-9][A-Z0-9/\-_.]{3,40})"
)
_TITLE_LABEL_RE = re.compile(r"(?im)^[ \t]*(?:subject|sub|title|regarding)[ \t]*[:\-][ \t]*([^\n]+)$")
_TITLE_LABEL_ONLY_RE = re.compile(r"(?im)^[ \t]*(?:subject|sub|title|regarding)[ \t]*[:\-][ \t]*(?:_+|\.\.\.+)?[ \t]*$")
_INLINE_NOTICE_TITLE_RE = re.compile(r"(?im)^[ \t]*(?:notice|circular|corrigendum)[ \t]*[:\-][ \t]*([^\n]+)$")
_DEPT_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:issued\s+by|department|issuing\s+department|office\s+of|section|cell|from)[ \t]*[:\-][ \t]*([^\n]+)$"
)
_ISSUE_DATE_RE = re.compile(
    r"(?im)(?<!event\s)(?<!exam\s)(?<!examination\s)(?<!revised\s)(?<!new\s)(?<!last\s)(?<!due\s)(?<!scheduled\s)\b"
    r"(?:issue\s+date|date\s+of\s+issue|published\s+on|dated|date)[ \t]*[:\-][ \t]*([^\n]{1,40})"
)
_ISSUE_DATE_LABEL_ONLY_RE = re.compile(
    r"(?im)^[ \t]*(?:issue\s+date|date\s+of\s+issue|published\s+on|dated|date)[ \t]*[:\-]?[ \t]*(?:_+|\.\.\.+)?[ \t]*$"
)
_EVENT_DATE_RE = re.compile(
    r"(?im)(?:^|[ \t])(?:event\s+date|exam(?:ination)?\s+date|revised\s+date|new\s+date|scheduled\s+(?:date|on)|date\s+of\s+(?:event|exam(?:ination)?|viva))[ \t]*[:\-]?[ \t]*([^\n]{1,45})"
)
_EVENT_DATE_PROSE_RE = re.compile(
    r"(?i)(?:will\s+remain\s+closed\s+on|will\s+be\s+operated\s+from|will\s+be\s+available\s+from|"
    r"available\s+from|closed\s+during|arranged\s+[^.\n]{0,55}\bon|held\s+on|scheduled\s+for|rescheduled\s+to|"
    r"effective\s+from|resumed\s+on|commences?\s+on|starts?\s+on|monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"[ ,]+([^\n.]{6,45})"
)
_DEADLINE_RE = re.compile(
    r"(?im)(?:deadline(?:\s+date)?|last\s+date(?:\s+(?:to|for|of)\s+[^:\n]{1,40})?|due\s+date|submit\s+by|submission\s+deadline)[ \t]*(?:is|[:\-])?[ \t]*([^\n]{1,45})"
)
_DATE_RANGE_FINE_RE = re.compile(
    r"(?im)(?:from\s+)?(\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})\s+to\s+(\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})[ \t,|:;\-]*(without\s+fine|with\s+fine[^\n]{0,30})?"
)
_TIME_LABEL_RE = re.compile(r"(?im)(?:^|[ \t]{2,})(?:time|timings?|schedule\s+time|slot)[ \t]*[:\-][ \t]*([^\n]{4,40})")
_TIME_INLINE_RE = re.compile(
    r"\b(\d{1,2}[:.]\d{2}\s*(?:AM|PM|am|pm)?\s*(?:[-–]|to)\s*\d{1,2}[:.]\d{2}\s*(?:AM|PM|am|pm)|\d{1,2}[:.]\d{2}\s*(?:AM|PM|am|pm))\b"
)
_VENUE_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:venue|location|place|room(?:\s+no\.?)?|hall|revised\s+venue)[ \t]*[:\-][ \t]*([^\n]+)$"
)
_VENUE_LABEL_ONLY_RE = re.compile(
    r"(?im)^[ \t]*(?:venue|location|place|room(?:\s+no\.?)?|hall|revised\s+venue)\s*[:\-][ \t]*(?:_+|\.\.\.+)?[ \t]*$"
)
_BHAVAN_RE = re.compile(
    r"\b((?:Gajjar|Mother\s+Teresa|Sarabhai|Nehru|Swami\s+Vivekanand|Tagore|Bhabha|Atal\s+Bihari\s+Vajpayee)\s+Bhavan)\b",
    re.IGNORECASE,
)
_ROOM_TOKEN_RE = re.compile(
    r"\b([A-Z]{2,5}-\d{2,4}|HOD\s+Office\s+Room|Seminar\s+Hall(?:\s+[A-Z0-9]+)?|Main\s+Auditorium(?:\s*,?\s*Block\s+[A-Z])?|Main\s+Gate)\b",
    re.IGNORECASE,
)
_AUDIENCE_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:target\s+audience|audience|eligible(?:\s+students)?|participants?|kind\s+attention|for\s+students|for|to)\s*[:\-]\s*(.+)$"
)
_AUDIENCE_PROSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(all\s+(?:the\s+)?(?:ph\.?\s*d|b\.?\s*tech|m\.?\s*tech|m\.?\s*sc|mba|ug|pg|first|1st|2nd|3rd|4th)[^.\n]{5,90}(?:students|20\d{2}-\d{2}))"),
    re.compile(r"(?i)\b(all\s+(?:the\s+)?students\s+and\s+(?:the\s+)?(?:staff|employees|faculty))"),
    re.compile(r"(?i)\b(all\s+(?:the\s+)?students\s+of\s+[A-Za-z0-9 &.,()\-]{3,60})"),
    re.compile(r"(?i)\b(all\s+hostel\s+residents)\b"),
    re.compile(r"(?i)\b(hostel\s+residents)\b"),
)
_CONTACT_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:contact(?:\s+info|\s+details)?|for\s+queries|enquir(?:y|ies)|helpdesk)\s*[:\-]\s*(.+)$"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+91[\s\-]?)?[6-9]\d{4}[\s\-]?\d{5}\b|\b0\d{2,4}[\s\-]\d{6,8}\b")
_URL_RE = re.compile(r"https?://[^\s,);\]>\"']+")
_DEPT_HINT_RE = re.compile(
    r"\b(?:department\s+of\s+[A-Za-z &]+|hostel\s+section|examination\s+cell|academic\s+section|registrar|office\s+of\s+[A-Za-z &]+|council\s+of\s+wardens|placement\s+cell|training\s+(?:and|&)\s+placement)\b",
    re.IGNORECASE,
)
_ACTION_HEADER_RE = re.compile(
    r"(?im)^[ \t]*(?:action\s+items?|required\s+documents?|documents?\s+required|documents?\s+to\s+be\s+submitted[^:\n]*|general\s+instructions?|instructions?|checklist|students?\s+are\s+required\s+to)\s*[:\-]?[ \t]*(.*)$"
)
_LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-*•—–o]|\d+[.)]|[a-zA-Z][.)]|\([ivxIVX]+\))\s+(.+)$")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")

# Fee & numeric line-item extraction (optional, enables independent math sum validation)
_FEE_CURRENCY = r"(?:₹|Rs\.?|INR|₹\s*)"
_TOTAL_FEE_RE = re.compile(
    r"(?im)^[ \t]*(?:grand\s+total|total\s+fee(?:s)?|total\s+amount|net\s+payable|amount\s+payable|payable\s+amount|total)[ \t]*[:\-]?[ \t]*"
    r"(-?)[ \t]*(?:₹|Rs\.?|INR)?[ \t]*(-?\d[\d,]*(?:\.\d{1,2})?)(?:/-)?[ \t]*$"
)
_FEE_LINE_RE = re.compile(
    r"(?im)^[ \t]*([A-Za-z][A-Za-z0-9 &()/\-]{2,48}?)\s*(?:[:\-]|\s{2,})[ \t]*"
    r"(-?)[ \t]*(?:₹|Rs\.?|INR)[ \t]*(-?\d[\d,]*(?:\.\d{1,2})?)(?:/-)?[ \t]*$"
)
_FEE_KEYWORD_LINE_RE = re.compile(
    r"(?im)^[ \t]*([A-Za-z][A-Za-z0-9 &()/\-]{2,48}?(?:fee|fees|charge|charges|deposit|advance|dues|rent|fine|levy))\s*[:\-]\s*"
    r"(-?)[ \t]*(?:₹|Rs\.?|INR)?[ \t]*(-?\d[\d,]*(?:\.\d{1,2})?)(?:/-)?[ \t]*$"
)
_TOTAL_LABEL_ONLY_RE = re.compile(
    r"(?im)^[ \t]*(?:grand\s+total|total\s+fee(?:s)?|total\s+amount|net\s+payable|payable\s+amount|total)\s*[:\-][ \t]*(?:_+|\.\.\.+)?[ \t]*$"
)


@dataclass
class ParsedNoticeOutput:
    """Output of pure rule/regex parsing before confidence, validation, and conflicts."""

    fields: NoticeFields
    evidence: dict[str, FieldEvidence] = field(default_factory=dict)
    null_reasons: dict[str, str] = field(default_factory=dict)
    ambiguous_candidates: dict[str, list[dict[str, object]]] = field(default_factory=dict)
    raw_snippets: dict[str, str] = field(default_factory=dict)


def _safe_iso(year: int, month: int, day: int) -> Optional[str]:
    try:
        return datetime(year, month, day).strftime("%Y-%m-%d")
    except ValueError:
        return None


def _clean_notice_id(raw: str) -> str:
    cleaned = re.sub(r"\s*/\s*", "/", raw.strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(".,;: ")


def _parse_amount(sign_prefix: str, num_str: str) -> Optional[float]:
    raw_num = num_str.replace(",", "").strip()
    try:
        val = float(raw_num)
    except ValueError:
        return None
    if sign_prefix == "-" and val >= 0:
        val = -val
    return val


def parse_date_to_iso(text: str) -> Optional[str]:
    """Extract and normalize the first valid calendar date in `text` to YYYY-MM-DD."""
    if not text:
        return None
    dates = extract_all_dates_iso(text)
    return dates[0] if dates else None


def extract_all_dates_iso(text: str) -> list[str]:
    """Extract all valid calendar dates in text in order of appearance (unique)."""
    if not text:
        return []
    found: list[tuple[int, str]] = []

    for m in _DATE_PATTERNS[0].finditer(text):
        iso = _safe_iso(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if iso:
            found.append((m.start(), iso))

    for m in _DATE_PATTERNS[1].finditer(text):
        y = int(m.group(3))
        if y < 100:
            y += 2000
        iso = _safe_iso(y, int(m.group(2)), int(m.group(1)))
        if iso:
            found.append((m.start(), iso))

    for m in _DATE_PATTERNS[2].finditer(text):
        mon = _MONTH_MAP.get(m.group(2).lower())
        if mon:
            iso = _safe_iso(int(m.group(3)), mon, int(m.group(1)))
            if iso:
                found.append((m.start(), iso))

    for m in _DATE_PATTERNS[3].finditer(text):
        mon = _MONTH_MAP.get(m.group(1).lower())
        if mon:
            iso = _safe_iso(int(m.group(3)), mon, int(m.group(2)))
            if iso:
                found.append((m.start(), iso))

    found.sort(key=lambda pair: pair[0])
    unique: list[str] = []
    seen: set[str] = set()
    for _, iso in found:
        if iso not in seen:
            unique.append(iso)
            seen.add(iso)
    return unique


def _normalize_time(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw).strip().rstrip(".;")
    cleaned = re.sub(r"\bonwards\b", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"(\d{1,2})\.(\d{2})", r"\1:\2", cleaned)
    cleaned = re.sub(r"\b(am|pm)\b", lambda m: m.group(1).upper(), cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*(?:to|–|-)\s*", " - ", cleaned)
    return cleaned.strip(" -")


def _detect_language(text: str) -> DocumentLanguage:
    deva = len(_DEVANAGARI_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    if deva == 0 and latin == 0:
        return "unknown"
    if deva >= 20 and latin >= 20:
        return "hi+en"
    if deva >= 20 and latin < 20:
        return "hi"
    return "en"


def _looks_like_clean_title(line: str) -> bool:
    """Reject garbled OCR letterhead fragments (e.g., Devanagari misread as English)."""
    if len(line) < 5 or len(line) > 140:
        return False
    alpha_chars = sum(1 for ch in line if ch.isalpha())
    if alpha_chars / max(1, len(line)) < 0.60:
        return False
    words = re.findall(r"[A-Za-z]+", line)
    if len(words) < 2:
        return len(words) == 1 and words[0].lower() in {"circular", "notice", "corrigendum"}
    vowel_words = sum(1 for w in words if re.search(r"[aeiouAEIOU]", w) and len(w) >= 2)
    return (vowel_words / len(words)) >= 0.72 and sum(1 for w in words if len(w) >= 3) >= 2


def _strip_inline_trailing_metadata(line: str) -> str:
    return re.split(r"\s{2,}(?:date|dated|notice\s+no\.?|ref)\s*[:\-]", line, flags=re.IGNORECASE)[0].strip()


def _span_ocr_score(
    snippet: Optional[str],
    word_confidences: Optional[dict[str, float]],
    base_ocr_conf: Optional[float],
) -> Optional[float]:
    if base_ocr_conf is None:
        return None
    if not snippet or not word_confidences:
        return base_ocr_conf
    tokens = [t.lower().strip(".,;:()[]{}") for t in re.split(r"\s+", snippet) if t.strip()]
    matched = [word_confidences[t] for t in tokens if t in word_confidences]
    if matched:
        return sum(matched) / len(matched)
    return base_ocr_conf


def _extract_action_items(text: str) -> list[str]:
    expanded_lines: list[str] = []
    for raw_line in text.split("\n"):
        if re.search(r"(?:general\s+instructions?|instructions?)\s*:\s*1\.", raw_line, re.IGNORECASE):
            parts = re.split(r"(?<=[.:;])\s+(?=\d+[.)]\s)", raw_line)
            expanded_lines.extend(parts)
        else:
            expanded_lines.append(raw_line)

    items: list[str] = []
    in_section = False
    intro_lines_skipped = 0

    for line in expanded_lines:
        stripped = line.strip()
        header_match = _ACTION_HEADER_RE.match(stripped)
        if header_match:
            in_section = True
            intro_lines_skipped = 0
            remainder = header_match.group(1).strip()
            if remainder and not re.match(r"^(?:the\s+)?(?:following|below)\b", remainder, re.IGNORECASE):
                list_m = _LIST_ITEM_RE.match(remainder)
                items.append((list_m.group(1) if list_m else remainder).strip())
            continue

        if not in_section:
            continue
        if not stripped:
            if items:
                break
            continue
        if re.match(r"^(?:contact|venue|date|dated|issued\s+by|registrar|dean|chief\s+warden|warden|copy\s+to|for\s+queries|note\s*:|page\s+\d+)\b", stripped, re.IGNORECASE):
            break

        list_m = _LIST_ITEM_RE.match(stripped)
        if list_m:
            items.append(list_m.group(1).strip())
        elif items and len(stripped) < 120 and not stripped.endswith(":"):
            items[-1] = f"{items[-1]} {stripped}"
        elif not items and intro_lines_skipped < 2 and len(stripped) < 120:
            intro_lines_skipped += 1
        elif items:
            break

    deduped: list[str] = []
    seen: set[str] = set()
    for item in items:
        key = item.lower()
        if item and key not in seen:
            deduped.append(item)
            seen.add(key)
    return deduped


def _extract_deadlines(text: str, primary_deadline: Optional[str]) -> list[DeadlineItem]:
    entries: list[DeadlineItem] = []
    seen_dates: set[str] = set()

    for m in _DATE_RANGE_FINE_RE.finditer(text):
        end_iso = parse_date_to_iso(m.group(2))
        label = m.group(3).strip() if m.group(3) else None
        if end_iso and end_iso not in seen_dates and (label or "fine" in text.lower()):
            entries.append(DeadlineItem(date=end_iso, label=label))
            seen_dates.add(end_iso)

    if primary_deadline and primary_deadline not in seen_dates:
        entries.insert(0, DeadlineItem(date=primary_deadline, label="primary"))
        seen_dates.add(primary_deadline)

    entries.sort(key=lambda d: d.date)
    return entries


def _extract_venues(text: str, primary_venue: Optional[str]) -> list[str]:
    venues: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        v = val.strip().rstrip(".")
        key = v.lower()
        if v and key not in seen:
            venues.append(v)
            seen.add(key)

    if primary_venue:
        _add(primary_venue)

    for line in text.split("\n"):
        if re.search(r"\bwill\s+be\s+closed\b", line, re.IGNORECASE):
            continue
        for m in _BHAVAN_RE.finditer(line):
            _add(m.group(1))
        for m in _ROOM_TOKEN_RE.finditer(line):
            _add(m.group(1))

    return venues


def _extract_fees(
    pages: list[PageTextPayload],
) -> tuple[list[FeeItem], Optional[float], Optional[str], list[dict[str, object]], Optional[str]]:
    """Extract optional fee line items and explicit total_fee without guessing missing totals."""
    fee_items: list[FeeItem] = []
    seen_labels: set[str] = set()
    total_candidates: list[dict[str, object]] = []
    total_blank = False

    for page_payload in pages:
        for raw_line in page_payload.text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            if _TOTAL_LABEL_ONLY_RE.match(line):
                total_blank = True
                continue

            tm = _TOTAL_FEE_RE.match(line)
            if tm:
                amt = _parse_amount(tm.group(1), tm.group(2))
                if amt is not None:
                    total_candidates.append(
                        {"value": amt, "source_text": line, "page": page_payload.page}
                    )
                continue

            # Exclude total-like lines from individual fee items
            if re.match(r"^(?:grand\s+total|total\b|net\s+payable|payable\s+amount|amount\s+payable)", line, re.IGNORECASE):
                continue

            lm = _FEE_LINE_RE.match(line) or _FEE_KEYWORD_LINE_RE.match(line)
            if lm:
                label = re.sub(r"\s+", " ", lm.group(1)).strip(" -:,.")
                # Skip date-like or notice-header false positives
                if re.search(r"\b(?:date|notice|circular|phone|room|no\.?)\b", label, re.IGNORECASE):
                    continue
                amt = _parse_amount(lm.group(2), lm.group(3))
                if amt is None:
                    continue
                # Avoid duplicate label capture on the same line pattern
                key = f"{label.lower()}:{amt}"
                if key not in seen_labels:
                    fee_items.append(FeeItem(label=label, amount=amt, raw_text=line))
                    seen_labels.add(key)

    unique_totals = list({round(float(c["value"]), 2) for c in total_candidates})
    total_fee: Optional[float] = None
    total_snippet: Optional[str] = None
    total_null_reason: Optional[str] = None
    ambiguous_totals: list[dict[str, object]] = []

    if len(unique_totals) == 1:
        total_fee = float(total_candidates[0]["value"])
        total_snippet = str(total_candidates[0]["source_text"])
    elif len(unique_totals) > 1:
        # Conflicting explicit Total lines — do not guess!
        total_fee = None
        total_null_reason = "ambiguous"
        ambiguous_totals = total_candidates
    elif total_blank:
        total_null_reason = "blank_or_cutoff"

    return fee_items, total_fee, total_snippet, ambiguous_totals, total_null_reason


def _classify_categories(
    text: str,
    title: Optional[str],
    references_notice_id: Optional[str],
) -> tuple[NoticeCategory, list[NoticeCategory]]:
    combined = f"{title or ''}\n{text}".lower()
    matched: list[NoticeCategory] = []

    if any(kw in combined for kw in ("holiday", "will remain closed", "vacation", "festival leave")):
        matched.append("holiday")
    if any(kw in combined for kw in ("exam", "examination", "mid-sem", "end-sem", "viva", "practical test", "seating arrangement", "project examination")):
        matched.append("exam")
    if any(kw in combined for kw in ("deadline", "last date", "submission", "registration closes", "due date", "without fine")):
        matched.append("deadline")
    if any(kw in combined for kw in ("seminar", "workshop", "hackathon", "guest lecture", "convocation", "orientation", "symposium", "garlanding", "birth anniversary", "ceremony")):
        matched.append("event")
    if references_notice_id or any(
        kw in combined for kw in ("corrigendum", "addendum", "supersedes", "amended", "rescheduled", "revised notice", "revised project", "in continuation of")
    ):
        matched.append("corrigendum")
    if any(kw in combined for kw in ("timetable", "course", "semester", "attendance", "admission", "academic", "curriculum", "scholarship", "hostel fee", "tuition fee", "mess advance")):
        matched.append("academic")

    if not matched:
        return "general", []

    if "corrigendum" in matched and (
        "corrigendum" in (title or "").lower()
        or "corrigendum to" in combined
        or "supersedes" in combined
    ):
        primary: NoticeCategory = "corrigendum"
    else:
        non_corr = [c for c in matched if c != "corrigendum"]
        primary = non_corr[0] if non_corr else matched[0]

    secondary = [c for c in matched if c != primary]
    return primary, secondary


def _normalize_pages(text: str, pages: Optional[list[PageTextPayload]]) -> list[PageTextPayload]:
    if pages:
        return pages
    return [PageTextPayload(page=1, text=text, used_ocr=False)]


def parse_notice_full(
    text: str,
    *,
    pages: Optional[list[PageTextPayload]] = None,
    ocr_avg_confidence: Optional[float] = None,
    word_confidences: Optional[dict[str, float]] = None,
) -> ParsedNoticeOutput:
    """Parse NoticeFields (21 fields), per-field evidence, null reasons, and ambiguity candidates."""
    page_payloads = _normalize_pages(text, pages)
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]

    raw_values: dict[str, object] = {name: None for name in CORE_FIELD_NAMES}
    raw_values["action_items"] = []
    raw_values["venues"] = []
    raw_values["deadlines"] = []
    raw_values["all_dates"] = []
    raw_values["secondary_categories"] = []
    raw_values["reference_urls"] = []
    raw_values["document_language"] = "unknown"
    raw_values["fee_items"] = []
    raw_values["total_fee"] = None

    raw_snippets: dict[str, str] = {}
    null_reasons: dict[str, str] = {}
    ambiguous_candidates: dict[str, list[dict[str, object]]] = {}

    def _reject_if_unreadable(field_name: str, snippet: str) -> bool:
        score = _span_ocr_score(snippet, word_confidences, ocr_avg_confidence)
        if score is not None and score < UNREADABLE_OCR_THRESHOLD:
            null_reasons[field_name] = "unreadable_ocr"
            return True
        return False

    # Language detection
    raw_values["document_language"] = _detect_language(text)

    # All dates
    all_dates = extract_all_dates_iso(text)
    raw_values["all_dates"] = all_dates
    if all_dates:
        raw_snippets["all_dates"] = ", ".join(all_dates[:3])

    # URLs
    urls = list(dict.fromkeys(u.rstrip(".,;:") for u in _URL_RE.findall(text)))
    raw_values["reference_urls"] = urls
    if urls:
        raw_snippets["reference_urls"] = urls[0]

    # notice_id (detect blank labels & conflicting explicit IDs)
    _HEADER_STOPWORDS = {"date", "dated", "subject", "title", "venue", "from", "to", "ref", "time", "total"}
    notice_id_matches: list[dict[str, object]] = []
    for p in page_payloads:
        for nm in _NOTICE_ID_RE.finditer(p.text):
            cleaned_id = _clean_notice_id(nm.group(1))
            if (
                cleaned_id
                and cleaned_id.lower() not in _HEADER_STOPWORDS
                and not re.match(r"^(?:_+|null|n/?a)$", cleaned_id, re.IGNORECASE)
            ):
                notice_id_matches.append({"value": cleaned_id, "source_text": nm.group(0).strip(), "page": p.page})

    unique_ids = list({str(c["value"]).upper() for c in notice_id_matches})
    if len(unique_ids) == 1:
        cand = notice_id_matches[0]
        if not _reject_if_unreadable("notice_id", str(cand["source_text"])):
            raw_values["notice_id"] = cand["value"]
            raw_snippets["notice_id"] = str(cand["source_text"])
    elif len(unique_ids) > 1:
        ambiguous_candidates["notice_id"] = notice_id_matches
        null_reasons["notice_id"] = "ambiguous"
    elif _NOTICE_ID_LABEL_ONLY_RE.search(text):
        null_reasons["notice_id"] = "blank_or_cutoff"

    # references_notice_id (avoid self-match only when distinct)
    for ref_match in _REF_ID_RE.finditer(text):
        candidate = _clean_notice_id(ref_match.group(1))
        if candidate:
            if not _reject_if_unreadable("references_notice_id", ref_match.group(0).strip()):
                raw_values["references_notice_id"] = candidate
                raw_snippets["references_notice_id"] = ref_match.group(0).strip()
            break

    # issuing_department
    m = _DEPT_LABEL_RE.search(text)
    if m:
        raw_values["issuing_department"] = _strip_inline_trailing_metadata(m.group(1))
        raw_snippets["issuing_department"] = m.group(0).strip()
    else:
        for line in lines[:8]:
            hint = _DEPT_HINT_RE.search(line)
            if hint and not re.match(r"^(?:subject|notice\s+no|no\.?|ref|date)\b", line, re.IGNORECASE):
                raw_values["issuing_department"] = hint.group(0).strip(" -:,")
                raw_snippets["issuing_department"] = line
                break
        if not raw_values["issuing_department"]:
            reg_match = _DEPT_HINT_RE.search(text)
            if reg_match:
                raw_values["issuing_department"] = reg_match.group(0).strip(" -:,")
                raw_snippets["issuing_department"] = reg_match.group(0).strip()

    # title: explicit label (supports 1-line continuation), inline header, or clean heading
    m = _TITLE_LABEL_RE.search(text)
    if m:
        subj = m.group(1).strip()
        if subj and not re.match(r"^[_.\-]+$", subj):
            raw_values["title"] = subj
            raw_snippets["title"] = m.group(0).strip()
        else:
            null_reasons["title"] = "blank_or_cutoff"
    elif _TITLE_LABEL_ONLY_RE.search(text):
        null_reasons["title"] = "blank_or_cutoff"
    else:
        m_inline = _INLINE_NOTICE_TITLE_RE.search(text)
        if m_inline:
            raw_values["title"] = m_inline.group(1).strip()
            raw_snippets["title"] = m_inline.group(0).strip()
        else:
            start_idx = 0
            for idx, line in enumerate(lines[:10]):
                if re.search(r"\b(?:no\.?\s*[:\-]|date\s*[:\-]|hostel\s+section)\b", line, re.IGNORECASE):
                    start_idx = idx + 1
            for line in lines[start_idx : start_idx + 6]:
                if re.match(r"^(?:page\s+\d+|notice\s+no|no\.?|ref|date|dated|issued\s+by|department|sardar\s+vallabhbhai|an\s+institute|svnit)", line, re.IGNORECASE):
                    continue
                if raw_values["issuing_department"] and line.lower() == str(raw_values["issuing_department"]).lower():
                    continue
                stripped_hdr = line.upper().strip(":/ ")
                if stripped_hdr in {"NOTICE", "MEMO", "CORRIGENDUM", "NOTIFICATION", "HOSTEL SECTION"}:
                    continue
                if "CIRCULAR" in stripped_hdr and len(stripped_hdr) <= 22:
                    raw_values["title"] = "Circular"
                    raw_snippets["title"] = line
                    break
                if _looks_like_clean_title(line):
                    raw_values["title"] = line.strip()
                    raw_snippets["title"] = line
                    break

    # issue_date (distinguish blank_or_cutoff vs invalid_format vs unreadable)
    m = _ISSUE_DATE_RE.search(text)
    if m:
        raw_date_span = m.group(1).strip()
        if not raw_date_span or re.match(r"^[_.\-]+$", raw_date_span):
            null_reasons["issue_date"] = "blank_or_cutoff"
        else:
            iso = parse_date_to_iso(raw_date_span)
            if iso:
                if not _reject_if_unreadable("issue_date", m.group(0).strip()):
                    raw_values["issue_date"] = iso
                    raw_snippets["issue_date"] = m.group(0).strip()
            else:
                null_reasons["issue_date"] = "invalid_format"
    elif _ISSUE_DATE_LABEL_ONLY_RE.search(text):
        null_reasons["issue_date"] = "blank_or_cutoff"

    # event_date (explicit label first, detect multiple conflicting explicit Event Dates)
    event_matches: list[dict[str, object]] = []
    for p in page_payloads:
        for em in _EVENT_DATE_RE.finditer(p.text):
            iso = parse_date_to_iso(em.group(1))
            if iso:
                event_matches.append({"value": iso, "source_text": em.group(0).strip(), "page": p.page})

    unique_events = list({str(c["value"]) for c in event_matches})
    if len(unique_events) == 1:
        cand = event_matches[0]
        raw_values["event_date"] = cand["value"]
        raw_snippets["event_date"] = str(cand["source_text"])
    elif len(unique_events) > 1:
        ambiguous_candidates["event_date"] = event_matches
        null_reasons["event_date"] = "ambiguous"
    else:
        for prose_m in _EVENT_DATE_PROSE_RE.finditer(text):
            iso = parse_date_to_iso(prose_m.group(1))
            if iso and iso != raw_values["issue_date"]:
                raw_values["event_date"] = iso
                raw_snippets["event_date"] = prose_m.group(0).strip()
                break

    # deadline_date + deadlines list
    m = _DEADLINE_RE.search(text)
    if m:
        raw_dl = m.group(1).strip()
        if not raw_dl or re.match(r"^[_.\-]+$", raw_dl):
            null_reasons["deadline_date"] = "blank_or_cutoff"
        else:
            iso = parse_date_to_iso(raw_dl)
            if iso:
                raw_values["deadline_date"] = iso
                raw_snippets["deadline_date"] = m.group(0).strip()
            else:
                null_reasons["deadline_date"] = "invalid_format"

    deadlines = _extract_deadlines(
        text,
        raw_values["deadline_date"] if isinstance(raw_values["deadline_date"], str) else None,
    )
    raw_values["deadlines"] = deadlines
    if not raw_values["deadline_date"] and deadlines:
        raw_values["deadline_date"] = deadlines[0].date
        raw_snippets["deadline_date"] = deadlines[0].date
    if deadlines:
        raw_snippets["deadlines"] = deadlines[0].date

    # event_time
    m = _TIME_LABEL_RE.search(text)
    if m:
        raw_values["event_time"] = _normalize_time(m.group(1))
        raw_snippets["event_time"] = m.group(0).strip()
    else:
        inline_time = _TIME_INLINE_RE.search(text)
        if inline_time:
            raw_values["event_time"] = _normalize_time(inline_time.group(1))
            raw_snippets["event_time"] = inline_time.group(0).strip()

    # venue + venues list (flag multiple contradictory explicit Venue: lines)
    venue_matches: list[dict[str, object]] = []
    for p in page_payloads:
        for vm in _VENUE_LABEL_RE.finditer(p.text):
            val = vm.group(1).strip().rstrip(".")
            if val and not re.match(r"^[_.\-]+$", val):
                venue_matches.append({"value": val, "source_text": vm.group(0).strip(), "page": p.page})

    unique_venues = list({str(c["value"]).lower() for c in venue_matches})
    if len(unique_venues) == 1:
        cand = venue_matches[0]
        raw_values["venue"] = cand["value"]
        raw_snippets["venue"] = str(cand["source_text"])
    elif len(unique_venues) > 1:
        ambiguous_candidates["venue"] = venue_matches
        null_reasons["venue"] = "ambiguous"
    elif _VENUE_LABEL_ONLY_RE.search(text):
        null_reasons["venue"] = "blank_or_cutoff"

    venues = _extract_venues(
        text,
        raw_values["venue"] if isinstance(raw_values["venue"], str) else None,
    )
    raw_values["venues"] = venues
    if not raw_values["venue"] and venues and "venue" not in null_reasons:
        raw_values["venue"] = ", ".join(venues[:3])
        raw_snippets["venue"] = venues[0]
    if venues:
        raw_snippets["venues"] = venues[0]

    # target_audience
    m = _AUDIENCE_LABEL_RE.search(text)
    if m:
        raw_values["target_audience"] = m.group(1).strip().rstrip(".")
        raw_snippets["target_audience"] = m.group(0).strip()
    else:
        for pat in _AUDIENCE_PROSE_PATTERNS:
            pm = pat.search(text)
            if pm:
                raw_values["target_audience"] = re.sub(r"\s+", " ", pm.group(1)).strip(" .,:;")
                raw_snippets["target_audience"] = pm.group(0).strip()
                break

    # contact_info
    m = _CONTACT_LABEL_RE.search(text)
    if m:
        raw_values["contact_info"] = m.group(1).strip().rstrip(".")
        raw_snippets["contact_info"] = m.group(0).strip()
    else:
        emails = _EMAIL_RE.findall(text)
        phones = _PHONE_RE.findall(text)
        parts = list(dict.fromkeys(emails + phones))
        if parts:
            raw_values["contact_info"] = " | ".join(parts[:6])
            raw_snippets["contact_info"] = parts[0]

    # action_items
    action_items = _extract_action_items(text)
    raw_values["action_items"] = action_items
    if action_items:
        raw_snippets["action_items"] = action_items[0]

    # fee_items & total_fee (optional, never guessed)
    fee_items, total_fee, total_snippet, amb_totals, total_null_reason = _extract_fees(page_payloads)
    raw_values["fee_items"] = fee_items
    raw_values["total_fee"] = total_fee
    if fee_items and fee_items[0].raw_text:
        raw_snippets["fee_items"] = fee_items[0].raw_text
    if total_fee is not None and total_snippet:
        raw_snippets["total_fee"] = total_snippet
    if amb_totals:
        ambiguous_candidates["total_fee"] = amb_totals
    if total_null_reason:
        null_reasons["total_fee"] = total_null_reason

    # category + secondary_categories
    primary_cat, secondary_cats = _classify_categories(
        text,
        title=raw_values["title"] if isinstance(raw_values["title"], str) else None,
        references_notice_id=(
            raw_values["references_notice_id"]
            if isinstance(raw_values["references_notice_id"], str)
            else None
        ),
    )
    raw_values["category"] = primary_cat
    raw_values["secondary_categories"] = secondary_cats
    if raw_values["title"]:
        raw_snippets["category"] = raw_snippets.get("title", str(raw_values["title"]))

    fields = NoticeFields(**raw_values)

    # Build verbatim per-field evidence & default null reasons
    evidence: dict[str, FieldEvidence] = {}
    date_fields = {"issue_date", "event_date", "deadline_date"}
    for name in CORE_FIELD_NAMES:
        val = getattr(fields, name)
        is_empty = val is None or val == [] or val == ""
        if is_empty:
            if name not in null_reasons:
                null_reasons[name] = "not_present"
            evidence[name] = FieldEvidence(source_text=None, page=None)
            continue

        snippet = raw_snippets.get(name)
        if name in date_fields and isinstance(val, str):
            ev = find_evidence_for_date(page_payloads, snippet, val)
        elif name == "fee_items" and isinstance(val, list) and val:
            ev = find_evidence_for_span(page_payloads, val[0].raw_text or snippet)
        elif name == "total_fee":
            ev = find_evidence_for_span(page_payloads, snippet, fallback_query=str(int(val) if float(val).is_integer() else val))
        elif name == "document_language":
            ev = FieldEvidence(source_text=lines[0][:120] if lines else None, page=page_payloads[0].page if page_payloads else None)
        else:
            fallback = str(val) if isinstance(val, str) else None
            ev = find_evidence_for_span(page_payloads, snippet, fallback_query=fallback)
        evidence[name] = ev

    return ParsedNoticeOutput(
        fields=fields,
        evidence=evidence,
        null_reasons=null_reasons,
        ambiguous_candidates=ambiguous_candidates,
        raw_snippets=raw_snippets,
    )
