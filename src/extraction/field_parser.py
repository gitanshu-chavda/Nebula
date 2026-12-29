"""Rule- and regex-based field parser for official notices with confidence scores."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from src.schemas import CORE_FIELD_NAMES, DeadlineItem, DocumentLanguage, NoticeCategory, NoticeFields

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
# Word boundary after `no` avoids matching "November" or "Notification".
_NOTICE_ID_RE = re.compile(
    r"(?im)^[ \t]*(?:(?:notice|circular|memo|notification|letter|office\s+order)\s*(?:no\.?|number|id|#)\b|no\.?\b)"
    r"\s*[:\-]?\s*([A-Za-z][A-Za-z0-9 &]*?(?:/\s*[A-Za-z0-9\-_.]+){1,4}|[A-Z0-9][A-Z0-9/\-_.]{3,40})"
)
_REF_ID_RE = re.compile(
    r"(?im)(?:corrigendum\s+to|in\s+continuation\s+of|supersedes?|amends?|vide\s+circular\s*(?:no\.?)?|ref(?:erence)?(?:\s+no\.?)?|earlier\s+notice)\s*"
    r"[:\-]?\s*(?:notice\s*(?:no\.?)?\s*|circular\s*(?:no\.?)?\s*)?([A-Za-z0-9]+(?:\s*/\s*[A-Za-z0-9\-_.]+){1,4}|[A-Z0-9][A-Z0-9/\-_.]{3,40})"
)
_TITLE_LABEL_RE = re.compile(r"(?im)^[ \t]*(?:subject|sub|title|regarding)\s*[:\-]\s*(.+)$")
_INLINE_NOTICE_TITLE_RE = re.compile(r"(?im)^[ \t]*(?:notice|circular|corrigendum)\s*[:\-]\s*(.+)$")
_DEPT_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:issued\s+by|department|issuing\s+department|office\s+of|section|cell|from)\s*[:\-]\s*(.+)$"
)
_ISSUE_DATE_RE = re.compile(
    r"(?im)(?<!event\s)(?<!exam\s)(?<!examination\s)(?<!revised\s)(?<!new\s)(?<!last\s)(?<!due\s)(?<!scheduled\s)\b"
    r"(?:issue\s+date|date\s+of\s+issue|published\s+on|dated|date)\s*[:\-]\s*([^\n]{6,40})"
)
_EVENT_DATE_RE = re.compile(
    r"(?im)(?:^|[ \t])(?:event\s+date|exam(?:ination)?\s+date|revised\s+date|new\s+date|scheduled\s+(?:date|on)|date\s+of\s+(?:event|exam(?:ination)?))\s*[:\-]?\s*([^\n]{6,45})"
)
_EVENT_DATE_PROSE_RE = re.compile(
    r"(?i)(?:will\s+remain\s+closed\s+on|will\s+be\s+operated\s+from|will\s+be\s+available\s+from|"
    r"available\s+from|closed\s+during|arranged\s+[^.\n]{0,55}\bon|held\s+on|rescheduled\s+to|"
    r"effective\s+from|resumed\s+on|monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"[ ,]+([^\n.]{6,45})"
)
_DEADLINE_RE = re.compile(
    r"(?im)(?:deadline(?:\s+date)?|last\s+date(?:\s+(?:to|for|of)\s+[^:\n]{1,40})?|due\s+date|submit\s+by|submission\s+deadline)\s*(?:is|[:\-])?\s*([^\n]{6,45})"
)
_DATE_RANGE_FINE_RE = re.compile(
    r"(?im)(?:from\s+)?(\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})\s+to\s+(\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})[ \t,|:;\-]*(without\s+fine|with\s+fine[^\n]{0,30})?"
)
_TIME_LABEL_RE = re.compile(r"(?im)(?:^|[ \t]{2,})(?:time|timings?|schedule\s+time|slot)\s*[:\-]\s*([^\n]{4,40})")
_TIME_INLINE_RE = re.compile(
    r"\b(\d{1,2}[:.]\d{2}\s*(?:AM|PM|am|pm)?\s*(?:[-–]|to)\s*\d{1,2}[:.]\d{2}\s*(?:AM|PM|am|pm)|\d{1,2}[:.]\d{2}\s*(?:AM|PM|am|pm))\b"
)
_VENUE_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:venue|location|place|room(?:\s+no\.?)?|hall|revised\s+venue)\s*[:\-]\s*(.+)$"
)
_BHAVAN_RE = re.compile(
    r"\b((?:Gajjar|Mother\s+Teresa|Sarabhai|Nehru|Swami\s+Vivekanand|Tagore|Bhabha|Atal\s+Bihari\s+Vajpayee)\s+Bhavan)\b",
    re.IGNORECASE,
)
_ROOM_TOKEN_RE = re.compile(r"\b([A-Z]{2,5}-\d{2,4}|HOD\s+Office\s+Room|Seminar\s+Hall(?:\s+[A-Z0-9]+)?|Main\s+Auditorium(?:\s*,?\s*Block\s+[A-Z])?|Main\s+Gate)\b", re.IGNORECASE)
_AUDIENCE_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:target\s+audience|audience|eligible(?:\s+students)?|participants?|kind\s+attention|for\s+students|for|to)\s*[:\-]\s*(.+)$"
)
_AUDIENCE_PROSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(all\s+(?:the\s+)?(?:ph\.?\s*d|b\.?\s*tech|m\.?\s*tech|m\.?\s*sc|mba|ug|pg|first|1st|2nd|3rd|4th)[^.\n]{5,90}(?:students|20\d{2}-\d{2}))"),
    re.compile(r"(?i)\b(all\s+(?:the\s+)?students\s+and\s+(?:the\s+)?(?:staff|employees|faculty))"),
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
_LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-*•]|\d+[.)]|[a-zA-Z][.)]|\([ivxIVX]+\))\s+(.+)$")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _safe_iso(year: int, month: int, day: int) -> Optional[str]:
    try:
        return datetime(year, month, day).strftime("%Y-%m-%d")
    except ValueError:
        return None


def _clean_notice_id(raw: str) -> str:
    cleaned = re.sub(r"\s*/\s*", "/", raw.strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(".,;: ")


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


def _detect_language(text: str) -> tuple[DocumentLanguage, float]:
    deva = len(_DEVANAGARI_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    if deva == 0 and latin == 0:
        return "unknown", 0.0
    if deva >= 20 and latin >= 20:
        return "hi+en", 0.92
    if deva >= 20 and latin < 20:
        return "hi", 0.92
    return "en", 0.92


def _looks_like_clean_title(line: str) -> bool:
    """Reject garbled OCR letterhead fragments (e.g., Devanagari misread as English)."""
    if len(line) < 5 or len(line) > 140:
        return False
    # Reject lines heavy with punctuation/symbols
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


def _field_ocr_confidence(
    value: Optional[str],
    word_confidences: Optional[dict[str, float]],
    base_ocr_conf: Optional[float],
) -> float:
    if base_ocr_conf is None:
        return 1.0
    if not value or not word_confidences:
        return max(0.2, min(0.99, base_ocr_conf))
    tokens = [t.lower().strip(".,;:()[]{}") for t in re.split(r"\s+", value) if t.strip()]
    matched = [word_confidences[t] for t in tokens if t in word_confidences]
    if matched:
        return sum(matched) / len(matched)
    return max(0.2, min(0.99, base_ocr_conf))


def _score(value: object, match_strength: float, source_quality: float) -> float:
    if value is None or value == [] or value == "":
        return 0.0
    return round(max(0.05, min(0.99, match_strength * source_quality)), 3)


def _extract_action_items(text: str) -> tuple[list[str], float]:
    # Split inline numbered items often emitted on one line by PDF text extraction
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
    match_strength = 0.0

    for line in expanded_lines:
        stripped = line.strip()
        header_match = _ACTION_HEADER_RE.match(stripped)
        if header_match:
            in_section = True
            intro_lines_skipped = 0
            match_strength = 0.90
            inline_rest = header_match.group(1).strip()
            if inline_rest:
                inline_list = re.split(r"(?<=[.:;])\s+(?=\d+[.)]\s)|[;]", inline_rest)
                for part in inline_list:
                    part = re.sub(r"^\d+[.)]\s+", "", part).strip(" -*•.")
                    if len(part) >= 5:
                        items.append(part)
            continue

        if in_section:
            if not stripped:
                if items:
                    break
                continue
            if re.match(
                r"^(?:contact|for\s+queries|issued\s+by|copy\s+to|sd/-|signature|registrar|dean|hod\b|head\s+of|\(dr\.|ug\s+project)",
                stripped,
                re.IGNORECASE,
            ):
                break
            list_match = _LIST_ITEM_RE.match(stripped)
            if list_match:
                items.append(list_match.group(1).strip().rstrip("."))
            elif items and len(stripped) < 140 and re.match(r"^[a-z]", stripped):
                items[-1] = f"{items[-1]} {stripped}".strip()
            elif not items and intro_lines_skipped < 3:
                # Skip short prose lead-ins between the section header and numbered list
                intro_lines_skipped += 1
                continue
            else:
                break

    deduped: list[str] = []
    seen: set[str] = set()
    for item in items:
        key = item.lower()
        if item and key not in seen:
            deduped.append(item)
            seen.add(key)
    return deduped, match_strength


def _extract_deadlines(text: str, primary_deadline: Optional[str]) -> tuple[list[DeadlineItem], float]:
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
    return entries, (0.88 if entries else 0.0)


def _extract_venues(text: str, primary_venue: Optional[str]) -> tuple[list[str], float]:
    venues: list[str] = []
    seen: set[str] = set()

    def _add(val: str, strip_closed_line: bool = False) -> None:
        v = val.strip().rstrip(".")
        key = v.lower()
        if v and key not in seen and not strip_closed_line:
            venues.append(v)
            seen.add(key)

    if primary_venue:
        _add(primary_venue)

    for line in text.split("\n"):
        # Avoid falsely tagging "closed" hostel lines as active venues
        is_closed_line = bool(re.search(r"\bwill\s+be\s+closed\b", line, re.IGNORECASE))
        if is_closed_line:
            continue
        for m in _BHAVAN_RE.finditer(line):
            _add(m.group(1))
        for m in _ROOM_TOKEN_RE.finditer(line):
            _add(m.group(1))

    return venues, (0.86 if venues else 0.0)


def _classify_categories(
    text: str,
    title: Optional[str],
    references_notice_id: Optional[str],
) -> tuple[NoticeCategory, list[NoticeCategory], float]:
    combined = f"{title or ''}\n{text}".lower()
    matched: list[NoticeCategory] = []

    if any(kw in combined for kw in ("holiday", "will remain closed", "vacation", "festival leave")):
        matched.append("holiday")
    if any(kw in combined for kw in ("exam", "examination", "mid-sem", "end-sem", "viva", "practical test", "seating arrangement", "project examination")):
        matched.append("exam")
    if any(kw in combined for kw in ("deadline", "last date", "submission", "registration closes", "due date", "without fine")):
        matched.append("deadline")
    if any(kw in combined for kw in ("seminar", "workshop", "hackathon", "guest lecture", "convocation", "orientation", "symposium", "function", "garlanding", "birth anniversary", "ceremony")):
        matched.append("event")
    if references_notice_id or any(
        kw in combined for kw in ("corrigendum", "addendum", "supersedes", "amended", "rescheduled", "revised notice", "revised project", "in continuation of")
    ):
        matched.append("corrigendum")
    if any(kw in combined for kw in ("timetable", "course", "semester", "attendance", "admission", "academic", "curriculum", "scholarship", "hostel fee")):
        matched.append("academic")

    if not matched:
        return "general", [], 0.55

    # Prefer explicit corrigendum only when notice explicitly amends/supersedes another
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
    return primary, secondary, 0.90


def parse_notice_fields(
    text: str,
    *,
    ocr_avg_confidence: Optional[float] = None,
    word_confidences: Optional[dict[str, float]] = None,
) -> tuple[NoticeFields, dict[str, float]]:
    """Parse structured NoticeFields (19 fields) and per-field confidence scores."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    raw_values: dict[str, object] = {name: None for name in CORE_FIELD_NAMES}
    raw_values["action_items"] = []
    raw_values["venues"] = []
    raw_values["deadlines"] = []
    raw_values["all_dates"] = []
    raw_values["secondary_categories"] = []
    raw_values["reference_urls"] = []
    raw_values["document_language"] = "unknown"
    strengths: dict[str, float] = {name: 0.0 for name in CORE_FIELD_NAMES}

    # Language detection
    lang, lang_strength = _detect_language(text)
    raw_values["document_language"] = lang
    strengths["document_language"] = lang_strength

    # All dates
    all_dates = extract_all_dates_iso(text)
    raw_values["all_dates"] = all_dates
    strengths["all_dates"] = 0.90 if all_dates else 0.0

    # URLs
    urls = list(dict.fromkeys(u.rstrip(".,;:") for u in _URL_RE.findall(text)))
    raw_values["reference_urls"] = urls
    strengths["reference_urls"] = 0.95 if urls else 0.0

    # notice_id
    m = _NOTICE_ID_RE.search(text)
    if m:
        raw_values["notice_id"] = _clean_notice_id(m.group(1))
        strengths["notice_id"] = 0.92

    # references_notice_id (avoid self-match)
    for ref_match in _REF_ID_RE.finditer(text):
        candidate = _clean_notice_id(ref_match.group(1))
        if candidate and raw_values["notice_id"] and candidate.lower() == str(raw_values["notice_id"]).lower():
            continue
        if candidate:
            raw_values["references_notice_id"] = candidate
            strengths["references_notice_id"] = 0.90
            break

    # issuing_department
    m = _DEPT_LABEL_RE.search(text)
    if m:
        raw_values["issuing_department"] = _strip_inline_trailing_metadata(m.group(1))
        strengths["issuing_department"] = 0.92
    else:
        for line in lines[:8]:
            hint = _DEPT_HINT_RE.search(line)
            if hint and not re.match(r"^(?:subject|notice\s+no|no\.?|ref|date)\b", line, re.IGNORECASE):
                raw_values["issuing_department"] = hint.group(0).strip(" -:,")
                strengths["issuing_department"] = 0.78
                break
        if not raw_values["issuing_department"]:
            reg_match = _DEPT_HINT_RE.search(text)
            if reg_match:
                raw_values["issuing_department"] = reg_match.group(0).strip(" -:,")
                strengths["issuing_department"] = 0.65

    # title: prefer explicit label, else clean heading line AFTER the No./Date header row
    m = _TITLE_LABEL_RE.search(text)
    if m:
        raw_values["title"] = m.group(1).strip()
        strengths["title"] = 0.94
    else:
        m_inline = _INLINE_NOTICE_TITLE_RE.search(text)
        if m_inline:
            raw_values["title"] = m_inline.group(1).strip()
            strengths["title"] = 0.90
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
                    strengths["title"] = 0.78
                    break
                if _looks_like_clean_title(line):
                    raw_values["title"] = line.strip()
                    strengths["title"] = 0.74
                    break

    # issue_date
    m = _ISSUE_DATE_RE.search(text)
    if m:
        iso = parse_date_to_iso(m.group(1))
        if iso:
            raw_values["issue_date"] = iso
            strengths["issue_date"] = 0.95

    # event_date (explicit label first, else prose event/holiday/start phrases)
    m = _EVENT_DATE_RE.search(text)
    if m:
        iso = parse_date_to_iso(m.group(1))
        if iso:
            raw_values["event_date"] = iso
            strengths["event_date"] = 0.94
    else:
        for prose_m in _EVENT_DATE_PROSE_RE.finditer(text):
            iso = parse_date_to_iso(prose_m.group(1))
            if iso and iso != raw_values["issue_date"]:
                raw_values["event_date"] = iso
                strengths["event_date"] = 0.76
                break

    # deadline_date + deadlines list
    m = _DEADLINE_RE.search(text)
    if m:
        iso = parse_date_to_iso(m.group(1))
        if iso:
            raw_values["deadline_date"] = iso
            strengths["deadline_date"] = 0.92
    deadlines, deadline_list_strength = _extract_deadlines(
        text,
        raw_values["deadline_date"] if isinstance(raw_values["deadline_date"], str) else None,
    )
    raw_values["deadlines"] = deadlines
    strengths["deadlines"] = deadline_list_strength
    if not raw_values["deadline_date"] and deadlines:
        raw_values["deadline_date"] = deadlines[0].date
        strengths["deadline_date"] = 0.72

    # event_time
    m = _TIME_LABEL_RE.search(text)
    if m:
        raw_values["event_time"] = _normalize_time(m.group(1))
        strengths["event_time"] = 0.93
    else:
        inline_time = _TIME_INLINE_RE.search(text)
        if inline_time:
            raw_values["event_time"] = _normalize_time(inline_time.group(1))
            strengths["event_time"] = 0.74

    # venue + venues list
    m = _VENUE_LABEL_RE.search(text)
    if m:
        raw_values["venue"] = m.group(1).strip().rstrip(".")
        strengths["venue"] = 0.93
    venues, venues_strength = _extract_venues(
        text,
        raw_values["venue"] if isinstance(raw_values["venue"], str) else None,
    )
    raw_values["venues"] = venues
    strengths["venues"] = venues_strength
    if not raw_values["venue"] and venues:
        raw_values["venue"] = ", ".join(venues[:3])
        strengths["venue"] = 0.72

    # target_audience (explicit label first, else prose audience phrases)
    m = _AUDIENCE_LABEL_RE.search(text)
    if m:
        raw_values["target_audience"] = m.group(1).strip().rstrip(".")
        strengths["target_audience"] = 0.88
    else:
        for pat in _AUDIENCE_PROSE_PATTERNS:
            pm = pat.search(text)
            if pm:
                raw_values["target_audience"] = re.sub(r"\s+", " ", pm.group(1)).strip(" .,:;")
                strengths["target_audience"] = 0.76
                break

    # contact_info
    m = _CONTACT_LABEL_RE.search(text)
    if m:
        raw_values["contact_info"] = m.group(1).strip().rstrip(".")
        strengths["contact_info"] = 0.93
    else:
        emails = _EMAIL_RE.findall(text)
        phones = _PHONE_RE.findall(text)
        parts = list(dict.fromkeys(emails + phones))
        if parts:
            raw_values["contact_info"] = " | ".join(parts[:6])
            strengths["contact_info"] = 0.80

    # action_items
    action_items, action_strength = _extract_action_items(text)
    raw_values["action_items"] = action_items
    strengths["action_items"] = action_strength if action_items else 0.0

    # category + secondary_categories
    primary_cat, secondary_cats, cat_strength = _classify_categories(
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
    strengths["category"] = cat_strength
    strengths["secondary_categories"] = cat_strength if secondary_cats else 0.0

    fields = NoticeFields(**raw_values)

    confidence: dict[str, float] = {}
    for name in CORE_FIELD_NAMES:
        val = getattr(fields, name)
        if name == "deadlines":
            probe = " ".join(d.date for d in val) if val else None
        elif isinstance(val, list):
            probe = " ".join(str(x) for x in val) if val else None
        else:
            probe = str(val) if val is not None else None
        src_q = _field_ocr_confidence(probe, word_confidences, ocr_avg_confidence)
        confidence[name] = _score(val, strengths[name], src_q)

    return fields, confidence
