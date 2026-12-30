"""Text-specific preprocessing for digital PDFs, plain text, and OCR output."""

from __future__ import annotations

import re
import unicodedata

LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "ft",
        "\ufb06": "st",
        "\u00a0": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
        "\ufeff": "",
    }
)

# Rejoin word fragments split by a line-break hyphen, e.g. "examina-\ntion" -> "examination"
_HYPHEN_WRAP_RE = re.compile(r"(?<=[A-Za-z])-\s*\r?\n\s*(?=[a-z])")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([,.;:])")
_OCR_PIPE_EDGE_RE = re.compile(r"(^|\s)\|+(\w)")
_OCR_BULLET_RE = re.compile(r"(?m)^[ \t]*[•●▪◦◆■][ \t]*")


def clean_text(raw_text: str) -> str:
    """Normalize noisy notice text while preserving line structure and key tokens.

    Preserves dates, notice IDs, emails, and line boundaries needed by the regex
    field parser. Safe to call on already-clean text (idempotent).
    """
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(LIGATURE_MAP)
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _HYPHEN_WRAP_RE.sub("", text)

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        line = _OCR_BULLET_RE.sub("- ", line)
        line = _OCR_PIPE_EDGE_RE.sub(r"\1\2", line)
        line = _MULTI_SPACE_RE.sub(" ", line)
        line = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", line)
        cleaned_lines.append(line.strip())

    result = "\n".join(cleaned_lines)
    result = _MULTI_BLANK_LINES_RE.sub("\n\n", result)
    return result.strip()
