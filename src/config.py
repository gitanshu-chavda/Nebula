"""Central configuration for the Nebula Week 1 pipeline."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
LABELS_DIR = DATA_DIR / "labels"
MANIFEST_PATH = DATA_DIR / "manifest.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PREPROCESSED_ARTIFACTS_DIR = ARTIFACTS_DIR / "preprocessed"

TEXT_EXTENSIONS = frozenset({".txt"})
PDF_EXTENSIONS = frozenset({".pdf"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"})
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | PDF_EXTENSIONS | IMAGE_EXTENSIONS

OCR_DPI = int(os.getenv("OCR_DPI", "250"))
OCR_MIN_TEXT_CHARS = int(os.getenv("OCR_MIN_TEXT_CHARS", "40"))
OCR_LANG = os.getenv("OCR_LANG", "eng")

DEFAULT_WINDOWS_TESSERACT_PATHS = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)


def resolve_tesseract_cmd() -> Optional[str]:
    """Locate the Tesseract binary from env, PATH, or standard Windows install paths."""
    env_cmd = os.getenv("TESSERACT_CMD", "").strip()
    if env_cmd:
        candidate = Path(env_cmd)
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(env_cmd)
        if found:
            return found

    found_on_path = shutil.which("tesseract")
    if found_on_path:
        return found_on_path

    for path in DEFAULT_WINDOWS_TESSERACT_PATHS:
        if path.is_file():
            return str(path)

    return None


def classify_extension(path: Path) -> str:
    """Return canonical input type ('text', 'pdf', 'image', or 'unsupported')."""
    ext = path.suffix.lower()
    if ext in TEXT_EXTENSIONS:
        return "text"
    if ext in PDF_EXTENSIONS:
        return "pdf"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    return "unsupported"
