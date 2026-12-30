"""Central configuration for the Nebula Week 2 pipeline."""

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

# Week 2: Confidence scoring formula weights (sum = 1.00)
CONFIDENCE_WEIGHT_OCR = 0.35
CONFIDENCE_WEIGHT_FORMAT = 0.20
CONFIDENCE_WEIGHT_AGREEMENT = 0.30
CONFIDENCE_WEIGHT_QUALITY = 0.15
CONFIDENCE_FORMULA_DOC = (
    "0.35 * ocr_confidence + 0.20 * format_match "
    "+ 0.30 * multi_pass_agreement + 0.15 * input_quality"
)

UNCERTAIN_CONFIDENCE_THRESHOLD = float(os.getenv("UNCERTAIN_CONFIDENCE_THRESHOLD", "0.70"))
MULTIPASS_FUZZY_THRESHOLD = float(os.getenv("MULTIPASS_FUZZY_THRESHOLD", "0.85"))
CROSS_DOC_TITLE_SIMILARITY = float(os.getenv("CROSS_DOC_TITLE_SIMILARITY", "0.72"))

# Week 2: OpenCV input quality thresholds
QUALITY_BLUR_LOW = 60.0       # Laplacian variance below this is heavily blurred
QUALITY_BLUR_GOOD = 250.0     # Laplacian variance at/above this is crisp
QUALITY_SKEW_WARN_DEG = 3.0   # Skew >= 3 deg lowers quality
QUALITY_SKEW_MAX_DEG = 15.0   # Skew >= 15 deg hits floor
QUALITY_CONTRAST_LOW = 25.0   # Grayscale std dev below this is faded/low-contrast
QUALITY_CONTRAST_GOOD = 55.0  # Grayscale std dev at/above this has healthy contrast
QUALITY_MIN_WIDTH = 900       # Below this width is low-res for OCR
QUALITY_GOOD_WIDTH = 1600     # At/above this width is good resolution

# Week 2: Low-OCR abstention cutoff (when candidate span is unreadable)
UNREADABLE_OCR_THRESHOLD = 0.32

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
