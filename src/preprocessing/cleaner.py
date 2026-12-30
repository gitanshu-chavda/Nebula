"""Unified preprocessing router preserving original raw inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from src.preprocessing.image_cleaner import (
    ImageCleanResult,
    clean_image,
    load_image_cv2,
    save_image_cv2,
)
from src.preprocessing.text_cleaner import clean_text


def preprocess_text(raw_text: str, save_path: Optional[Path] = None) -> str:
    """Clean text input and optionally save a side-by-side debug copy."""
    cleaned = clean_text(raw_text)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(cleaned, encoding="utf-8")
    return cleaned


def preprocess_image_array(
    image: np.ndarray,
    save_path: Optional[Path] = None,
    *,
    enable_deskew: bool = True,
    enable_threshold: bool = True,
) -> ImageCleanResult:
    """Clean an in-memory OpenCV image and optionally save the processed artifact."""
    result = clean_image(
        image,
        enable_deskew=enable_deskew,
        enable_threshold=enable_threshold,
    )
    if save_path is not None:
        save_image_cv2(result.image, save_path)
    return result


def preprocess_image_file(
    image_path: Path,
    save_path: Optional[Path] = None,
    *,
    enable_deskew: bool = True,
    enable_threshold: bool = True,
) -> ImageCleanResult:
    """Load and clean an image file without altering the original file on disk."""
    image = load_image_cv2(image_path)
    return preprocess_image_array(
        image,
        save_path=save_path,
        enable_deskew=enable_deskew,
        enable_threshold=enable_threshold,
    )
