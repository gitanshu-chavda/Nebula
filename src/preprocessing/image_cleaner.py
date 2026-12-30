"""OpenCV image preprocessing for scanned notices and photographed documents."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.config import (
    QUALITY_BLUR_GOOD,
    QUALITY_BLUR_LOW,
    QUALITY_CONTRAST_GOOD,
    QUALITY_CONTRAST_LOW,
    QUALITY_GOOD_WIDTH,
    QUALITY_MIN_WIDTH,
    QUALITY_SKEW_MAX_DEG,
    QUALITY_SKEW_WARN_DEG,
)
from src.schemas import ImageQualityMetrics


@dataclass
class ImageCleanResult:
    """Processed image array plus diagnostic steps applied."""

    image: np.ndarray
    original_shape: tuple[int, ...]
    processed_shape: tuple[int, ...]
    skew_angle_deg: float
    upscaled: bool
    shadow_normalized: bool
    steps: list[str]


def load_image_cv2(path: Path) -> np.ndarray:
    """Load an image safely (supports Windows Unicode paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"Empty image file: {path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image file: {path}")
    return image


def save_image_cv2(image: np.ndarray, path: Path) -> Path:
    """Write an image safely (supports Windows Unicode paths)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"Failed to encode image as {ext}: {path}")
    encoded.tofile(str(path))
    return path


def _upscale_if_small(gray: np.ndarray, min_width: int = 1400, max_scale: float = 2.5) -> tuple[np.ndarray, bool]:
    height, width = gray.shape[:2]
    if width >= min_width or width == 0 or height == 0:
        return gray, False
    scale = min(min_width / float(width), max_scale)
    if scale <= 1.05:
        return gray, False
    resized = cv2.resize(
        gray,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    return resized, True


def _normalize_illumination(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Remove uneven shadows/gradients via Gaussian background division."""
    kernel_size = max(41, (min(gray.shape[:2]) // 16) | 1)
    kernel_size = min(kernel_size, 121)
    # Estimate smooth illumination field (use median-ish dilation first so text doesn't darken bg)
    dil_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    bg_est = cv2.dilate(gray, dil_k)
    background = cv2.GaussianBlur(bg_est, (kernel_size, kernel_size), 0)
    bg_std = float(np.std(background))
    # Only normalize when background lighting genuinely varies (e.g., phone photo shadows)
    if bg_std < 12.0:
        return gray, False
    background = np.clip(background, 1, 255).astype(np.float32)
    normalized = np.clip((gray.astype(np.float32) / background) * 245.0, 0, 255).astype(np.uint8)
    return normalized, True


def estimate_skew_angle(gray: np.ndarray, max_angle_deg: float = 20.0) -> float:
    """Estimate document skew angle (degrees) using rotated text-line bounding boxes.

    Positive return means rotate counter-clockwise by that angle to deskew.
    """
    if gray.size == 0:
        return 0.0

    # Binary inverse where text pixels are white
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Dilate horizontally so words merge into line blocks
    h, w = thresh.shape[:2]
    kx = max(15, w // 40)
    ky = max(2, h // 250)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    dilated = cv2.dilate(thresh, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles: list[float] = []
    weights: list[float] = []
    min_area = (h * w) * 0.0005

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        (_, _), (bw, bh), angle = cv2.minAreaRect(contour)
        if bw == 0 or bh == 0:
            continue
        # Convert OpenCV angle so text-line tilt lies near 0 deg
        if bw < bh:
            angle = angle + 90.0
        if angle > 45.0:
            angle -= 90.0
        if angle < -45.0:
            angle += 90.0
        if abs(angle) <= max_angle_deg:
            aspect = max(bw, bh) / max(1.0, min(bw, bh))
            if aspect >= 2.0:
                angles.append(angle)
                weights.append(area * aspect)

    if not angles:
        # Fallback to minAreaRect of all foreground points
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 200:
            return 0.0
        rect_angle = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))[-1]
        if rect_angle > 45.0:
            rect_angle -= 90.0
        elif rect_angle < -45.0:
            rect_angle += 90.0
        return float(rect_angle) if abs(rect_angle) <= max_angle_deg else 0.0

    # Weighted median is robust against outlier stamps/borders
    order = np.argsort(angles)
    sorted_angles = np.array(angles)[order]
    sorted_weights = np.array(weights)[order]
    cumulative = np.cumsum(sorted_weights)
    median_idx = int(np.searchsorted(cumulative, cumulative[-1] / 2.0))
    return float(sorted_angles[min(median_idx, len(sorted_angles) - 1)])


def rotate_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image around its center with white border padding (no text cropping)."""
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int(round((h * sin) + (w * cos)))
    new_h = int(round((h * cos) + (w * sin)))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    border_val = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def rotate_right_angle(image: np.ndarray, angle_cw_deg: int) -> np.ndarray:
    """Losslessly rotate an image clockwise by 90, 180, or 270 degrees."""
    norm = angle_cw_deg % 360
    if norm == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if norm == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if norm == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def _needs_denoising(gray: np.ndarray) -> bool:
    """Detect impulsive salt-and-pepper noise even on faded, low-contrast scans."""
    median = cv2.medianBlur(gray, 3)
    diff = cv2.absdiff(gray, median)
    # Relative threshold catches salt/pepper spikes even after contrast compression
    gray_std = float(np.std(gray))
    spike_thresh = max(35.0, min(95.0, 2.2 * gray_std))
    spike_ratio = float(np.mean(diff > spike_thresh))
    if spike_ratio > 0.008:
        return True
    # Also trigger for high-variance low-contrast grainy scans (extreme pixel outliers)
    p99 = float(np.percentile(diff, 99.2))
    return p99 > max(55.0, 2.5 * gray_std)


def clean_image(
    image: np.ndarray,
    *,
    enable_deskew: bool = True,
    enable_threshold: bool = True,
    min_width: int = 1400,
    deskew_threshold_deg: float = 0.7,
) -> ImageCleanResult:
    """Clean a notice image for Tesseract OCR without modifying the original input."""
    if image is None or image.size == 0:
        raise ValueError("Cannot preprocess an empty image.")

    original_shape = image.shape
    steps: list[str] = []

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        steps.append("grayscale")
    else:
        gray = image.copy()

    gray, upscaled = _upscale_if_small(gray, min_width=min_width)
    if upscaled:
        steps.append("upscale")

    gray, shadow_normalized = _normalize_illumination(gray)
    if shadow_normalized:
        steps.append("illumination_norm")

    # Mild contrast boost for faded scans
    if float(np.std(gray)) < 48.0:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        steps.append("clahe_contrast")

    if _needs_denoising(gray):
        gray = cv2.medianBlur(gray, 3)
        steps.append("median_denoise")
        # Gentle unsharp mask restores crisp digit strokes after median filtering
        blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
        gray = cv2.addWeighted(gray, 1.35, blur, -0.35, 0)
        steps.append("unsharp_mask")
    elif float(np.std(gray)) < 75.0:
        gray = cv2.bilateralFilter(gray, d=5, sigmaColor=25, sigmaSpace=25)
        steps.append("bilateral_denoise")

    angle_deg = 0.0
    if enable_deskew:
        estimated = estimate_skew_angle(gray)
        if abs(estimated) >= deskew_threshold_deg:
            gray = rotate_image(gray, estimated)
            angle_deg = estimated
            steps.append(f"deskew({estimated:.2f}deg)")

    processed = gray
    if enable_threshold:
        if shadow_normalized:
            processed = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                41,
                15,
            )
            steps.append("adaptive_threshold")
        else:
            _, processed = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            steps.append("otsu_threshold")

    return ImageCleanResult(
        image=processed,
        original_shape=original_shape,
        processed_shape=processed.shape,
        skew_angle_deg=round(angle_deg, 2),
        upscaled=upscaled,
        shadow_normalized=shadow_normalized,
        steps=steps,
    )


def pil_or_bytes_to_cv2(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes (e.g. from PyMuPDF page render) into OpenCV BGR array."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("Could not decode image bytes.")
    return decoded


def save_artifact(image: np.ndarray, output_dir: Path, stem: str, suffix: str = ".png") -> Optional[Path]:
    """Persist a preprocessed image artifact for mentor demo inspection."""
    output_path = output_dir / f"{stem}{suffix}"
    return save_image_cv2(image, output_path)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _linear_score(value: float, low: float, good: float) -> float:
    if good <= low:
        return 1.0
    return _clamp01((value - low) / (good - low))


def measure_image_quality(image: np.ndarray) -> ImageQualityMetrics:
    """Measure blur, skew, contrast, and resolution of an image using OpenCV."""
    if image is None or image.size == 0:
        return ImageQualityMetrics(quality_score=0.0, flags=["empty_image"])

    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    # 1. Sharpness via variance of Laplacian
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur_norm = _linear_score(blur_var, QUALITY_BLUR_LOW * 0.5, QUALITY_BLUR_GOOD)

    # 2. Absolute skew angle in degrees
    skew_abs = abs(float(estimate_skew_angle(gray)))
    if skew_abs <= QUALITY_SKEW_WARN_DEG:
        skew_norm = 1.0
    else:
        skew_norm = 1.0 - _linear_score(skew_abs, QUALITY_SKEW_WARN_DEG, QUALITY_SKEW_MAX_DEG)

    # 3. Contrast via grayscale standard deviation
    contrast_std = float(np.std(gray))
    contrast_norm = _linear_score(contrast_std, QUALITY_CONTRAST_LOW * 0.6, QUALITY_CONTRAST_GOOD)

    # 4. Horizontal resolution
    res_norm = _linear_score(float(w), float(QUALITY_MIN_WIDTH) * 0.5, float(QUALITY_GOOD_WIDTH))

    flags: list[str] = []
    if blur_var < QUALITY_BLUR_LOW:
        flags.append("blurry")
    if skew_abs >= QUALITY_SKEW_WARN_DEG:
        flags.append("skewed")
    if contrast_std < QUALITY_CONTRAST_LOW:
        flags.append("low_contrast")
    if w < QUALITY_MIN_WIDTH:
        flags.append("low_resolution")

    # Weighted quality score (blur and skew hurt OCR most)
    combined = (
        0.35 * blur_norm
        + 0.25 * skew_norm
        + 0.20 * contrast_norm
        + 0.20 * res_norm
    )
    return ImageQualityMetrics(
        blur_score=round(blur_var, 2),
        skew_deg=round(skew_abs, 2),
        contrast_score=round(contrast_std, 2),
        width_px=int(w),
        height_px=int(h),
        quality_score=round(_clamp01(combined), 4),
        flags=flags,
    )


def combine_image_quality(metrics_list: list[ImageQualityMetrics]) -> Optional[ImageQualityMetrics]:
    """Aggregate quality metrics across multiple scanned PDF pages (worst-weighted mean)."""
    if not metrics_list:
        return None
    if len(metrics_list) == 1:
        return metrics_list[0]
    n = len(metrics_list)
    flags = sorted({flag for m in metrics_list for flag in m.flags})
    avg_q = sum(m.quality_score for m in metrics_list) / n
    min_q = min(m.quality_score for m in metrics_list)
    return ImageQualityMetrics(
        blur_score=round(sum(m.blur_score for m in metrics_list) / n, 2),
        skew_deg=round(max(m.skew_deg for m in metrics_list), 2),
        contrast_score=round(sum(m.contrast_score for m in metrics_list) / n, 2),
        width_px=min(m.width_px for m in metrics_list),
        height_px=min(m.height_px for m in metrics_list),
        quality_score=round(0.6 * avg_q + 0.4 * min_q, 4),
        flags=flags,
    )
