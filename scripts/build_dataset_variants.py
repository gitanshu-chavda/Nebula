"""Build clean, noisy, and difficult dataset variants from seed notices.

Takes real/seed notices placed in `data/raw/custom/` (PDF, PNG/JPG, or TXT),
keeps the originals completely untouched, creates realistic noisy & difficult
degradations, emits starter ground-truth JSON templates (never auto-filled from
the extractor!), and writes `data/manifest.json`.

Usage:
    python scripts/build_dataset_variants.py
    python scripts/build_dataset_variants.py --source-dir data/raw/custom --max-variants-per-tier 2
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import pymupdf
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    LABELS_DIR,
    MANIFEST_PATH,
    RAW_DATA_DIR,
    SUPPORTED_EXTENSIONS,
    classify_extension,
)
from src.preprocessing.image_cleaner import load_image_cv2, pil_or_bytes_to_cv2, rotate_image, save_image_cv2
from src.schemas import CORE_FIELD_NAMES


def _empty_label_template(sample_id: str, note: str) -> dict[str, Any]:
    fields: dict[str, Any] = {name: None for name in CORE_FIELD_NAMES}
    fields["action_items"] = []
    fields["venues"] = []
    fields["deadlines"] = []
    fields["all_dates"] = []
    fields["secondary_categories"] = []
    fields["reference_urls"] = []
    fields["document_language"] = "unknown"
    return {
        "_meta": {
            "sample_id": sample_id,
            "verified_by_human": False,
            "notes": note,
        },
        "fields": fields,
    }


def _apply_shadow_gradient(image: np.ndarray, strength: float = 0.45) -> np.ndarray:
    h, w = image.shape[:2]
    x = np.linspace(1.0, 1.0 - strength, w, dtype=np.float32)
    y = np.linspace(1.0, 1.0 - strength * 0.6, h, dtype=np.float32)
    grad = np.outer(y, x)
    if image.ndim == 3:
        grad = grad[:, :, None]
    out = np.clip(image.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    return out


def _apply_blur(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    return cv2.GaussianBlur(image, (ksize, ksize), 0)


def _apply_salt_pepper(image: np.ndarray, amount: float = 0.015, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    mask = rng.random(image.shape[:2])
    salt = mask < (amount / 2.0)
    pepper = (mask >= (amount / 2.0)) & (mask < amount)
    noisy[salt] = 255
    noisy[pepper] = 0
    return noisy


def _reduce_contrast(image: np.ndarray, alpha: float = 0.55, beta: float = 75.0) -> np.ndarray:
    return np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


def _save_jpeg_compressed(image: np.ndarray, out_path: Path, quality: int = 38) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError(f"Failed to JPEG-encode {out_path}")
    buf.tofile(str(out_path))
    return out_path


def _save_scanned_pdf(images: list[np.ndarray], out_path: Path) -> Path:
    """Wrap rasterized page image(s) inside an image-only PDF requiring OCR."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        for img in images:
            ok, encoded = cv2.imencode(".png", img)
            if not ok:
                raise ValueError(f"Failed to encode page image for {out_path}")
            h, w = img.shape[:2]
            page = doc.new_page(width=w * 72 / 180, height=h * 72 / 180)
            page.insert_image(page.rect, stream=encoded.tobytes())
        doc.save(str(out_path))
    finally:
        doc.close()
    return out_path


def _render_pdf_pages(pdf_path: Path, dpi: int = 180) -> list[np.ndarray]:
    doc = pymupdf.open(str(pdf_path))
    try:
        pages: list[np.ndarray] = []
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            pages.append(pil_or_bytes_to_cv2(pix.tobytes("png")))
        return pages
    finally:
        doc.close()


def _corrupt_text_mild(text: str) -> str:
    """Introduce realistic digital-copy noise (ligatures, extra spaces, hyphen wraps)."""
    out = text.replace("fi", "\ufb01").replace("fl", "\ufb02")
    out = out.replace(": ", "  :   ")
    lines = out.splitlines()
    mutated: list[str] = []
    for line in lines:
        words = line.split()
        if len(words) >= 6 and len(words[3]) >= 8 and words[3].isalpha():
            w = words[3]
            mid = len(w) // 2
            left = " ".join(words[:3] + [w[:mid] + "-"])
            right = " ".join([w[mid:]] + words[4:])
            mutated.append(left)
            mutated.append(right)
        else:
            mutated.append(line)
    return "\n".join(mutated)


def _write_label_if_absent(label_path: Path, sample_id: str, note: str) -> None:
    if label_path.exists():
        return
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text(
        json.dumps(_empty_label_template(sample_id, note), indent=2),
        encoding="utf-8",
    )


def _rel(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def build_variants(source_dir: Path, seed: int = 42) -> list[dict[str, Any]]:
    """Generate clean copies plus noisy & difficult variants from seed notices."""
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    sources = sorted(
        p for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not sources:
        raise ValueError(
            f"No supported notice files found in {source_dir}. "
            "Add .pdf, .txt, .png, or .jpg notices first."
        )

    clean_dir = RAW_DATA_DIR / "clean"
    noisy_dir = RAW_DATA_DIR / "noisy"
    difficult_dir = RAW_DATA_DIR / "difficult"
    for d in (
        clean_dir, noisy_dir, difficult_dir,
        LABELS_DIR / "clean", LABELS_DIR / "noisy", LABELS_DIR / "difficult",
    ):
        d.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, Any]] = []

    for idx, src in enumerate(sources):
        file_type = classify_extension(src)
        stem = src.stem

        # 1. Clean copy (preserves original untouched)
        clean_out = clean_dir / f"{stem}_clean{src.suffix.lower()}"
        shutil.copy2(src, clean_out)
        clean_id = f"{stem}_clean"
        clean_label = LABELS_DIR / "clean" / f"{clean_id}.json"
        _write_label_if_absent(clean_label, clean_id, f"Original seed notice from {src.name}")
        manifest_entries.append(
            {
                "id": clean_id,
                "tier": "clean",
                "seed_source": _rel(src),
                "input_path": _rel(clean_out),
                "label_path": _rel(clean_label),
                "noise_notes": "unmodified copy of seed notice",
            }
        )

        # 2. Format-specific noisy & difficult variants
        if file_type == "text":
            raw_text = src.read_text(encoding="utf-8", errors="replace")
            noisy_text = _corrupt_text_mild(raw_text)
            noisy_out = noisy_dir / f"{stem}_noisy_fmt.txt"
            noisy_out.write_text(noisy_text, encoding="utf-8")
            noisy_id = f"{stem}_noisy_fmt"
            noisy_label = LABELS_DIR / "noisy" / f"{noisy_id}.json"
            _write_label_if_absent(noisy_label, noisy_id, f"Ligatures/hyphen-wrap/spacing noise from {src.name}")
            manifest_entries.append(
                {
                    "id": noisy_id,
                    "tier": "noisy",
                    "seed_source": _rel(src),
                    "input_path": _rel(noisy_out),
                    "label_path": _rel(noisy_label),
                    "noise_notes": "ligatures, extra spacing, hyphenated line wraps",
                }
            )
            continue

        pages = _render_pdf_pages(src) if file_type == "pdf" else [load_image_cv2(src)]
        first_page = pages[0]
        angle = 4.5 if idx % 2 == 0 else -5.0

        # Noisy variant A: skew + mild shadow
        skewed = _apply_shadow_gradient(rotate_image(first_page, angle), strength=0.32)
        noisy_skew_out = noisy_dir / f"{stem}_noisy_skew.png"
        save_image_cv2(skewed, noisy_skew_out)
        skew_id = f"{stem}_noisy_skew"
        skew_label = LABELS_DIR / "noisy" / f"{skew_id}.json"
        _write_label_if_absent(skew_label, skew_id, f"Skew ({angle} deg) + mild shadow from {src.name}")
        manifest_entries.append(
            {
                "id": skew_id,
                "tier": "noisy",
                "seed_source": _rel(src),
                "input_path": _rel(noisy_skew_out),
                "label_path": _rel(skew_label),
                "noise_notes": f"rotated {angle} deg + mild shadow gradient",
            }
        )

        # Noisy variant B: blur + JPEG compression
        blurred = _apply_blur(first_page, ksize=3)
        noisy_blur_out = noisy_dir / f"{stem}_noisy_blur.jpg"
        _save_jpeg_compressed(blurred, noisy_blur_out, quality=38)
        blur_id = f"{stem}_noisy_blur"
        blur_label = LABELS_DIR / "noisy" / f"{blur_id}.json"
        _write_label_if_absent(blur_label, blur_id, f"Gaussian blur + JPEG compression from {src.name}")
        manifest_entries.append(
            {
                "id": blur_id,
                "tier": "noisy",
                "seed_source": _rel(src),
                "input_path": _rel(noisy_blur_out),
                "label_path": _rel(blur_label),
                "noise_notes": "mild Gaussian blur + JPEG quality=38",
            }
        )

        # Difficult variant: heavy skew + low contrast + salt-pepper noise inside scanned PDF
        hard_angle = 11.0 if idx % 2 == 0 else -10.5
        hard_pages = [
            _apply_salt_pepper(
                _reduce_contrast(
                    _apply_shadow_gradient(rotate_image(p, hard_angle), strength=0.48),
                    alpha=0.60,
                    beta=70.0,
                ),
                amount=0.012,
                seed=seed + idx + p_i,
            )
            for p_i, p in enumerate(pages)
        ]
        hard_out = difficult_dir / f"{stem}_difficult_scan.pdf"
        _save_scanned_pdf(hard_pages, hard_out)
        hard_id = f"{stem}_difficult_scan"
        hard_label = LABELS_DIR / "difficult" / f"{hard_id}.json"
        _write_label_if_absent(
            hard_label,
            hard_id,
            f"Scanned image-only PDF: {hard_angle} deg skew + shadow + low contrast + salt-pepper noise",
        )
        manifest_entries.append(
            {
                "id": hard_id,
                "tier": "difficult",
                "seed_source": _rel(src),
                "input_path": _rel(hard_out),
                "label_path": _rel(hard_label),
                "noise_notes": f"scanned image-only PDF ({hard_angle} deg skew, shadow, low contrast, noise)",
            }
        )

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps({"samples": manifest_entries}, indent=2), encoding="utf-8")
    return manifest_entries


def main() -> int:
    parser = argparse.ArgumentParser(description="Create clean/noisy/difficult variants from seed notices.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=RAW_DATA_DIR / "custom",
        help="Folder containing your seed notices (default: data/raw/custom)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for repeatable noise")
    args = parser.parse_args()

    entries = build_variants(args.source_dir, seed=args.seed)
    print(f"Generated {len(entries)} manifest entries -> {MANIFEST_PATH}")
    print("Next step: fill in & verify the expected fields in data/labels/<tier>/*.json, then run:")
    print("  .venv\\Scripts\\python.exe -m src.pipeline --eval")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
