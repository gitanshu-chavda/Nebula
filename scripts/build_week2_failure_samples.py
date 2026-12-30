"""Generate privacy-safe synthetic Week 2 failure & conflict-pair samples.

Appends 12 synthetic notices (tiers: `validation_failure`, `conflict_pair`, `noisy_synthetic`)
to `data/manifest.json` while leaving the 24 existing real SVNIT samples completely untouched.
Safe to re-run (idempotent).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
LABELS_DIR = DATA_DIR / "labels"
MANIFEST_PATH = DATA_DIR / "manifest.json"
SYNTHETIC_PREFIX = "w2_syn_"


def _write_pdf(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 72
    for line in body.strip().splitlines():
        page.insert_text((60, y), line, fontsize=11, fontname="helv")
        y += 18
    doc.save(str(path))
    doc.close()


def _write_blurred_skewed_png(path: Path, body: str, *, blur_ksize: int = 7, angle_deg: float = 7.5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 72
    for line in body.strip().splitlines():
        page.insert_text((60, y), line, fontsize=12, fontname="helv")
        y += 20
    pix = page.get_pixmap(dpi=160, alpha=False)
    doc.close()

    arr = np.frombuffer(pix.tobytes("png"), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    # Apply skew
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    skewed = cv2.warpAffine(img, mat, (w, h), borderValue=(255, 255, 255))
    # Apply blur + low contrast
    blurred = cv2.GaussianBlur(skewed, (blur_ksize, blur_ksize), 1.8)
    faded = np.clip(blurred.astype(np.float32) * 0.72 + 52.0, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".png", faded)
    if not ok:
        raise RuntimeError(f"Failed encoding PNG: {path}")
    enc.tofile(str(path))


def _base_fields(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "notice_id": None,
        "title": None,
        "issuing_department": None,
        "issue_date": None,
        "event_date": None,
        "event_time": None,
        "venue": None,
        "venues": [],
        "deadline_date": None,
        "deadlines": [],
        "all_dates": [],
        "target_audience": None,
        "category": "general",
        "secondary_categories": [],
        "references_notice_id": None,
        "contact_info": None,
        "reference_urls": [],
        "document_language": "en",
        "action_items": [],
        "fee_items": [],
        "total_fee": None,
    }
    base.update(overrides)
    return base


def _specs() -> list[dict[str, Any]]:
    return [
        {
            "id": f"{SYNTHETIC_PREFIX}01_fee_valid_control",
            "tier": "validation_failure",
            "ext": ".pdf",
            "notes": "Clean synthetic control fee notice where sum matches total (10,000).",
            "text": (
                "Hostel Section\n"
                "Notice No: SYN/FEE/2026/01\n"
                "Date: 2026-12-01\n"
                "Subject: Semester Hostel Fee Schedule\n"
                "For: B.Tech 2nd Year Students\n"
                "Tuition Fee: Rs. 8,000\n"
                "Lab Fee: Rs. 1,000\n"
                "Library Fee: Rs. 1,000\n"
                "Total: Rs. 10,000\n"
                "Last Date: 2026-12-20\n"
                "Contact: hostel@demo-univ.edu\n"
            ),
            "fields": _base_fields(
                notice_id="SYN/FEE/2026/01",
                title="Semester Hostel Fee Schedule",
                issuing_department="Hostel Section",
                issue_date="2026-12-01",
                deadline_date="2026-12-20",
                deadlines=[{"date": "2026-12-20", "label": "primary"}],
                all_dates=["2026-12-01", "2026-12-20"],
                target_audience="B.Tech 2nd Year Students",
                category="deadline",
                secondary_categories=["academic"],
                contact_info="hostel@demo-univ.edu",
                fee_items=[
                    {"label": "Tuition Fee", "amount": 8000.0, "raw_text": "Tuition Fee: Rs. 8,000"},
                    {"label": "Lab Fee", "amount": 1000.0, "raw_text": "Lab Fee: Rs. 1,000"},
                    {"label": "Library Fee", "amount": 1000.0, "raw_text": "Library Fee: Rs. 1,000"},
                ],
                total_fee=10000.0,
            ),
            "expected_validation_status": "PASSED",
            "expected_failed_rules": [],
            "expected_conflicts_present": False,
        },
        {
            "id": f"{SYNTHETIC_PREFIX}02_fee_wrong_total_clear",
            "tier": "validation_failure",
            "ext": ".pdf",
            "notes": "Deliberate math error: 8000+1000+1000=10000 vs printed Total: 9500 (high confidence!).",
            "text": (
                "Hostel Section\n"
                "Notice No: SYN/FEE/2026/02\n"
                "Date: 2026-12-02\n"
                "Subject: Revised Hostel Fee Payment Notice\n"
                "For: B.Tech 3rd Year Students\n"
                "Tuition Fee: Rs. 8,000\n"
                "Lab Fee: Rs. 1,000\n"
                "Library Fee: Rs. 1,000\n"
                "Total: Rs. 9,500\n"
                "Last Date: 2026-12-22\n"
                "Contact: accounts@demo-univ.edu\n"
            ),
            "fields": _base_fields(
                notice_id="SYN/FEE/2026/02",
                title="Revised Hostel Fee Payment Notice",
                issuing_department="Hostel Section",
                issue_date="2026-12-02",
                deadline_date="2026-12-22",
                deadlines=[{"date": "2026-12-22", "label": "primary"}],
                all_dates=["2026-12-02", "2026-12-22"],
                target_audience="B.Tech 3rd Year Students",
                category="deadline",
                secondary_categories=["corrigendum", "academic"],
                contact_info="accounts@demo-univ.edu",
                fee_items=[
                    {"label": "Tuition Fee", "amount": 8000.0, "raw_text": "Tuition Fee: Rs. 8,000"},
                    {"label": "Lab Fee", "amount": 1000.0, "raw_text": "Lab Fee: Rs. 1,000"},
                    {"label": "Library Fee", "amount": 1000.0, "raw_text": "Library Fee: Rs. 1,000"},
                ],
                total_fee=9500.0,
            ),
            "expected_validation_status": "FAILED",
            "expected_failed_rules": ["total_matches_fee_sum"],
            "expected_conflicts_present": True,
        },
        {
            "id": f"{SYNTHETIC_PREFIX}03_fee_negative_amount",
            "tier": "validation_failure",
            "ext": ".pdf",
            "notes": "Deliberate negative fee amount (-500).",
            "text": (
                "Academic Section\n"
                "Notice No: SYN/FEE/2026/03\n"
                "Date: 2026-12-03\n"
                "Subject: Lab Fee Adjustment Notice\n"
                "Tuition Fee: Rs. 5,000\n"
                "Lab Fee: -Rs. 500\n"
                "Total: Rs. 4,500\n"
                "Contact: academic@demo-univ.edu\n"
            ),
            "fields": _base_fields(
                notice_id="SYN/FEE/2026/03",
                title="Lab Fee Adjustment Notice",
                issuing_department="Academic Section",
                issue_date="2026-12-03",
                all_dates=["2026-12-03"],
                category="academic",
                contact_info="academic@demo-univ.edu",
                fee_items=[
                    {"label": "Tuition Fee", "amount": 5000.0, "raw_text": "Tuition Fee: Rs. 5,000"},
                    {"label": "Lab Fee", "amount": -500.0, "raw_text": "Lab Fee: -Rs. 500"},
                ],
                total_fee=4500.0,
            ),
            "expected_validation_status": "FAILED",
            "expected_failed_rules": ["non_negative_amounts"],
            "expected_conflicts_present": False,
        },
        {
            "id": f"{SYNTHETIC_PREFIX}04_blank_required_fields",
            "tier": "validation_failure",
            "ext": ".pdf",
            "notes": "Required fields Notice No and Date left blank; system must return null + blank_or_cutoff.",
            "text": (
                "Examination Cell\n"
                "Notice No:\n"
                "Date:\n"
                "Subject: Supplementary Exam Registration\n"
                "Venue: Main Auditorium\n"
                "Contact: exam@demo-univ.edu\n"
            ),
            "fields": _base_fields(
                notice_id=None,
                title="Supplementary Exam Registration",
                issuing_department="Examination Cell",
                issue_date=None,
                venue="Main Auditorium",
                venues=["Main Auditorium"],
                category="exam",
                contact_info="exam@demo-univ.edu",
            ),
            "expected_validation_status": "FAILED",
            "expected_failed_rules": ["required_fields_present"],
            "expected_conflicts_present": False,
        },
        {
            "id": f"{SYNTHETIC_PREFIX}05_bad_chronology",
            "tier": "validation_failure",
            "ext": ".pdf",
            "notes": "Deadline and event date both occur BEFORE issue_date.",
            "text": (
                "Examination Cell\n"
                "Notice No: SYN/CHR/2026/05\n"
                "Date: 2026-12-20\n"
                "Subject: Practical Viva Schedule\n"
                "Last Date: 2026-12-10\n"
                "Event Date: 2026-12-15\n"
                "Venue: Seminar Hall A\n"
            ),
            "fields": _base_fields(
                notice_id="SYN/CHR/2026/05",
                title="Practical Viva Schedule",
                issuing_department="Examination Cell",
                issue_date="2026-12-20",
                deadline_date="2026-12-10",
                deadlines=[{"date": "2026-12-10", "label": "primary"}],
                event_date="2026-12-15",
                all_dates=["2026-12-20", "2026-12-10", "2026-12-15"],
                venue="Seminar Hall A",
                venues=["Seminar Hall A"],
                category="exam",
                secondary_categories=["deadline"],
            ),
            "expected_validation_status": "FAILED",
            "expected_failed_rules": ["issue_before_deadline", "issue_before_event"],
            "expected_conflicts_present": True,
        },
        {
            "id": f"{SYNTHETIC_PREFIX}06_self_reference_corrigendum",
            "tier": "validation_failure",
            "ext": ".pdf",
            "notes": "Deliberate logical error: notice references its own notice_id.",
            "text": (
                "Academic Section\n"
                "Notice No: SYN/COR/2026/06\n"
                "Date: 2026-12-08\n"
                "Corrigendum to: SYN/COR/2026/06\n"
                "Subject: Corrigendum to Lab Allotment\n"
                "Venue: Lab Block B\n"
            ),
            "fields": _base_fields(
                notice_id="SYN/COR/2026/06",
                references_notice_id="SYN/COR/2026/06",
                title="Corrigendum to Lab Allotment",
                issuing_department="Academic Section",
                issue_date="2026-12-08",
                all_dates=["2026-12-08"],
                venue="Lab Block B",
                venues=["Lab Block B"],
                category="corrigendum",
            ),
            "expected_validation_status": "FAILED",
            "expected_failed_rules": ["no_self_reference"],
            "expected_conflicts_present": True,
        },
        {
            "id": f"{SYNTHETIC_PREFIX}07_ambiguous_venue_intra_conflict",
            "tier": "validation_failure",
            "ext": ".pdf",
            "notes": "Two contradictory Venue lines in the same notice; venue must be null (ambiguous) + conflict.",
            "text": (
                "Training and Placement\n"
                "Notice No: SYN/AMB/2026/07\n"
                "Date: 2026-12-09\n"
                "Subject: Pre-Placement Talk\n"
                "Event Date: 2026-12-18\n"
                "Venue: Hall A\n"
                "Venue: Hall B\n"
                "Contact: tnp@demo-univ.edu\n"
            ),
            "fields": _base_fields(
                notice_id="SYN/AMB/2026/07",
                title="Pre-Placement Talk",
                issuing_department="Training and Placement",
                issue_date="2026-12-09",
                event_date="2026-12-18",
                all_dates=["2026-12-09", "2026-12-18"],
                venue=None,
                venues=["Hall A", "Hall B"],
                category="general",
                contact_info="tnp@demo-univ.edu",
            ),
            "expected_validation_status": "PASSED",
            "expected_failed_rules": [],
            "expected_conflicts_present": True,
        },
        {
            "id": f"{SYNTHETIC_PREFIX}08_blur_skew_low_quality",
            "tier": "noisy_synthetic",
            "ext": ".png",
            "notes": "Heavily blurred, skewed, low-contrast synthetic image notice to test input_quality signal.",
            "text": (
                "Academic Section\n"
                "Notice No: SYN/IMG/2026/08\n"
                "Date: 2026-12-11\n"
                "Subject: Annual Technical Symposium\n"
                "Event Date: 2026-12-28\n"
                "Time: 10:00 AM - 04:00 PM\n"
                "Venue: Seminar Hall C\n"
                "Contact: symp@demo-univ.edu\n"
            ),
            "fields": _base_fields(
                notice_id="SYN/IMG/2026/08",
                title="Annual Technical Symposium",
                issuing_department="Academic Section",
                issue_date="2026-12-11",
                event_date="2026-12-28",
                event_time="10:00 AM - 04:00 PM",
                all_dates=["2026-12-11", "2026-12-28"],
                venue="Seminar Hall C",
                venues=["Seminar Hall C"],
                category="event",
                contact_info="symp@demo-univ.edu",
            ),
            "expected_validation_status": "PASSED",
            "expected_failed_rules": [],
            "expected_conflicts_present": False,
        },
        # Conflict Pair A: Original vs Corrigendum (venue + event_date disagree)
        {
            "id": f"{SYNTHETIC_PREFIX}09_pairA_original_seminar",
            "tier": "conflict_pair",
            "ext": ".pdf",
            "pair_id": "pair_a",
            "notes": "Original notice for Conflict Pair A (Hall A, 2026-12-24).",
            "text": (
                "Academic Section\n"
                "Notice No: SYN/EVT/2026/100\n"
                "Date: 2026-12-05\n"
                "Subject: AI Safety Seminar\n"
                "For: All B.Tech Students\n"
                "Event Date: 2026-12-24\n"
                "Time: 02:00 PM - 04:00 PM\n"
                "Venue: Hall A\n"
                "Contact: events@demo-univ.edu\n"
            ),
            "fields": _base_fields(
                notice_id="SYN/EVT/2026/100",
                title="AI Safety Seminar",
                issuing_department="Academic Section",
                issue_date="2026-12-05",
                event_date="2026-12-24",
                event_time="02:00 PM - 04:00 PM",
                all_dates=["2026-12-05", "2026-12-24"],
                venue="Hall A",
                venues=["Hall A"],
                target_audience="All B.Tech Students",
                category="event",
                contact_info="events@demo-univ.edu",
            ),
            "expected_validation_status": "PASSED",
            "expected_failed_rules": [],
            "expected_conflicts_present": False,
        },
        {
            "id": f"{SYNTHETIC_PREFIX}10_pairA_corrigendum_seminar",
            "tier": "conflict_pair",
            "ext": ".pdf",
            "pair_id": "pair_a",
            "notes": "Corrigendum to SYN/EVT/2026/100 changing venue to Hall B and date to 2026-12-27.",
            "text": (
                "Academic Section\n"
                "Notice No: SYN/EVT/2026/105\n"
                "Date: 2026-12-12\n"
                "Corrigendum to: SYN/EVT/2026/100\n"
                "Subject: Corrigendum - AI Safety Seminar\n"
                "For: All B.Tech Students\n"
                "Event Date: 2026-12-27\n"
                "Time: 02:00 PM - 04:00 PM\n"
                "Venue: Hall B\n"
                "Contact: events@demo-univ.edu\n"
            ),
            "fields": _base_fields(
                notice_id="SYN/EVT/2026/105",
                references_notice_id="SYN/EVT/2026/100",
                title="Corrigendum - AI Safety Seminar",
                issuing_department="Academic Section",
                issue_date="2026-12-12",
                event_date="2026-12-27",
                event_time="02:00 PM - 04:00 PM",
                all_dates=["2026-12-12", "2026-12-27"],
                venue="Hall B",
                venues=["Hall B"],
                target_audience="All B.Tech Students",
                category="corrigendum",
                secondary_categories=["event"],
                contact_info="events@demo-univ.edu",
            ),
            "expected_validation_status": "PASSED",
            "expected_failed_rules": [],
            "expected_conflicts_present": False,
        },
        # Conflict Pair B: Shared notice_id with conflicting deadline & total_fee
        {
            "id": f"{SYNTHETIC_PREFIX}11_pairB_mess_v1",
            "tier": "conflict_pair",
            "ext": ".txt",
            "pair_id": "pair_b",
            "notes": "Conflict Pair B doc 1: deadline 2026-12-18, total Rs. 15,000.",
            "text": (
                "Hostel Section\n"
                "Notice No: SYN/MESS/2026/200\n"
                "Date: 2026-12-01\n"
                "Subject: Winter Mess Advance Fee\n"
                "Mess Charge: Rs. 14,000\n"
                "Maintenance Fee: Rs. 1,000\n"
                "Total: Rs. 15,000\n"
                "Last Date: 2026-12-18\n"
            ),
            "fields": _base_fields(
                notice_id="SYN/MESS/2026/200",
                title="Winter Mess Advance Fee",
                issuing_department="Hostel Section",
                issue_date="2026-12-01",
                deadline_date="2026-12-18",
                deadlines=[{"date": "2026-12-18", "label": "primary"}],
                all_dates=["2026-12-01", "2026-12-18"],
                category="deadline",
                secondary_categories=["academic"],
                fee_items=[
                    {"label": "Mess Charge", "amount": 14000.0, "raw_text": "Mess Charge: Rs. 14,000"},
                    {"label": "Maintenance Fee", "amount": 1000.0, "raw_text": "Maintenance Fee: Rs. 1,000"},
                ],
                total_fee=15000.0,
            ),
            "expected_validation_status": "PASSED",
            "expected_failed_rules": [],
            "expected_conflicts_present": False,
        },
        {
            "id": f"{SYNTHETIC_PREFIX}12_pairB_mess_v2",
            "tier": "conflict_pair",
            "ext": ".txt",
            "pair_id": "pair_b",
            "notes": "Conflict Pair B doc 2: same ID, deadline 2026-12-23, total Rs. 16,500.",
            "text": (
                "Hostel Section\n"
                "Notice No: SYN/MESS/2026/200\n"
                "Date: 2026-12-04\n"
                "Subject: Winter Mess Advance Fee\n"
                "Mess Charge: Rs. 15,500\n"
                "Maintenance Fee: Rs. 1,000\n"
                "Total: Rs. 16,500\n"
                "Last Date: 2026-12-23\n"
            ),
            "fields": _base_fields(
                notice_id="SYN/MESS/2026/200",
                title="Winter Mess Advance Fee",
                issuing_department="Hostel Section",
                issue_date="2026-12-04",
                deadline_date="2026-12-23",
                deadlines=[{"date": "2026-12-23", "label": "primary"}],
                all_dates=["2026-12-04", "2026-12-23"],
                category="deadline",
                secondary_categories=["academic"],
                fee_items=[
                    {"label": "Mess Charge", "amount": 15500.0, "raw_text": "Mess Charge: Rs. 15,500"},
                    {"label": "Maintenance Fee", "amount": 1000.0, "raw_text": "Maintenance Fee: Rs. 1,000"},
                ],
                total_fee=16500.0,
            ),
            "expected_validation_status": "PASSED",
            "expected_failed_rules": [],
            "expected_conflicts_present": False,
        },
    ]


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.is_file() else {"samples": []}
    existing_real = [s for s in manifest.get("samples", []) if not s.get("id", "").startswith(SYNTHETIC_PREFIX)]

    new_entries: list[dict[str, Any]] = []
    for spec in _specs():
        sid = spec["id"]
        tier = spec["tier"]
        ext = spec["ext"]

        raw_path = RAW_DIR / tier / f"{sid}{ext}"
        label_path = LABELS_DIR / tier / f"{sid}.json"

        if ext == ".pdf":
            _write_pdf(raw_path, spec["text"])
        elif ext == ".png":
            _write_blurred_skewed_png(raw_path, spec["text"])
        else:
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(spec["text"], encoding="utf-8")

        label_payload = {
            "_meta": {
                "sample_id": sid,
                "seed_source": "synthetic_week2_privacy_safe",
                "noise_notes": spec["notes"],
                "verified_by_human": False,
                "notes": "Synthetic Week 2 sample. Review expected output and set verified_by_human=true after checking.",
                "pair_id": spec.get("pair_id"),
                "expected_validation_status": spec["expected_validation_status"],
                "expected_failed_rules": spec["expected_failed_rules"],
                "expected_conflicts_present": spec["expected_conflicts_present"],
            },
            "fields": spec["fields"],
        }
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text(json.dumps(label_payload, indent=2), encoding="utf-8")

        entry: dict[str, Any] = {
            "id": sid,
            "tier": tier,
            "seed_source": "synthetic_week2_privacy_safe",
            "input_path": raw_path.relative_to(PROJECT_ROOT).as_posix(),
            "label_path": label_path.relative_to(PROJECT_ROOT).as_posix(),
            "noise_notes": spec["notes"],
        }
        if spec.get("pair_id"):
            entry["pair_id"] = spec["pair_id"]
        new_entries.append(entry)

    manifest["samples"] = existing_real + new_entries
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(new_entries)} synthetic Week 2 samples. Total manifest samples: {len(manifest['samples'])}.")


if __name__ == "__main__":
    main()
