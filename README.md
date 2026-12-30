# Nebula — Verifiable Data Intelligence (Genesis 2.0)

**Track:** CEV × ACM Genesis 2.0 / Data & AI / Problem Statement 03 — Nebula  
**Domain:** Official Notices & Updates (`.pdf`, `.txt`, scanned PDFs, and notice images)  
**Current Milestone:** Week 1 — Core extraction engine

Nebula converts messy official notices (digital PDFs, plain text, skewed/blurred scans, low-contrast photos, and corrigenda) into validated, structured JSON records with per-field confidence scores—setting up cross-notice conflict detection and human-in-the-loop review in Weeks 2–4.

---

## Finalized Output Schema (19 Fields)

| Field | Type | Description |
| --- | --- | --- |
| `notice_id` | `str \| null` | Unique notice/circular identifier (e.g., `Hostel Section/2325/2026-27`) |
| `title` | `str \| null` | Subject / heading of the notice |
| `issuing_department` | `str \| null` | Issuing office, cell, or department |
| `issue_date` | `str \| null` | Publication date (normalized ISO `YYYY-MM-DD`) |
| `event_date` | `str \| null` | Primary event, start, or exam date (ISO `YYYY-MM-DD`) |
| `event_time` | `str \| null` | Normalized time or range (e.g., `02:30 PM - 05:00 PM`) |
| `venue` | `str \| null` | Primary location, hall, or room string |
| `venues` | `list[str]` | All active venues/rooms/Bhavans mentioned (excludes "closed" hostel lines) |
| `deadline_date` | `str \| null` | Primary submission/action deadline (ISO `YYYY-MM-DD`) |
| `deadlines` | `list[{date, label}]` | Structured deadline tiers (e.g., without fine vs. late-fine windows) |
| `all_dates` | `list[str]` | All unique ISO dates extracted from the notice (used for year-typo checks) |
| `target_audience` | `str \| null` | Intended recipients / eligible students |
| `category` | `Literal \| null` | `exam`, `event`, `deadline`, `holiday`, `academic`, `corrigendum`, `general` |
| `secondary_categories` | `list[Literal]` | Additional applicable categories for hybrid notices (e.g., `["corrigendum"]`) |
| `references_notice_id` | `str \| null` | Earlier notice amended or referenced (for Week 2 conflict detection) |
| `contact_info` | `str \| null` | Email and/or phone number(s) |
| `reference_urls` | `list[str]` | Official portal/reference URLs (e.g., MIS payment portal) |
| `document_language` | `Literal` | Script detection: `en`, `hi`, `hi+en`, `unknown` |
| `action_items` | `list[str]` | Required documents or action steps |

Each run wraps these fields with `input_metadata`, `field_confidence` (`0.0–1.0` per field), `overall_confidence`, `validation` (`is_valid`, `errors`, `warnings`), `status`, and `error`.

---

## Architecture

```text
Raw input (.pdf / .txt / image)
   │
   ▼
Input Guard & Provenance (missing / empty / corrupt / unsupported)
   │
   ▼
Preprocessing (optional, preserves original file)
   ├── text_cleaner.py   (NFKC, ligatures, hyphen-wrap rejoin, whitespace)
   └── image_cleaner.py  (OpenCV: grayscale, upscale, illumination norm, denoise, deskew, threshold)
   │
   ▼
Extraction (modular registry in src/extraction/extractor.py)
   ├── pdf_reader.py     (PyMuPDF text + auto OCR fallback for scanned pages)
   ├── ocr_engine.py     (Tesseract OCR with word-level confidences)
   └── field_parser.py   (regex + heuristics -> 19 fields + confidence scores)
   │
   ▼
Validation (src/validation/validator.py — Pydantic v2 + independent rules)
   │
   ▼
Structured JSON Output  ──►  Evaluator (baseline vs. preprocessed, identical rules)
```

---

## Setup Instructions

### 1. Python Environment (Python 3.13 recommended)

```powershell
# Windows PowerShell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(On macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)*

### 2. Tesseract OCR (required for scanned PDFs and image notices)

- **Windows:**
  ```powershell
  winget install UB-Mannheim.TesseractOCR
  ```
- **macOS:** `brew install tesseract`
- **Ubuntu/Debian:** `sudo apt install tesseract-ocr`

If Tesseract is installed outside `PATH`, copy `.env.example` to `.env` and set `TESSERACT_CMD` (e.g., `C:\Program Files\Tesseract-OCR\tesseract.exe`).

---

## Preparing the Dataset (Seeded From Real Notices)

1. Place your privacy-safe seed notices (`.pdf`, `.png`, `.jpg`, `.txt`) in `data/raw/custom/`. Never commit real personal IDs or private student data.
2. Generate clean copies plus realistic **noisy** and **difficult** variants (skew, blur, shadows, low contrast, scanned image-only PDFs, text ligature/hyphen noise):
   ```powershell
   .venv\Scripts\python.exe scripts/build_dataset_variants.py
   ```
3. Manually fill in and verify the expected fields in `data/labels/<tier>/*.json` (do **not** auto-label from extractor output). Set `"verified_by_human": true` as you verify each sample.

---

## Running the Pipeline & Evaluation

### Launch the Streamlit Test Lab & Human Label Review UI
```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```
- **Test & Demo tab:** upload any notice (or pick a dataset/seed notice), compare Baseline vs. Preprocessed side-by-side, inspect cleaned artifacts, validation flags, confidence bars, and download JSON.
- **Human Label Review tab:** view each notice side-by-side with an editable 19-field form, validate dates automatically, save directly to `data/labels/`, and track human-verification progress.
- **Evaluation Summary tab:** view and re-run the Baseline vs. Preprocessed comparison metrics.

### Single unseen file (with preprocessing + saved before/after artifacts)
```powershell
.venv\Scripts\python.exe -m src.pipeline --input path/to/notice.pdf --save-preprocessed
```

### Single file baseline (no preprocessing)
```powershell
.venv\Scripts\python.exe -m src.pipeline --input path/to/notice.pdf --no-preprocess
```

### Dataset evaluation (baseline vs. preprocessed, saves `reports/eval_summary.json`)
```powershell
.venv\Scripts\python.exe -m src.pipeline --eval --save-preprocessed
```

### Run automated tests
```powershell
.venv\Scripts\python.exe -m pytest -v
```

---

## Week 1 Buddy-Check Checklist

Before the mentor review, have a teammate (who did not write that module) verify:

- [ ] Clean `.venv` install reproduces `pytest -v` with zero unexpected failures.
- [ ] Running `--input` on an **unseen notice** outputs valid structured JSON conforming to the 19-field schema.
- [ ] Running with `--save-preprocessed` creates readable debug artifacts under `artifacts/preprocessed/` while leaving the original raw input byte-for-byte unchanged.
- [ ] Running on an **empty file**, **corrupted PDF**, and **unsupported extension** (e.g. `.zip`) returns structured JSON with `"status": "error"` and clear error codes (no uncaught tracebacks).
- [ ] Running `--eval` uses the exact same labelled samples and comparison rules for both baseline and preprocessed passes, counts missing/wrong/hallucinated fields as errors, and writes `reports/eval_summary.json`.
- [ ] Dataset has **20+ manually verified labelled samples** covering clean, noisy, and difficult cases with zero real personal data.

---

## Git Workflow

- Work on short-lived branches (e.g., `geet-week1/core-pipeline`).
- Keep commits small and focused per module/task.
- Open a pull request for a teammate buddy check before merging into `main`.
