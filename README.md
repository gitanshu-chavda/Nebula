# Nebula — Verifiable Data Intelligence (Genesis 2.0)

**Track:** CEV × ACM Genesis 2.0 / Data & AI / Problem Statement 03 — Nebula  
**Domain:** Official Notices & Updates (`.pdf`, `.txt`, scanned PDFs, and notice images)  
**Current Milestone:** Week 2 — Intelligence and verification engine

Nebula converts messy official notices into validated, structured JSON records with **4-signal measurable confidence scores**, **independent rule-based validation**, **3-scope conflict detection** (intra-document, cross-attempt, cross-document), **null-with-reason abstention**, and **verbatim per-field evidence** (`source_text` + 1-indexed `page`).

---

## Architecture (Week 2 Flow)

```text
Raw input (.pdf / .txt / image) — kept byte-for-byte unchanged
   │
   ▼
Input Guard (missing / empty / corrupted / unsupported -> clean JSON error)
   │
   ▼
Dual-Pass Extraction (src/extraction/)
   ├── Pass A: Baseline (no preprocessing)
   ├── Pass B: Preprocessed (OpenCV deskew/denoise/contrast + text cleaner)
   ├── Evidence mapping (verbatim source_text + page number)
   └── Null-with-reason (not_present / ambiguous / unreadable_ocr / invalid_format / blank_or_cutoff)
   │
   ▼
Confidence Scoring (src/confidence/scorer.py — 4 measurable signals)
   │
   ▼
Independent Validation (src/validation/validator.py — Pydantic v2 + rule IDs)
   │
   ▼
Conflict Detection (src/conflicts/detector.py — intra-doc / cross-attempt / cross-doc)
   │
   ▼
Strict Week 2 JSON Output: { fields, confidence, validation, conflicts, evidence, metadata }
```

---

## Structured Output Schema (21 Fields)

Includes all **19 Week 1 fields** plus **2 optional numeric fee fields** for mathematical sum checks:

| Field | Type | Description |
| --- | --- | --- |
| `notice_id` | `str \| null` | Unique notice/circular identifier (**required**) |
| `title` | `str \| null` | Subject / heading (**required**) |
| `issuing_department` | `str \| null` | Issuing office, cell, or department |
| `issue_date` | `str \| null` | Publication date, ISO `YYYY-MM-DD` (**required**) |
| `event_date` | `str \| null` | Primary event, start, or exam date (ISO `YYYY-MM-DD`) |
| `event_time` | `str \| null` | Normalized time or range |
| `venue` | `str \| null` | Primary location, hall, or room |
| `venues` | `list[str]` | All active venues/rooms/Bhavans mentioned |
| `deadline_date` | `str \| null` | Primary submission/action deadline (ISO `YYYY-MM-DD`) |
| `deadlines` | `list[{date, label}]` | Structured deadline tiers |
| `all_dates` | `list[str]` | All unique ISO dates extracted from the notice |
| `target_audience` | `str \| null` | Intended recipients / eligible students |
| `category` | `Literal \| null` | `exam`, `event`, `deadline`, `holiday`, `academic`, `corrigendum`, `general` |
| `secondary_categories` | `list[Literal]` | Additional applicable categories |
| `references_notice_id` | `str \| null` | Earlier notice amended or referenced |
| `contact_info` | `str \| null` | Email and/or phone number(s) |
| `reference_urls` | `list[str]` | Official portal/reference URLs |
| `document_language` | `Literal` | Script detection: `en`, `hi`, `hi+en`, `unknown` |
| `action_items` | `list[str]` | Required documents or action steps |
| `fee_items` | `list[{label, amount, raw_text}]` | Optional individual fee line items (Week 2) |
| `total_fee` | `float \| null` | Optional explicit printed total amount — never computed/guessed (Week 2) |

Top-level JSON keys match the Week 2 spec:
- `fields` — the 21 structured values (`null` when missing/ambiguous/unreadable)
- `confidence` — `0.0–1.0` per field
- `validation` — `{ status: "PASSED"|"FAILED"|"WARNING", failed_rules, warning_rules, passed_rules, messages, errors, warnings }`
- `conflicts` — list of `{ type, field, message, values, evidence }`
- `evidence` — `{ <field>: { source_text, page } }`
- `metadata` — grouped operational/diagnostic keys (`status`, `error`, `overall_confidence`, `null_reasons`, `uncertain_fields`, `confidence_details`, `input_metadata`, `raw_text_preview`)

---

## How Confidence Is Calculated (`src/confidence/scorer.py`)

For every non-null field, Nebula combines **4 measurable signals** (no AI self-grading):

```text
confidence(field) = clamp([0.05, 0.99],
    0.35 * ocr_confidence        # Tesseract word confidence (0.55*min + 0.45*avg); 1.0 for digital text
  + 0.20 * format_match          # Regex / ISO calendar / type / range check
  + 0.30 * multi_pass_agreement  # Full baseline vs. preprocessed pass agreement (exact or difflib ratio)
  + 0.15 * input_quality         # OpenCV blur (Laplacian), skew, contrast (std), resolution; 1.0 for digital
)
```

- Missing/null fields always score `0.0` (with an explicit reason in `metadata.null_reasons`).
- Any populated field scoring below `UNCERTAIN_CONFIDENCE_THRESHOLD` (default **`0.70`**) is flagged in `metadata.uncertain_fields`.
- **Confidence is NOT proof of correctness:** a clear digital notice with `Total: 9,500` vs sum `10,000` can score `> 0.95` and still fail validation. Both are reported separately.

---

## Independent Validation Rules (`src/validation/validator.py`)

| Rule ID | Severity | Check |
| --- | --- | --- |
| `schema_valid` | `FAILED` | All fields match Pydantic v2 `NoticeFields` |
| `required_fields_present` | `FAILED` | `notice_id`, `title`, and `issue_date` are non-null |
| `valid_iso_dates` | `FAILED` | All date values are valid ISO `YYYY-MM-DD` calendar dates |
| `non_negative_amounts` | `FAILED` | Fee line items and `total_fee` are finite and `>= 0` |
| `total_matches_fee_sum` | `FAILED` | `abs(total_fee - sum(fee_items)) <= 0.01` when both exist |
| `issue_before_deadline` | `FAILED` | `deadline_date >= issue_date` |
| `issue_before_event` | `FAILED` | `event_date >= issue_date` |
| `no_self_reference` | `FAILED` | `references_notice_id != notice_id` |
| `deadline_before_event` | `WARNING` | `deadline_date <= event_date` |
| `date_year_bounds` | `WARNING` | Dates within expected window (`2000–2035`) |
| `academic_year_consistency` | `WARNING` | `issue_date` year matches academic year in `notice_id` |
| `date_outlier_year_typo` | `WARNING` | Flags `issue_date` >180 days earlier than median of `all_dates` |
| `corrigendum_has_reference` | `WARNING` | Corrigendum notices include `references_notice_id` |
| `valid_notice_id_format` | `WARNING` | Expected identifier characters/length |
| `valid_contact_format` | `WARNING` | Email or phone recognizable in `contact_info` |
| `bilingual_ocr_warning` | `WARNING` | Hindi script detected while Tesseract `hin` traineddata is missing |

---

## Setup Instructions

```powershell
# Windows PowerShell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
winget install UB-Mannheim.TesseractOCR
```

*(Optionally set `TESSERACT_CMD` in `.env` if Tesseract is outside `PATH`. For Hindi/bilingual notices, also install Tesseract's `hin` traineddata.)*

---

## Dataset (36 Labelled Samples)

- **24 real SVNIT samples** (clean, noisy, difficult) in `data/manifest.json` from `data/raw/custom/`.
  - To add more real/redacted notices: drop them in `data/raw/custom/` and run `scripts/build_dataset_variants.py`.
- **12 privacy-safe synthetic Week 2 samples** (deliberate validation failures, ambiguous venues, blurred/skewed image, and Conflict Pairs A & B) generated by:
  ```powershell
  .venv\Scripts\python.exe scripts/build_week2_failure_samples.py
  ```
- Review and mark `"verified_by_human": true` via the Streamlit **Human Label Review** tab.

---

## Running the Pipeline, Conflict Checker & Evaluation

```powershell
# Single notice (dual-pass + confidence + validation + conflicts + evidence)
.venv\Scripts\python.exe -m src.pipeline --input path/to/notice.pdf --save-preprocessed

# Single notice baseline (no preprocessing, single pass)
.venv\Scripts\python.exe -m src.pipeline --input path/to/notice.pdf --no-preprocess --single-pass

# Compare two notices for cross-document conflicts
.venv\Scripts\python.exe -m src.pipeline --compare data/raw/conflict_pair/w2_syn_09_pairA_original_seminar.pdf data/raw/conflict_pair/w2_syn_10_pairA_corrigendum_seminar.pdf

# Batch auto-grouping & cross-document conflict detection
.venv\Scripts\python.exe -m src.pipeline --batch data/manifest.json --output reports/batch_conflicts.json

# Full evaluation + Week 2 high-confidence wrong-output audit
.venv\Scripts\python.exe -m src.pipeline --eval --save-preprocessed

# Streamlit Verification Lab & Conflict Checker UI
.venv\Scripts\python.exe -m streamlit run app.py

# Automated test suite
.venv\Scripts\python.exe -m pytest -v
```

---

## Buddy Check

See [CHECKS.md](CHECKS.md) for the Week 2 teammate verification table (`checker`, `date`, `module`, `input`, `expected result`, `actual result`, `fix`).
