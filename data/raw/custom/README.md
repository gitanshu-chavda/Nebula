# Custom / Seed Notices Drop-In Folder

Place your real or privacy-safe sample notices here (`.pdf`, `.png`, `.jpg`, `.jpeg`, `.txt`).

## Guidelines
- **Never commit real personal data** (remove student roll numbers, personal phone numbers, or ID scans if present).
- Keep these originals untouched — the pipeline never modifies raw input files.
- After adding your seed notices here, run:
  ```powershell
  .venv\Scripts\python.exe scripts/build_dataset_variants.py
  ```
  This will:
  1. Copy clean originals into `data/raw/clean/`.
  2. Generate realistic **noisy** and **difficult** variants (skew, blur, shadows, low contrast, scanned image-only PDFs, text OCR/ligature noise) in `data/raw/noisy/` and `data/raw/difficult/`.
  3. Create empty/starter label templates under `data/labels/<tier>/` for you to verify and fill in **before** running evaluation.
  4. Write `data/manifest.json` tying every raw sample to its label file.
