# CHECKS.md — Nebula Buddy-Check Log

Record each teammate buddy check performed on a module they did **not** build. Write the **expected result first**, then run deliberately broken inputs and record the actual result and fix.

## Week 2 — Intelligence and Verification Engine

| Checker | Date | Module | Input | Expected Result | Actual Result | Fix |
| --- | --- | --- | --- | --- | --- | --- |
| _(TBD)_ | _(YYYY-MM-DD)_ | Extraction (`field_parser.py`) | `data/raw/validation_failure/w2_syn_04_blank_required_fields.pdf` | `notice_id=null`, `issue_date=null`, `null_reasons=blank_or_cutoff`; nothing guessed; `validation.status=FAILED` | _(fill in after run)_ | _(none / PR link)_ |
| _(TBD)_ | _(YYYY-MM-DD)_ | Confidence (`confidence/scorer.py`) | `data/raw/noisy_synthetic/w2_syn_08_blur_skew_low_quality.png` | Lower `input_quality` & `ocr_confidence` signals; affected fields flagged in `metadata.uncertain_fields` | _(fill in after run)_ | _(none / PR link)_ |
| _(TBD)_ | _(YYYY-MM-DD)_ | Validation (`validation/validator.py`) | `data/raw/validation_failure/w2_syn_02_fee_wrong_total_clear.pdf` | High confidence (`>= 0.90`) on `total_fee=9500`, **AND** `validation.status=FAILED` with `failed_rules=["total_matches_fee_sum"]` | _(fill in after run)_ | _(none / PR link)_ |
| _(TBD)_ | _(YYYY-MM-DD)_ | Conflicts (`conflicts/detector.py`) | `--compare w2_syn_09_pairA_original_seminar.pdf w2_syn_10_pairA_corrigendum_seminar.pdf` | Detects `cross_document` conflicts for `venue` (`Hall A` vs `Hall B`) and `event_date` with both values + evidence preserved | _(fill in after run)_ | _(none / PR link)_ |
| _(TBD)_ | _(YYYY-MM-DD)_ | Input Guard (`pipeline.py`) | Empty file, corrupted `.pdf`, unsupported `.zip` | Clean JSON with `metadata.status="error"` and clear error code (`EMPTY_FILE`, `CORRUPTED_PDF`, `UNSUPPORTED_FORMAT`); no crash | _(fill in after run)_ | _(none / PR link)_ |
| _(TBD)_ | _(YYYY-MM-DD)_ | Validation (`validation/validator.py`) | `data/raw/validation_failure/w2_syn_05_bad_chronology.pdf` | `validation.status=FAILED` with `issue_before_deadline` and `issue_before_event` | _(fill in after run)_ | _(none / PR link)_ |
| _(TBD)_ | _(YYYY-MM-DD)_ | Validation (`validation/validator.py`) | `data/raw/validation_failure/w2_syn_06_self_reference_corrigendum.pdf` | `validation.status=FAILED` with `no_self_reference` and intra-document conflict recorded | _(fill in after run)_ | _(none / PR link)_ |
| _(TBD)_ | _(YYYY-MM-DD)_ | Conflicts (`conflicts/detector.py`) | `data/raw/validation_failure/w2_syn_07_ambiguous_venue_intra_conflict.pdf` | `venue=null` (`null_reasons.venue="ambiguous"`), both `Hall A` and `Hall B` preserved in `conflicts` | _(fill in after run)_ | _(none / PR link)_ |
