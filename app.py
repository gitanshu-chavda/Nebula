"""Nebula — Streamlit Verification Lab, Conflict Checker & Human Label Review App.

Run with:
    .venv\\Scripts\\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import CONFIDENCE_FORMULA_DOC, MANIFEST_PATH, RAW_DATA_DIR, REPORTS_DIR
from src.evaluation.evaluator import evaluate_dataset
from src.pipeline import compare_two_files, run_batch_analysis, run_pipeline
from src.schemas import CORE_FIELD_NAMES, NOTICE_CATEGORIES, PipelineResult
from src.ui_helpers import (
    confidence_tier,
    format_deadlines_text,
    format_fee_items_text,
    format_field_value,
    load_label_file,
    load_manifest_samples,
    parse_deadlines_text,
    parse_fee_items_text,
    parse_lines_input,
    render_document_preview,
    resolve_project_path,
    save_label_file,
)

st.set_page_config(
    page_title="Nebula — Intelligence & Verification Engine",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
      }
      .badge-high   { background: #dcfce7; color: #166534; }
      .badge-medium { background: #fef3c7; color: #92400e; }
      .badge-low    { background: #fee2e2; color: #991b1b; }
      .badge-empty  { background: #f1f5f9; color: #475569; }
      .subtle-meta  { color: #64748b; font-size: 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_preview(path: Path, caption: str) -> None:
    kind, content = render_document_preview(path)
    if kind == "image":
        for i, img_bytes in enumerate(content):
            label = f"{caption} (Page {i + 1})" if len(content) > 1 else caption
            st.image(img_bytes, caption=label, width="stretch")
    elif kind == "text":
        st.text_area(caption, value=content, height=420, disabled=True, key=f"prev_{path}_{caption}")
    else:
        st.warning(content)


def _render_result_panel(result: PipelineResult, title: str, show_raw: bool = True) -> None:
    st.subheader(title)
    pmeta = result.metadata
    if pmeta.status != "ok":
        err = pmeta.error
        st.error(f"**{err.code if err else 'ERROR'}**: {err.message if err else 'Processing failed'}")
        return

    in_meta = in_m = pmeta.input_metadata
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Extraction Method", in_meta.extraction_method or "—")
    c2.metric(
        "OCR Confidence",
        f"{in_meta.ocr_avg_confidence * 100:.1f}%" if in_meta.ocr_avg_confidence is not None else "Digital (100%)",
    )
    c3.metric("Overall Confidence", f"{pmeta.overall_confidence * 100:.1f}%")
    c4.metric("Validation Status", result.validation.status)

    # Validation summary & rule details (reported separately from confidence!)
    if result.validation.status == "FAILED":
        st.error(f"**Validation FAILED** — Failed rules: `{', '.join(result.validation.failed_rules)}`")
    elif result.validation.status == "WARNING":
        st.warning(f"**Validation WARNING** — Warning rules: `{', '.join(result.validation.warning_rules)}`")
    else:
        st.success("**Validation PASSED** — All active schema, math, and logical checks passed.")

    if in_m.input_quality is not None:
        q = in_m.input_quality
        flag_str = ", ".join(q.flags) if q.flags else "none"
        st.caption(
            f"Input quality: **{q.quality_score * 100:.1f}%** "
            f"(blur={q.blur_score}, skew={q.skew_deg}°, contrast={q.contrast_score}, "
            f"width={q.width_px}px, flags={flag_str}) • Multi-pass: `{'on' if in_m.multi_pass_enabled else 'off'}`"
        )

    # Conflicts section
    if result.conflicts:
        with st.expander(f"Conflicts Detected ({len(result.conflicts)})", expanded=True):
            for idx, conflict in enumerate(result.conflicts, start=1):
                st.warning(f"**[{conflict.type}] `{conflict.field}`**: {conflict.message}")
                st.json({"values": conflict.values, "evidence": conflict.evidence}, expanded=False)

    # Preprocessed artifact preview
    if in_meta.preprocessed and in_meta.preprocessed_artifact_paths:
        with st.expander("Preprocessed Output Artifact (Before / After)", expanded=False):
            for art in in_meta.preprocessed_artifact_paths:
                art_path = Path(art)
                if art_path.is_file():
                    if art_path.suffix.lower() == ".txt":
                        st.text_area(art_path.name, art_path.read_text(encoding="utf-8", errors="replace"), height=220, disabled=True)
                    else:
                        st.image(art_path.read_bytes(), caption=f"Cleaned: {art_path.name}", width="stretch")

    # Fields + 4-signal confidence breakdown + evidence + null reason
    field_dict = result.fields.model_dump()
    rows = []
    for name in CORE_FIELD_NAMES:
        val = field_dict.get(name)
        conf = result.confidence.get(name, 0.0)
        sig = pmeta.confidence_details.get(name)
        ev = result.evidence.get(name)
        has_val = val is not None and val != "" and val != []
        tier = confidence_tier(conf, has_val)
        flag = "UNCERTAIN" if name in pmeta.uncertain_fields else (
            f"NULL ({pmeta.null_reasons.get(name, 'not_present')})" if not has_val else tier.upper()
        )
        rows.append(
            {
                "Field": name,
                "Extracted Value": format_field_value(val),
                "Confidence": round(conf * 100, 1),
                "OCR": round(sig.ocr, 2) if (sig and has_val) else None,
                "Fmt": round(sig.format, 2) if (sig and has_val) else None,
                "Agree": round(sig.agreement, 2) if (sig and has_val) else None,
                "Qual": round(sig.quality, 2) if (sig and has_val) else None,
                "Flag": flag,
                "Page": ev.page if (ev and has_val) else None,
                "Source Evidence": ev.source_text if (ev and has_val) else "—",
            }
        )
    df = pd.DataFrame(rows)
    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        column_config={
            "Confidence": st.column_config.ProgressColumn(
                "Conf %",
                min_value=0.0,
                max_value=100.0,
                format="%.1f%%",
            ),
        },
    )

    with st.expander("Validation Rule Breakdown", expanded=(result.validation.status == "FAILED")):
        rule_rows = []
        for r in result.validation.failed_rules:
            rule_rows.append({"Rule ID": r, "Result": "FAILED", "Message": result.validation.messages.get(r, "")})
        for r in result.validation.warning_rules:
            rule_rows.append({"Rule ID": r, "Result": "WARNING", "Message": result.validation.messages.get(r, "")})
        for r in result.validation.passed_rules:
            rule_rows.append({"Rule ID": r, "Result": "PASSED", "Message": "OK"})
        st.dataframe(pd.DataFrame(rule_rows), width="stretch", hide_index=True)

    if show_raw:
        with st.expander("Raw Text Preview & Strict Week 2 JSON Download"):
            st.code(pmeta.raw_text_preview or "(no preview)", language="text")
            st.download_button(
                label="Download Week 2 Result JSON",
                data=result.model_dump_json(indent=2),
                file_name=f"{Path(in_meta.file_name).stem}_week2_result.json",
                mime="application/json",
                key=f"dl_{title}_{in_meta.file_name}_{in_meta.preprocessed}",
            )


def _tab_test_demo(samples: list[dict[str, Any]]) -> None:
    st.markdown(f"Formula: `{CONFIDENCE_FORMULA_DOC}` — confidence is **never** proof of correctness; validation runs independently.")

    source_col, opt_col = st.columns([2, 1])
    with source_col:
        source_mode = st.radio(
            "Input source",
            ["Upload a notice file", "Pick from dataset manifest", "Pick a seed notice (data/raw/custom/)"],
            horizontal=True,
        )
    with opt_col:
        run_mode = st.selectbox(
            "Execution mode",
            ["Preprocessed + Multi-Pass (Week 2)", "Compare Baseline vs. Preprocessed", "Baseline only (no preprocessing)"],
        )

    uploaded = None
    selected_path: Path | None = None

    if source_mode == "Upload a notice file":
        uploaded = st.file_uploader(
            "Upload PDF, image, or TXT notice",
            type=["pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp", "txt"],
            help="Uploaded files are processed in a temporary folder and never saved into data/raw/.",
        )
    elif source_mode == "Pick from dataset manifest":
        if not samples:
            st.info("No samples found in `data/manifest.json`.")
        else:
            labels = [f"[{s['tier']}] {s['id']}" for s in samples]
            choice = st.selectbox("Sample", labels)
            selected_entry = samples[labels.index(choice)]
            selected_path = resolve_project_path(selected_entry["input_path"])
            st.caption(f"Notes: {selected_entry.get('noise_notes', '—')}")
    else:
        custom_dir = RAW_DATA_DIR / "custom"
        custom_files = sorted(
            p for p in custom_dir.iterdir()
            if p.is_file() and p.suffix.lower() not in {".md", ".gitkeep"}
        ) if custom_dir.exists() else []
        if not custom_files:
            st.info("No seed notices found in `data/raw/custom/`.")
        else:
            chosen = st.selectbox("Seed notice", [p.name for p in custom_files])
            selected_path = custom_dir / chosen

    if st.button("Run Pipeline", type="primary", width="content"):
        if source_mode == "Upload a notice file" and uploaded is None:
            st.warning("Please upload a file first.")
            return
        if source_mode != "Upload a notice file" and selected_path is None:
            st.warning("Please pick a sample first.")
            return

        with st.spinner("Running Week 2 verification pipeline..."):
            if uploaded is not None:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = Path(tmp_dir) / uploaded.name
                    tmp_path.write_bytes(uploaded.getvalue())
                    art_dir = Path(tmp_dir) / "artifacts"
                    preview_kind, preview_content = render_document_preview(tmp_path)
                    results = {}
                    if run_mode in ("Compare Baseline vs. Preprocessed", "Baseline only (no preprocessing)"):
                        results["baseline"] = run_pipeline(tmp_path, preprocess=False, multi_pass=False)
                    if run_mode in ("Preprocessed + Multi-Pass (Week 2)", "Compare Baseline vs. Preprocessed"):
                        results["preprocessed"] = run_pipeline(
                            tmp_path, preprocess=True, multi_pass=True, save_preprocessed=True, artifact_dir=art_dir
                        )
                    art_bytes: dict[str, bytes | str] = {}
                    pre_res = results.get("preprocessed")
                    if pre_res and pre_res.metadata.input_metadata.preprocessed_artifact_paths:
                        for ap in pre_res.metadata.input_metadata.preprocessed_artifact_paths:
                            p = Path(ap)
                            if p.is_file():
                                art_bytes[p.name] = (
                                    p.read_text(encoding="utf-8", errors="replace")
                                    if p.suffix.lower() == ".txt"
                                    else p.read_bytes()
                                )
                    st.session_state["demo_state"] = {
                        "name": uploaded.name,
                        "preview_kind": preview_kind,
                        "preview_content": preview_content,
                        "results": results,
                        "inline_artifacts": art_bytes,
                    }
            else:
                assert selected_path is not None
                preview_kind, preview_content = render_document_preview(selected_path)
                results = {}
                if run_mode in ("Compare Baseline vs. Preprocessed", "Baseline only (no preprocessing)"):
                    results["baseline"] = run_pipeline(selected_path, preprocess=False, multi_pass=False)
                if run_mode in ("Preprocessed + Multi-Pass (Week 2)", "Compare Baseline vs. Preprocessed"):
                    results["preprocessed"] = run_pipeline(
                        selected_path, preprocess=True, multi_pass=True, save_preprocessed=True
                    )
                st.session_state["demo_state"] = {
                    "name": selected_path.name,
                    "preview_kind": preview_kind,
                    "preview_content": preview_content,
                    "results": results,
                    "inline_artifacts": {},
                }

    state = st.session_state.get("demo_state")
    if not state:
        return

    st.divider()
    left, right = st.columns([0.9, 1.55])
    with left:
        st.subheader(f"Input: {state['name']}")
        if state["preview_kind"] == "image":
            for i, img_bytes in enumerate(state["preview_content"]):
                st.image(img_bytes, caption=f"Page {i + 1}", width="stretch")
        elif state["preview_kind"] == "text":
            st.text_area("Original text", state["preview_content"], height=480, disabled=True)
        else:
            st.warning(state["preview_content"])

        inline_arts = state.get("inline_artifacts", {})
        if inline_arts:
            with st.expander("Preprocessed Artifact Preview", expanded=True):
                for art_name, data in inline_arts.items():
                    if isinstance(data, str):
                        st.text_area(art_name, data, height=200, disabled=True)
                    else:
                        st.image(data, caption=f"Cleaned: {art_name}", width="stretch")

    with right:
        results = state["results"]
        if "baseline" in results and "preprocessed" in results:
            sub_pre, sub_base = st.tabs(["Preprocessed (Multi-Pass)", "Baseline (Raw)"])
            with sub_pre:
                _render_result_panel(results["preprocessed"], "Week 2 Verified Output")
            with sub_base:
                _render_result_panel(results["baseline"], "Baseline Output (No Preprocessing)")
        elif "preprocessed" in results:
            _render_result_panel(results["preprocessed"], "Week 2 Verified Output")
        elif "baseline" in results:
            _render_result_panel(results["baseline"], "Baseline Output (No Preprocessing)")


def _tab_compare_conflicts(samples: list[dict[str, Any]]) -> None:
    st.markdown("Detect **cross-document conflicts** between any two notices (or auto-group the entire manifest).")
    mode = st.radio("Comparison mode", ["Compare two notices", "Batch auto-group manifest"], horizontal=True)

    if mode == "Compare two notices":
        if not samples:
            st.info("No samples in `data/manifest.json`.")
            return
        labels = [f"[{s['tier']}] {s['id']}" for s in samples]
        default_a = next((i for i, s in enumerate(samples) if "pairA_original" in s["id"]), 0)
        default_b = next((i for i, s in enumerate(samples) if "pairA_corrigendum" in s["id"]), min(1, len(samples) - 1))

        col_a, col_b = st.columns(2)
        with col_a:
            choice_a = st.selectbox("Notice A", labels, index=default_a)
            up_a = st.file_uploader("Or upload Notice A", type=["pdf", "png", "jpg", "jpeg", "txt"], key="cmp_up_a")
        with col_b:
            choice_b = st.selectbox("Notice B", labels, index=default_b)
            up_b = st.file_uploader("Or upload Notice B", type=["pdf", "png", "jpg", "jpeg", "txt"], key="cmp_up_b")

        if st.button("Compare for Conflicts", type="primary"):
            with st.spinner("Extracting and comparing both notices..."):
                with tempfile.TemporaryDirectory() as td:
                    if up_a is not None:
                        path_a = Path(td) / up_a.name
                        path_a.write_bytes(up_a.getvalue())
                    else:
                        path_a = resolve_project_path(samples[labels.index(choice_a)]["input_path"])
                    if up_b is not None:
                        path_b = Path(td) / up_b.name
                        path_b.write_bytes(up_b.getvalue())
                    else:
                        path_b = resolve_project_path(samples[labels.index(choice_b)]["input_path"])
                    st.session_state["compare_out"] = compare_two_files(path_a, path_b)

        out = st.session_state.get("compare_out")
        if out:
            st.metric("Cross-Document Conflicts Found", out["conflict_count"])
            if out["cross_document_conflicts"]:
                for c in out["cross_document_conflicts"]:
                    st.warning(f"**`{c['field']}`**: {c['message']}")
                    st.json({"values": c["values"], "evidence": c["evidence"]}, expanded=False)
            else:
                st.success("No cross-document conflicts detected between these two notices.")
    else:
        if st.button("Run Batch Auto-Grouping on Manifest", type="primary"):
            with st.spinner("Running batch conflict detection across manifest (may take ~1-2 min)..."):
                st.session_state["batch_out"] = run_batch_analysis(MANIFEST_PATH)

        bout = st.session_state.get("batch_out")
        if bout:
            c1, c2, c3 = st.columns(3)
            c1.metric("Documents Processed", bout["document_count"])
            c2.metric("Related Clusters", bout["group_count"])
            c3.metric("Cross-Doc Conflicts", bout["conflict_count"])
            for c in bout["cross_document_conflicts"]:
                st.warning(f"**`{c['field']}`**: {c['message']}")
                st.json({"values": c["values"], "evidence": c["evidence"]}, expanded=False)


def _tab_human_review(samples: list[dict[str, Any]]) -> None:
    st.markdown("Verify and edit ground-truth labels side-by-side with each notice—no raw JSON editing needed.")
    if not samples:
        st.info("No samples in `data/manifest.json`.")
        return

    verified_flags: dict[str, bool] = {}
    for s in samples:
        data = load_label_file(resolve_project_path(s["label_path"]))
        verified_flags[s["id"]] = bool(data["_meta"].get("verified_by_human", False))

    done_count = sum(1 for v in verified_flags.values() if v)
    st.progress(done_count / len(samples), text=f"Human verification progress: {done_count} / {len(samples)} samples verified")

    f1, f2 = st.columns([1, 1])
    with f1:
        status_filter = st.selectbox("Verification filter", ["All", "Unverified only", "Verified only"])
    with f2:
        tier_choices = ["All tiers"] + sorted({s.get("tier", "unspecified") for s in samples})
        tier_filter = st.selectbox("Tier filter", tier_choices)

    filtered = [
        s for s in samples
        if (status_filter == "All" or (status_filter == "Verified only") == verified_flags[s["id"]])
        and (tier_filter == "All tiers" or s.get("tier", "unspecified") == tier_filter)
    ]
    if not filtered:
        st.info("No samples match the current filter.")
        return

    idx_key = "review_sample_idx"
    if idx_key not in st.session_state or st.session_state[idx_key] >= len(filtered):
        st.session_state[idx_key] = 0

    nav_l, nav_mid, nav_r = st.columns([1, 3, 1])
    with nav_l:
        if st.button("← Previous", width="stretch", disabled=st.session_state[idx_key] <= 0):
            st.session_state[idx_key] -= 1
            st.rerun()
    with nav_r:
        if st.button("Next →", width="stretch", disabled=st.session_state[idx_key] >= len(filtered) - 1):
            st.session_state[idx_key] += 1
            st.rerun()
    with nav_mid:
        display_names = [
            f"{'✅' if verified_flags[s['id']] else '⏳'} [{s['tier']}] {s['id']}" for s in filtered
        ]
        chosen_name = st.selectbox("Select sample", display_names, index=st.session_state[idx_key], label_visibility="collapsed")
        new_idx = display_names.index(chosen_name)
        if new_idx != st.session_state[idx_key]:
            st.session_state[idx_key] = new_idx
            st.rerun()

    entry = filtered[st.session_state[idx_key]]
    sample_id = entry["id"]
    input_path = resolve_project_path(entry["input_path"])
    label_path = resolve_project_path(entry["label_path"])
    label_data = load_label_file(label_path)
    meta = label_data["_meta"]
    fields = label_data["fields"]

    hint_key = f"prefill_{sample_id}"
    active_fields = st.session_state.get(hint_key, fields)

    st.divider()
    left, right = st.columns([1.05, 1.25])

    with left:
        st.subheader(f"Notice: {sample_id}")
        st.caption(f"Tier: `{entry.get('tier')}` • Notes: {entry.get('noise_notes', '—')}")
        if meta.get("notes"):
            st.info(f"Notes: {meta['notes']}")
        _render_preview(input_path, sample_id)

    with right:
        st.subheader("Expected Ground-Truth Fields")
        if st.button("Load Pipeline Prediction as Draft (Does NOT Verify)", key=f"btn_prefill_{sample_id}"):
            with st.spinner("Extracting draft prediction..."):
                pred = run_pipeline(input_path, preprocess=True)
            if pred.metadata.status == "ok":
                st.session_state[hint_key] = pred.fields.model_dump()
                st.rerun()
            else:
                st.error(f"Pipeline error: {pred.metadata.error.message if pred.metadata.error else 'failed'}")

        with st.form(key=f"form_{sample_id}"):
            c1, c2 = st.columns(2)
            with c1:
                notice_id = st.text_input("Notice ID", value=active_fields.get("notice_id") or "")
                issuing_department = st.text_input("Issuing Department", value=active_fields.get("issuing_department") or "")
                issue_date = st.text_input("Issue Date (YYYY-MM-DD)", value=active_fields.get("issue_date") or "")
                event_date = st.text_input("Event Date (YYYY-MM-DD)", value=active_fields.get("event_date") or "")
                event_time = st.text_input("Event Time", value=active_fields.get("event_time") or "")
                deadline_date = st.text_input("Primary Deadline (YYYY-MM-DD)", value=active_fields.get("deadline_date") or "")
            with c2:
                title = st.text_input("Title / Subject", value=active_fields.get("title") or "")
                target_audience = st.text_input("Target Audience", value=active_fields.get("target_audience") or "")
                venue = st.text_input("Primary Venue", value=active_fields.get("venue") or "")
                references_notice_id = st.text_input("References Notice ID", value=active_fields.get("references_notice_id") or "")
                contact_info = st.text_input("Contact Info (email/phone)", value=active_fields.get("contact_info") or "")
                lang_options = ["en", "hi", "hi+en", "unknown"]
                cur_lang = active_fields.get("document_language") or "unknown"
                document_language = st.selectbox(
                    "Document Language",
                    lang_options,
                    index=lang_options.index(cur_lang) if cur_lang in lang_options else 3,
                )

            c3, c4 = st.columns(2)
            with c3:
                cat_options = list(NOTICE_CATEGORIES)
                cur_cat = active_fields.get("category") or "general"
                category = st.selectbox(
                    "Primary Category",
                    cat_options,
                    index=cat_options.index(cur_cat) if cur_cat in cat_options else 0,
                )
            with c4:
                secondary_categories = st.multiselect(
                    "Secondary Categories",
                    options=cat_options,
                    default=[c for c in (active_fields.get("secondary_categories") or []) if c in cat_options],
                )

            c5, c6 = st.columns(2)
            with c5:
                venues_txt = st.text_area("All Active Venues (one per line)", value="\n".join(active_fields.get("venues") or []), height=80)
                all_dates_txt = st.text_area("All Dates Mentioned (YYYY-MM-DD)", value="\n".join(active_fields.get("all_dates") or []), height=85)
                urls_txt = st.text_area("Reference URLs (one per line)", value="\n".join(active_fields.get("reference_urls") or []), height=70)
                total_fee_raw = active_fields.get("total_fee")
                total_fee_txt = st.text_input("Total Fee (optional number)", value="" if total_fee_raw is None else str(total_fee_raw))
            with c6:
                deadlines_txt = st.text_area("Deadline Tiers (YYYY-MM-DD | label)", value=format_deadlines_text(active_fields.get("deadlines") or []), height=80)
                action_items_txt = st.text_area("Action Items (one per line)", value="\n".join(active_fields.get("action_items") or []), height=110)
                fee_items_txt = st.text_area("Fee Items (Label | amount)", value=format_fee_items_text(active_fields.get("fee_items") or []), height=90)

            reviewer_notes = st.text_area("Reviewer Notes", value=meta.get("notes") or "", height=60)
            verified_flag = st.checkbox("Mark this sample as human-verified", value=bool(meta.get("verified_by_human", False)))

            if st.form_submit_button("Save Label JSON", type="primary", width="stretch"):
                deadlines_parsed, d_err = parse_deadlines_text(deadlines_txt)
                fee_items_parsed, f_err = parse_fee_items_text(fee_items_txt)
                total_fee_val = None
                tf_err = None
                if total_fee_txt.strip():
                    try:
                        total_fee_val = float(total_fee_txt.strip().replace(",", ""))
                    except ValueError:
                        tf_err = f"total_fee: '{total_fee_txt}' is not a valid number."
                if d_err or f_err or tf_err:
                    st.error(d_err or f_err or tf_err)
                else:
                    new_fields = {
                        "notice_id": notice_id or None,
                        "title": title or None,
                        "issuing_department": issuing_department or None,
                        "issue_date": issue_date or None,
                        "event_date": event_date or None,
                        "event_time": event_time or None,
                        "venue": venue or None,
                        "venues": parse_lines_input(venues_txt),
                        "deadline_date": deadline_date or None,
                        "deadlines": deadlines_parsed,
                        "all_dates": parse_lines_input(all_dates_txt),
                        "target_audience": target_audience or None,
                        "category": category,
                        "secondary_categories": secondary_categories,
                        "references_notice_id": references_notice_id or None,
                        "contact_info": contact_info or None,
                        "reference_urls": parse_lines_input(urls_txt),
                        "document_language": document_language,
                        "action_items": parse_lines_input(action_items_txt),
                        "fee_items": fee_items_parsed,
                        "total_fee": total_fee_val,
                    }
                    new_meta = dict(meta)
                    new_meta["notes"] = reviewer_notes
                    new_meta["verified_by_human"] = verified_flag
                    ok, message = save_label_file(label_path, new_meta, new_fields)
                    if ok:
                        st.session_state.pop(hint_key, None)
                        st.success(message)
                    else:
                        st.error(message)


def _tab_evaluation() -> None:
    st.markdown("View baseline vs. preprocessed accuracy and the **Week 2 High-Confidence Wrong-Output Audit**.")
    report_path = REPORTS_DIR / "eval_summary.json"

    if st.button("Re-run Evaluation Across Dataset", type="primary"):
        with st.spinner("Running baseline + preprocessed multi-pass evaluation..."):
            try:
                evaluate_dataset(MANIFEST_PATH, report_path=report_path, save_preprocessed=False)
                st.success(f"Evaluation finished and saved to {report_path.name}.")
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")

    if not report_path.is_file():
        st.info("No evaluation report found yet. Click **Re-run Evaluation Across Dataset** above.")
        return

    report = json.loads(report_path.read_text(encoding="utf-8"))
    b = report["baseline"]
    p = report["preprocessed"]
    d = report["delta"]

    st.caption(
        f"Last generated: `{report.get('generated_at', 'unknown')}` • Samples: `{p['sample_count']}` "
        f"• Failures: baseline `{b['pipeline_failures']}`, preproc `{p['pipeline_failures']}`"
    )

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Overall Field Accuracy (Preprocessed)",
        f"{p['overall_field_accuracy'] * 100:.1f}%",
        delta=f"{d['overall_field_accuracy'] * 100:+.1f}% vs baseline ({b['overall_field_accuracy'] * 100:.1f}%)",
    )
    m2.metric("Exact Record Match", f"{p['exact_record_accuracy'] * 100:.1f}%", delta=f"{d['exact_record_accuracy'] * 100:+.1f}%")
    m3.metric("Average Similarity", f"{p['avg_similarity'] * 100:.1f}%", delta=f"{(p['avg_similarity'] - b['avg_similarity']) * 100:+.1f}%")

    # Week 2 Verification Audit section
    audit = report.get("week2_audit")
    if audit:
        st.divider()
        st.subheader("Week 2 Verification Audit")
        vc = audit.get("validation_catch_rate", {})
        ic = audit.get("intra_conflict_catch_rate", {})
        cp = audit.get("cross_document_pairs", {})
        cal = audit.get("calibration", {})

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("High-Conf Wrong Outputs", audit.get("high_confidence_wrong_count", 0))
        a2.metric("Validation Catch Rate", f"{vc.get('caught', 0)}/{vc.get('expected', 0)}")
        a3.metric("Intra/Pass Conflicts Caught", f"{ic.get('caught', 0)}/{ic.get('expected', 0)}")
        a4.metric("Cross-Doc Pairs Caught", f"{cp.get('caught', 0)}/{cp.get('total', 0)}")
        st.caption(
            f"Calibration — avg confidence on correct populated fields: **{cal.get('avg_confidence_correct', 0.0):.3f}** • "
            f"on wrong populated fields: **{cal.get('avg_confidence_wrong', 0.0):.3f}**"
        )
        hc_list = audit.get("high_confidence_wrong_outputs", [])
        if hc_list:
            with st.expander(f"Wrong Values Given High Confidence (>= {audit['confidence_threshold']:.2f})", expanded=True):
                st.dataframe(pd.DataFrame(hc_list), width="stretch", hide_index=True)

    st.subheader("Accuracy by Difficulty Tier")
    tier_rows = []
    for tier in sorted(set(b["by_tier"]) | set(p["by_tier"])):
        bt = b["by_tier"].get(tier, {}).get("field_accuracy", 0.0) * 100
        pt = p["by_tier"].get(tier, {}).get("field_accuracy", 0.0) * 100
        tier_rows.append({"Tier": tier, "Baseline %": round(bt, 1), "Preprocessed %": round(pt, 1), "Delta %": round(pt - bt, 1)})
    tier_df = pd.DataFrame(tier_rows)
    st.bar_chart(tier_df.set_index("Tier")[["Baseline %", "Preprocessed %"]])
    st.dataframe(tier_df, width="stretch", hide_index=True)

    st.subheader("Accuracy by Field")
    field_rows = []
    for field_name in CORE_FIELD_NAMES:
        bf = b["by_field"].get(field_name, {}).get("accuracy", 0.0) * 100
        pf = p["by_field"].get(field_name, {}).get("accuracy", 0.0) * 100
        field_rows.append({"Field": field_name, "Baseline %": round(bf, 1), "Preprocessed %": round(pf, 1), "Delta %": round(pf - bf, 1)})
    st.dataframe(pd.DataFrame(field_rows), width="stretch", hide_index=True)


def main() -> None:
    samples = load_manifest_samples()

    with st.sidebar:
        st.title("🛰️ Nebula")
        st.caption("Week 2 — Intelligence & Verification Engine")
        st.divider()
        st.write(f"**Dataset samples:** {len(samples)}")
        if samples:
            verified = sum(
                1 for s in samples if load_label_file(resolve_project_path(s["label_path"]))["_meta"].get("verified_by_human")
            )
            st.write(f"**Human verified:** {verified} / {len(samples)}")
        st.write(f"**Schema fields:** {len(CORE_FIELD_NAMES)}")
        st.divider()
        st.markdown(
            "<span class='subtle-meta'>Originals in <code>data/raw/</code> are never modified. "
            "Human edits save only to <code>data/labels/</code>.</span>",
            unsafe_allow_html=True,
        )

    st.title("Nebula — Verification Engine & Conflict Lab")
    tab_demo, tab_cmp, tab_review, tab_eval = st.tabs(
        ["Test & Verify", "Compare Conflicts", "Human Label Review", "Evaluation & Audit"]
    )

    with tab_demo:
        _tab_test_demo(samples)
    with tab_cmp:
        _tab_compare_conflicts(samples)
    with tab_review:
        _tab_human_review(samples)
    with tab_eval:
        _tab_evaluation()


if __name__ == "__main__":
    main()
