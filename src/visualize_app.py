"""Streamlit viewer for SpanNER + Clavien-Dindo model output on a patient Parquet file.

    uv run streamlit run src/visualize_app.py
    uv run streamlit run src/visualize_app.py -- --checkpoint models/gemma2_spanner.pth
"""

from __future__ import annotations

import argparse
import hashlib
from html import escape
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.datasets.dataset import (  # noqa: E402
    CLASS_IGNORE_INDEX,
    CLASSES,
    ID2CLASS,
    ID2IMPROVEMENT,
    IMPROVEMENT,
    LABELS,
    Dataset,
    SpanCollator,
)
from src.modeling.detector_gemma2 import get_embedding_gemma2_spanner, load_spanner_state_dict  # noqa: E402
from src.training.trainer import (  # noqa: E402
    classification_metrics,
    decode,
    dedup_char_spans,
    resolve_device,
    resolve_dtype,
    span_metrics,
)

DATE_RE = re.compile(r"<date>([^<]+)</date>")
MIN_DECODE_THR = 0.05  # decode once at this threshold; the slider only filters by score


def _cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/gemma2_spanner.pth")
    parser.add_argument("--data-dir", default="data")
    args, _ = parser.parse_known_args()
    return args


# ---------------------------------------------------------------- model / inference


@st.cache_resource(show_spinner="Loading model…")
def load_model(ckpt_path: str, device_name: str) -> tuple[Any, Any, dict[str, Any], torch.device, torch.dtype]:
    from transformers import AutoTokenizer

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if list(ckpt.get("labels", LABELS)) != list(LABELS):
        st.warning(f"Checkpoint labels {ckpt.get('labels')} differ from current LABELS {LABELS}.")
    device = resolve_device(device_name)
    amp_dtype = resolve_dtype(cfg.get("dtype", "bfloat16"), device)

    model = get_embedding_gemma2_spanner(
        model_path=cfg["model_path"],
        num_labels=len(LABELS),
        num_classes=len(CLASSES),
        max_width=cfg["max_width"],
        span_hidden=cfg["span_hidden"],
        dropout=0.0,
        gradient_checkpointing=False,
    )
    missing_heads = load_spanner_state_dict(model, ckpt["model_state_dict"])
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"])
    info = {
        "config": cfg,
        "epoch": ckpt.get("epoch"),
        "best_threshold": (ckpt.get("metrics") or {}).get("best_threshold"),
        # Pre-improvement checkpoints leave the improvement head randomly initialised.
        "has_improvement_head": not any(k.startswith("improvement_classification.") for k in missing_heads),
    }
    return model, tokenizer, info, device, amp_dtype


@torch.inference_mode()
def run_model(
    parquet_path: str,
    ckpt_path: str,
    device_name: str,
    postop_only: bool,
) -> dict[str, Any]:
    """Run the model over all windows of one patient; returns raw spans (with scores), class and improvement probs."""
    model, tokenizer, info, device, amp_dtype = load_model(ckpt_path, device_name)
    cfg = info["config"]
    K = model.K
    ds = Dataset(
        parquet_path,
        tokenizer=tokenizer,
        max_width=K,
        max_length=cfg["max_length"],
        stride=cfg["stride"],
        postop_only=postop_only,
    )
    collate = SpanCollator(pad_token_id=tokenizer.pad_token_id, max_width=K, num_labels=len(LABELS))
    use_amp = device.type in ("cuda", "mps") and amp_dtype != torch.float32

    raw_spans: list[tuple[int, int, str, float, bool]] = []
    class_logits: list[torch.Tensor] = []
    imp_logits: list[torch.Tensor] = []
    n_items = len(ds)
    for i, item in enumerate(ds.items):
        batch = collate([item])
        args = [batch[k].to(device) for k in ("input_ids", "attention_mask", "word_pos", "word_mask")]
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            span_logits, valid, cls_logits, win_imp_logits = model(*args)
        chars = item["word_chars"]
        n_words = int(chars.shape[0])
        first_win = int(item.get("word_offset", 0)) == 0
        last_win = i + 1 >= n_items or ds.doc_index[i + 1] != ds.doc_index[i]
        for s, e, label, score in decode(span_logits.float().cpu(), valid.cpu(), K, MIN_DECODE_THR)[0]:
            clipped = (not first_win and s == 0) or (not last_win and e == n_words - 1)
            raw_spans.append((int(chars[s, 0]), int(chars[e, 1]), label, score, clipped))
        class_logits.append(cls_logits.float().cpu()[0])
        imp_logits.append(win_imp_logits.float().cpu()[0])

    row = ds.data.iloc[0]
    probs = (
        F.softmax(torch.stack(class_logits).mean(0), dim=-1).tolist()
        if class_logits
        else [0.0] * len(CLASSES)
    )
    # Patient-level improvement: softmax of window-mean logits, as in `Trainer.predict_dataset`.
    imp_probs = (
        F.softmax(torch.stack(imp_logits).mean(0), dim=-1).tolist()
        if imp_logits
        else [0.0] * len(IMPROVEMENT)
    )
    window_imp_probs = [F.softmax(lg, dim=-1).tolist() for lg in imp_logits]
    docs = row.get("docs")
    timeline = [
        {"day": d.get("day"), "doc_type": d.get("doc_type", ""), "change": d.get("change")}
        for d in (docs if isinstance(docs, list) else [])
    ]
    gold_imp = row.get("improvement_label", CLASS_IGNORE_INDEX)
    return {
        "doc_id": str(row["doc_id"]),
        "text": str(row["text"]),
        "gold_entities": list(row["entities"]),
        "gold_class": int(row["class_label"]),
        "grade": row.get("grade", ""),
        "raw_spans": raw_spans,
        "class_probs": probs,
        "gold_improvement": int(gold_imp) if pd.notna(gold_imp) else CLASS_IGNORE_INDEX,
        "improvement_probs": imp_probs,
        "window_improvement_probs": window_imp_probs,
        "timeline": timeline,
        "n_windows": n_items,
    }


def _argmax(xs: list[float]) -> int:
    return max(range(len(xs)), key=xs.__getitem__)


def evaluate_folder(
    files: list[str],
    ckpt_path: str,
    device_name: str,
    postop_only: bool,
    cache: dict[tuple, dict[str, Any]],
) -> pd.DataFrame:
    """Run (or reuse cached) inference on every file; one row per patient with gold/pred improvement and class."""
    rows = []
    bar = st.progress(0.0, text="Evaluating folder…")
    for n, f in enumerate(files):
        key = (f, ckpt_path, device_name, postop_only)
        if key not in cache:
            cache[key] = run_model(f, ckpt_path, device_name, postop_only)
        res = cache[key]
        ip, cp = res["improvement_probs"], res["class_probs"]
        rows.append(
            {
                "patient": Path(f).stem,
                "gold_improvement": res["gold_improvement"],
                "pred_improvement": _argmax(ip),
                "improvement_conf": ip[_argmax(ip)],
                "gold_class": res["gold_class"],
                "pred_class": _argmax(cp),
            }
        )
        bar.progress((n + 1) / len(files), text=f"Evaluating folder… {n + 1}/{len(files)}")
    bar.empty()
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- rendering


def _gold_char_spans(entities: list[dict[str, Any]]) -> list[tuple[int, int]]:
    out = []
    for en in entities:
        t = str(en["text"])
        s = int(en["start"]) + len(t) - len(t.lstrip())
        e = int(en["end"]) - len(t) + len(t.rstrip())
        if e > s:
            out.append((s, e))
    return sorted(set(out))


def render_text(
    text: str,
    preds: list[tuple[int, int, str, float]],
    gold: list[tuple[int, int]],
    show_gold: bool,
) -> str:
    """HTML for the patient text: predicted spans as highlights, gold spans as underlines, dates as badges."""
    n = len(text)
    pred_at = [-1] * n
    for pi, (s, e, _, _) in enumerate(preds):
        for c in range(s, min(e, n)):
            pred_at[c] = pi
    gold_at = [False] * n
    if show_gold:
        for s, e in gold:
            for c in range(s, min(e, n)):
                gold_at[c] = True
    gold_set = set(gold)
    dates = [(m.start(), m.end(), m.group(1)) for m in DATE_RE.finditer(text)]
    date_at = [-1] * n
    for di, (s, e, _) in enumerate(dates):
        for c in range(s, e):
            date_at[c] = di

    parts: list[str] = []
    c = 0
    while c < n:
        key = (pred_at[c], gold_at[c], date_at[c])
        c2 = c + 1
        while c2 < n and (pred_at[c2], gold_at[c2], date_at[c2]) == key:
            c2 += 1
        pi, is_gold, di = key
        if di >= 0:
            if c == dates[di][0]:
                parts.append(f'<span class="date">{escape(dates[di][2])}</span>')
            c = c2
            continue
        seg = escape(text[c:c2])
        classes = []
        title = ""
        if pi >= 0:
            s, e, label, score = preds[pi]
            if show_gold and gold:
                classes.append("tp" if (s, e) in gold_set else "fp")
            else:
                classes.append("pred")
            title = f"{label} · score {score:.3f}"
        if is_gold:
            classes.append("gold")
            title = title or "gold span (missed)"
        if classes:
            seg = f'<span class="{" ".join(classes)}" title="{escape(title)}">{seg}</span>'
        parts.append(seg)
        c = c2
    return "".join(parts)


CSS = """
<style>
.doc { white-space: pre-wrap; font-family: ui-sans-serif, system-ui, sans-serif; font-size: 0.92rem;
       line-height: 1.65; max-height: 75vh; overflow-y: auto; padding: 1rem;
       border: 1px solid rgba(128,128,128,.3); border-radius: 8px; }
.doc .pred { background: rgba(250,204,21,.45); border-radius: 3px; }
.doc .tp   { background: rgba(34,197,94,.40); border-radius: 3px; }
.doc .fp   { background: rgba(239,68,68,.35); border-radius: 3px; }
.doc .gold { text-decoration: underline 2px rgba(59,130,246,.9); text-underline-offset: 3px; }
.doc .date { display: inline-block; margin: .6rem 0 .1rem; padding: 0 .5rem; border-radius: 999px;
             font-weight: 600; font-size: .8rem; background: rgba(99,102,241,.2); }
.legend span { margin-right: 1rem; padding: 0 .35rem; border-radius: 3px; }
</style>
"""


# ---------------------------------------------------------------- UI


def _pick_parquet(data_dir: str) -> tuple[str | None, str | None, list[str]]:
    """Return (local path, display name, all Parquet files in the chosen folder) from an upload or a local picker."""
    source = st.sidebar.radio("Input", ["Local file", "Upload"], horizontal=True)
    if source == "Upload":
        up = st.sidebar.file_uploader("Patient Parquet", type=["parquet"])
        if up is None:
            return None, None, []
        data = up.getvalue()
        digest = hashlib.sha1(data).hexdigest()[:12]
        tmp = Path(tempfile.gettempdir()) / "spanner_viewer" / f"{Path(up.name).stem}-{digest}.parquet"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        if not tmp.exists():
            tmp.write_bytes(data)
        return str(tmp), up.name, []

    root = Path(data_dir)
    dirs = sorted({p.parent for p in root.rglob("*.parquet")})
    if not dirs:
        st.sidebar.info(f"No Parquet files under {root}/ — use Upload.")
        return None, None, []
    d = st.sidebar.selectbox("Folder", dirs, format_func=lambda p: str(p))
    files = sorted(d.glob("*.parquet"))
    f = st.sidebar.selectbox("Patient", files, format_func=lambda p: p.stem)
    return str(f), f.name, [str(p) for p in files]


def main() -> None:
    args = _cli_args()
    st.set_page_config(page_title="SpanNER viewer", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    st.sidebar.header("Model")
    ckpt_path = st.sidebar.text_input("Checkpoint", args.checkpoint)
    device_name = st.sidebar.selectbox("Device", ["auto", "cuda", "mps", "cpu"])
    if not Path(ckpt_path).is_file():
        st.error(f"Checkpoint not found: {ckpt_path}")
        return
    _, _, info, _, _ = load_model(ckpt_path, device_name)
    cfg = info["config"]
    st.sidebar.caption(f"epoch {info['epoch']} · K={cfg['max_width']} · max_length={cfg['max_length']}")

    st.sidebar.header("Data")
    path, name, folder_files = _pick_parquet(args.data_dir)
    postop_only = st.sidebar.checkbox("Post-op documents only", value=bool(cfg.get("postop_only", False)))

    st.sidebar.header("Display")
    default_thr = float(info["best_threshold"] or cfg.get("threshold", 0.3))
    thr = st.sidebar.slider("Span threshold", MIN_DECODE_THR, 0.95, default_thr, 0.01)
    show_gold = st.sidebar.checkbox("Show gold spans", value=True)

    if not info["has_improvement_head"]:
        st.warning("This checkpoint has no trained improvement head — improvement predictions are random.")

    cache = st.session_state.setdefault("results", {})
    folder_evals = st.session_state.setdefault("folder_evals", {})
    if folder_files:
        st.sidebar.header("Folder evaluation")
        st.sidebar.caption(f"{len(folder_files)} patient(s) in folder")
        if st.sidebar.button("Evaluate improvement on folder"):
            fkey = (tuple(folder_files), ckpt_path, device_name, postop_only)
            folder_evals[fkey] = evaluate_folder(folder_files, ckpt_path, device_name, postop_only, cache)
            st.session_state["folder_eval_key"] = fkey
        fkey = st.session_state.get("folder_eval_key")
        if fkey is not None and fkey[0] == tuple(folder_files) and fkey in folder_evals:
            render_folder_eval(folder_evals[fkey])

    if path is None:
        st.info("Choose a patient Parquet file in the sidebar.")
        return

    key = (path, ckpt_path, device_name, postop_only)
    if key not in cache:
        with st.spinner(f"Running model on {name}…"):
            cache[key] = run_model(path, ckpt_path, device_name, postop_only)
    res = cache[key]

    preds = dedup_char_spans([sp for sp in res["raw_spans"] if sp[3] > thr])
    gold = _gold_char_spans(res["gold_entities"])
    has_gold = bool(gold)

    st.title(res["doc_id"])
    st.caption(f"{name} · {len(res['text']):,} chars · {res['n_windows']} window(s)")

    # --- classification
    probs = res["class_probs"]
    pred_cls = max(range(len(probs)), key=probs.__getitem__)
    gold_cls = res["gold_class"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Clavien-Dindo", ID2CLASS[pred_cls], f"{probs[pred_cls]:.0%} confidence", delta_color="off")
    c2.metric("Gold", ID2CLASS.get(gold_cls, "—"))
    c3.metric("Predicted spans", len(preds))
    if has_gold:
        m = span_metrics([preds], [res["gold_entities"]])
        c4.metric("Span exact F1", f"{m['exact_f1']:.2f}", f"overlap F1 {m['overlap_f1']:.2f}", delta_color="off")
    else:
        c4.metric("Gold spans", "none")

    prob_df = pd.DataFrame({"class": [ID2CLASS[i] for i in range(len(probs))], "probability": probs})
    st.bar_chart(prob_df, x="class", y="probability", horizontal=True, height=260, sort=False)

    # --- improvement (latest visible day)
    st.subheader("Improvement at latest day")
    imp_probs = res["improvement_probs"]
    pred_imp = _argmax(imp_probs)
    gold_imp = res["gold_improvement"]
    has_gold_imp = gold_imp in ID2IMPROVEMENT
    i1, i2, i3 = st.columns(3)
    i1.metric("Predicted", ID2IMPROVEMENT[pred_imp], f"{imp_probs[pred_imp]:.0%} confidence", delta_color="off")
    i2.metric("Gold", ID2IMPROVEMENT[gold_imp] if has_gold_imp else "—")
    if has_gold_imp:
        ok = pred_imp == gold_imp
        i3.metric("Result", "✅ correct" if ok else "❌ wrong", f"p(gold) {imp_probs[gold_imp]:.0%}", delta_color="off")
    else:
        i3.metric("Result", "no gold label")
    imp_df = pd.DataFrame(
        {"improvement": [ID2IMPROVEMENT[i] for i in range(len(imp_probs))], "probability": imp_probs}
    )
    st.bar_chart(imp_df, x="improvement", y="probability", horizontal=True, height=150, sort=False)

    # --- text
    legend = (
        '<span class="tp">correct</span><span class="fp">false positive</span>'
        '<span class="gold" style="text-decoration:underline 2px rgba(59,130,246,.9)">gold</span>'
        if has_gold and show_gold
        else '<span class="pred">predicted span</span>'
    )
    st.markdown(f'<div class="legend doc" style="padding:.25rem;border:none">{legend}</div>', unsafe_allow_html=True)
    tab_text, tab_spans, tab_imp = st.tabs(["Text", "Spans", "Improvement"])
    with tab_text:
        html = render_text(res["text"], preds, gold, show_gold and has_gold)
        st.markdown(f'<div class="doc">{html}</div>', unsafe_allow_html=True)
    with tab_spans:
        gold_set = set(gold)
        rows = [
            {
                "text": res["text"][s:e],
                "score": round(score, 3),
                "label": label,
                "start": s,
                "end": e,
                **({"match": "exact" if (s, e) in gold_set else "—"} if has_gold else {}),
            }
            for s, e, label, score in sorted(preds, key=lambda x: -x[3])
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        if has_gold:
            pred_set = {(s, e) for s, e, _, _ in preds}
            missed = [{"text": res["text"][s:e], "start": s, "end": e} for s, e in gold if (s, e) not in pred_set]
            st.subheader(f"Missed gold spans ({len(missed)})")
            st.dataframe(pd.DataFrame(missed), hide_index=True)
    with tab_imp:
        st.markdown("**Per-window probabilities** (patient prediction = softmax of mean window logits)")
        win_rows = [
            {
                "window": w,
                "pred": ID2IMPROVEMENT[_argmax(pw)],
                **{ID2IMPROVEMENT[c]: round(pw[c], 3) for c in range(len(pw))},
            }
            for w, pw in enumerate(res["window_improvement_probs"])
        ]
        st.dataframe(pd.DataFrame(win_rows), hide_index=True)
        st.markdown("**Gold `change` per document** (gold label = latest day with a valid value)")
        if res["timeline"]:
            st.dataframe(pd.DataFrame(res["timeline"]), hide_index=True)
        else:
            st.caption("No per-document timeline available.")


def render_folder_eval(df: pd.DataFrame) -> None:
    """Main-area summary of improvement (and Clavien-Dindo) performance across a folder."""
    with st.expander(f"Folder evaluation — {len(df)} patient(s)", expanded=True):
        im = classification_metrics(
            df["gold_improvement"].tolist(),
            df["pred_improvement"].tolist(),
            num_classes=len(IMPROVEMENT),
            names=ID2IMPROVEMENT,
        )
        cm_cls = classification_metrics(df["gold_class"].tolist(), df["pred_class"].tolist())
        n_ignored = len(df) - im["total"]
        a, b, c, d = st.columns(4)
        a.metric("Improvement accuracy", f"{im['accuracy']:.3f}", f"{im['correct']}/{im['total']}", delta_color="off")
        b.metric("Improvement macro F1", f"{im['macro_f1']:.3f}", f"weighted {im['weighted_f1']:.3f}", delta_color="off")
        c.metric("Unlabelled (ignored)", n_ignored)
        d.metric("Clavien-Dindo accuracy", f"{cm_cls['accuracy']:.3f}", f"macro F1 {cm_cls['macro_f1']:.3f}",
                 delta_color="off")
        names = [ID2IMPROVEMENT[i] for i in range(len(IMPROVEMENT))]
        left, right = st.columns(2)
        with left:
            st.markdown("**Per-class**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "class": v["name"],
                            "support": v["support"],
                            "predicted": v["pred"],
                            "precision": round(v["precision"], 3),
                            "recall": round(v["recall"], 3),
                            "f1": round(v["f1"], 3),
                        }
                        for v in im["per_class"].values()
                    ]
                ),
                hide_index=True,
            )
        with right:
            st.markdown("**Confusion matrix** (rows = gold, cols = predicted)")
            st.dataframe(pd.DataFrame(im["confusion_matrix"], index=names, columns=names))
        st.markdown("**Per patient**")
        view = df.assign(
            gold_improvement=df["gold_improvement"].map(lambda x: ID2IMPROVEMENT.get(int(x), "—")),
            pred_improvement=df["pred_improvement"].map(ID2IMPROVEMENT),
            improvement_conf=df["improvement_conf"].round(3),
            gold_class=df["gold_class"].map(lambda x: ID2CLASS.get(int(x), "—")),
            pred_class=df["pred_class"].map(ID2CLASS),
        )
        st.dataframe(view, hide_index=True)


if __name__ == "__main__":  # streamlit runs scripts as __main__
    main()
