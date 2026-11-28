"""Streamlit viewer for random *training* samples from `src.datasets.dataset` (no model needed).

Shows the merged patient text exactly as the model sees it (after the optional train-time
augmentation), gold spans as colorful highlights, date markers as badges, and the
Clavien-Dindo classification target.

    uv run streamlit run src/dataset_viewer_app.py
    uv run streamlit run src/dataset_viewer_app.py -- --data-dir data
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.datasets.dataset import (  # noqa: E402
    CLASSES,
    ID2CLASS,
    LABELS,
    _build_windows_for_patient,
    align_char_spans_to_words,
    augment_documents,
    load_patient_parquet,
    merge_documents,
    resolve_parquet_paths,
    split_words,
)

DATE_RE = re.compile(r"<date>([^<]+)</date>")

# One hue per class: green (no issue) -> red/purple (severe / death).
CLASS_COLORS = {
    "NO ISSUE": "#16a34a",
    "I": "#65a30d",
    "II": "#ca8a04",
    "IIIa": "#ea580c",
    "IIIb": "#dc2626",
    "IVa": "#be123c",
    "IVb": "#9d174d",
    "V": "#581c87",
}
# Rotating span palette so adjacent spans are distinguishable.
SPAN_HUES = [48, 200, 330, 140, 25, 265, 175, 0]


def _cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--tokenizer", default="google/embeddinggemma-2")
    args, _ = parser.parse_known_args()
    return args


# ---------------------------------------------------------------- data


@st.cache_resource(show_spinner="Loading patients…")
def load_records(dirs: tuple[str, ...], postop_only: bool) -> list[dict[str, Any]]:
    paths = resolve_parquet_paths(list(dirs))
    return [load_patient_parquet(p, postop_only=postop_only) for p in paths]


@st.cache_resource(show_spinner="Loading tokenizer…")
def load_tokenizer(name: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def build_sample(
    rec: dict[str, Any],
    *,
    seed: int,
    augment: bool,
    final_report_drop_prob: float,
    max_drop_newest_frac: float,
) -> dict[str, Any]:
    """Reproducibly augment one patient record and return text, char spans and removed documents."""
    docs = rec["docs"]
    if augment:
        kept = augment_documents(
            docs,
            rng=random.Random(seed),
            final_report_drop_prob=final_report_drop_prob,
            max_drop_newest_frac=max_drop_newest_frac,
        )
    else:
        kept = list(docs)
    kept_ids = {id(d) for d in kept}
    removed = [d for d in docs if id(d) not in kept_ids]
    text, entities = merge_documents(kept)
    return {**rec, "docs": kept, "text": text, "entities": entities, "removed": removed}


def word_spans_to_chars(
    spans: list[tuple[int, int, int]], word_chars: Any
) -> list[tuple[int, int, int]]:
    return [(int(word_chars[s][0]), int(word_chars[e][1]), lbl) for s, e, lbl in spans]


# ---------------------------------------------------------------- rendering


def span_style(idx: int) -> str:
    h = SPAN_HUES[idx % len(SPAN_HUES)]
    return (
        f"background:hsla({h},90%,55%,.32);"
        f"box-shadow:inset 0 -2px 0 hsla({h},85%,40%,.9);"
    )


def render_text(text: str, char_spans: list[tuple[int, int, int]], base: int = 0) -> str:
    """HTML: spans as colorful highlights (numbered), literal `<date>` markers tinted inline.

    `char_spans` are absolute offsets; `base` is the offset of `text` within the full patient text.
    """
    n = len(text)
    span_at = [-1] * n
    for si, (s, e, _) in enumerate(char_spans):
        for c in range(max(0, s - base), min(e - base, n)):
            span_at[c] = si
    dates = [(m.start(), m.end(), m.group(1)) for m in DATE_RE.finditer(text)]
    date_at = [-1] * n
    for di, (s, e, _) in enumerate(dates):
        for c in range(s, e):
            date_at[c] = di

    parts: list[str] = []
    c = 0
    while c < n:
        key = (span_at[c], date_at[c])
        c2 = c + 1
        while c2 < n and (span_at[c2], date_at[c2]) == key:
            c2 += 1
        si, di = key
        if di >= 0:
            # Literal `<date>D+X</date>` exactly as the model sees it, just tinted.
            parts.append(f'<span class="date">{escape(text[c:c2])}</span>')
        elif si >= 0:
            s, _, lbl = char_spans[si]
            tag = f'<sup class="sid">{si + 1}</sup>' if c == s - base else ""
            title = f"#{si + 1} · {LABELS[lbl]}"
            parts.append(
                f'<span class="span" style="{span_style(si)}" title="{escape(title)}">'
                f"{tag}{escape(text[c:c2])}</span>"
            )
        else:
            parts.append(escape(text[c:c2]))
        c = c2
    return "".join(parts)


def class_badge(class_id: int, grade: str, dc: Any) -> str:
    name = ID2CLASS.get(class_id, "IGNORE")
    color = CLASS_COLORS.get(name, "#6b7280")
    chips = "".join(
        f'<span class="cchip" style="{"background:" + CLASS_COLORS[c] + ";color:#fff" if c == name else ""}">'
        f"{escape(c)}</span>"
        for c in CLASSES
    )
    return (
        f'<div class="cls"><div class="cbig" style="background:{color}">{escape(name)}</div>'
        f'<div><div class="cmeta">Clavien-Dindo target · class id {class_id}'
        f' · grade={escape(str(grade) or "—")} · dindo_clavien={escape(str(dc))}</div>'
        f'<div class="cchips">{chips}</div></div></div>'
    )


CSS = """
<style>
.doc { white-space: pre-wrap; font-family: ui-sans-serif, system-ui, sans-serif; font-size: .92rem;
       line-height: 1.7; }
.doc .span { border-radius: 3px; padding: 0 1px; }
.doc .sid { font-size: .62rem; font-weight: 700; opacity: .75; margin-right: 2px; }
.doc .date { font-family: ui-monospace, monospace; font-size: .85rem; color: rgb(99,102,241); font-weight: 600; }
.cls { display: flex; gap: 1rem; align-items: center; margin: .25rem 0 1rem; }
.cbig { color: #fff; font-weight: 800; font-size: 1.6rem; padding: .35rem 1.1rem; border-radius: 10px;
        min-width: 5.5rem; text-align: center; }
.cmeta { font-size: .85rem; opacity: .75; margin-bottom: .35rem; }
.cchip { display: inline-block; font-size: .75rem; padding: .05rem .5rem; margin-right: .3rem;
         border-radius: 999px; border: 1px solid rgba(128,128,128,.35); }
</style>
"""


# ---------------------------------------------------------------- UI


def main() -> None:
    args = _cli_args()
    st.set_page_config(page_title="Dataset viewer", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    # --- data selection
    st.sidebar.header("Data")
    root = Path(args.data_dir)
    all_dirs = sorted(str(p.parent) for p in {p for p in root.rglob("*.parquet")})
    all_dirs = sorted(set(all_dirs))
    if not all_dirs:
        st.error(f"No Parquet files under {root}/")
        return
    default_dirs = [d for d in all_dirs if Path(d).name.startswith("parquet") and "validation" not in d]
    dirs = st.sidebar.multiselect("Folders", all_dirs, default=default_dirs or all_dirs[:1])
    postop_only = st.sidebar.checkbox("Post-op documents only", value=False)
    if not dirs:
        st.info("Select at least one folder.")
        return
    records = load_records(tuple(dirs), postop_only)
    if not records:
        st.error("No patients loaded.")
        return

    # --- augmentation
    st.sidebar.header("Augmentation")
    augment = st.sidebar.checkbox("Train-time augmentation", value=True)
    fr_prob = st.sidebar.slider("Final report drop prob", 0.0, 1.0, 0.5, 0.05, disabled=not augment)
    newest_frac = st.sidebar.slider("Max newest D+X drop fraction", 0.0, 1.0, 0.3, 0.05, disabled=not augment)

    # --- windowing
    st.sidebar.header("Windows")
    use_tok = st.sidebar.checkbox("Tokenize into training windows", value=True)
    tok_name = st.sidebar.text_input("Tokenizer", args.tokenizer, disabled=not use_tok)
    max_length = st.sidebar.number_input("max_length", 64, 32768, 8192, 64, disabled=not use_tok)
    stride = st.sidebar.number_input("stride", 0, 4096, 128, 16, disabled=not use_tok)
    max_width = st.sidebar.number_input("max_width (K)", 1, 64, 22, 1)

    # --- sample picking
    state = st.session_state
    if "idx" not in state or state.idx >= len(records):
        state.idx = random.randrange(len(records))
        state.seed = random.randrange(2**31)

    st.sidebar.header("Sample")
    class_filter = st.sidebar.multiselect("Only classes", list(CLASSES), default=[])
    c1, c2 = st.sidebar.columns(2)
    if c1.button("🎲 Random patient", width="stretch"):
        pool = [
            i for i, r in enumerate(records)
            if not class_filter or ID2CLASS.get(r["class_label"]) in class_filter
        ]
        if pool:
            state.idx = random.choice(pool)
        state.seed = random.randrange(2**31)
    if c2.button("🔁 Re-augment", width="stretch", disabled=not augment):
        state.seed = random.randrange(2**31)
    ids = [r["doc_id"] for r in records]
    picked = st.sidebar.selectbox("Patient", range(len(records)), index=state.idx, format_func=lambda i: ids[i])
    if picked != state.idx:
        state.idx = picked
    state.seed = int(st.sidebar.number_input("Augmentation seed", 0, 2**31 - 1, int(state.seed)))

    rec = records[state.idx]
    sample = build_sample(
        rec,
        seed=state.seed,
        augment=augment,
        final_report_drop_prob=fr_prob,
        max_drop_newest_frac=newest_frac,
    )
    text = sample["text"]
    words, word_chars = split_words(text)
    word_spans = align_char_spans_to_words(sample["entities"], word_chars)
    in_width = [sp for sp in word_spans if sp[1] - sp[0] < max_width]

    # The training sample: one (random, like `Dataset.__getitem__`) window, or the whole patient text.
    view_text, base, view_spans = text, 0, word_spans_to_chars(in_width, word_chars)
    if use_tok:
        windows = _build_windows_for_patient(
            doc_idx=state.idx,
            record=sample,
            tokenizer=load_tokenizer(tok_name),
            max_length=int(max_length),
            stride=int(stride),
            max_width=int(max_width),
        )
        if windows:
            win = random.Random(state.seed).choice(windows)
            wc = win["word_chars"]
            base, end = int(wc[0, 0]), int(wc[-1, 1])
            view_text = text[base:end]
            view_spans = word_spans_to_chars(win["spans"], wc)

    st.markdown(
        class_badge(sample["class_label"], sample["grade"], sample["dindo_clavien"])
        + f'<div class="doc">{render_text(view_text, view_spans, base)}</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":  # streamlit runs scripts as __main__
    main()
