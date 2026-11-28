"""PyTorch Dataset and SpanCollator for SYN-XXXX clinical Parquet files (`detector_gemma2.py`).

For each patient Parquet file:
1. Loads all non-empty documents in chronological (`doc_index`) order.
2. Merges them into a single patient text, inserting `<date>D+X</date>` markup whenever the
   relative day (`D-X`) changes.
3. Extracts `<span>...</span>` annotations from `content_annotated` (when present) as exact
   character positions in the merged text and aligns them to word-level `(start_word, end_word, label_id)`
   span positions for `SpanNER` (`src/modeling/detector_gemma2.py`).
4. Optionally (`augment=True`, training only) re-merges each patient on every access after randomly
   removing the final report ("ZÁVĚREČNÁ ZPRÁVA") and up to 30% of the newest `D+X` documents.
5. When a HuggingFace tokenizer is provided, tokenizes into sliding windows producing
   `input_ids`, `attention_mask`, `word_pos`, `word_mask`, `word_chars`, dense span `targets`
   of shape `[B, N * K, C]`, and classification `class_labels` / `improvement_labels` of shape `[B]`
   for cross-entropy. `improvement_labels` is the `change` value of the latest-day document.

Test with any Parquet file:
    uv run python -m src.datasets.dataset data/parquet/SYN-0001.parquet
    uv run python -m src.datasets.dataset data/parquet/SYN-0088.parquet --postop-only --max-width 18
    uv run python -m src.datasets.dataset data/parquet/SYN-0001.parquet --tokenizer google/embeddinggemma-2
"""

from __future__ import annotations

import argparse
import glob
import math
import random
import re
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import torch
import torch.utils.data as data


LABELS = [
    "IMPORTANT",
]

LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}
DEFAULT_LABEL = LABELS[0]

SPAN_RE = re.compile(r"<span>(.*?)</span>", re.DOTALL)
DAY_RE = re.compile(r"^D([+-]\d+)")
# Keeps `<date>D+X</date>` as a single token and preserves clinical numbers/units (e.g. 38,6, 85/53, µkat/l)
# while separating boundary punctuation so 100% of gold spans align cleanly to word boundaries.
CLINICAL_WORD_RE = re.compile(
    r"<date>[^<]+</date>|[\w]+(?:[.,:/+\-][\w]+)*|[^\w\s]",
    re.UNICODE,
)


CLASSES = {
    "NO ISSUE": 0,
    "I": 1,
    "II": 2,
    "IIIa": 3,
    "IIIb": 4,
    "IVa": 5,
    "IVb": 6,
    "V": 7,
}

IMPROVEMENT: dict[str, int] = {
    "no improvement": 0,
    "better": 1,
    "worse": 2,
}
ID2IMPROVEMENT: dict[int, str] = {idx: name for name, idx in IMPROVEMENT.items()}


ID2CLASS: dict[int, str] = {idx: name for name, idx in CLASSES.items()}
CLASS_IGNORE_INDEX = -100

FINAL_REPORT_DOC_TYPE = "INP.ZaverecnaZprava"
FINAL_REPORT_MARKER = "ZÁVĚREČNÁ ZPRÁVA"


def resolve_class_label(
    grade: object = None,
    dindo_clavien: object = None,
    *,
    ignore_index: int = CLASS_IGNORE_INDEX,
) -> int:
    """Map a patient's Clavien-Dindo `grade` / `dindo_clavien` to a class index for CrossEntropyLoss."""
    if grade is not None and not (isinstance(grade, float) and pd.isna(grade)):
        grade_str = str(grade).strip()
        if grade_str in CLASSES:
            return CLASSES[grade_str]
        if grade_str == "0":
            return CLASSES["NO ISSUE"]

    if dindo_clavien is not None and not (isinstance(dindo_clavien, float) and pd.isna(dindo_clavien)):
        try:
            dc = int(dindo_clavien)
        except (TypeError, ValueError):
            dc = -1
        if dc in ID2CLASS:
            return dc

    return ignore_index

def resolve_improvement_label(change: object, *, ignore_index: int = CLASS_IGNORE_INDEX) -> int:
    """Map a `change` value ("no improvement" / "better" / "worse") to a class index for CrossEntropyLoss."""
    if change is None or (isinstance(change, float) and pd.isna(change)):
        return ignore_index
    key = str(change).strip().lower().replace("_", " ")
    return IMPROVEMENT.get(key, ignore_index)


def improvement_label_from_docs(
    docs: Sequence[dict[str, Any]],
    *,
    ignore_index: int = CLASS_IGNORE_INDEX,
) -> int:
    """Improvement class of the latest (maximum `day`) document that has a valid `change` value.

    Ties on the same day are resolved by the last document in chronological (`doc_index`) order.
    """
    best_day: int | None = None
    best_label = ignore_index
    for doc in docs:
        day = doc.get("day")
        label = resolve_improvement_label(doc.get("change"), ignore_index=ignore_index)
        if day is None or label == ignore_index:
            continue
        if best_day is None or day >= best_day:
            best_day, best_label = day, label
    return best_label


def parse_day_offset(dx: object) -> int | None:
    """Parse signed day offset from a 'D-X' string (e.g. 'D-3' -> -3, 'D+5' -> 5)."""
    if dx is None:
        return None
    m = DAY_RE.match(str(dx).strip())
    return int(m.group(1)) if m else None


def extract_spans_from_annotated(annotated: str) -> tuple[str, list[tuple[int, int]]]:
    """Strip `<span>...</span>` tags and return `(clean_text, [(start, end), ...])`."""
    if not annotated or "<span>" not in annotated:
        return annotated, []

    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    cursor = 0
    for match in SPAN_RE.finditer(annotated):
        before = annotated[cursor : match.start()]
        if before:
            parts.append(before)
            pos += len(before)
        inner = match.group(1)
        parts.append(inner)
        if inner:
            spans.append((pos, pos + len(inner)))
        pos += len(inner)
        cursor = match.end()

    tail = annotated[cursor:]
    if tail:
        parts.append(tail)
    return "".join(parts), spans


def split_words(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Split text into word tokens and their exact `(char_start, char_end)` offsets."""
    words: list[str] = []
    chars: list[tuple[int, int]] = []
    for m in CLINICAL_WORD_RE.finditer(text):
        words.append(m.group(0))
        chars.append((m.start(), m.end()))
    return words, chars


def align_char_spans_to_words(
    entities: Sequence[dict[str, Any]],
    word_chars: Sequence[tuple[int, int]],
) -> list[tuple[int, int, int]]:
    """Map character-level entity dicts to inclusive word-index spans `(start_word, end_word, label_id)`."""
    if not entities or not word_chars:
        return []

    word_spans: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for ent in entities:
        cs = int(ent["start"])
        ce = int(ent["end"])
        label = str(ent.get("label", DEFAULT_LABEL))
        label_id = LABEL2ID.get(label, 0)

        first_w: int | None = None
        last_w: int | None = None
        for idx, (ws, we) in enumerate(word_chars):
            if we <= cs:
                continue
            if ws >= ce:
                break
            if first_w is None:
                first_w = idx
            last_w = idx

        if first_w is not None and last_w is not None:
            span = (first_w, last_w, label_id)
            if span not in seen:
                seen.add(span)
                word_spans.append(span)

    word_spans.sort()
    return word_spans


def merge_documents(
    docs: Sequence[dict[str, Any]],
    *,
    label: str = DEFAULT_LABEL,
) -> tuple[str, list[dict[str, Any]]]:
    """Merge per-document `{dx, text, spans}` dicts into one patient text with `<date>D+X</date>` headers.

    Returns `(merged_text, entities)` where entities carry character offsets in the merged text.
    """
    chunks: list[str] = []
    entities: list[dict[str, Any]] = []
    cursor = 0
    current_day: str | None = None

    for doc in docs:
        clean_text = doc["text"]
        dx = doc["dx"]
        if chunks:
            sep = "\n\n"
            chunks.append(sep)
            cursor += len(sep)

        if dx != current_day:
            date_header = f"<date>{dx}</date>\n"
            chunks.append(date_header)
            cursor += len(date_header)
            current_day = dx

        doc_offset = cursor
        chunks.append(clean_text)
        cursor += len(clean_text)

        for ls, le in doc["spans"]:
            entities.append(
                {
                    "start": doc_offset + ls,
                    "end": doc_offset + le,
                    "text": clean_text[ls:le],
                    "label": label,
                }
            )

    return "".join(chunks), entities


def is_final_report(doc: dict[str, Any]) -> bool:
    """True for the discharge summary (`INP.ZaverecnaZprava` / text containing "ZÁVĚREČNÁ ZPRÁVA")."""
    return doc.get("doc_type") == FINAL_REPORT_DOC_TYPE or FINAL_REPORT_MARKER in doc.get("text", "")


def augment_documents(
    docs: Sequence[dict[str, Any]],
    *,
    rng: random.Random | None = None,
    final_report_drop_prob: float = 0.5,
    max_drop_newest_frac: float = 0.3,
) -> list[dict[str, Any]]:
    """Randomly hide information so the model must infer the outcome from limited data.

    1. With probability `final_report_drop_prob`, removes the final report ("ZÁVĚREČNÁ ZPRÁVA").
    2. Removes the newest `k ~ U{0, floor(max_drop_newest_frac * n)}` postoperative (`D+X`, X >= 0)
       documents, where `n` is the number of postoperative documents remaining after step 1.
    """
    rng = rng or random
    kept = list(docs)

    if final_report_drop_prob > 0 and rng.random() < final_report_drop_prob:
        kept = [d for d in kept if not is_final_report(d)]

    postop_idx = [i for i, d in enumerate(kept) if d.get("day") is not None and d["day"] >= 0]
    max_drop = int(math.floor(max_drop_newest_frac * len(postop_idx)))
    if max_drop > 0:
        k = rng.randint(0, max_drop)
        if k > 0:
            # Docs are in chronological `doc_index` order, so the newest are the last ones.
            drop = set(postop_idx[-k:])
            kept = [d for i, d in enumerate(kept) if i not in drop]

    # Never return an empty patient.
    return kept if kept else list(docs)


def load_patient_parquet(
    path: str | Path,
    *,
    postop_only: bool = False,
    label: str = DEFAULT_LABEL,
) -> dict[str, Any]:
    """Load one SYN-XXXX Parquet file and merge all non-empty documents into a single text.

    Inserts `<date>D+X</date>` markup whenever the relative day (`D-X`) changes and extracts
    all `<span>...</span>` decision spans as exact character offsets in the merged text.
    """
    parquet_path = Path(path)
    df = pd.read_parquet(parquet_path)
    if "doc_index" in df.columns:
        df = df.sort_values("doc_index", kind="stable")

    has_annotated = "content_annotated" in df.columns
    first_row = df.iloc[0] if len(df) > 0 else None
    doc_id = (
        str(first_row["pseudonym"])
        if first_row is not None and "pseudonym" in df.columns and pd.notna(first_row["pseudonym"])
        else parquet_path.stem
    )
    grade = (
        str(first_row["grade"])
        if first_row is not None and "grade" in df.columns and pd.notna(first_row["grade"])
        else ""
    )
    dindo_clavien = (
        int(first_row["dindo_clavien"])
        if first_row is not None and "dindo_clavien" in df.columns and pd.notna(first_row["dindo_clavien"])
        else None
    )

    docs: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        dx_raw = row.get("D-X")
        dx = str(dx_raw).strip() if dx_raw is not None and pd.notna(dx_raw) else "unknown"
        day_num = parse_day_offset(dx)
        if postop_only and day_num is not None and day_num < 0:
            continue

        raw_content = row.get("content")
        content = "" if raw_content is None or (isinstance(raw_content, float) and pd.isna(raw_content)) else str(raw_content)
        if not content.strip():
            continue

        if has_annotated:
            raw_ann = row.get("content_annotated")
            annotated = "" if raw_ann is None or (isinstance(raw_ann, float) and pd.isna(raw_ann)) else str(raw_ann)
            clean_text, local_spans = extract_spans_from_annotated(annotated)
            # Fall back to `content` if `content_annotated` was empty.
            if not clean_text and content:
                clean_text, local_spans = content, []
        else:
            clean_text, local_spans = content, []

        raw_type = row.get("typ_dokumentu")
        doc_type = str(raw_type) if raw_type is not None and pd.notna(raw_type) else ""
        docs.append(
            {
                "dx": dx,
                "day": day_num,
                "doc_type": doc_type,
                "text": clean_text,
                "spans": local_spans,
                "change": row.get("change"),
            }
        )

    merged_text, entities = merge_documents(docs, label=label)
    class_label = resolve_class_label(grade, dindo_clavien)
    return {
        "doc_id": doc_id,
        "path": str(parquet_path),
        "text": merged_text,
        "entities": entities,
        "grade": grade,
        "dindo_clavien": dindo_clavien,
        "class_label": class_label,
        "improvement_label": improvement_label_from_docs(docs),
        "docs": docs,
    }


def resolve_parquet_paths(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    """Expand a file path, directory, glob string, or sequence of paths into sorted `.parquet` Paths."""
    items = [paths] if isinstance(paths, (str, Path)) else list(paths)
    resolved: list[Path] = []
    seen: set[Path] = set()

    for item in items:
        s = str(item)
        p = Path(s)
        if any(ch in s for ch in "*?["):
            candidates = sorted(Path(m) for m in glob.glob(s))
        elif p.is_dir():
            candidates = sorted(p.glob("*.parquet"))
        else:
            candidates = [p]
        for c in candidates:
            if c not in seen:
                seen.add(c)
                resolved.append(c)
    return resolved


def _tokenize_words(words: list[str], tokenizer: Any) -> list[list[int]]:
    """Tokenize pre-split words into per-word subword ID lists."""
    if not words:
        return []

    unk_id = tokenizer.unk_token_id
    if unk_id is None:
        unk_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    try:
        enc = tokenizer(
            words,
            is_split_into_words=True,
            add_special_tokens=False,
            truncation=False,
        )
        word_ids = enc.word_ids()
        if word_ids is not None:
            per_word: list[list[int]] = [[] for _ in range(len(words))]
            for tok_id, wid in zip(enc["input_ids"], word_ids):
                if wid is not None:
                    per_word[wid].append(int(tok_id))
            return [ids if ids else [int(unk_id)] for ids in per_word]
    except Exception:
        pass

    per_word = []
    for idx, w in enumerate(words):
        prefix = " " if idx > 0 else ""
        ids = tokenizer.encode(prefix + w, add_special_tokens=False)
        per_word.append([int(t) for t in ids] if ids else [int(unk_id)])
    return per_word


def _record_improvement_label(record: dict[str, Any]) -> int:
    """Improvement class of a record: explicit `improvement_label`, else derived from its `docs`."""
    raw = record.get("improvement_label")
    if raw is not None and not (isinstance(raw, float) and pd.isna(raw)):
        return int(raw)
    docs = record.get("docs")
    if isinstance(docs, list):
        return improvement_label_from_docs(docs)
    return resolve_improvement_label(record.get("change"))


def _build_windows_for_patient(
    doc_idx: int,
    record: dict[str, Any],
    tokenizer: Any,
    *,
    max_length: int,
    stride: int,
    max_width: int,
) -> list[dict[str, Any]]:
    """Slice one merged patient text into overlapping word-aligned token windows for `SpanNER`."""
    text: str = record["text"]
    entities: list[dict[str, Any]] = record["entities"]
    words, word_chars = split_words(text)
    if not words:
        return []

    gold_word_spans = align_char_spans_to_words(entities, word_chars)
    per_word_subwords = _tokenize_words(words, tokenizer)
    raw_class_label = record.get("class_label")
    class_label = (
        int(raw_class_label)
        if raw_class_label is not None and not (isinstance(raw_class_label, float) and pd.isna(raw_class_label))
        else resolve_class_label(record.get("grade"), record.get("dindo_clavien"))
    )
    improvement_label = _record_improvement_label(record)

    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    has_bos = 1 if bos_id is not None else 0
    has_eos = 1 if eos_id is not None else 0
    content_budget = max(1, max_length - has_bos - has_eos)

    windows: list[dict[str, Any]] = []
    num_words = len(words)
    w0 = 0

    while w0 < num_words:
        input_ids: list[int] = [int(bos_id)] if bos_id is not None else []
        word_pos: list[int] = []
        subword_count = 0
        w1 = w0

        while w1 < num_words:
            subs = per_word_subwords[w1]
            if w1 > w0 and subword_count + len(subs) > content_budget:
                break
            if w1 == w0 and len(subs) > content_budget:
                subs = subs[:content_budget]
            word_pos.append(len(input_ids))
            input_ids.extend(subs)
            subword_count += len(subs)
            w1 += 1

        if eos_id is not None:
            input_ids.append(int(eos_id))

        local_spans = [
            (s - w0, e - w0, lbl)
            for s, e, lbl in gold_word_spans
            if w0 <= s and e < w1 and (e - s) < max_width
        ]

        windows.append(
            {
                "doc_id": record["doc_id"],
                "doc_idx": doc_idx,
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "word_pos": torch.tensor(word_pos, dtype=torch.long),
                "word_chars": torch.tensor(word_chars[w0:w1], dtype=torch.long),
                "spans": local_spans,
                "word_offset": w0,
                "grade": record.get("grade", ""),
                "dindo_clavien": record.get("dindo_clavien"),
                "class_label": class_label,
                "improvement_label": improvement_label,
            }
        )

        if w1 >= num_words:
            break

        # Step back by `stride` subword tokens (and at least `max_width` words) to avoid cutting boundary spans.
        back_tokens = 0
        back_words = 0
        next_w0 = w1
        while next_w0 > w0 + 1 and (back_tokens < stride or back_words < max_width):
            next_w0 -= 1
            back_tokens += len(per_word_subwords[next_w0])
            back_words += 1
        w0 = next_w0 if next_w0 > w0 else w1

    return windows


class Dataset(data.Dataset):
    """Dataset of merged SYN-XXXX patient texts and span positions for `SpanNER`.

    Args:
        source: Parquet file path, directory, glob pattern, list of paths, or an already-loaded
            DataFrame with `text` and `entities` columns.
        tokenizer: Optional HuggingFace tokenizer. When provided, each patient is converted into
            word-aligned sliding windows ready for `SpanCollator` and `SpanNER`. When `None`,
            each item corresponds to one full patient with `text`, `words`, `word_chars`,
            `entities` (char offsets), and `spans` (word-index `(start, end, label_id)` positions).
        max_width: Maximum span width `K` in words (matching `SpanNER(..., max_width=K)`).
        max_length: Maximum subword sequence length per window when `tokenizer` is provided.
        stride: Subword token overlap between consecutive windows for long patients.
        postop_only: If True, include only postoperative documents (`D+0` and later).
        augment: If True, every `__getitem__` re-merges the patient's documents after random
            removal (see `augment_documents`): the final report ("ZÁVĚREČNÁ ZPRÁVA") is dropped with
            probability `final_report_drop_prob`, and up to `max_drop_newest_frac` of the newest
            `D+X` documents are dropped. Use only for the training split.
        final_report_drop_prob: Probability of removing the final report when `augment=True`.
        max_drop_newest_frac: Maximum fraction of newest postoperative documents removed when `augment=True`.
    """

    def __init__(
        self,
        source: str | Path | Sequence[str | Path] | pd.DataFrame,
        tokenizer: Any | None = None,
        *,
        max_width: int = 10,
        max_length: int = 8192,
        stride: int = 512,
        postop_only: bool = False,
        augment: bool = False,
        final_report_drop_prob: float = 0.5,
        max_drop_newest_frac: float = 0.3,
    ) -> None:
        self.tokenizer = tokenizer
        self.augment = augment
        self.final_report_drop_prob = final_report_drop_prob
        self.max_drop_newest_frac = max_drop_newest_frac
        self.max_width = max_width
        self.max_length = max_length
        self.stride = stride
        self.postop_only = postop_only

        if isinstance(source, pd.DataFrame):
            if "text" in source.columns and "entities" in source.columns:
                records = source.to_dict(orient="records")
                for rec in records:
                    raw_cl = rec.get("class_label")
                    if raw_cl is None or (isinstance(raw_cl, float) and pd.isna(raw_cl)):
                        rec["class_label"] = resolve_class_label(rec.get("grade"), rec.get("dindo_clavien"))
                    else:
                        rec["class_label"] = int(raw_cl)
                    rec["improvement_label"] = _record_improvement_label(rec)
            else:
                raise ValueError("DataFrame input must contain 'text' and 'entities' columns.")
        else:
            file_paths = resolve_parquet_paths(source)
            if not file_paths:
                raise FileNotFoundError(f"No Parquet files found for source: {source}")
            records = [load_patient_parquet(p, postop_only=postop_only) for p in file_paths]

        self.records = records
        self.data = pd.DataFrame(records)
        self.items: list[dict[str, Any]] = []
        self.doc_index: list[int] = []
        # Position of each item among its patient's windows (used to pick the matching augmented window).
        self.window_pos: list[int] = []

        for doc_idx, rec in enumerate(records):
            if tokenizer is not None:
                windows = _build_windows_for_patient(
                    doc_idx=doc_idx,
                    record=rec,
                    tokenizer=tokenizer,
                    max_length=max_length,
                    stride=stride,
                    max_width=max_width,
                )
                for pos, win in enumerate(windows):
                    self.items.append(win)
                    self.doc_index.append(doc_idx)
                    self.window_pos.append(pos)
            else:
                self.items.append(self._build_raw_item(doc_idx, rec))
                self.doc_index.append(doc_idx)
                self.window_pos.append(0)

    @staticmethod
    def _build_raw_item(doc_idx: int, rec: dict[str, Any]) -> dict[str, Any]:
        words, word_chars = split_words(rec["text"])
        word_spans = align_char_spans_to_words(rec["entities"], word_chars)
        return {
            "doc_id": rec["doc_id"],
            "doc_idx": doc_idx,
            "text": rec["text"],
            "words": words,
            "word_chars": torch.tensor(word_chars, dtype=torch.long)
            if word_chars
            else torch.zeros((0, 2), dtype=torch.long),
            "entities": rec["entities"],
            "spans": word_spans,
            "grade": rec.get("grade", ""),
            "dindo_clavien": rec.get("dindo_clavien"),
            "class_label": rec["class_label"],
            "improvement_label": _record_improvement_label(rec),
        }

    def _augmented_record(self, rec: dict[str, Any]) -> dict[str, Any]:
        docs = augment_documents(
            rec["docs"],
            final_report_drop_prob=self.final_report_drop_prob,
            max_drop_newest_frac=self.max_drop_newest_frac,
        )
        text, entities = merge_documents(docs)
        # Improvement is re-derived from the latest day still visible after augmentation.
        return {
            **rec,
            "text": text,
            "entities": entities,
            "docs": docs,
            "improvement_label": improvement_label_from_docs(docs),
        }

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        doc_idx = self.doc_index[index]
        rec = self.records[doc_idx]
        if not self.augment or not isinstance(rec.get("docs"), list):
            return self.items[index]

        aug_rec = self._augmented_record(rec)
        if self.tokenizer is None:
            return self._build_raw_item(doc_idx, aug_rec)

        windows = _build_windows_for_patient(
            doc_idx=doc_idx,
            record=aug_rec,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            stride=self.stride,
            max_width=self.max_width,
        )
        if not windows:
            return self.items[index]
        pos = self.window_pos[index]
        # Truncated patients may have fewer windows than the original; pick a random one then.
        return windows[pos] if pos < len(windows) else random.choice(windows)


class SpanCollator:
    """Collate tokenized `Dataset` window items into a batch for `SpanNER` (`detector_gemma2.py`).

    Produces:
        - `input_ids`: `[B, L]` long
        - `attention_mask`: `[B, L]` long
        - `word_pos`: `[B, N]` long (first subword index for each word)
        - `word_mask`: `[B, N]` bool
        - `targets`: `[B, N * K, C]` float (`1.0` at `s * K + (e - s)` for each gold span `(s, e, label_id)`)
        - `class_labels`: `[B]` long (class index in `0..len(CLASSES)-1`, or `-100` if unknown, for `CrossEntropyLoss`)
        - `improvement_labels`: `[B]` long (index into `IMPROVEMENT` of the `change` value at the latest
          visible day, or `-100` if unknown, for `CrossEntropyLoss`)
        - `word_chars`: list of `[N_i, 2]` character-offset tensors
        - `spans`: list of per-item `(start_word, end_word, label_id)` position lists
        - `doc_ids`: list of patient IDs
        - `doc_indices`: `[B]` long
    """

    def __init__(
        self,
        pad_token_id: int | None,
        max_width: int = 18,
        num_labels: int = len(LABELS),
    ) -> None:
        self.pad_token_id = 0 if pad_token_id is None else int(pad_token_id)
        self.max_width = max_width
        self.num_labels = num_labels

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        B = len(batch)
        L = max(len(item["input_ids"]) for item in batch)
        N = max(len(item["word_pos"]) for item in batch)
        K = self.max_width

        input_ids = torch.full((B, L), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((B, L), dtype=torch.long)
        word_pos = torch.zeros((B, N), dtype=torch.long)
        word_mask = torch.zeros((B, N), dtype=torch.bool)
        targets = torch.zeros((B, N * K, self.num_labels), dtype=torch.float32)

        for b, item in enumerate(batch):
            ids = item["input_ids"]
            wp = item["word_pos"]
            input_ids[b, : len(ids)] = ids
            attention_mask[b, : len(ids)] = 1
            word_pos[b, : len(wp)] = wp
            word_mask[b, : len(wp)] = True

            for s, e, lbl in item["spans"]:
                width_idx = e - s
                if 0 <= s and e < len(wp) and 0 <= width_idx < K and 0 <= lbl < self.num_labels:
                    targets[b, s * K + width_idx, lbl] = 1.0

        class_labels = torch.tensor(
            [
                int(item["class_label"])
                if "class_label" in item and item["class_label"] is not None
                else resolve_class_label(item.get("grade"), item.get("dindo_clavien"))
                for item in batch
            ],
            dtype=torch.long,
        )
        improvement_labels = torch.tensor(
            [_record_improvement_label(item) for item in batch],
            dtype=torch.long,
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "word_pos": word_pos,
            "word_mask": word_mask,
            "targets": targets,
            "class_labels": class_labels,
            "improvement_labels": improvement_labels,
            "word_chars": [item["word_chars"] for item in batch],
            "spans": [item["spans"] for item in batch],
            "doc_ids": [item["doc_id"] for item in batch],
            "doc_indices": torch.tensor([item["doc_idx"] for item in batch], dtype=torch.long),
        }


def get_dataloader(
    paths: str | Path | Sequence[str | Path] | pd.DataFrame,
    tokenizer: Any,
    *,
    max_width: int = 18,
    max_length: int = 8192,
    stride: int = 128,
    batch_size: int = 8,
    shuffle: bool = True,
    postop_only: bool = False,
    num_workers: int = 0,
    augment: bool = False,
    final_report_drop_prob: float = 0.5,
    max_drop_newest_frac: float = 0.3,
) -> data.DataLoader:
    """Create a DataLoader yielding `SpanNER`-ready batches for SYN Parquet files."""
    ds = Dataset(
        paths,
        tokenizer=tokenizer,
        max_width=max_width,
        max_length=max_length,
        stride=stride,
        postop_only=postop_only,
        augment=augment,
        final_report_drop_prob=final_report_drop_prob,
        max_drop_newest_frac=max_drop_newest_frac,
    )
    collate = SpanCollator(
        pad_token_id=tokenizer.pad_token_id,
        max_width=max_width,
        num_labels=len(LABELS),
    )
    return data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate,
    )


# Alias kept for backward compatibility
get_dataloaders = get_dataloader


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect merged patient text (<date>D+X</date>) and SpanNER span positions for SYN Parquet files."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        default=["data/parquet/SYN-0001.parquet"],
        help="One or more SYN-*.parquet files, globs, or directories (default: data/parquet/SYN-0001.parquet).",
    )
    parser.add_argument(
        "--postop-only",
        action="store_true",
        help="Include only postoperative documents (D+0 and later).",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=18,
        help="Maximum span width K in words for SpanNER (default: 18).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=8192,
        help="Maximum subword tokens per window when --tokenizer is provided (default: 8192).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=128,
        help="Subword overlap between sliding windows when --tokenizer is provided (default: 128).",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Apply random final-report / newest-D+X removal augmentation to the inspected items.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional HuggingFace tokenizer name (e.g. google/embeddinggemma-2) to test full batching.",
    )
    parser.add_argument(
        "--preview-words",
        type=int,
        default=4096,
        help="Number of words of merged text to print per patient (default: print full text; 0 to hide).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_cli_args()

    # 1. Inspect raw merged text + word-level span positions (works offline with any parquet)
    raw_ds = Dataset(
        args.paths,
        tokenizer=None,
        max_width=args.max_width,
        postop_only=args.postop_only,
        augment=args.augment,
    )
    print(f"Loaded {len(raw_ds)} patient(s) from {args.paths}")
    for item in raw_ds:
        text = item["text"]
        words = item["words"]
        word_chars = item["word_chars"]
        spans = item["spans"]
        entities = item["entities"]
        dates = re.findall(r"<date>[^<]+</date>", text)

        cls_id = item["class_label"]
        cls_name = ID2CLASS.get(cls_id, "IGNORE")
        imp_id = item["improvement_label"]
        imp_name = ID2IMPROVEMENT.get(imp_id, "IGNORE")
        print(
            f"\n=== {item['doc_id']} | grade={item['grade']} (dc={item['dindo_clavien']}, "
            f"class={cls_id}:{cls_name}, improvement={imp_id}:{imp_name}) | "
            f"chars={len(text):,} | words={len(words):,} | dates={len(dates)} | spans={len(spans)} ==="
        )
        print(f"Date markers: {' '.join(dates)}")
        if args.preview_words is None:
            print(f"\n--- Merged text (full, {len(words):,} words) ---")
            print(text)
        elif args.preview_words > 0:
            shown = min(args.preview_words, len(words))
            end_char = int(word_chars[shown - 1, 1]) if shown > 0 else 0
            print(f"\n--- Merged text preview (first {shown:,} of {len(words):,} words) ---")
            print(text[:end_char])
            if shown < len(words):
                print(f"... [truncated {len(words) - shown:,} words; omit --preview-words to see all] ...")

        print(f"\n--- Span positions (start_word, end_word, label_id) [max_width={args.max_width}] ---")
        over_width = 0
        for s, e, lbl in spans:
            width = e - s + 1
            if width > args.max_width:
                over_width += 1
            cs, ce = int(word_chars[s, 0]), int(word_chars[e, 1])
            flat_idx = s * args.max_width + (e - s)
            flag = " [>max_width]" if width > args.max_width else ""
            print(
                f"  ({s:>4}, {e:>4}, {lbl}={LABELS[lbl]}) | w={width:>2} | flat={flat_idx:>6} | "
                f"chars=[{cs}:{ce}] | {text[cs:ce]!r}{flag}"
            )
        if over_width:
            print(f"  Note: {over_width} span(s) exceed max_width={args.max_width}.")
        # Verify exact alignment between word-indexed spans and extracted entities
        assert len(spans) == len(entities), f"Span alignment mismatch: {len(spans)} vs {len(entities)}"

    # 2. Optional full tokenizer + SpanCollator verification
    if args.tokenizer:
        from transformers import AutoTokenizer

        print(f"\nLoading tokenizer '{args.tokenizer}'...")
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        loader = get_dataloader(
            args.paths,
            tok,
            max_width=args.max_width,
            max_length=args.max_length,
            stride=args.stride,
            batch_size=4,
            shuffle=False,
            postop_only=args.postop_only,
        )
        batch = next(iter(loader))
        print(
            f"Tokenized windows: {len(loader.dataset)} | First batch shapes: "
            f"input_ids={tuple(batch['input_ids'].shape)}, "
            f"attention_mask={tuple(batch['attention_mask'].shape)}, "
            f"word_pos={tuple(batch['word_pos'].shape)}, "
            f"word_mask={tuple(batch['word_mask'].shape)}, "
            f"targets={tuple(batch['targets'].shape)}, "
            f"positive_targets={int(batch['targets'].sum().item())}, "
            f"class_labels={tuple(batch['class_labels'].shape)} {batch['class_labels'].tolist()}, "
            f"improvement_labels={tuple(batch['improvement_labels'].shape)} {batch['improvement_labels'].tolist()}"
        )
