"""Compute word, token, and `<span>` length statistics in `content` / `content_annotated` for SYN-XXXX cases.

Usage examples:
    # Print per-case table and summary statistics for all SYN-*.parquet files:
    uv run python data/count_content_tokens.py

    # Print summary statistics only (including span length distributions):
    uv run python data/count_content_tokens.py --summary-only

    # Analyze only files that already have `content_annotated`:
    uv run python data/count_content_tokens.py --only-annotated --summary-only

    # Filter to postoperative documents (D+0 and later):
    uv run python data/count_content_tokens.py --postop-only --summary-only

    # Export per-case counts to CSV:
    uv run python data/count_content_tokens.py --csv /tmp/content_counts.csv

    # Compute exact subword token counts with a HuggingFace tokenizer (if transformers is installed):
    uv run python data/count_content_tokens.py --tokenizer google/gemma-2-2b
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pyarrow.parquet as pq

WORD_PUNCT_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SPAN_RE = re.compile(r"<span>(.*?)</span>", re.DOTALL)
DAY_RE = re.compile(r"^D([+-]\d+)")


@dataclass(frozen=True)
class SpanSample:
    """Single extracted `<span>...</span>` occurrence with its token lengths."""

    case_id: str
    grade: str
    text: str
    words: int
    regex_tokens: int
    chars: int
    model_tokens: int | None = None


@dataclass(frozen=True)
class CaseStats:
    """Word, token, and span length statistics for a single patient Parquet file."""

    case_id: str
    grade: str
    total_docs: int
    non_empty_docs: int
    words: int
    regex_tokens: int
    chars: int
    max_doc_words: int
    has_annotated: bool
    span_count: int = 0
    span_words: int = 0
    span_regex_tokens: int = 0
    span_chars: int = 0
    max_span_regex_tokens: int = 0
    model_tokens: int | None = None
    span_model_tokens: int | None = None
    max_span_model_tokens: int | None = None
    spans: tuple[SpanSample, ...] = field(default_factory=tuple)


def parse_day_offset(dx: object) -> int | None:
    """Parse signed day offset from a 'D-X' string (e.g. 'D-3' -> -3, 'D+5' -> 5)."""
    if dx is None:
        return None
    m = DAY_RE.match(str(dx).strip())
    return int(m.group(1)) if m else None


def load_tokenizer_counter(name: str) -> Callable[[str], int]:
    """Load an optional HuggingFace or tiktoken tokenizer and return a text->token_count function."""
    try:
        import tiktoken

        try:
            enc = tiktoken.encoding_for_model(name)
        except KeyError:
            enc = tiktoken.get_encoding(name)
        return lambda text: len(enc.encode(text))
    except Exception:
        pass

    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(name)
        return lambda text: len(tok.encode(text, add_special_tokens=False))
    except ImportError as exc:
        raise RuntimeError(
            f"Could not load tokenizer '{name}'. Install 'transformers' or 'tiktoken' to use --tokenizer."
        ) from exc


def compute_case_stats(
    path: Path,
    *,
    postop_only: bool = False,
    token_counter: Callable[[str], int] | None = None,
) -> CaseStats:
    """Compute word/token/span statistics across `content` and `content_annotated` of one Parquet case."""
    schema_names = set(pq.read_schema(path).names)
    has_annotated = "content_annotated" in schema_names
    cols = [
        c
        for c in ("pseudonym", "grade", "D-X", "content", "content_annotated")
        if c in schema_names
    ]
    table = pq.read_table(path, columns=cols)
    rows = table.to_pylist()

    first = rows[0] if rows else {}
    case_id = str(first.get("pseudonym") or path.stem)
    grade = str(first.get("grade") or "")

    total_docs = 0
    non_empty_docs = 0
    total_words = 0
    total_regex_tokens = 0
    total_chars = 0
    max_doc_words = 0
    total_model_tokens = 0 if token_counter is not None else None

    extracted_spans: list[SpanSample] = []

    for row in rows:
        if postop_only:
            day = parse_day_offset(row.get("D-X"))
            if day is not None and day < 0:
                continue
        total_docs += 1
        content = row.get("content") or ""
        if content.strip():
            non_empty_docs += 1
            doc_words = len(content.split())
            total_words += doc_words
            if doc_words > max_doc_words:
                max_doc_words = doc_words
            total_regex_tokens += len(WORD_PUNCT_RE.findall(content))
            total_chars += len(content)
            if token_counter is not None and total_model_tokens is not None:
                total_model_tokens += token_counter(content)

        if has_annotated:
            annotated = row.get("content_annotated") or ""
            if "<span>" in annotated:
                for span_text in SPAN_RE.findall(annotated):
                    sp_words = len(span_text.split())
                    sp_regex_tok = len(WORD_PUNCT_RE.findall(span_text))
                    sp_chars = len(span_text)
                    sp_model_tok = token_counter(span_text) if token_counter is not None else None
                    extracted_spans.append(
                        SpanSample(
                            case_id=case_id,
                            grade=grade,
                            text=span_text,
                            words=sp_words,
                            regex_tokens=sp_regex_tok,
                            chars=sp_chars,
                            model_tokens=sp_model_tok,
                        )
                    )

    span_words = sum(sp.words for sp in extracted_spans)
    span_regex_tokens = sum(sp.regex_tokens for sp in extracted_spans)
    span_chars = sum(sp.chars for sp in extracted_spans)
    max_span_regex_tokens = max((sp.regex_tokens for sp in extracted_spans), default=0)

    if token_counter is not None:
        span_model_tokens: int | None = sum(sp.model_tokens or 0 for sp in extracted_spans)
        max_span_model_tokens: int | None = max((sp.model_tokens or 0 for sp in extracted_spans), default=0)
    else:
        span_model_tokens = None
        max_span_model_tokens = None

    return CaseStats(
        case_id=case_id,
        grade=grade,
        total_docs=total_docs,
        non_empty_docs=non_empty_docs,
        words=total_words,
        regex_tokens=total_regex_tokens,
        chars=total_chars,
        max_doc_words=max_doc_words,
        has_annotated=has_annotated,
        span_count=len(extracted_spans),
        span_words=span_words,
        span_regex_tokens=span_regex_tokens,
        span_chars=span_chars,
        max_span_regex_tokens=max_span_regex_tokens,
        model_tokens=total_model_tokens,
        span_model_tokens=span_model_tokens,
        max_span_model_tokens=max_span_model_tokens,
        spans=tuple(extracted_spans),
    )


def percentile(sorted_values: list[int], q: float) -> float:
    """Compute linear-interpolated percentile q in [0, 100] on a non-empty sorted list."""
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def format_summary_row(label: str, values: list[int]) -> str:
    """Format aggregate statistics for one integer metric."""
    s = sorted(values)
    return (
        f"{label:<22} "
        f"total={sum(s):>10,} | "
        f"min={s[0]:>6,} | "
        f"p50={percentile(s, 50):>7,.0f} | "
        f"mean={statistics.mean(s):>7,.1f} | "
        f"p90={percentile(s, 90):>7,.0f} | "
        f"p95={percentile(s, 95):>7,.0f} | "
        f"p99={percentile(s, 99):>7,.0f} | "
        f"max={s[-1]:>6,}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute word, token, and `<span>` length statistics in `content` and `content_annotated` "
            "for each SYN-XXXX Parquet case."
        )
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="Specific Parquet files to inspect (default: all --glob matches in --parquet-dir).",
    )
    parser.add_argument(
        "--parquet-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "parquet",
        help="Directory with per-case Parquet files (default: data/parquet).",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="SYN-*.parquet",
        help="Filename glob inside --parquet-dir (default: SYN-*.parquet).",
    )
    parser.add_argument(
        "--postop-only",
        action="store_true",
        help="Count only postoperative documents (D+0 and later).",
    )
    parser.add_argument(
        "--only-annotated",
        action="store_true",
        help="Include only Parquet files that have a `content_annotated` column.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional HuggingFace or tiktoken tokenizer name for exact subword token counts.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Only print aggregate summary statistics (omit per-case table).",
    )
    parser.add_argument(
        "--top-longest-spans",
        type=int,
        default=5,
        help="Show the N longest individual spans in the summary (default: 5; 0 to hide).",
    )
    parser.add_argument(
        "--sort-by",
        choices=("case", "words", "regex_tokens", "chars", "model_tokens", "spans", "span_tokens", "max_span"),
        default="case",
        help="Sort order for the per-case table (default: case).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path to write per-case results as CSV.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    files = sorted(args.files) if args.files else sorted(args.parquet_dir.glob(args.glob))
    if not files:
        print(f"No Parquet files found matching '{args.glob}' in {args.parquet_dir}.", file=sys.stderr)
        return 1

    token_counter = load_tokenizer_counter(args.tokenizer) if args.tokenizer else None
    results = [
        compute_case_stats(p, postop_only=args.postop_only, token_counter=token_counter)
        for p in files
    ]
    if args.only_annotated:
        results = [r for r in results if r.has_annotated]
        if not results:
            print("No Parquet files with `content_annotated` found.", file=sys.stderr)
            return 1

    if args.sort_by == "words":
        results.sort(key=lambda r: r.words, reverse=True)
    elif args.sort_by == "regex_tokens":
        results.sort(key=lambda r: r.regex_tokens, reverse=True)
    elif args.sort_by == "chars":
        results.sort(key=lambda r: r.chars, reverse=True)
    elif args.sort_by == "model_tokens" and token_counter is not None:
        results.sort(key=lambda r: r.model_tokens or 0, reverse=True)
    elif args.sort_by == "spans":
        results.sort(key=lambda r: r.span_count, reverse=True)
    elif args.sort_by == "span_tokens":
        results.sort(
            key=lambda r: (r.span_model_tokens if token_counter is not None else r.span_regex_tokens) or 0,
            reverse=True,
        )
    elif args.sort_by == "max_span":
        results.sort(
            key=lambda r: (r.max_span_model_tokens if token_counter is not None else r.max_span_regex_tokens) or 0,
            reverse=True,
        )

    has_tok = token_counter is not None
    if not args.summary_only:
        header = (
            f"{'case_id':<10} {'grade':<5} {'docs':>5} {'non_empty':>9} "
            f"{'words':>7} {'regex_tok':>9} {'chars':>8} "
            f"{'spans':>6} {'sp_words':>8} {'sp_tok':>7} {'max_sp_t':>8}"
        )
        if has_tok:
            header += f" {'model_tok':>10} {'sp_m_tok':>9} {'max_sp_m':>8}"
        print(header)
        print("-" * len(header))
        for r in results:
            if r.has_annotated:
                sp_cols = f"{r.span_count:>6,} {r.span_words:>8,} {r.span_regex_tokens:>7,} {r.max_span_regex_tokens:>8,}"
            else:
                sp_cols = f"{'—':>6} {'—':>8} {'—':>7} {'—':>8}"
            line = (
                f"{r.case_id:<10} {r.grade:<5} {r.total_docs:>5} {r.non_empty_docs:>9} "
                f"{r.words:>7,} {r.regex_tokens:>9,} {r.chars:>8,} {sp_cols}"
            )
            if has_tok:
                m_sp = f"{(r.span_model_tokens or 0):>9,} {(r.max_span_model_tokens or 0):>8,}" if r.has_annotated else f"{'—':>9} {'—':>8}"
                line += f" {(r.model_tokens or 0):>10,} {m_sp}"
            print(line)
        print()

    scope = "post-op (D+0+)" if args.postop_only else "all documents"
    print(f"Content summary across {len(results)} cases ({scope}):")
    print(format_summary_row("words", [r.words for r in results]))
    print(format_summary_row("regex_tokens", [r.regex_tokens for r in results]))
    print(format_summary_row("chars", [r.chars for r in results]))
    print(format_summary_row("non_empty_docs", [r.non_empty_docs for r in results]))
    print(format_summary_row("max_doc_words", [r.max_doc_words for r in results]))
    if has_tok:
        print(format_summary_row("model_tokens", [r.model_tokens or 0 for r in results]))

    annotated_cases = [r for r in results if r.has_annotated]
    all_spans = [sp for r in annotated_cases for sp in r.spans]
    if annotated_cases:
        print(
            f"\nSpan summary across {len(annotated_cases)} annotated cases "
            f"({len(all_spans):,} total spans, {scope}):"
        )
        print(format_summary_row("spans_per_case", [r.span_count for r in annotated_cases]))
        print(format_summary_row("case_span_words", [r.span_words for r in annotated_cases]))
        print(format_summary_row("case_span_regex_tok", [r.span_regex_tokens for r in annotated_cases]))
        if all_spans:
            print(format_summary_row("span_len_words", [sp.words for sp in all_spans]))
            print(format_summary_row("span_len_regex_tok", [sp.regex_tokens for sp in all_spans]))
            print(format_summary_row("span_len_chars", [sp.chars for sp in all_spans]))
            if has_tok:
                print(format_summary_row("case_span_model_tok", [r.span_model_tokens or 0 for r in annotated_cases]))
                print(format_summary_row("span_len_model_tok", [sp.model_tokens or 0 for sp in all_spans]))

        ann_total_words = sum(r.words for r in annotated_cases)
        ann_total_regex_tok = sum(r.regex_tokens for r in annotated_cases)
        ann_span_words = sum(r.span_words for r in annotated_cases)
        ann_span_regex_tok = sum(r.span_regex_tokens for r in annotated_cases)
        w_pct = (100.0 * ann_span_words / ann_total_words) if ann_total_words else 0.0
        t_pct = (100.0 * ann_span_regex_tok / ann_total_regex_tok) if ann_total_regex_tok else 0.0
        ratio_line = (
            f"Positive token ratio: words={ann_span_words:,}/{ann_total_words:,} ({w_pct:.2f}%) | "
            f"regex_tokens={ann_span_regex_tok:,}/{ann_total_regex_tok:,} ({t_pct:.2f}%)"
        )
        if has_tok:
            ann_total_m = sum(r.model_tokens or 0 for r in annotated_cases)
            ann_span_m = sum(r.span_model_tokens or 0 for r in annotated_cases)
            m_pct = (100.0 * ann_span_m / ann_total_m) if ann_total_m else 0.0
            ratio_line += f" | model_tokens={ann_span_m:,}/{ann_total_m:,} ({m_pct:.2f}%)"
        print(ratio_line)

        if all_spans and args.top_longest_spans > 0:
            sort_key = (
                (lambda sp: (sp.model_tokens or 0, sp.regex_tokens, sp.chars))
                if has_tok
                else (lambda sp: (sp.regex_tokens, sp.words, sp.chars))
            )
            top_spans = sorted(all_spans, key=sort_key, reverse=True)[: args.top_longest_spans]
            print(f"\nTop {len(top_spans)} longest individual spans:")
            for sp in top_spans:
                m_part = f", model_tok={sp.model_tokens}" if has_tok else ""
                print(
                    f"  {sp.case_id} (grade={sp.grade:<4}) | "
                    f"words={sp.words:>2}, regex_tok={sp.regex_tokens:>2}, chars={sp.chars:>3}{m_part} | {sp.text!r}"
                )

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "case_id",
            "grade",
            "total_docs",
            "non_empty_docs",
            "words",
            "regex_tokens",
            "chars",
            "max_doc_words",
            "has_annotated",
            "span_count",
            "span_words",
            "span_regex_tokens",
            "span_chars",
            "max_span_regex_tokens",
        ]
        if has_tok:
            fieldnames.extend(["model_tokens", "span_model_tokens", "max_span_model_tokens"])
        with args.csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                row_dict = {
                    "case_id": r.case_id,
                    "grade": r.grade,
                    "total_docs": r.total_docs,
                    "non_empty_docs": r.non_empty_docs,
                    "words": r.words,
                    "regex_tokens": r.regex_tokens,
                    "chars": r.chars,
                    "max_doc_words": r.max_doc_words,
                    "has_annotated": r.has_annotated,
                    "span_count": r.span_count if r.has_annotated else "",
                    "span_words": r.span_words if r.has_annotated else "",
                    "span_regex_tokens": r.span_regex_tokens if r.has_annotated else "",
                    "span_chars": r.span_chars if r.has_annotated else "",
                    "max_span_regex_tokens": r.max_span_regex_tokens if r.has_annotated else "",
                }
                if has_tok:
                    row_dict["model_tokens"] = r.model_tokens
                    row_dict["span_model_tokens"] = r.span_model_tokens if r.has_annotated else ""
                    row_dict["max_span_model_tokens"] = r.max_span_model_tokens if r.has_annotated else ""
                writer.writerow(row_dict)
        print(f"\nWrote CSV to {args.csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
