"""Remove selected columns from Parquet files.

Add the column names you want to drop to the COLUMNS_TO_REMOVE list below,
then run:

    python remove_columns.py [--parquet-dir DIR] [--in-place]

By default the cleaned files are written next to the originals with a
'.cleaned.parquet' suffix; use --in-place to overwrite the original files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pyarrow.parquet as pq

COLUMNS_TO_REMOVE: list[str] = [
   "reason",
   "note",
   "has_content",
   "day_num",
   "op_start",
   "op_end"
]


def remove_columns(path: Path, columns: list[str], in_place: bool) -> None:
    table = pq.read_table(path)
    existing = [c for c in columns if c in table.column_names]
    missing = [c for c in columns if c not in table.column_names]
    for col in missing:
        print(f"  warning: column '{col}' not found in {path.name}, skipping")
    if not existing:
        print(f"  nothing to remove in {path.name}")
        return
    table = table.drop_columns(existing)
    out_path = path if in_place else path.with_suffix(".cleaned.parquet")
    pq.write_table(table, out_path)
    print(f"  removed {existing} -> {out_path.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet-dir",
        type=Path,
        default=Path(__file__).parent / "parquet",
        help="Directory with parquet files (default: ./parquet)",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite original files instead of writing '.cleaned.parquet' copies",
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="Specific parquet files to process (default: all in --parquet-dir)",
    )
    args = parser.parse_args()

    if not COLUMNS_TO_REMOVE:
        print("COLUMNS_TO_REMOVE is empty - edit the list in this script first.")
        return 1

    files = args.files or sorted(args.parquet_dir.glob("*.parquet"))
    if not files:
        print(f"No parquet files found in {args.parquet_dir}")
        return 1

    print(f"Columns to remove: {COLUMNS_TO_REMOVE}")
    for path in files:
        print(f"Processing {path.name}")
        remove_columns(path, COLUMNS_TO_REMOVE, args.in_place)
    return 0


if __name__ == "__main__":
    sys.exit(main())
