"""Convert each patient's clinical XML file into a single Parquet file with a 'D-X' day column."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DAY_TIME_RE = re.compile(r"^(D[+-]\d+)(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?$")

PARQUET_SCHEMA = pa.schema(
    [
        ("pseudonym", pa.string()),
        ("D-X", pa.string()),
        ("day_num", pa.int32()),
        ("doc_index", pa.int32()),
        ("typ_dokumentu", pa.string()),
        ("reason", pa.string()),
        ("date_start", pa.string()),
        ("date_end", pa.string()),
        ("has_content", pa.bool_()),
        ("note", pa.string()),
        ("content", pa.string()),
        ("metadata_json", pa.string()),
        ("dg", pa.string()),
        ("op_start", pa.string()),
        ("op_end", pa.string()),
        ("dt_prijeti", pa.string()),
        ("dt_propusteni", pa.string()),
        ("dindo_clavien", pa.int32()),
        ("grade", pa.string()),
        ("dindo_clavien_raw", pa.string()),
        ("sex", pa.string()),
        ("age_at_op", pa.int32()),
    ]
)


def parse_day_and_time(value: str) -> tuple[str, int, tuple[int, int, int]]:
    """Extract day label (e.g. 'D-1'), signed integer offset, and (H, M, S) tuple."""
    match = DAY_TIME_RE.match(value.strip())
    if not match:
        return ("unknown", 999_999, (0, 0, 0))
    day_label = match.group(1)
    day_num = int(day_label[1:])
    hms = (
        int(match.group(2) or 0),
        int(match.group(3) or 0),
        int(match.group(4) or 0),
    )
    return (day_label, day_num, hms)


def load_labels(labels_path: Path | None) -> dict[str, dict[str, str]]:
    """Load patient-level labels from semicolon-delimited labels.csv if present."""
    if labels_path is None or not labels_path.is_file():
        return {}
    labels: dict[str, dict[str, str]] = {}
    with labels_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            pid = (row.get("pseudonym") or "").strip()
            if pid:
                labels[pid] = row
    return labels


def xml_to_rows(
    xml_path: Path,
    labels_by_id: dict[str, dict[str, str]],
    only_with_content: bool = False,
) -> tuple[str, list[dict[str, object]]]:
    """Parse one patient XML file into chronologically sorted row dicts."""
    pseudonym = xml_path.stem.removesuffix("_documents_content")
    root = ET.parse(xml_path).getroot()
    operation = root.find("Operation")
    op_attrs = dict(operation.attrib) if operation is not None else {}
    redcap = operation.find("REDCap") if operation is not None else root.find("REDCap")
    rc_attrs = dict(redcap.attrib) if redcap is not None else {}

    doc_elements = (
        operation.findall("Document") if operation is not None else root.findall(".//Document")
    )

    label_row = labels_by_id.get(pseudonym, {})
    dc_val = int(label_row["dindo_clavien"]) if label_row.get("dindo_clavien") else None
    age_val = int(label_row["_age_at_op"]) if label_row.get("_age_at_op") else None

    parsed_docs: list[tuple[int, tuple[int, int, int], int, dict[str, object]]] = []
    for raw_idx, elem in enumerate(doc_elements):
        content = (elem.findtext("Content") or "").strip("\n")
        has_content = bool(content.strip())
        if only_with_content and not has_content:
            continue

        date_start = elem.attrib.get("DateStart", "")
        day_label, day_num, hms = parse_day_and_time(date_start)

        metadata: dict[str, str] = {}
        meta_el = elem.find("Metadata")
        if meta_el is not None:
            for item in meta_el.findall("Item"):
                key = item.attrib.get("Key", "")
                if key:
                    metadata[key] = (item.text or "").strip()

        row: dict[str, object] = {
            "pseudonym": pseudonym,
            "D-X": day_label,
            "day_num": day_num,
            "doc_index": 0,
            "typ_dokumentu": elem.attrib.get("TypDokumentu", ""),
            "reason": elem.attrib.get("Reason", ""),
            "date_start": date_start,
            "date_end": elem.attrib.get("DateEnd", ""),
            "has_content": has_content,
            "note": (elem.findtext("Note") or "").strip(),
            "content": content,
            "metadata_json": json.dumps(metadata, ensure_ascii=False),
            "dg": rc_attrs.get("dg", ""),
            "op_start": op_attrs.get("op_start", ""),
            "op_end": op_attrs.get("op_end", ""),
            "dt_prijeti": op_attrs.get("DTPrijeti", ""),
            "dt_propusteni": op_attrs.get("DTPropusteni", ""),
            "dindo_clavien": dc_val,
            "grade": label_row.get("grade"),
            "dindo_clavien_raw": label_row.get("dindo_clavien_raw"),
            "sex": label_row.get("_sex"),
            "age_at_op": age_val,
        }
        parsed_docs.append((day_num, hms, raw_idx, row))

    parsed_docs.sort(key=lambda item: (item[0], item[1], item[2]))
    rows: list[dict[str, object]] = []
    for doc_idx, (_, _, _, row) in enumerate(parsed_docs, start=1):
        row["doc_index"] = doc_idx
        rows.append(row)

    return pseudonym, rows


def write_patient_parquet(
    xml_path: Path,
    output_dir: Path,
    labels_by_id: dict[str, dict[str, str]],
    only_with_content: bool = False,
) -> tuple[Path, int]:
    """Write a single patient's documents into <output_dir>/<pseudonym>.parquet."""
    pseudonym, rows = xml_to_rows(
        xml_path=xml_path,
        labels_by_id=labels_by_id,
        only_with_content=only_with_content,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{pseudonym}.parquet"
    table = pa.Table.from_pylist(rows, schema=PARQUET_SCHEMA)
    pq.write_table(table, out_path, compression="snappy")
    return out_path, len(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Export each patient XML file to a single Parquet file with column 'D-X'."
    )
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent,
        help="Input XML file or directory of XML files (default: script directory).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "parquet",
        help="Output directory for per-patient .parquet files (default: ./parquet).",
    )
    parser.add_argument(
        "-l",
        "--labels",
        type=Path,
        default=Path(__file__).resolve().parent / "labels.csv",
        help="Optional path to labels.csv (default: ./labels.csv).",
    )
    parser.add_argument(
        "--only-with-content",
        action="store_true",
        help="Exclude metadata-only documents with empty <Content>.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    if args.input.is_file():
        xml_files = [args.input]
    elif args.input.is_dir():
        xml_files = sorted(args.input.glob("*.xml"))
    else:
        print(f"Input path not found: {args.input}", file=sys.stderr)
        return 1

    if not xml_files:
        print(f"No XML files found at: {args.input}", file=sys.stderr)
        return 1

    labels_by_id = load_labels(args.labels)
    total_rows = 0
    for xml_path in xml_files:
        _, count = write_patient_parquet(
            xml_path=xml_path,
            output_dir=args.output,
            labels_by_id=labels_by_id,
            only_with_content=args.only_with_content,
        )
        total_rows += count

    print(
        f"Wrote {len(xml_files)} Parquet file(s) ({total_rows} document rows) to '{args.output}'."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
