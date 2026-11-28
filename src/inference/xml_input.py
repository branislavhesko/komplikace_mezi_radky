"""Standalone conversion of a patient documents XML into the merged model-input text.

Reproduces exactly what the training data went through:
`data/xml_to_parquet.py` (XML -> per-patient Parquet, chronological `doc_index`) followed by
`src.datasets.dataset.load_patient_parquet` (merge non-empty documents, `<date>D±X</date>` headers).
Depends only on the standard library.

    from src.inference.xml_input import xml_to_model_text

    text = xml_to_model_text("data/original/SYN-0001_documents_content.xml")  # path
    text = xml_to_model_text(xml_string_or_bytes)                              # raw XML
    result = inferencer.predict(text)   # span offsets index into `text`
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import re
import xml.etree.ElementTree as ET

# Same pattern as data/xml_to_parquet.py (DAY_TIME_RE).
_DAY_TIME_RE = re.compile(r"^(D[+-]\d+)(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?$")
_UNKNOWN_DAY = ("unknown", 999_999, (0, 0, 0))


def _parse_day_and_time(value: str) -> tuple[str, int, tuple[int, int, int]]:
    m = _DAY_TIME_RE.match(value.strip())
    if not m:
        return _UNKNOWN_DAY
    label = m.group(1)
    return label, int(label[1:]), (int(m.group(2) or 0), int(m.group(3) or 0), int(m.group(4) or 0))


def _parse_root(xml: str | bytes | Path) -> ET.Element:
    if isinstance(xml, bytes):
        return ET.fromstring(xml)
    if isinstance(xml, Path):
        return ET.parse(xml).getroot()
    if xml.lstrip().startswith("<"):
        return ET.fromstring(xml)
    return ET.parse(xml).getroot()  # str path


def merge_document_text(documents: Iterable[tuple[str, str]]) -> tuple[str, list[tuple[int, int]]]:
    """Join (DateStart, content) pairs in order and return each report's character range."""
    chunks: list[str] = []
    offsets: list[tuple[int, int]] = []
    cursor = 0
    current_day: str | None = None
    for date_start, content in documents:
        if not content.strip():
            offsets.append((cursor, cursor))
            continue
        day, _, _ = _parse_day_and_time(date_start)
        if chunks:
            chunks.append("\n\n")
            cursor += 2
        if day != current_day:
            header = f"<date>{day}</date>\n"
            chunks.append(header)
            cursor += len(header)
            current_day = day
        offsets.append((cursor, cursor + len(content)))
        chunks.append(content)
        cursor += len(content)
    return "".join(chunks), offsets


def xml_to_model_text(xml: str | bytes | Path, *, postop_only: bool = False) -> str:
    """Convert a `<PatientDocuments>` XML (file path, XML string, or bytes) to the merged patient text
    the model was trained on.

    Documents are ordered by (day, time, original position); empty documents are dropped; documents
    are joined with a blank line and a `<date>D±X</date>` line is inserted whenever the day changes.
    With `postop_only=True`, documents before the operation day (D-1 and earlier) are skipped.
    """
    root = _parse_root(xml)
    operation = root.find("Operation")
    elements = operation.findall("Document") if operation is not None else root.findall(".//Document")

    docs: list[tuple[int, tuple[int, int, int], int, str, str]] = []
    for raw_idx, el in enumerate(elements):
        content = (el.findtext("Content") or "").strip("\n")
        date_start = el.attrib.get("DateStart", "")
        _, day_num, hms = _parse_day_and_time(date_start)
        if not postop_only or day_num >= 0:
            docs.append((day_num, hms, raw_idx, date_start, content))
    docs.sort(key=lambda d: (d[0], d[1], d[2]))

    text, _ = merge_document_text((date_start, content) for _, _, _, date_start, content in docs)
    return text
