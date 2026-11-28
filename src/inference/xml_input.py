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

from pathlib import Path
import re
import xml.etree.ElementTree as ET

# Same patterns as data/xml_to_parquet.py (DAY_TIME_RE) and src/datasets/dataset.py (DAY_RE).
_DAY_TIME_RE = re.compile(r"^(D[+-]\d+)(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?$")
_DAY_RE = re.compile(r"^D([+-]\d+)")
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
        day_label, day_num, hms = _parse_day_and_time(el.attrib.get("DateStart", ""))
        docs.append((day_num, hms, raw_idx, day_label, content))
    docs.sort(key=lambda d: (d[0], d[1], d[2]))

    chunks: list[str] = []
    current_day: str | None = None
    for _, _, _, day_label, content in docs:
        dx = day_label.strip()
        if postop_only:
            m = _DAY_RE.match(dx)
            if m and int(m.group(1)) < 0:
                continue
        if not content.strip():
            continue
        if chunks:
            chunks.append("\n\n")
        if dx != current_day:
            chunks.append(f"<date>{dx}</date>\n")
            current_day = dx
        chunks.append(content)
    return "".join(chunks)
