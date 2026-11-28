"""Shared patient records and XML and Parquet parsing for the document viewers."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html import escape
from io import BytesIO

import pyarrow.parquet as pq

REL_TIME_RE = re.compile(r"^D([+-]\d+)(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?$")
ANNOTATION_RE = re.compile(r"<span>(.*?)</span>", re.DOTALL)


@dataclass
class DocumentRecord:
    """Reprezentuje jeden element <Document> z XML súboru."""

    index: int
    doc_type: str
    reason: str
    date_start: str
    date_end: str
    note: str
    content: str
    metadata: dict[str, str] = field(default_factory=dict)
    raw_xml: str = ""
    content_annotated: str = ""

    @property
    def has_content(self) -> bool:
        return bool(self.content_annotated.strip() or self.content.strip())

    @property
    def sort_key(self) -> tuple[int, int, int, int, int]:
        return (*parse_relative_time(self.date_start), self.index)


@dataclass
class PatientBundle:
    """Reprezentuje načítané dokumenty a pacientské údaje jedného zdrojového súboru."""

    source_name: str
    rc: str
    operation_attrs: dict[str, str]
    redcap_attrs: dict[str, str]
    documents: list[DocumentRecord]
    patient_attrs: dict[str, str] = field(default_factory=dict)


def parse_relative_time(value: str) -> tuple[int, int, int, int]:
    """Prevedie relatívny čas typu 'D-22 14:30:00' alebo 'D+5T10:13:00' na kľúč pre triedenie."""
    match = REL_TIME_RE.match(value.strip())
    if not match:
        return (999_999, 0, 0, 0)
    day = int(match.group(1))
    hour = int(match.group(2) or 0)
    minute = int(match.group(3) or 0)
    second = int(match.group(4) or 0)
    return (day, hour, minute, second)


def highlight_annotated_text(text: str, span_probabilities: tuple[int, ...] | None = None) -> str:
    """Escape document text and render dataset annotation spans as highlights."""
    parts = [escape(part) for part in ANNOTATION_RE.split(text)]
    for index in range(1, len(parts), 2):
        attributes = ""
        if span_probabilities is not None:
            probability = span_probabilities[index // 2]
            attributes = f' title="Jistota {probability} %"'
        parts[index] = f"<mark{attributes}>{parts[index]}</mark>"
    return "".join(parts)


def parse_patient_xml(xml_bytes: bytes, source_name: str) -> PatientBundle:
    """Načíta a rozparsuje XML pacienta do štruktúry PatientBundle."""
    root = ET.fromstring(xml_bytes)
    operation = root.find("Operation")
    op_attrs = dict(operation.attrib) if operation is not None else {}
    redcap = operation.find("REDCap") if operation is not None else root.find("REDCap")
    redcap_attrs = dict(redcap.attrib) if redcap is not None else {}

    doc_elements = operation.findall("Document") if operation is not None else root.findall(".//Document")
    documents: list[DocumentRecord] = []
    for idx, elem in enumerate(doc_elements, start=1):
        metadata: dict[str, str] = {}
        meta_el = elem.find("Metadata")
        if meta_el is not None:
            for item in meta_el.findall("Item"):
                key = item.attrib.get("Key", "")
                if key:
                    metadata[key] = (item.text or "").strip()

        note = (elem.findtext("Note") or "").strip()
        content = (elem.findtext("Content") or "").strip("\n")
        raw_xml = ET.tostring(elem, encoding="unicode")
        documents.append(
            DocumentRecord(
                index=idx,
                doc_type=elem.attrib.get("TypDokumentu", "Neznámy"),
                reason=elem.attrib.get("Reason", ""),
                date_start=elem.attrib.get("DateStart", ""),
                date_end=elem.attrib.get("DateEnd", ""),
                note=note,
                content=content,
                metadata=metadata,
                raw_xml=raw_xml,
            )
        )

    return PatientBundle(
        source_name=source_name,
        rc=root.attrib.get("rc", ""),
        operation_attrs=op_attrs,
        redcap_attrs=redcap_attrs,
        documents=documents,
    )


def _as_text(value: object) -> str:
    """Bezpečne prevedie hodnotu z Parquetu na text."""
    return "" if value is None else str(value)


def parse_metadata_json(value: object) -> dict[str, str]:
    """Rozparsuje metadata_json stĺpec z Parquetu."""
    if isinstance(value, dict):
        return {str(k): _as_text(v) for k, v in value.items()}
    text = _as_text(value).strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): _as_text(v) for k, v in parsed.items()}


def parse_patient_parquet(parquet_bytes: bytes, source_name: str) -> PatientBundle:
    """Načíta jeden pacientský Parquet súbor do štruktúry PatientBundle."""
    table = pq.read_table(BytesIO(parquet_bytes))
    rows = table.to_pylist()
    first_row = rows[0] if rows else {}

    documents: list[DocumentRecord] = []
    for idx, row in enumerate(rows, start=1):
        content = _as_text(row.get("content"))
        documents.append(
            DocumentRecord(
                index=int(row.get("doc_index") or idx),
                doc_type=_as_text(row.get("typ_dokumentu")) or "Neznámy",
                reason=_as_text(row.get("reason")),
                date_start=_as_text(row.get("date_start")),
                date_end=_as_text(row.get("date_end")),
                note=_as_text(row.get("note")),
                content=content,
                metadata=parse_metadata_json(row.get("metadata_json")),
                raw_xml="",
                content_annotated=_as_text(row.get("content_annotated")),
            )
        )

    operation_attrs = {
        "op_start": _as_text(first_row.get("op_start")),
        "op_end": _as_text(first_row.get("op_end")),
        "DTPrijeti": _as_text(first_row.get("dt_prijeti")),
        "DTPropusteni": _as_text(first_row.get("dt_propusteni")),
    }
    redcap_attrs = {"dg": _as_text(first_row.get("dg"))}

    patient_attrs: dict[str, str] = {}
    for label, key in [
        ("Pseudonym", "pseudonym"),
        ("Dindo-Clavien", "dindo_clavien"),
        ("Grade", "grade"),
        ("Dindo-Clavien (raw)", "dindo_clavien_raw"),
        ("Pohlavie", "sex"),
        ("Vek pri operácii", "age_at_op"),
    ]:
        value = first_row.get(key)
        if value is not None and str(value) != "":
            patient_attrs[label] = str(value)

    return PatientBundle(
        source_name=source_name,
        rc=_as_text(first_row.get("pseudonym")),
        operation_attrs=operation_attrs,
        redcap_attrs=redcap_attrs,
        documents=documents,
        patient_attrs=patient_attrs,
    )
