import json
import logging
import sys
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cache
from html import escape
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Literal
from xml.etree.ElementTree import ParseError

from nicegui import app, events, run, ui
from pyarrow import ArrowException
from pyarrow import parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(REPO_ROOT))

from data.patient_records import (
    DocumentRecord,
    REL_TIME_RE,
    parse_patient_parquet,
    parse_patient_xml,
    parse_relative_time,
)
from src.inference.xml_input import _parse_day_and_time, merge_document_text

if TYPE_CHECKING:
    from src.inference.inferencer import Inferencer
    from src.inference.remote import RemoteInferencer
    from src.inference.schema import InferenceResult

DATA_DIR = REPO_ROOT / "data"
SAVED_REVIEWS_DIR = REPO_ROOT / "outputs" / "saved_reviews"
CHECKPOINT = REPO_ROOT / "models" / "gemma2_spanner.pth"
# host/port of `src.inference.server`; if it is reachable, all inference runs there.
INFERENCE_SERVER_CONFIG = Path(__file__).with_name("inference_server.toml")
LOGGER = logging.getLogger(__name__)
MODEL_LOAD_LOCK = Lock()
LOCAL_PREDICTION_LOCK = Lock()
DOCUMENT_TEXT_STYLE = "white-space: pre-wrap; overflow-wrap: anywhere"
OPERATION_DOCUMENT_TYPE = "OPE.Protokol"
DAY0_COLOR = "#22d3ee"
CASE_TABLE_COLUMNS = "grid grid-cols-[minmax(7rem,1fr)_9rem_9rem_8rem] items-center gap-3"

PAGE_CSS = """
:root {
    --fnb-bg: #243042;
    --fnb-sidebar: #2a374b;
    --fnb-surface: #314056;
    --fnb-surface-alt: #3a4b64;
    --fnb-border: #4d617e;
    --fnb-navy: #0b2265;
    --fnb-accent: #68b5f0;
    --fnb-text: #ebf1f9;
    --fnb-muted: #b3c3d9;
    --fnb-success: #4ade80;
    --fnb-warning: #fbbf24;
    --fnb-cyan: #22d3ee;
}

html, body, .q-layout, .q-page-container, .q-page, .nicegui-layout, .nicegui-content {
    background-color: var(--fnb-bg) !important;
    color: var(--fnb-text);
    font-family: "Helvetica Neue", Helvetica, Arial, system-ui, sans-serif;
}

.nicegui-content {
    padding: 0 !important;
    gap: 0 !important;
    min-height: 100vh;
}

html {
    scrollbar-gutter: stable;
}

/* UI fonts one step larger; report text uses its standard Tailwind size. */
body, .q-btn, .q-field, .q-notification { font-size: 0.875rem; }
.text-\\[10px\\]:not(.document-scroll *) { font-size: 0.75rem !important; }
.text-\\[11px\\]:not(.document-scroll *) { font-size: 0.8125rem !important; }
.text-xs:not(.document-scroll *) { font-size: 0.875rem !important; line-height: 1.25rem !important; }
.text-sm:not(.document-scroll *) { font-size: 1rem !important; line-height: 1.5rem !important; }
.text-base:not(.document-scroll, .document-scroll *) { font-size: 1.125rem !important; line-height: 1.75rem !important; }
.text-lg:not(.document-scroll *) { font-size: 1.25rem !important; line-height: 1.75rem !important; }
.text-xl:not(.document-scroll *) { font-size: 1.4375rem !important; line-height: 2rem !important; }
.text-2xl:not(.document-scroll *) { font-size: 1.6875rem !important; line-height: 2.25rem !important; }
.text-3xl:not(.document-scroll *) { font-size: 2.0625rem !important; line-height: 2.5rem !important; }

.font-size-button[aria-disabled="true"] {
    cursor: default;
    opacity: 0.45;
}

.document-panel, .prediction-panel {
    height: clamp(18rem, 55dvh, 30rem);
}

.document-scroll, .prediction-panel {
    overflow-y: auto;
    scrollbar-gutter: stable;
}

.document-metadata {
    width: fit-content;
    max-width: 100%;
}

.document-metadata.q-expansion-item--expanded {
    width: 100%;
}

@media (min-width: 1024px) and (min-height: 680px) {
    html {
        scrollbar-gutter: auto;
    }

    .nicegui-content {
        height: max(100dvh, 42.5rem);
        min-height: 0;
    }

    .case-list {
        min-height: 0;
        max-height: none;
    }

    .document-panel, .prediction-panel {
        height: auto;
    }
}

.timeline-scroll {
    scrollbar-color: var(--fnb-border) var(--fnb-bg);
}

.fnb-box {
    transition: border-color 180ms ease, box-shadow 180ms ease;
}

.fnb-box:hover {
    border-color: rgba(104, 181, 240, 0.72) !important;
    box-shadow: 0 0 18px rgba(104, 181, 240, 0.18);
}

.step-btn {
    transition: border-color 180ms ease, box-shadow 180ms ease, background-color 180ms ease;
}

.step-btn:not([data-locked="true"]):hover {
    border-color: rgba(104, 181, 240, 0.72) !important;
    box-shadow: 0 0 14px rgba(104, 181, 240, 0.2);
    background-color: var(--fnb-surface-alt) !important;
}

.grade-btn {
    transition: transform 140ms ease, background-color 140ms ease, border-color 140ms ease, box-shadow 140ms ease, color 140ms ease;
}

.grade-btn:hover {
    border-color: var(--grade-color) !important;
    background-color: color-mix(in srgb, var(--grade-color) 38%, #1e293b) !important;
    color: #f8fafc !important;
    box-shadow: 0 0 14px color-mix(in srgb, var(--grade-color) 48%, transparent) !important;
    transform: translateY(-1px);
}

.q-tooltip {
    background-color: #131c2e !important;
    color: #ebf1f9 !important;
    border: 1px solid #68b5f0 !important;
    border-radius: 0.5rem !important;
    font-size: 0.875rem !important;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.55) !important;
    opacity: 1 !important;
}

.q-field__control {
    background-color: var(--fnb-bg) !important;
    color: var(--fnb-text) !important;
    border-radius: 0.5rem !important;
}

.q-field__native, .q-field__input, .q-field__label {
    color: var(--fnb-text) !important;
}

.xml-upload.q-uploader {
    width: fit-content;
    max-width: 100%;
    background: transparent;
}

.xml-upload .q-uploader__header {
    background: transparent;
}

.xml-upload .q-uploader__list {
    display: none;
}

.xml-upload .q-btn {
    padding: 0.5rem 1.25rem;
    border: 1px solid var(--fnb-text);
    border-radius: 0.625rem;
    background: var(--fnb-navy);
    color: var(--fnb-text);
}

.timeline-dragging, .timeline-dragging * {
    cursor: grabbing !important;
}

.timeline-track {
    overflow: clip;
}

[data-timeline-hidden] {
    visibility: hidden;
}

.prediction-chart svg text {
    fill: currentColor;
}

.timeline-chart svg text {
    font-size: 0.8125rem !important;
}

.document-highlight--predicted {
    background-color: rgba(251, 191, 36, 0.25);
    --highlight-underline: #f59e0b;
    --highlight-line-style: solid;
    color: #fef3c7 !important;
}

.document-highlight--manual {
    background-color: rgba(104, 181, 240, 0.26);
    --highlight-underline: #68b5f0;
    --highlight-line-style: dashed;
    color: #e0f2fe !important;
}

.document-content mark {
    text-decoration: underline;
    text-decoration-color: var(--highlight-underline);
    text-decoration-style: var(--highlight-line-style);
    text-decoration-thickness: 0.12em;
    text-underline-offset: 0.16em;
    border-radius: 0.2em;
    padding: 0 2px;
    box-decoration-break: clone;
    cursor: context-menu;
}

.document-highlight-menu {
    position: fixed;
    inset: 0 auto auto 0;
    margin: 0;
    padding: 0.25rem;
    border: 1px solid #68b5f0;
    border-radius: 0.5rem;
    background: #131c2e;
    color: #ebf1f9;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
}

.document-highlight-menu:popover-open {
    display: flex;
    gap: 0.25rem;
}

.document-highlight-menu button {
    padding: 0.25rem 0.6rem;
    border-radius: 0.25rem;
    font-size: 1rem;
    cursor: pointer;
    color: #ebf1f9;
}

.document-highlight-menu button:hover {
    background: #243042;
}

.document-highlight-menu button:first-child {
    color: #f87171;
}
"""

TIMELINE_PAN_JS = Path(__file__).with_name("timeline_pan.js").read_text(encoding="utf-8")
DOCUMENT_HIGHLIGHTS_JS = Path(__file__).with_name("document_highlights.js").read_text(encoding="utf-8")
FONT_SCALE_JS = Path(__file__).with_name("font_scale.js").read_text(encoding="utf-8")
DOCUMENT_TYPES = {
    OPERATION_DOCUMENT_TYPE: ("healing", "Operace"),
    "INP.ZaverecnaZprava": ("assignment_turned_in", "Závěr. zpráva"),
    "INP.Epikriza": ("medical_services", "Epikríza"),
    "INP.PrijmaciZprava": ("login", "Příjem"),
    "INP.HospZprava": ("local_hospital", "Hospitalizace"),
    "AMB.Zaznam": ("edit_note", "Ambulance"),
    "AMB.Karta": ("folder_shared", "Amb. karta"),
    "PAC.Anamneza": ("history", "Anamnéza"),
    "PAC.Alergie": ("warning_amber", "Alergie"),
    "RIS.Nalez": ("image_search", "Nález"),
    "RIS.Zadanka": ("request_page", "Žádanka RIS"),
    "RIS.Vysetreni": ("camera_alt", "Vyšetření"),
    "LAB.Metoda": ("science", "Laboratoř"),
    "LAB.Zadanka": ("assignment", "Žádanka lab."),
    "RCP.Lek": ("medication", "Lék"),
    "RCP.Hlavicka": ("receipt", "Recept"),
}
TIMELINE_POINT_WIDTH_REM = 7.5
TIMELINE_ICON_CENTER_REM = 2.625
CHART_BACKGROUND = "#243042"
CHART_HEIGHT_CLASSES = "h-28 sm:h-32"
CHART_VERTICAL_PADDING = 14
DINDO_GRADES = ("0", "I", "II", "IIIa", "IIIb", "IVa", "IVb", "V")
DINDO_MODEL_CLASSES = ("NO ISSUE", *DINDO_GRADES[1:])
DINDO_MAX_SCORE = len(DINDO_GRADES) - 1
DINDO_GRADE_FORMATTER = f'value => {json.dumps(DINDO_GRADES)}[value] ?? ""'
DINDO_COLORS = [
    "#4ade80", "#86efac", "#a3e635", "#facc15",
    "#fb923c", "#f97316", "#f87171", "#ef4444",
]
IMPROVEMENT_LABELS = {
    "no improvement": "Beze změny",
    "better": "Zlepšení",
    "worse": "Zhoršení",
}
# Text color of the timeline marker; "no improvement" has no marker.
IMPROVEMENT_MARKERS = {
    "better": "#4ade80",
    "worse": "#f87171",
}


@dataclass
class CaseItem:
    case_id: str
    kind: Literal["parquet", "xml_dir", "xml_upload"]
    source_label: str
    path: Path | None = None
    last_report_at: str = "—"


@dataclass
class TimelineDocument:
    record: DocumentRecord
    score: int | None = None
    class_probs: dict[str, float] = field(default_factory=dict)
    predicted_spans: tuple[tuple[int, int, float], ...] = ()
    manual_spans: list[tuple[int, int]] = field(default_factory=list)
    removed_spans: list[tuple[int, int]] = field(default_factory=list)
    predicted_improvement: str | None = None
    is_analyzing: bool = False

    @property
    def spans(self) -> tuple[tuple[int, int, float | None], ...]:
        if not self.manual_spans and not self.removed_spans:
            return self.predicted_spans
        visible: list[tuple[int, int, float | None]] = [(start, end, None) for start, end in self.manual_spans]
        exclusions = sorted([*self.manual_spans, *self.removed_spans])
        for start, end, probability in self.predicted_spans:
            for excluded_start, excluded_end in exclusions:
                if excluded_start >= end or start >= end:
                    break
                if excluded_end <= start:
                    continue
                if start < excluded_start:
                    visible.append((start, excluded_start, probability))
                start = excluded_end
            if start < end:
                visible.append((start, end, probability))
        return tuple(sorted(visible))

    def add_highlight(self, start: int, end: int) -> None:
        self.manual_spans = merge_highlight_ranges([*self.manual_spans, (start, end)])

    def remove_highlight(self, start: int, end: int) -> None:
        if not any((start, end) == span[:2] for span in self.spans):
            return
        if (start, end) in self.manual_spans:
            self.manual_spans.remove((start, end))
        self.removed_spans = merge_highlight_ranges([*self.removed_spans, (start, end)])


@dataclass
class TimelinePatient:
    case_id: str
    source_documents: Sequence[DocumentRecord | Path]
    source_kind: Literal["server", "xml"] = "server"
    documents: list[TimelineDocument] = field(default_factory=list)
    inference_state: Literal["waiting_for_operation", "paused", "running"] = "running"
    pending_from: int | None = None
    case_class_probs: dict[str, float] = field(default_factory=dict)
    manual_case_score: int | None = None
    initial_report_index: int = -1
    pending_local_reports: list[int] = field(default_factory=list)

    @property
    def case_ai_score(self) -> int | None:
        if not self.case_class_probs:
            return None
        return max(range(len(DINDO_MODEL_CLASSES)), key=lambda i: self.case_class_probs[DINDO_MODEL_CLASSES[i]])

    @property
    def inference_paused(self) -> bool:
        return self.inference_state != "running"


@dataclass
class TimelinePoint:
    button: ui.button
    icon: ui.icon
    caption: ui.label
    tooltip: ui.tooltip
    span_badge: ui.element
    span_count: ui.label
    improvement: ui.label
    spinner: ui.spinner


def get_remote_model() -> "RemoteInferencer | None":
    """The inference server from `inference_server.toml`, or None if unconfigured or unreachable.

    Checked again for every case, so a server started after the UI is picked up without a restart.
    """
    if not INFERENCE_SERVER_CONFIG.is_file():
        return None
    from src.inference.remote import RemoteInferencer

    try:
        config = tomllib.loads(INFERENCE_SERVER_CONFIG.read_text(encoding="utf-8"))
        host, port = str(config["host"]).strip(), int(config["port"])
    except (OSError, tomllib.TOMLDecodeError, KeyError, TypeError, ValueError):
        LOGGER.exception("Invalid inference server config %s", INFERENCE_SERVER_CONFIG)
        return None
    url = host if host.startswith(("http://", "https://")) else f"http://{host}:{port}"
    model = RemoteInferencer(url, timeout=float(config.get("request_timeout", 600.0)))
    if model.is_available(timeout=float(config.get("health_timeout", 2.0))):
        return model
    LOGGER.warning("Inference server %s unavailable; using progressive local inference", url)
    return None


@cache
def load_local_model() -> "Inferencer":
    from src.inference.inferencer import Inferencer

    return Inferencer.from_checkpoint(CHECKPOINT, device="auto")


def get_local_model() -> "Inferencer":
    with MODEL_LOAD_LOCK:
        return load_local_model()


def predict_patient(documents: list[DocumentRecord], model: "Inferencer | RemoteInferencer") -> tuple[
    "InferenceResult", list[tuple[tuple[int, int, float], ...]]
]:
    text, offsets = merge_document_text((document.date_start, document.content) for document in documents)
    result = model.predict(text)
    spans_by_document = [
        tuple(
            (max(span.start, start) - start, min(span.end, end) - start, span.score)
            for span in result.spans
            if start < end and span.start < end and start < span.end
        )
        for start, end in offsets
    ]
    return result, spans_by_document


def predict_local_report(documents: list[DocumentRecord]) -> tuple["InferenceResult", tuple[tuple[int, int, float], ...]]:
    """Run a history prefix locally and retain the spans for its final report."""
    with LOCAL_PREDICTION_LOCK:
        result, spans = predict_patient(documents, get_local_model())
    return result, spans[-1]


def is_empty_report(document: DocumentRecord) -> bool:
    return not document.content.strip()


def is_preoperative(document: DocumentRecord) -> bool:
    """Reports dated before the operation day (D-1 and earlier) get no AI prediction."""
    return _parse_day_and_time(document.date_start)[1] < 0


def merge_highlight_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start < merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(end, previous_end))
        else:
            merged.append((start, end))
    return merged


def escape_document_text(text: str) -> str:
    # Preserve character offsets when the browser parses the escaped text as HTML.
    return escape(text).replace("\r", "&#13;").replace("\0", "\ufffd")


def highlight_document_text(text: str, spans: tuple[tuple[int, int, float | None], ...]) -> str:
    parts = []
    cursor = 0
    for start, end, probability in spans:
        if probability is None:
            source, title = "manual", "Ruční výběr"
        else:
            source, title = "predicted", f"Predikce AI · jistota {100 * probability:.0f} %"
        parts.append(escape_document_text(text[cursor:start]))
        parts.append(
            f'<mark class="document-highlight--{source}" data-span-start="{start}" data-span-end="{end}" '
            f'tabindex="0" role="button" aria-haspopup="dialog" title="{title}">{escape_document_text(text[start:end])}</mark>'
        )
        cursor = end
    parts.append(escape_document_text(text[cursor:]))
    return "".join(parts)


def last_report_timestamp(path: Path) -> str:
    """Read only the report timestamps needed by the patient picker."""
    try:
        with pq.ParquetFile(path) as parquet:
            timestamps = parquet.read(columns=["date_start"])["date_start"].to_pylist()
    except (OSError, ArrowException, KeyError):
        LOGGER.warning("Failed to read report timestamps for %s", path.name, exc_info=True)
        return "—"

    latest_date = "—"
    latest_key: tuple[int, ...] = ()
    for value in timestamps:
        if value is None:
            continue
        date_text = str(value).strip()
        if REL_TIME_RE.fullmatch(date_text):
            key = (0, *parse_relative_time(date_text))
            display = date_text.replace("T", " ")
        else:
            try:
                parsed = datetime.fromisoformat(date_text)
            except ValueError:
                continue
            ordered = parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed
            key = (1, ordered.toordinal(), ordered.hour, ordered.minute, ordered.second, ordered.microsecond)
            display = parsed.strftime("%d.%m.%Y %H:%M" if len(date_text) > 10 else "%d.%m.%Y")
        if key > latest_key:
            latest_key = key
            latest_date = display
    return latest_date


def discover_cases() -> list[CaseItem]:
    """List curated examples, then validation patients and up to ten training patients."""
    examples_dir = DATA_DIR / "parquet_good_examples"
    example_paths = sorted(path for path in examples_dir.glob("*.parquet") if path.is_file())
    example_ids = {path.stem for path in example_paths}
    validation_dir = DATA_DIR / "parquet_validation"
    validation_paths = sorted(
        path for path in validation_dir.glob("*.parquet")
        if path.is_file() and path.stem not in example_ids
    )
    listed_ids = example_ids | {path.stem for path in validation_paths}
    training_paths = sorted(
        path for path in (DATA_DIR / "parquet").glob("*.parquet")
        if path.is_file() and path.stem not in listed_ids
    )[:10]
    return [
        CaseItem(
            case_id=path.stem,
            kind="parquet",
            source_label=path.parent.name,
            path=path,
            last_report_at=last_report_timestamp(path),
        )
        for path in [*example_paths, *validation_paths, *training_paths]
    ]


def load_case_documents(item: CaseItem) -> list[DocumentRecord]:
    if item.kind == "parquet" and item.path is not None:
        bundle = parse_patient_parquet(item.path.read_bytes(), item.path.name)
        return sorted(bundle.documents, key=lambda doc: doc.sort_key)
    if item.kind == "xml_dir" and item.path is not None:
        records: list[DocumentRecord] = []
        for idx, xml_path in enumerate(sorted(f for f in item.path.glob("*.xml") if f.is_file()), start=1):
            doc, = parse_patient_xml(xml_path.read_bytes(), xml_path.name).documents
            doc.index = idx
            records.append(doc)
        return sorted(records, key=lambda doc: doc.sort_key)
    return []


def patient_review_path(case_id: str) -> Path:
    safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in case_id)
    return SAVED_REVIEWS_DIR / f"{safe_id}.json"


def last_save_timestamp(case_id: str) -> str:
    try:
        payload = json.loads(patient_review_path(case_id).read_text(encoding="utf-8"))
        saved_at = datetime.fromisoformat(payload["saved_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return "—"
    return saved_at.strftime("%d.%m.%Y %H:%M:%S")


def save_patient_review(patient: TimelinePatient) -> Path:
    """Persist clinician overrides and manual highlights to outputs/saved_reviews/<case_id>.json."""
    SAVED_REVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = patient_review_path(patient.case_id)
    payload = {
        "hospital": "FN Brno - Fakultní nemocnice Brno",
        "patient_id": patient.case_id,
        "source_kind": patient.source_kind,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "predicted_case_grade": DINDO_GRADES[patient.case_ai_score] if patient.case_ai_score is not None else None,
        "manual_case_grade": (
            DINDO_GRADES[patient.manual_case_score] if patient.manual_case_score is not None else None
        ),
        "documents": [
            {
                "index": entry.record.index,
                "doc_type": entry.record.doc_type,
                "date_start": entry.record.date_start,
                "predicted_grade": DINDO_GRADES[entry.score] if entry.score is not None else None,
                "manual_spans": entry.manual_spans,
                "removed_spans": entry.removed_spans,
            }
            for entry in patient.documents
        ],
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def render_probability_histogram(
    title: str, icon: str, header_color: str, probabilities: dict[str, float], unavailable: str,
) -> None:
    with ui.element("section").classes("w-full flex flex-col gap-1.5 rounded-lg border border-[#4d617e] bg-[#243042]/50 p-2.5").props(
        f'aria-label="{title}"'
    ):
        with ui.row(wrap=False).classes("items-center gap-1.5").style(f"color: {header_color}"):
            ui.icon(icon, size="16px").props('aria-hidden="true"')
            ui.label(title).classes("text-xs font-semibold")
        if not probabilities:
            ui.label(unavailable).classes("text-xs text-[#b3c3d9]")
            return
        for grade, label, color in zip(DINDO_GRADES, DINDO_MODEL_CLASSES, DINDO_COLORS, strict=True):
            pct = 100 * probabilities[label]
            with ui.row(wrap=False).classes("w-full items-center gap-2 text-xs"):
                ui.label(grade).classes("w-8 font-mono text-[#b3c3d9]")
                with ui.element("div").classes("flex-1 h-2 rounded-full bg-[#243042] overflow-hidden"):
                    ui.element("div").classes("h-full rounded-full").style(f"width: {pct:.2f}%; background-color: {color}")
                ui.label(f"{pct:.0f}%").classes("w-9 text-right font-mono tabular-nums text-[#b3c3d9]")


def render_prediction_card(
    entry: TimelineDocument,
    patient: TimelinePatient,
    on_manual_case_grade: Callable[[int | None], None],
) -> Callable[[], None]:
    """Per-report AI prediction (read-only) plus the whole-case grade, which is the only one editable by hand."""
    case_ai_score = patient.case_ai_score
    manual_case_score = patient.manual_case_score

    def refresh_report_prediction() -> None:
        day = _parse_day_and_time(entry.record.date_start)[0]
        if entry.is_analyzing:
            unavailable = "Probíhá AI analýza zprávy…"
        elif is_empty_report(entry.record):
            unavailable = "Zpráva nemá textový obsah."
        elif is_preoperative(entry.record):
            unavailable = "Předoperační zpráva (D−X) se nepredikuje."
        else:
            unavailable = "Predikce pro zprávu není dostupná."
        report_histogram.clear()
        with report_histogram:
            render_probability_histogram(
                "Vybraná zpráva" if day == "unknown" else f"Vybraná zpráva · {day}",
                "description", "#68b5f0", entry.class_probs, unavailable,
            )

    with ui.element("aside").classes(
        "prediction-panel fnb-box rounded-xl border border-[#4d617e] bg-[#314056] p-5 flex flex-col no-wrap gap-4 min-w-0 min-h-0"
    ):
        with ui.column().classes("w-full shrink-0 gap-3"):
            ui.label("Predikce komplikace").classes(
                "text-xs font-semibold uppercase tracking-wider text-[#b3c3d9]"
            )

            # Final case classification: manual grade if set, otherwise the AI prediction.
            final_score = manual_case_score if manual_case_score is not None else case_ai_score
            with ui.row(wrap=False).classes(
                "w-full shrink-0 items-center justify-between gap-2 rounded-xl border-2 px-3.5 py-2.5"
            ).style(
                f"border-color: {DINDO_COLORS[final_score]}; background-color: {DINDO_COLORS[final_score]}1f"
                if final_score is not None else "border-color: #4d617e; background-color: #243042"
            ).props('role="status"'):
                with ui.row().classes("min-w-0 items-baseline gap-x-2 gap-y-0"):
                    ui.label("Predikce: třída" if final_score is not None else "Predikce:").classes(
                        "text-2xl font-normal leading-tight text-[#8796ab]"
                    )
                    if final_score is not None:
                        ui.label(DINDO_GRADES[final_score]).classes(
                            "text-2xl font-black leading-tight"
                        ).style(f"color: {DINDO_COLORS[final_score]}")
                    else:
                        ui.label("není dostupná").classes("text-2xl font-black leading-tight text-[#b3c3d9]")
                if final_score is not None:
                    ui.label("Ručně" if manual_case_score is not None else "AI").classes(
                        "text-xs px-2 py-0.5 rounded bg-[#243042] border border-[#4d617e] text-[#b3c3d9] font-semibold"
                    )

            report_histogram = ui.element("div").classes("w-full")
            refresh_report_prediction()
            render_probability_histogram(
                "Celý případ · finální predikce", "folder_open", "#6ee7b7", patient.case_class_probs,
                "Predikce pro celý případ není dostupná.",
            )

        # Manual grade editor — whole case only
        with ui.element("div").classes(
            "fnb-box w-full mt-auto shrink-0 p-3.5 rounded-xl border-2 border-[#68b5f0]/55 bg-[#243042]/75 flex flex-col gap-2.5"
        ):
            with ui.row(wrap=False).classes("w-full items-center justify-between gap-2"):
                with ui.row(wrap=False).classes("items-center gap-2"):
                    with ui.element("span").classes(
                        "w-8 h-8 rounded-md bg-[#0b2265] border border-[#68b5f0]/50 text-[#68b5f0] flex items-center justify-center shrink-0"
                    ):
                        ui.icon("edit", size="18px")
                    with ui.column().classes("gap-0.5 leading-tight"):
                        ui.label("Ruční změna klasifikace").classes("text-base font-semibold text-[#ebf1f9]")
                        if manual_case_score is not None:
                            status = f"Ručně {DINDO_GRADES[manual_case_score]}"
                            if case_ai_score is not None:
                                status += f" · AI {DINDO_GRADES[case_ai_score]}"
                        elif case_ai_score is not None:
                            status = f"AI {DINDO_GRADES[case_ai_score]} · kliknutím označte"
                        else:
                            status = "Bez AI predikce · zvolte stupeň"
                        ui.label(status).classes("text-sm text-[#b3c3d9]")

                reset_btn = ui.button(
                    "Reset", icon="restart_alt", color=None, on_click=lambda: on_manual_case_grade(None)
                ).props("flat dense no-caps").classes(
                    "fnb-box px-2.5 py-1 rounded-md border border-[#4d617e] bg-[#314056] text-xs font-medium text-[#ebf1f9]"
                )
                if manual_case_score is None:
                    reset_btn.disable()
                with reset_btn:
                    ui.tooltip("Zruší ruční celkový stupeň a vrátí predikci AI").props("delay=350")

            with ui.grid(columns=4).classes("w-full gap-1.5"):
                for idx, (grade, color) in enumerate(zip(DINDO_GRADES, DINDO_COLORS, strict=True)):
                    selected = manual_case_score == idx
                    bg = f"{color}38" if selected else f"{color}16"
                    border = color if selected else f"{color}66"
                    text_color = "#f8fafc" if selected else color
                    glow = f"box-shadow: 0 0 14px {color}55;" if selected else ""
                    btn = ui.button(
                        grade, color=None, on_click=lambda s=idx: on_manual_case_grade(s)
                    ).props("flat dense no-caps").classes(
                        "grade-btn py-1.5 rounded-md border text-center text-xs font-semibold"
                    ).style(
                        f"--grade-color:{color}; border-color:{border}; background-color:{bg}; color:{text_color}; {glow}"
                    )
                    with btn:
                        ui.tooltip(f"Celkový stupeň případu {grade} · přepíše predikci AI").props("delay=350")
    return refresh_report_prediction


def render_document_card(
    entry: TimelineDocument, on_highlights_changed: Callable[[], None],
) -> Callable[[], None]:
    document = entry.record
    icon, title = DOCUMENT_TYPES.get(document.doc_type, ("description", document.doc_type))
    content: ui.html | None = None

    def refresh_prediction() -> None:
        prediction = entry.predicted_improvement
        improvement.set_text(f"Vývoj stavu podle modelu · {IMPROVEMENT_LABELS[prediction]}" if prediction else "")
        improvement.set_visibility(prediction is not None)
        if content is not None:
            content.set_content(highlight_document_text(document.content, entry.spans))

    def edit_highlight(event: events.GenericEventArguments) -> None:
        if not isinstance(event.args, dict):
            return
        start, end = event.args.get("start"), event.args.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(document.content):
            return
        operation = event.args.get("operation")
        if operation == "remove":
            entry.remove_highlight(start, end)
        elif operation == "add" and document.content[start:end].strip():
            entry.add_highlight(start, end)
        else:
            return
        refresh_prediction()
        on_highlights_changed()

    with ui.element("article").classes(
        "document-panel fnb-box rounded-xl border border-[#4d617e] bg-[#314056] p-5 flex flex-col no-wrap gap-4 min-w-0 min-h-0"
    ):
        with ui.row().classes("w-full shrink-0 items-start justify-between gap-3 border-b border-[#4d617e] pb-3"):
            with ui.column().classes("gap-1 min-w-0"):
                with ui.row().classes("items-center gap-2"):
                    ui.label(document.doc_type).classes(
                        "px-2 py-0.5 rounded text-xs font-semibold bg-[#0b2265] text-[#68b5f0] border border-[#68b5f0]/40"
                    )
                    ui.icon(icon, size="xs").classes("text-[#68b5f0]")
                    ui.label(title).classes("text-lg font-semibold text-[#ebf1f9]")
                meta_parts = [f"Začátek · {document.date_start or 'Datum neuvedeno'}"]
                if document.date_end:
                    meta_parts.append(f"Konec · {document.date_end}")
                ui.label(" · ".join(meta_parts)).classes("text-xs text-[#b3c3d9]")
                improvement = ui.label().classes("text-xs font-semibold text-[#ebf1f9]")

            with ui.element("div").classes(
                "fnb-box inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-[#68b5f0]/45 bg-[#243042]/75 text-xs font-medium text-[#ebf1f9] shrink-0 cursor-help"
            ):
                ui.icon("border_color", size="14px").classes("text-[#68b5f0]")
                ui.label("Zvýraznění textu")
                ui.tooltip(
                    "Označte pasáž a pravým kliknutím přidejte zvýraznění, nebo pravým kliknutím odeberte stávající."
                ).props("delay=350")

        with ui.column().classes("document-scroll w-full flex-1 min-h-0 gap-4").props(
            'tabindex="0" role="region" aria-label="Obsah zprávy"'
        ):
            if document.content.strip():
                content = ui.html(sanitize=False).style(
                    DOCUMENT_TEXT_STYLE
                ).classes("document-content w-full text-base leading-relaxed text-[#ebf1f9]")
                for event_type in ("contextmenu", "keydown"):
                    content.on(event_type, edit_highlight, js_handler="event => globalThis.documentHighlights.handle(event, emit)")
            else:
                ui.label("Dokument nemá textový obsah.").classes("text-sm font-medium text-amber-300")

            if document.note:
                ui.label(document.note).style(DOCUMENT_TEXT_STYLE).classes("text-sm text-[#b3c3d9]")
            if document.metadata:
                with ui.expansion("Metadata").props("dense").classes(
                    "document-metadata rounded-lg border border-[#4d617e] bg-[#243042]/60 text-xs"
                ):
                    for key, value in document.metadata.items():
                        ui.label(f"{key} · {value}").style(DOCUMENT_TEXT_STYLE).classes("text-xs text-[#b3c3d9]")
    refresh_prediction()
    return refresh_prediction


def render_patient(
    patient: TimelinePatient,
    timeline_panel: ui.element,
) -> Callable[[int], None] | None:
    if not patient.documents:
        ui.label("Tento případ neobsahuje žádné dokumenty.").classes("text-sm text-[#b3c3d9]")
        return

    selected_point: TimelinePoint | None = None
    selected_document = patient.documents[patient.initial_report_index]
    refresh_selected_document: Callable[[], None]
    refresh_selected_prediction: Callable[[], None]
    points: list[TimelinePoint] = []
    report_count = len(patient.documents)

    def show_document(entry: TimelineDocument, point: TimelinePoint) -> None:
        nonlocal refresh_selected_document, refresh_selected_prediction
        detail.clear()
        with detail:
            with ui.element("div").classes(
                "w-full flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_21rem] gap-4 items-stretch"
            ):
                refresh_selected_document = render_document_card(entry, lambda: update_timeline_point(entry, point))
                refresh_selected_prediction = render_prediction_card(entry, patient, apply_manual_case_score)

    def open_document(entry: TimelineDocument, point: TimelinePoint) -> None:
        nonlocal selected_point, selected_document
        if selected_point is not None:
            selected_point.button.props["aria-pressed"] = "false"
            selected_point.button.style("background-color: transparent; border-color: transparent;")
        selected_point = point
        selected_document = entry
        point.button.props["aria-pressed"] = "true"
        if is_empty_report(entry.record):
            point.button.style("background-color: #2a3546; border-color: #5b6b82;")
        else:
            point.button.style("background-color: #0b2265; border-color: #68b5f0;")
        show_document(entry, point)

    def update_timeline_point(entry: TimelineDocument, point: TimelinePoint) -> None:
        document = entry.record
        is_operation = document.doc_type == OPERATION_DOCUMENT_TYPE
        caption = document.date_start.partition(" ")[0].partition("T")[0] or "—"
        description = f"{document.doc_type} · {document.date_start or 'Datum neuvedeno'}"

        is_empty = is_empty_report(document)
        span_count = 0 if is_empty else len(entry.spans)
        point.span_badge.set_visibility(bool(span_count))
        point.span_count.set_text(f"{span_count} důležité")
        if span_count:
            description += f" · Důležité pasáže: {span_count}"

        if is_empty:
            caption += " · Bez textu"
            description += " · Bez textového obsahu"
            icon_colors = "border border-[#4d617e] bg-[#243042] text-[#6b7a90]"
        elif is_operation:
            icon_colors = "border-2 border-cyan-300 bg-cyan-500/30 text-cyan-100 ring-2 ring-cyan-300/40"
        elif span_count:
            icon_colors = "border-2 border-[#c9a55a] bg-[#c9a55a]/15 text-[#e3c98f] ring-1 ring-[#c9a55a]/30"
        else:
            icon_colors = "border border-[#4d617e] bg-[#314056] text-[#68b5f0]"

        icon_size = "size-11" if is_operation and not is_empty else "size-8"
        point.icon.classes(replace=f"{icon_size} justify-center rounded-full {icon_colors}")
        point.caption.set_text(caption)
        improvement = entry.predicted_improvement
        point.improvement.set_visibility(not is_empty and improvement in IMPROVEMENT_MARKERS)
        if improvement in IMPROVEMENT_MARKERS:
            point.improvement.set_text(IMPROVEMENT_LABELS[improvement].lower())
            point.improvement.style(f"color: {IMPROVEMENT_MARKERS[improvement]}")
        if improvement is not None and not is_empty:
            description += f" · Vývoj stavu podle modelu: {IMPROVEMENT_LABELS[improvement]}"
        point.spinner.set_visibility(entry.is_analyzing)
        if entry.is_analyzing:
            description += " · Probíhá AI analýza zprávy"
        point.button.props["aria-label"] = description
        point.tooltip.set_text(f"{description} · Kliknutím otevřete zprávu")

    def add_timeline_point(entry: TimelineDocument) -> ui.button:
        document = entry.record
        icon, title = DOCUMENT_TYPES.get(document.doc_type, ("description", document.doc_type))
        is_empty = is_empty_report(document)
        is_operation = document.doc_type == OPERATION_DOCUMENT_TYPE and not is_empty
        with ui.button(color=None).props('flat no-caps padding="0"').classes(
            "fnb-box rounded-lg border border-transparent "
            + ("text-[#8796ab] opacity-60 hover:opacity-90" if is_empty else "text-[#ebf1f9]")
        ).style(
            f"position: absolute; top: 0.625rem; width: {TIMELINE_POINT_WIDTH_REM}rem; transform: translateX(-50%)"
        ) as point:
            if is_operation:
                title_classes = "text-sm font-bold text-cyan-200"
            elif is_empty:
                title_classes = "text-xs font-medium text-[#8796ab]"
            else:
                title_classes = "text-xs font-semibold text-[#ebf1f9]"
            with ui.column().classes("w-full items-center gap-0.5 py-1"):
                with ui.row().classes("relative h-11 items-center justify-center"):
                    improvement = ui.label().classes(
                        "pointer-events-none absolute bottom-full left-1/2 mb-0.5 -translate-x-1/2 "
                        "whitespace-nowrap text-[11px] font-semibold leading-none"
                    ).props('aria-hidden="true"')
                    symbol = ui.icon(icon, size="24px" if is_operation else "18px")
                    spinner = ui.spinner("oval", size="3rem", color="cyan-3").classes(
                        "pointer-events-none absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2"
                    ).props('aria-hidden="true"')
                ui.label(title).classes(f"w-full truncate px-1 text-center {title_classes}")
                caption = ui.label().classes("whitespace-nowrap text-[11px] leading-4 text-[#b3c3d9]")
                with ui.row(wrap=False).classes(
                    "pointer-events-none mt-0.5 items-center rounded-sm border border-[#c9a55a]/50 "
                    "bg-[#c9a55a]/20 px-1.5 py-px text-[11px] font-semibold leading-4 text-[#e3c98f]"
                ).props('aria-hidden="true"') as span_badge:
                    span_count = ui.label()
            tooltip = ui.tooltip().props("delay=350")
        point.props["aria-pressed"] = "false"
        timeline_point = TimelinePoint(point, symbol, caption, tooltip, span_badge, span_count, improvement, spinner)
        point.on_click(lambda: open_document(entry, timeline_point))
        update_timeline_point(entry, timeline_point)
        points.append(timeline_point)
        return point

    def update_chart() -> None:
        chart_data = []
        for index, entry in enumerate(patient.documents):
            record = entry.record
            score = entry.score
            source = f"AI {entry.class_probs[DINDO_MODEL_CLASSES[score]]:.1%}" if score is not None else "bez predikce"

            sample: dict[str, object] = {
                "name": f"{record.date_start or 'Datum neuvedeno'} · {record.doc_type} · {source}",
                "value": [index + 0.5, score],
            }
            is_operation = record.doc_type == OPERATION_DOCUMENT_TYPE
            if is_operation:
                sample["symbolSize"] = 18
                sample["itemStyle"] = {"color": DAY0_COLOR, "borderColor": "#cffafe", "borderWidth": 2}
            chart_data.append(sample)

        chart.options["series"][0]["data"] = chart_data
        case_series = chart.options["series"][1]
        case_series["data"], case_series["lineStyle"]["color"] = case_prediction_line(report_count)
        chart.update()

    def refresh_report(index: int) -> None:
        entry = patient.documents[index]
        update_timeline_point(entry, points[index])
        if not entry.is_analyzing:
            update_chart()
        if entry is selected_document:
            refresh_selected_prediction()
            if not entry.is_analyzing:
                refresh_selected_document()

    def apply_manual_case_score(score: int | None) -> None:
        patient.manual_case_score = score
        update_chart()
        if selected_point is not None:
            show_document(selected_document, selected_point)

    def case_prediction_line(added: int) -> tuple[list[dict[str, object]], str]:
        """Whole-case (global) prediction as a solid line spanning the whole timeline, with its grade color."""
        if patient.manual_case_score is not None:
            score = patient.manual_case_score
            label = f"Celý případ · {DINDO_GRADES[score]} · ručně"
        elif patient.case_ai_score is not None:
            score = patient.case_ai_score
            pct = 100 * patient.case_class_probs[DINDO_MODEL_CLASSES[score]]
            label = f"Celý případ · {DINDO_GRADES[score]} · AI {pct:.0f} %"
        else:
            return [], "#6ee7b7"
        color = DINDO_COLORS[score]
        return [
            {"value": [0, score]},
            {
                "value": [added, score],
                "label": {
                    "show": True, "position": "top", "align": "right", "offset": [-8, 0],
                    "formatter": label,
                    "color": color, "fontSize": 13, "fontWeight": "bold",
                },
            },
        ], color

    detail = ui.column().classes("w-full flex-1 min-h-0 gap-0")

    with timeline_panel:
        with ui.element("div").classes(
            "fnb-box w-full rounded-xl border border-[#4d617e] bg-[#314056] px-4 py-2.5 flex flex-col gap-2"
        ):
            ui.label("Časová osa & Skóre Clavien–Dindo").classes("text-xs font-semibold text-[#ebf1f9]")

            with ui.row(wrap=False).classes(
                "w-full items-start gap-0 rounded-lg border border-[#4d617e] bg-[#243042] overflow-hidden"
            ) as plot_row:
                with ui.element("aside").classes(
                    f"relative w-10 shrink-0 select-none {CHART_HEIGHT_CLASSES}"
                ).props('aria-label="Stupnice Clavien–Dindo"').style(f"background-color: {CHART_BACKGROUND}"):
                    with ui.element("div").classes("absolute inset-x-0 border-r border-[#4d617e]").style(
                        f"top: {CHART_VERTICAL_PADDING}px; bottom: {CHART_VERTICAL_PADDING}px"
                    ):
                        for score in reversed(range(len(DINDO_GRADES))):
                            top = 100 * (1 - score / DINDO_MAX_SCORE)
                            ui.label(DINDO_GRADES[score]).classes(
                                "absolute w-full -translate-y-1/2 text-center text-[11px] font-semibold text-[#b3c3d9]"
                            ).style(f"top: {top}%")

            with plot_row, ui.element("div").classes(
                "timeline-scroll min-w-0 flex-1 select-none overflow-x-scroll overflow-y-hidden"
            ) as scroller:
                scroller.on("scroll.passive", js_handler="(event) => globalThis.timelinePan.refreshVisibility(event.currentTarget)")
                for event_name in (
                    "pointerdown", "pointermove", "pointerup", "pointercancel",
                    "lostpointercapture", "wheel", "click",
                ):
                    scroller.on(f"{event_name}.capture", js_handler=f"(event) => globalThis.timelinePan.{event_name}(event)")

                with ui.column().classes("timeline-track relative w-full gap-0").style(
                    f"min-width: {report_count * TIMELINE_POINT_WIDTH_REM}rem"
                ):
                    with ui.element("div").classes("relative w-full"):
                        chart = ui.echart({
                            "animation": False,
                            "backgroundColor": CHART_BACKGROUND,
                            "grid": {
                                "left": 0, "right": 0,
                                "top": CHART_VERTICAL_PADDING, "bottom": CHART_VERTICAL_PADDING,
                            },
                            "tooltip": {
                                "trigger": "item",
                                "confine": True,
                                "backgroundColor": "#131c2e",
                                "borderColor": "#68b5f0",
                                "textStyle": {"color": "#ebf1f9", "fontSize": 14},
                                "extraCssText": "font-size: 0.875rem; line-height: 1.5;",
                                ":valueFormatter": DINDO_GRADE_FORMATTER,
                            },
                            "xAxis": {"type": "value", "min": 0, "max": report_count, "show": False},
                            "yAxis": {
                                "type": "value", "min": 0, "max": DINDO_MAX_SCORE, "interval": 1,
                                "axisLabel": {"show": False},
                                "splitLine": {"lineStyle": {"color": "#3a4b64", "width": 1}},
                            },
                            "visualMap": {
                                "seriesIndex": 0,
                                "type": "continuous", "show": False, "dimension": 1, "min": 0, "max": DINDO_MAX_SCORE,
                                "inRange": {"color": DINDO_COLORS},
                            },
                            "series": [{
                                "type": "line", "name": "Skóre", "data": [],
                                "encode": {"x": 0, "y": 1, "tooltip": [1]},
                                "connectNulls": True,
                                "symbol": "circle", "symbolSize": 11, "clip": False,
                                "lineStyle": {"width": 2.5, "type": "dashed"},
                                "itemStyle": {"borderColor": "#243042", "borderWidth": 1.5},
                                "z": 3,
                            }, {
                                "type": "line", "name": "Celý případ", "data": [],
                                "encode": {"x": 0, "y": 1},
                                "symbol": "none", "clip": False, "silent": True, "z": 2,
                                "lineStyle": {"width": 3, "type": "solid"},
                                "tooltip": {"show": False},
                            }],
                        }, renderer="svg").classes(f"timeline-chart w-full {CHART_HEIGHT_CLASSES}")
                    with ui.element("nav").classes("w-full").props('aria-label="Časová osa dokumentů"'):
                        with ui.element("div").classes("relative h-[8.25rem] w-full"):
                            inset = 50 / report_count
                            ui.element("div").classes(
                                "pointer-events-none absolute h-0.5 bg-[#4d617e]"
                            ).style(f"top: {TIMELINE_ICON_CENTER_REM}rem; left: {inset}%; right: {inset}%")
                            for index, entry in enumerate(patient.documents):
                                plot_position = (index + 0.5) / report_count
                                point = add_timeline_point(entry)
                                point.style(f"left: {100 * plot_position}%")
                                point.props["data-timeline-x"] = plot_position

    update_chart()
    initial_point = points[patient.initial_report_index]
    open_document(selected_document, initial_point)
    ui.run_javascript(
        "requestAnimationFrame(() => {"
        f'const scroller = document.getElementById("{scroller.html_id}");'
        "if (!scroller) return;"
        f'const point = document.getElementById("{initial_point.button.html_id}");'
        "const position = Number(point?.dataset.timelineX ?? 1);"
        "scroller.scrollLeft = scroller.scrollWidth * position - scroller.clientWidth / 2;"
        "globalThis.timelinePan.observeViewport(scroller);"
        "})"
    )
    return refresh_report


@ui.page("/")
def home() -> None:
    ui.add_css(PAGE_CSS)
    ui.add_head_html(f"<script>{TIMELINE_PAN_JS}</script>")
    ui.add_head_html(f"<script>{DOCUMENT_HIGHLIGHTS_JS}</script>")
    ui.add_head_html(f"<script>{FONT_SCALE_JS}</script>")

    client = ui.context.client
    cases: list[CaseItem] = discover_cases()
    patients_cache: dict[str, TimelinePatient] = {}
    current_patient: TimelinePatient | None = None
    refresh_workspace_report: Callable[[int], None] | None = None
    active_step: Literal["load", "workspace"] = "load"
    is_loading = False

    def update_chrome() -> None:
        has_data = current_patient is not None
        patient_dot.style(f"background-color: {'#4ade80' if has_data else '#fbbf24'}")
        if current_patient is not None:
            patient_pill_text.set_text(f"{current_patient.case_id} · {len(current_patient.documents)} zpráv")
            patient_pill_text.classes(replace="truncate text-[#ebf1f9] font-medium")
            sidebar_source_path.set_text("lokální XML" if current_patient.source_kind == "xml" else "data / server")
        else:
            patient_pill_text.set_text("Pacient nenačten")
            patient_pill_text.classes(replace="truncate text-[#b3c3d9] font-medium")
            sidebar_source_path.set_text("data / server")

        sidebar_sync_time.set_text(datetime.now().strftime("%H:%M"))

        # Step 1 button
        s1_active = active_step == "load"
        step1_btn.props["data-locked"] = "false"
        step1_btn.style(
            f"background-color: {'#0b2265' if s1_active else 'transparent'}; "
            f"border: 1px solid {'rgba(104,181,240,0.5)' if s1_active else 'transparent'}; "
            f"color: {'#ebf1f9' if s1_active else '#b3c3d9'};"
        )
        badge1.style(
            f"background-color: {'#68b5f0' if s1_active else '#3a4b64'}; "
            f"color: {'#0c1220' if s1_active else '#b3c3d9'};"
        )

        # Step 2 button
        s2_locked = not has_data
        s2_active = active_step == "workspace"
        step2_btn.props["data-locked"] = "true" if s2_locked else "false"
        step2_btn.style(
            f"background-color: {'#0b2265' if s2_active else 'transparent'}; "
            f"border: 1px solid {'rgba(104,181,240,0.5)' if s2_active else 'transparent'}; "
            f"color: {'#ebf1f9' if s2_active else '#b3c3d9'}; "
            f"opacity: {'0.45' if s2_locked else '1'}; cursor: {'not-allowed' if s2_locked else 'pointer'};"
        )
        badge2.style(
            f"background-color: {'#68b5f0' if s2_active else '#3a4b64'}; "
            f"color: {'#0c1220' if s2_active else '#b3c3d9'};"
        )
        lock2.set_visibility(s2_locked)

        # Step 3 Save button
        s3_locked = not has_data
        step3_btn.props["data-locked"] = "true" if s3_locked else "false"
        if s3_locked:
            step3_btn.style(
                "background-color: transparent; border: 1px solid transparent; color: #b3c3d9; opacity: 0.45; cursor: not-allowed;"
            )
            badge3.style("background-color: #3a4b64; color: #b3c3d9;")
        else:
            step3_btn.style(
                "background-color: rgba(16, 185, 129, 0.18); border: 1px solid rgba(52, 211, 153, 0.5); "
                "color: #a7f3d0; opacity: 1; cursor: pointer;"
            )
            badge3.style("background-color: #34d399; color: #064e3b;")
        lock3.set_visibility(s3_locked)

    def select_step(step: Literal["load", "workspace"]) -> None:
        nonlocal active_step
        if step == "workspace" and current_patient is None:
            ui.notify("Nejprve vyberte pacienta v kroku 1.", type="warning")
            return
        active_step = step
        view_load.set_visibility(step == "load")
        view_workspace.set_visibility(step == "workspace")
        timeline_panel.set_visibility(step == "workspace")
        update_chrome()

    async def predict_daily_improvement(
        patient: TimelinePatient,
        predicted: list[TimelineDocument],
        latest_report: TimelineDocument,
        case_result: "InferenceResult",
        model: "Inferencer | RemoteInferencer",
    ) -> None:
        """Set each post-op report's improvement from the patient history up to the end of its day.

        The model was trained on the merged history up to the latest visible day (the improvement label
        is the change at that day), so a lone report is out of distribution and has nothing to compare
        against. All reports of one day share one prediction; the latest day reuses the whole-case result.
        """
        index_of = {id(entry): i for i, entry in enumerate(patient.documents)}
        groups: dict[object, list[TimelineDocument]] = {}
        for entry in predicted:
            day = _parse_day_and_time(entry.record.date_start)[0]
            groups.setdefault(day if day != "unknown" else id(entry), []).append(entry)

        latest_idx = index_of[id(latest_report)]
        prefix_end = {key: max(index_of[id(e)] for e in members) for key, members in groups.items()}
        prefix_keys = [key for key, end in prefix_end.items() if end < latest_idx]
        prefix_texts = [
            merge_document_text(
                (entry.record.date_start, entry.record.content)
                for entry in patient.documents[: prefix_end[key] + 1]
            )[0]
            for key in prefix_keys
        ]

        improvement_by_key: dict[object, str | None] = {}
        if prefix_texts:
            batch_stage.set_text("Výpočet vývoje stavu pro jednotlivé dny…")
            try:
                prefix_results = await run.io_bound(model.predict_batch, prefix_texts)
            except Exception:
                LOGGER.exception("Daily improvement inference failed for case %s", patient.case_id)
                prefix_results = [None] * len(prefix_keys)
            for key, prefix_result in zip(prefix_keys, prefix_results, strict=True):
                improvement_by_key[key] = prefix_result.predicted_improvement if prefix_result else None

        for key, members in groups.items():
            improvement = (
                improvement_by_key.get(key) if prefix_end[key] < latest_idx else case_result.predicted_improvement
            )
            for entry in members:
                entry.predicted_improvement = improvement

    async def run_batch_inference(patient: TimelinePatient) -> None:
        """Run remote inference in full, or prepare the latest local prediction before showing the case."""
        non_empty = [entry for entry in patient.documents if not is_empty_report(entry.record)]
        if not non_empty:
            return
        batch_stage.set_text("Připojování k inferenčnímu serveru…")
        remote = await run.io_bound(get_remote_model)
        if remote is not None:
            await run_full_inference(patient, non_empty, remote)
        else:
            await run_latest_local_inference(patient)

    async def infer_local_report(patient: TimelinePatient, index: int) -> "InferenceResult":
        records = [entry.record for entry in patient.documents[:index + 1]]
        result, spans = await run.io_bound(predict_local_report, records)
        entry = patient.documents[index]
        entry.score = DINDO_MODEL_CLASSES.index(result.predicted_class) if result.predicted_class is not None else None
        entry.class_probs = result.class_probs
        entry.predicted_spans = spans
        entry.predicted_improvement = result.predicted_improvement
        return result

    async def run_latest_local_inference(patient: TimelinePatient) -> None:
        indices = [
            index for index, entry in enumerate(patient.documents)
            if not is_empty_report(entry.record) and not is_preoperative(entry.record)
        ]
        if not indices:
            return
        if not CHECKPOINT.is_file():
            LOGGER.warning("Checkpoint %s not found and inference server unavailable; skipping inference", CHECKPOINT)
            return
        try:
            batch_stage.set_text("Načítání lokálního AI modelu…")
            await run.io_bound(get_local_model)
        except Exception:
            LOGGER.exception("Failed to load the local model for case %s", patient.case_id)
            ui.notify("AI predikce se nezdařila — zprávy byly načteny bez predikce.", type="warning")
            return

        patient.initial_report_index = indices.pop()
        patient.pending_local_reports = indices
        batch_stage.set_text("Výpočet lokální AI predikce pro poslední zprávu…")
        try:
            result = await infer_local_report(patient, patient.initial_report_index)
            patient.case_class_probs = result.class_probs
        except Exception:
            LOGGER.exception("Latest report inference failed for case %s", patient.case_id)
            ui.notify("AI predikce poslední zprávy se nezdařila.", type="warning")

    async def run_pending_local_reports(patient: TimelinePatient) -> None:
        # Reopening a cached case can render a new view while its previous worker finishes a report.
        if not patient.pending_local_reports or any(entry.is_analyzing for entry in patient.documents):
            return
        while patient.pending_local_reports and current_patient is patient and not is_loading and not client.is_deleted:
            index = patient.pending_local_reports.pop()
            entry = patient.documents[index]
            entry.is_analyzing = True
            if refresh_workspace_report is not None:
                refresh_workspace_report(index)
            try:
                await infer_local_report(patient, index)
            except Exception:
                LOGGER.exception("Local inference failed for case %s, report %s", patient.case_id, entry.record.index)
            finally:
                entry.is_analyzing = False
                if current_patient is patient and refresh_workspace_report is not None and not client.is_deleted:
                    refresh_workspace_report(index)

    async def run_full_inference(
        patient: TimelinePatient, non_empty: list[TimelineDocument], model: "RemoteInferencer"
    ) -> None:
        """Predict the whole case and each post-operative report with text (D-X reports are skipped)."""
        try:
            batch_stage.set_text("Výpočet AI predikcí pro celý případ…")
            result, spans_by_doc = await run.io_bound(
                predict_patient, [entry.record for entry in patient.documents], model
            )
        except Exception:
            LOGGER.exception("Batch inference failed for case %s", patient.case_id)
            ui.notify("AI predikce se nezdařila — zprávy byly načteny bez predikce.", type="warning")
            return

        patient.case_class_probs = result.class_probs
        for entry, spans in zip(patient.documents, spans_by_doc, strict=True):
            if not is_preoperative(entry.record):
                entry.predicted_spans = spans

        # Pre-operative reports (D-X) are not predicted.
        predicted = [entry for entry in non_empty if not is_preoperative(entry.record)]
        if not predicted:
            return
        latest_report = predicted[-1]
        # Kept even if per-report inference below fails; `predict_daily_improvement` fills the other days.
        latest_report.predicted_improvement = result.predicted_improvement

        if len(non_empty) == 1:
            report_results = [result]
        else:
            batch_stage.set_text("Výpočet AI predikcí pro jednotlivé zprávy…")
            report_texts = [merge_document_text([(entry.record.date_start, entry.record.content)])[0] for entry in predicted]
            try:
                report_results = await run.io_bound(model.predict_batch, report_texts)
            except Exception:
                LOGGER.exception("Report inference failed for case %s", patient.case_id)
                return
        for entry, report_result in zip(predicted, report_results, strict=True):
            entry.class_probs = report_result.class_probs
            entry.score = (
                DINDO_MODEL_CLASSES.index(report_result.predicted_class)
                if report_result.predicted_class is not None else None
            )

        await predict_daily_improvement(patient, predicted, latest_report, result, model)

        # Reports from the last hospital day show the whole-case (final) prediction.
        last_day = _parse_day_and_time(latest_report.record.date_start)[0]
        case_score = DINDO_MODEL_CLASSES.index(result.predicted_class) if result.predicted_class is not None else None
        for entry in predicted:
            same_day = last_day != "unknown" and _parse_day_and_time(entry.record.date_start)[0] == last_day
            if entry is latest_report or same_day:
                entry.class_probs = dict(result.class_probs)
                entry.score = case_score

    async def open_patient_batch(
        case_id: str,
        records: list[DocumentRecord],
        source_kind: Literal["server", "xml"],
    ) -> None:
        nonlocal current_patient, is_loading, refresh_workspace_report
        if is_loading:
            return
        is_loading = True
        batch_progress_box.set_visibility(True)
        batch_stage.set_text(f"Načítání všech zpráv pro {case_id}…")
        try:
            if case_id in patients_cache and source_kind == "server":
                patient = patients_cache[case_id]
            else:
                patient = TimelinePatient(
                    case_id=case_id,
                    source_documents=records,
                    source_kind=source_kind,
                    documents=[TimelineDocument(record=r) for r in records],
                )
                await run_batch_inference(patient)
                if source_kind == "server":
                    patients_cache[case_id] = patient

            if client.is_deleted:
                return
            current_patient = patient
            workspace_host.clear()
            timeline_panel.clear()
            with workspace_host:
                refresh_workspace_report = render_patient(patient, timeline_panel)
            select_step("workspace")
        finally:
            is_loading = False
            batch_progress_box.set_visibility(False)
        await run_pending_local_reports(patient)

    async def load_case_item(item: CaseItem) -> None:
        try:
            records = await run.io_bound(load_case_documents, item)
        except (OSError, ParseError, TypeError, ValueError):
            LOGGER.exception("Failed to load case %s", item.case_id)
            ui.notify(f"Případ {item.case_id} se nepodařilo načíst.", type="negative")
            return
        await open_patient_batch(item.case_id, records, "server")

    async def handle_xml_upload(event: events.UploadEventArguments) -> None:
        try:
            raw = await event.file.read()
            parsed = parse_patient_xml(raw, event.file.name)
            records = sorted(parsed.documents, key=lambda d: d.sort_key)
        except (OSError, ParseError, ValueError):
            LOGGER.exception("Failed to parse uploaded XML %s", event.file.name)
            ui.notify(f"Nepodařilo se načíst XML soubor {event.file.name}.", type="negative")
            return
        case_id = Path(event.file.name).stem
        await open_patient_batch(case_id, records, "xml")

    def render_case_rows() -> None:
        query = (search_input.value or "").strip().lower()
        filtered = [
            c for c in cases
            if not query or query in c.case_id.lower() or query in c.source_label.lower()
        ]
        case_list_container.clear()
        with case_list_container:
            if not filtered:
                ui.label("Žádný pacient neodpovídá filtru.").classes("p-4 text-xs text-[#b3c3d9]")
                return
            for item in filtered[:150]:
                with ui.element("div").classes(
                    f"{CASE_TABLE_COLUMNS} w-full px-4 py-2.5 border-b border-[#4d617e]/60 hover:bg-[#3a4b64] transition-colors"
                ):
                    ui.label(item.case_id).classes("font-mono text-xs font-semibold text-[#ebf1f9] truncate")
                    ui.label(item.last_report_at).classes("text-xs tabular-nums whitespace-nowrap text-[#b3c3d9]")
                    ui.label(last_save_timestamp(item.case_id)).classes("text-xs tabular-nums whitespace-nowrap text-[#b3c3d9]")
                    ui.button(
                        "Načíst pacienta",
                        color=None,
                        on_click=lambda _, c=item: load_case_item(c),
                    ).props("unelevated dense no-caps").classes(
                        "justify-self-end px-3 py-1 rounded-md bg-[#68b5f0] text-[#0c1220] text-xs font-semibold"
                    )

    def refresh_case_list() -> None:
        nonlocal cases
        cases = discover_cases()
        search_input.value = ""
        render_case_rows()
        update_chrome()

    def handle_save_step() -> None:
        if current_patient is None:
            ui.notify("Nejprve vyberte pacienta v kroku 1.", type="warning")
            return
        try:
            saved_path = save_patient_review(current_patient)
        except OSError:
            LOGGER.exception("Failed to save review for %s", current_patient.case_id)
            ui.notify("Nepodařilo se uložit změny na disk.", type="negative")
            return
        render_case_rows()
        manual = current_patient.manual_case_score
        save_modal_desc.set_text(
            f"Případ {current_patient.case_id} uložen do {saved_path.name} "
            f"({f'ruční celkový stupeň {DINDO_GRADES[manual]}' if manual is not None else 'ponechána AI predikce'})."
        )
        save_dialog.open()

    # =========================================================
    # TOP BAR
    # =========================================================
    with ui.element("header").classes(
        "w-full h-14 px-2 sm:px-4 border-b border-[#4d617e] bg-[#314056] flex items-center gap-2 sm:gap-3 shrink-0"
    ):
        with ui.row(wrap=False).classes("items-center gap-2 sm:gap-3 min-w-0"):
            with ui.element("div").classes(
                "w-8 h-8 rounded-md bg-[#0b2265] border border-[#68b5f0]/40 flex items-center justify-center shrink-0"
            ):
                ui.icon("add", size="18px").classes("text-[#68b5f0] font-bold")
            with ui.column().classes("gap-0 leading-tight min-w-0"):
                ui.label("Komplikace mezi řádky").classes("max-w-full font-semibold text-sm text-[#ebf1f9] truncate")
                ui.label("FN Brno · Fakultní nemocnice Brno").classes("max-w-full text-xs text-[#b3c3d9] truncate")

        with ui.element("div").classes(
            "fnb-box flex min-w-0 items-center px-3 py-1.5 rounded-full "
            "border border-[#4d617e] bg-[#243042] text-xs"
        ):
            patient_dot = ui.element("span").classes("mr-2 h-2 w-2 shrink-0 rounded-full")
            patient_pill_text = ui.label("Pacient nenačten").classes("truncate text-[#b3c3d9] font-medium")

        with ui.row(wrap=False).classes("ml-auto shrink-0 items-center gap-1").props(
            'role="group" aria-label="Velikost písma"'
        ):
            for symbol, label, step in (("−", "Zmenšit písmo", -10), ("+", "Zvětšit písmo", 10)):
                ui.button(symbol, color=None).props(
                    f'flat dense no-caps aria-label="{label}" title="{label}" data-font-step={step}'
                ).classes(
                    "font-size-button fnb-box size-8 rounded-md border border-[#4d617e] bg-[#243042] text-lg text-[#ebf1f9]"
                ).on("click", js_handler="event => globalThis.changeFontSize(event.currentTarget)")

    # =========================================================
    # MAIN SHELL: FLOATING ROUNDED SIDEBAR + CONTENT
    # =========================================================
    with ui.element("div").classes("w-full flex flex-1 min-h-0 flex-col lg:flex-row no-wrap p-4 gap-4"):
        # LEFT FLOATING SIDEBAR (Steps 1, 2, 3 + Server FN Brno card)
        with ui.element("aside").classes(
            "fnb-box w-full lg:w-56 rounded-xl border border-[#4d617e] bg-[#2a374b] p-3 flex flex-col justify-between gap-4 shrink-0"
        ):
            with ui.column().classes("w-full gap-4"):
                ui.label("Postup").classes("px-2 pt-1 text-xs font-semibold uppercase tracking-wider text-[#b3c3d9]")

                with ui.column().classes("w-full gap-1.5"):
                    # Step 1
                    with ui.button(color=None, on_click=lambda: select_step("load")).props(
                        "flat no-caps align=between"
                    ).classes("step-btn w-full px-2.5 py-2 rounded-lg text-xs font-medium") as step1_btn:
                        with ui.row(wrap=False).classes("items-center gap-2.5"):
                            badge1 = ui.label("1").classes(
                                "w-5 h-5 rounded-full flex items-center justify-center font-bold text-xs"
                            )
                            ui.label("Výběr pacienta").classes("truncate")

                    # Step 2
                    with ui.button(color=None, on_click=lambda: select_step("workspace")).props(
                        "flat no-caps align=between"
                    ).classes("step-btn w-full px-2.5 py-2 rounded-lg text-xs font-medium") as step2_btn:
                        with ui.row(wrap=False).classes("w-full items-center justify-between"):
                            with ui.row(wrap=False).classes("items-center gap-2.5 min-w-0"):
                                badge2 = ui.label("2").classes(
                                    "w-5 h-5 rounded-full flex items-center justify-center font-bold text-xs shrink-0"
                                )
                                ui.label("Zprávy & Predikce").classes("truncate")
                            lock2 = ui.icon("lock", size="14px").classes("text-[#b3c3d9]")

                    # Step 3: Uložit změny
                    with ui.button(color=None, on_click=handle_save_step).props(
                        "flat no-caps align=between"
                    ).classes("step-btn w-full px-2.5 py-2 rounded-lg text-xs font-semibold") as step3_btn:
                        with ui.row(wrap=False).classes("w-full items-center justify-between"):
                            with ui.row(wrap=False).classes("items-center gap-2.5 min-w-0"):
                                badge3 = ui.label("3").classes(
                                    "w-5 h-5 rounded-full flex items-center justify-center font-bold text-xs shrink-0"
                                )
                                ui.icon("save", size="15px").classes("text-emerald-300 shrink-0")
                                ui.label("Uložit změny").classes("truncate")
                            lock3 = ui.icon("lock", size="14px").classes("text-[#b3c3d9]")
                        ui.tooltip(
                            "Uloží aktuální stupně Clavien–Dindo a anotace."
                        ).props("delay=350")

            # Bottom Server FN Brno Status Card
            with ui.element("div").classes(
                "fnb-box w-full px-2.5 py-3 rounded-xl border border-[#4d617e] bg-gradient-to-b from-[#314056] to-[#243042] flex flex-col gap-2"
            ):
                with ui.row(wrap=False).classes("w-full items-center justify-between gap-2"):
                    with ui.row(wrap=False).classes("min-w-0 items-center gap-1.5"):
                        ui.icon("dns", size="14px").classes("shrink-0 text-[#68b5f0]")
                        ui.label("Server FN Brno").classes("truncate text-xs font-semibold text-[#ebf1f9]")
                    with ui.element("span").classes(
                        "inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap px-1.5 py-0.5 rounded-full "
                        "bg-emerald-500/15 border border-emerald-400/35 text-[#4ade80] text-[11px] font-medium"
                    ):
                        ui.element("span").classes("h-1.5 w-1.5 shrink-0 rounded-full bg-current").props('aria-hidden="true"')
                        ui.label("Online")
                with ui.row(wrap=False).classes("w-full items-center justify-between pt-2 border-t border-[#4d617e]/70 text-[11px] text-[#b3c3d9] font-mono"):
                    sidebar_source_path = ui.label("data / server").classes("truncate")
                    sidebar_sync_time = ui.label("--:--").classes("tabular-nums shrink-0")

        # RIGHT CONTENT COLUMN
        with ui.element("div").classes("flex-1 flex flex-col no-wrap min-w-0 min-h-0"):
            # STEP 1: PATIENT LIST + MANUAL XML
            with ui.element("main").classes("w-full flex-1 flex flex-col no-wrap gap-4 min-h-0") as view_load:
                with ui.element("div").classes(
                    "fnb-box flex-1 flex flex-col no-wrap min-h-0 rounded-xl border border-[#4d617e] bg-[#314056] p-5 gap-4"
                ):
                    with ui.row().classes("w-full items-center justify-between gap-3 border-b border-[#4d617e] pb-3.5"):
                        with ui.column().classes("gap-0.5"):
                            ui.label("1. Výběr pacienta").classes("text-lg font-semibold text-[#ebf1f9]")
                            ui.label(
                                "Vyberte pacienta ze seznamu (server / datová složka) nebo nahrajte XML soubory ručně níže."
                            ).classes("text-xs text-[#b3c3d9]")
                        with ui.row(wrap=False).classes("items-center gap-2"):
                            search_input = ui.input(
                                placeholder="Hledat ID pacienta…",
                                on_change=lambda _: render_case_rows(),
                            ).props("dense outlined dark clearable").classes("w-56 text-xs")
                            ui.button("Obnovit", icon="refresh", color=None, on_click=refresh_case_list).props(
                                "flat dense no-caps"
                            ).classes(
                                "fnb-box px-3 py-1.5 rounded-lg border border-[#4d617e] bg-[#243042] text-xs text-[#ebf1f9]"
                            )

                    with ui.element("div").classes(
                        "case-list flex-1 overflow-y-auto rounded-lg border border-[#4d617e] bg-[#243042] min-h-[16rem] max-h-[54vh]"
                    ):
                        with ui.element("div").classes(
                            f"{CASE_TABLE_COLUMNS} sticky top-0 z-10 w-full min-w-[38rem] px-4 py-2 border-b border-[#4d617e] bg-[#243042] text-xs font-medium text-[#b3c3d9]"
                        ):
                            ui.label("Pacient")
                            ui.label("Poslední zpráva")
                            ui.label("Poslední uložení")
                            ui.label("Akce").classes("justify-self-end")
                        case_list_container = ui.column().classes("w-full min-w-[38rem] gap-0")

                    with ui.column().classes("w-full gap-1.5 pt-2 border-t border-[#4d617e]") as batch_progress_box:
                        batch_stage = ui.label("Načítání…").classes("text-xs font-medium text-[#ebf1f9]")
                        ui.linear_progress(show_value=False).props("indeterminate color=light-blue-4").classes("w-full")
                    batch_progress_box.set_visibility(False)

                # Bottom-anchored Manual XML card
                with ui.element("div").classes(
                    "fnb-box shrink-0 rounded-xl border border-[#4d617e] bg-[#314056] p-5 sm:px-6 flex flex-wrap items-center justify-between gap-4"
                ):
                    with ui.column().classes("gap-0.5"):
                        ui.label("Ruční načtení (XML)").classes("text-base font-semibold text-[#ebf1f9]")
                        ui.label("Vyberte lokální XML soubor pacienta, pokud případ není v seznamu výše.").classes(
                            "text-sm text-[#b3c3d9]"
                        )
                    xml_upload = ui.upload(
                        auto_upload=True,
                        on_upload=handle_xml_upload,
                        on_rejected=lambda: ui.notify("Vyberte soubor ve formátu XML.", type="warning"),
                    ).props('accept=".xml" flat').classes("xml-upload")
                    xml_upload.add_slot("header", """
                        <q-btn unelevated no-caps label="Vybrat XML soubor…"
                               :loading="props.isUploading" @click="props.pickFiles">
                            <q-uploader-add-trigger />
                        </q-btn>
                    """)
                    xml_upload.on("failed", lambda: ui.notify("Nahrávání XML souboru se nezdařilo.", type="negative"), args=[])
                    xml_upload.on("finish", lambda: xml_upload.reset(), args=[])

            # STEP 2: WORKSPACE HOST
            with ui.element("div").classes("w-full flex-1 flex flex-col no-wrap min-h-0") as view_workspace:
                workspace_host = ui.column().classes("w-full flex-1 min-h-0 gap-0")
            view_workspace.set_visibility(False)

    timeline_panel = ui.element("footer").classes("w-full shrink-0 px-4 pb-4")
    timeline_panel.set_visibility(False)

    # SAVE CONFIRMATION MODAL
    with ui.dialog() as save_dialog, ui.card().classes(
        "w-full max-w-md gap-4 rounded-xl border border-[#68b5f0]/60 bg-[#314056] p-5 text-[#ebf1f9]"
    ):
        with ui.row(wrap=False).classes("items-start gap-3"):
            with ui.element("span").classes(
                "w-9 h-9 rounded-lg bg-emerald-500/20 border border-emerald-400/40 text-[#4ade80] flex items-center justify-center shrink-0"
            ):
                ui.icon("check", size="20px")
            with ui.column().classes("gap-1"):
                ui.label("Změny uloženy").classes("text-base font-semibold text-[#ebf1f9]")
                save_modal_desc = ui.label().classes("text-xs text-[#b3c3d9]")

        with ui.row().classes("w-full items-center justify-end gap-2 pt-1"):
            ui.button("Zůstat zde", color=None, on_click=save_dialog.close).props("flat dense no-caps").classes(
                "px-3 py-1.5 rounded-lg border border-[#4d617e] bg-[#243042] text-xs text-[#b3c3d9]"
            )
            ui.button(
                "Zpět na seznam",
                color=None,
                on_click=lambda: (save_dialog.close(), select_step("load")),
            ).props("flat dense no-caps").classes(
                "px-3 py-1.5 rounded-lg border border-[#4d617e] bg-[#3a4b64] text-xs text-[#ebf1f9]"
            )

    render_case_rows()
    update_chrome()


async def preload_model() -> None:
    """Load the checkpoint when the server starts so the first case opens without the model-load delay."""
    remote = await run.io_bound(get_remote_model)
    if remote is not None:
        LOGGER.info("Using inference server %s; local model not loaded", remote.base_url)
        return
    if not CHECKPOINT.is_file():
        LOGGER.warning("Checkpoint %s not found; skipping model preload", CHECKPOINT)
        return
    try:
        await run.io_bound(get_local_model)
        LOGGER.info("Local model loaded from %s", CHECKPOINT)
    except Exception:
        LOGGER.exception("Model preload failed; it will be retried when a case is opened")


app.on_startup(preload_model)


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(host="127.0.0.1", port=8080, title="Komplikace mezi řádky · FN Brno")
