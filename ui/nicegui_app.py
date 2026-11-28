import json
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import cache
from html import escape
from math import isfinite
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Literal
from xml.etree.ElementTree import ParseError

from nicegui import events, run, ui

REPO_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(REPO_ROOT))

from data.patient_records import (
    REL_TIME_RE,
    DocumentRecord,
    parse_patient_parquet,
    parse_patient_xml,
    parse_relative_time,
)
from src.inference.xml_input import merge_document_text

if TYPE_CHECKING:
    from src.inference.inferencer import InferenceResult, Inferencer

DATA_DIR = REPO_ROOT / "data"
SAVED_REVIEWS_DIR = REPO_ROOT / "outputs" / "saved_reviews"
CHECKPOINT = REPO_ROOT / "models" / "gemma2_spanner.pth"
LOGGER = logging.getLogger(__name__)
MODEL_LOAD_LOCK = Lock()
DOCUMENT_TEXT_STYLE = "white-space: pre-wrap; overflow-wrap: anywhere"
OPERATION_DOCUMENT_TYPE = "OPE.Protokol"
DAY0_COLOR = "#22d3ee"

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

.document-panel, .prediction-panel {
    height: clamp(18rem, 55dvh, 30rem);
}

.document-scroll, .prediction-panel {
    overflow-y: auto;
    scrollbar-gutter: stable;
}

@media (min-width: 1024px) and (min-height: 680px) {
    html {
        scrollbar-gutter: auto;
    }

    .nicegui-content {
        height: 100dvh;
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
    font-size: 0.75rem !important;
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
    font-size: 0.875rem;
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
SPAN_GLOW = "box-shadow: 0 0 0 2px #fbbf24, 0 0 12px 2px rgba(251, 191, 36, 0.45)"
TIMELINE_POINT_WIDTH_REM = 7.5
TIMELINE_ICON_CENTER_REM = 2.25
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


@dataclass
class CaseItem:
    case_id: str
    kind: Literal["parquet", "xml_dir", "xml_upload"]
    source_label: str
    path: Path | None = None
    doc_count_hint: str = "—"


@dataclass
class TimelineDocument:
    record: DocumentRecord
    score: int | None = None
    class_probs: dict[str, float] = field(default_factory=dict)
    predicted_spans: tuple[tuple[int, int, float], ...] = ()
    manual_spans: list[tuple[int, int]] = field(default_factory=list)
    removed_spans: list[tuple[int, int]] = field(default_factory=list)
    manual_score: int | None = None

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
    spacing_by_time: bool = False
    inference_state: Literal["waiting_for_operation", "paused", "running"] = "running"
    pending_from: int | None = None

    @property
    def inference_paused(self) -> bool:
        return self.inference_state != "running"


@dataclass
class TimelinePoint:
    button: ui.button
    icon: ui.icon
    caption: ui.label
    tooltip: ui.tooltip


@cache
def load_model() -> "Inferencer":
    from src.inference.inferencer import Inferencer

    return Inferencer.from_checkpoint(CHECKPOINT, device="auto")


def get_model() -> "Inferencer":
    with MODEL_LOAD_LOCK:
        return load_model()


def predict_patient(documents: list[DocumentRecord], model: "Inferencer") -> tuple[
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


def timeline_positions(documents: list[TimelineDocument], by_time: bool) -> tuple[list[float], float]:
    centers = [index + 0.5 for index in range(len(documents))]
    if not by_time or len(documents) < 2:
        return centers, max(1, len(centers))

    timestamps: dict[int, int] = {}
    for index, document in enumerate(documents):
        date = document.record.date_start
        if REL_TIME_RE.match(date.strip()):
            day, hour, minute, second = parse_relative_time(date)
            timestamps[index] = ((day * 24 + hour) * 60 + minute) * 60 + second

    if len(timestamps) < 2:
        return centers, len(centers)

    start = min(timestamps.values())
    duration = max(timestamps.values()) - start
    first_dated = next(iter(timestamps))
    last_dated = next(reversed(timestamps))
    if duration == 0:
        midpoint = (centers[first_dated] + centers[last_dated]) / 2
        plot_centers = [midpoint if index in timestamps else center for index, center in enumerate(centers)]
        return plot_centers, len(centers)

    elapsed = {index: (timestamp - start) / duration for index, timestamp in timestamps.items()}
    slot_centers = []
    elapsed_so_far = 0.0
    for index, center in enumerate(centers):
        elapsed_so_far = max(elapsed_so_far, elapsed.get(index, elapsed_so_far))
        slot_centers.append(center + elapsed_so_far * (len(centers) - 1))

    plot_start = slot_centers[first_dated]
    plot_span = slot_centers[last_dated] - plot_start
    plot_centers = [
        plot_start + elapsed[index] * plot_span if index in elapsed else center
        for index, center in enumerate(slot_centers)
    ]
    return plot_centers, slot_centers[-1] + 0.5


def place_timeline_icons(preferred: list[float], step: float) -> list[float]:
    """Keep as many icons as possible directly under their chart points."""
    count = len(preferred)
    if not count:
        return []

    ordered = sorted(range(len(preferred)), key=preferred.__getitem__)
    centers = [preferred[index] for index in ordered]
    offsets = [center - position * step for position, center in enumerate(centers)]
    left_limit = step / 2
    right_limit = max(left_limit, 1 - (count - 0.5) * step)
    tolerance = 1e-9

    weights = [0] * count
    previous_anchor = [-1] * count
    for position, offset in enumerate(offsets):
        if not left_limit - tolerance <= offset <= right_limit + tolerance:
            continue
        previous = max(
            (index for index in range(position) if weights[index] and offsets[index] <= offset + tolerance),
            key=weights.__getitem__,
            default=-1,
        )
        free_left = position == 0 or centers[position] - centers[position - 1] >= step - tolerance
        free_right = position == count - 1 or centers[position + 1] - centers[position] >= step - tolerance
        weights[position] = count + 1 + int(free_left and free_right)
        if previous >= 0:
            weights[position] += weights[previous]
            previous_anchor[position] = previous

    anchors = [count]
    last = max(range(count), key=weights.__getitem__)
    if weights[last]:
        while last >= 0:
            anchors.append(last)
            last = previous_anchor[last]

    positions = [0.0] * count
    occupied = left_limit
    anchor = anchors.pop()
    for position, index in enumerate(ordered):
        if position == anchor:
            positions[index] = centers[position]
            occupied = offsets[position]
            anchor = anchors.pop()
        else:
            upper = offsets[anchor] if anchor < count else right_limit
            occupied = min(upper, max(occupied, offsets[position]))
            positions[index] = occupied + position * step
    return positions


def discover_cases() -> list[CaseItem]:
    """Build a unified patient list from DATA_DIR (preferring parquet_martin, then other folders)."""
    items: list[CaseItem] = []
    seen_ids: set[str] = set()

    parquet_dirs = sorted(
        {path.parent for path in DATA_DIR.glob("*/*.parquet") if path.is_file()},
        key=lambda d: (0 if d.name == "parquet_martin" else 1, d.name),
    )
    for folder in parquet_dirs:
        for path in sorted(folder.glob("*.parquet")):
            if not path.is_file() or path.stem in seen_ids:
                continue
            seen_ids.add(path.stem)
            items.append(CaseItem(
                case_id=path.stem,
                kind="parquet",
                source_label=folder.name,
                path=path,
                doc_count_hint="Parquet",
            ))

    split_dir = DATA_DIR / "original_split"
    if split_dir.is_dir():
        for folder in sorted(split_dir.glob("*")):
            if not folder.is_dir() or folder.name in seen_ids:
                continue
            xml_count = sum(1 for f in folder.glob("*.xml") if f.is_file())
            seen_ids.add(folder.name)
            items.append(CaseItem(
                case_id=folder.name,
                kind="xml_dir",
                source_label="original_split",
                path=folder,
                doc_count_hint=f"{xml_count} zpráv",
            ))
    return items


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


def save_patient_review(patient: TimelinePatient) -> Path:
    """Persist clinician overrides and manual highlights to outputs/saved_reviews/<case_id>.json."""
    SAVED_REVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in patient.case_id)
    out_path = SAVED_REVIEWS_DIR / f"{safe_id}.json"
    payload = {
        "hospital": "FN Brno - Fakultní nemocnice Brno",
        "patient_id": patient.case_id,
        "source_kind": patient.source_kind,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "documents": [
            {
                "index": entry.record.index,
                "doc_type": entry.record.doc_type,
                "date_start": entry.record.date_start,
                "predicted_grade": DINDO_GRADES[entry.score] if entry.score is not None else None,
                "manual_grade": DINDO_GRADES[entry.manual_score] if entry.manual_score is not None else None,
                "manual_spans": entry.manual_spans,
                "removed_spans": entry.removed_spans,
            }
            for entry in patient.documents
        ],
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def render_prediction_card(
    entry: TimelineDocument,
    on_manual_grade: Callable[[int | None], None],
) -> None:
    active_score = entry.manual_score if entry.manual_score is not None else entry.score
    is_manual = entry.manual_score is not None

    with ui.element("aside").classes(
        "prediction-panel fnb-box rounded-xl border border-[#4d617e] bg-[#314056] p-5 flex flex-col no-wrap justify-between gap-4 min-w-0 min-h-0"
    ):
        with ui.column().classes("w-full gap-4"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Predikce komplikace").classes(
                    "text-xs font-semibold uppercase tracking-wider text-[#b3c3d9]"
                )
                ui.label("Ručně" if is_manual else "AI").classes(
                    "text-xs px-2 py-0.5 rounded bg-[#243042] border border-[#4d617e] text-[#b3c3d9] font-semibold"
                )

            with ui.row().classes("w-full items-baseline justify-between gap-2"):
                if active_score is not None:
                    ui.label(f"Clavien–Dindo {DINDO_GRADES[active_score]}").classes("text-xl font-bold").style(
                        f"color: {DINDO_COLORS[active_score]}"
                    )
                else:
                    ui.label("Bez predikce").classes("text-xl font-bold text-[#b3c3d9]")

                if is_manual:
                    ui.label("Ručně").classes("text-sm font-mono text-[#b3c3d9]")
                elif entry.class_probs and entry.score is not None:
                    pct = entry.class_probs[DINDO_MODEL_CLASSES[entry.score]] * 100
                    ui.label(f"{pct:.1f} %").classes("text-base font-mono tabular-nums text-[#b3c3d9]")

            # Probability bars (0..V)
            if entry.class_probs:
                grades = [round(entry.class_probs[label] * 100, 1) for label in DINDO_MODEL_CLASSES]
                with ui.column().classes("w-full gap-2"):
                    for grade, prob, color in zip(DINDO_GRADES, grades, DINDO_COLORS, strict=True):
                        with ui.row(wrap=False).classes("w-full items-center gap-2 text-xs"):
                            ui.label(grade).classes("w-8 font-mono text-[#b3c3d9]")
                            with ui.element("div").classes("flex-1 h-2 rounded-full bg-[#243042] overflow-hidden"):
                                ui.element("div").classes("h-full rounded-full").style(
                                    f"width: {prob}%; background-color: {color}"
                                )
                            ui.label(f"{prob:.0f}%").classes("w-9 text-right font-mono tabular-nums text-[#b3c3d9]")
            elif entry.score is not None:
                ui.label(f"Doplněný stupeň · {DINDO_GRADES[entry.score]}").classes("text-xs text-[#b3c3d9]")
            else:
                ui.label("Model zatím nevypočítal pravděpodobnosti pro tuto zprávu.").classes("text-xs text-[#b3c3d9]")

        # Standout pencil-icon manual grade editor
        with ui.element("div").classes(
            "fnb-box w-full p-3.5 rounded-xl border-2 border-[#68b5f0]/55 bg-[#243042]/75 flex flex-col gap-2.5"
        ):
            with ui.row(wrap=False).classes("w-full items-center justify-between gap-2"):
                with ui.row(wrap=False).classes("items-center gap-2"):
                    with ui.element("span").classes(
                        "w-6 h-6 rounded-md bg-[#0b2265] border border-[#68b5f0]/50 text-[#68b5f0] flex items-center justify-center shrink-0"
                    ):
                        ui.icon("edit", size="14px")
                    with ui.column().classes("gap-0 leading-tight"):
                        ui.label("Upravit stupeň ručně").classes("text-xs font-semibold text-[#ebf1f9]")
                        ui.label("Kliknutím přepíšete AI").classes("text-[11px] text-[#b3c3d9]")

                reset_btn = ui.button(
                    "Reset", icon="restart_alt", color=None, on_click=lambda: on_manual_grade(None)
                ).props("flat dense no-caps").classes(
                    "fnb-box px-2.5 py-1 rounded-md border border-[#4d617e] bg-[#314056] text-xs font-medium text-[#ebf1f9]"
                )
                with reset_btn:
                    ui.tooltip("Zruší ruční stupeň pro tuto zprávu").props("delay=350")

            with ui.grid(columns=4).classes("w-full gap-1.5"):
                for idx, (grade, color) in enumerate(zip(DINDO_GRADES, DINDO_COLORS, strict=True)):
                    selected = entry.manual_score == idx
                    bg = f"{color}38" if selected else f"{color}16"
                    border = color if selected else f"{color}66"
                    text_color = "#f8fafc" if selected else color
                    glow = f"box-shadow: 0 0 14px {color}55;" if selected else ""
                    btn = ui.button(
                        grade, color=None, on_click=lambda s=idx: on_manual_grade(s)
                    ).props("flat dense no-caps").classes(
                        "grade-btn py-1.5 rounded-md border text-center text-xs font-semibold"
                    ).style(
                        f"--grade-color:{color}; border-color:{border}; background-color:{bg}; color:{text_color}; {glow}"
                    )
                    with btn:
                        ui.tooltip(f"Ruční stupeň {grade} · přepíše predikci AI").props("delay=350")


def render_document_card(entry: TimelineDocument, on_highlights_changed: Callable[[], None]) -> None:
    document = entry.record
    icon, title = DOCUMENT_TYPES.get(document.doc_type, ("description", document.doc_type))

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
        content.set_content(highlight_document_text(document.content, entry.spans))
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
                content = ui.html(highlight_document_text(document.content, entry.spans), sanitize=False).style(
                    DOCUMENT_TEXT_STYLE
                ).classes("document-content w-full text-base leading-relaxed text-[#ebf1f9]")
                for event_type in ("contextmenu", "keydown"):
                    content.on(event_type, edit_highlight, js_handler="event => globalThis.documentHighlights.handle(event, emit)")
            else:
                ui.label("Dokument nemá textový obsah.").classes("text-sm font-medium text-amber-300")

            if document.note:
                ui.label(document.note).style(DOCUMENT_TEXT_STYLE).classes("text-sm text-[#b3c3d9]")
            if document.metadata:
                with ui.expansion("Metadata").classes("w-full rounded-lg border border-[#4d617e] bg-[#243042]/60 text-xs"):
                    for key, value in document.metadata.items():
                        ui.label(f"{key} · {value}").style(DOCUMENT_TEXT_STYLE).classes("text-xs text-[#b3c3d9]")


def render_patient(
    patient: TimelinePatient,
    timeline_panel: ui.element,
) -> None:
    if not patient.documents:
        ui.label("Tento případ neobsahuje žádné dokumenty.").classes("text-sm text-[#b3c3d9]")
        return

    selected_point: TimelinePoint | None = None
    selected_document: TimelineDocument = patient.documents[0]
    score_target: TimelineDocument | None = None
    points: list[TimelinePoint] = []
    viewport_width_rem = 0.0
    zoom_width_rem = 0.0

    def show_document(entry: TimelineDocument, point: TimelinePoint) -> None:
        detail.clear()
        with detail:
            with ui.element("div").classes(
                "w-full flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_21rem] gap-4 items-stretch"
            ):
                render_document_card(entry, lambda: update_timeline_point(entry, point))
                render_prediction_card(entry, lambda score: apply_manual_score(entry, score))

    def open_document(entry: TimelineDocument, point: TimelinePoint) -> None:
        nonlocal selected_point, selected_document
        if selected_point is not None:
            selected_point.button.props["aria-pressed"] = "false"
            selected_point.button.style("background-color: transparent; border-color: transparent;")
        selected_point = point
        selected_document = entry
        point.button.props["aria-pressed"] = "true"
        point.button.style("background-color: #0b2265; border-color: #68b5f0;")
        show_document(entry, point)

    def update_timeline_point(entry: TimelineDocument, point: TimelinePoint) -> None:
        document = entry.record
        is_operation = document.doc_type == OPERATION_DOCUMENT_TYPE
        caption = document.date_start.partition(" ")[0].partition("T")[0] or "—"
        description = f"{document.doc_type} · {document.date_start or 'Datum neuvedeno'}"

        if is_operation:
            icon_colors = "border-cyan-400 bg-cyan-500/20 text-cyan-200"
        elif entry.spans:
            caption += " · Zvýr."
            description += " · Obsahuje zvýrazněné pasáže"
            icon_colors = "border-amber-400 bg-amber-500/20 text-amber-200"
        elif not document.content.strip():
            caption += " · Bez textu"
            description += " · Bez textového obsahu"
            icon_colors = "border-[#4d617e] bg-[#243042] text-[#b3c3d9]"
        else:
            icon_colors = "border-[#4d617e] bg-[#314056] text-[#68b5f0]"

        icon_size = "size-11" if is_operation else "size-8"
        point.icon.classes(replace=f"{icon_size} justify-center rounded-full border {icon_colors}")
        point.icon.style(SPAN_GLOW if entry.spans else "box-shadow: none")
        point.caption.set_text(caption)
        point.button.props["aria-label"] = description
        point.tooltip.set_text(f"{description} · Kliknutím otevřete zprávu")

    def add_timeline_point(entry: TimelineDocument) -> ui.button:
        document = entry.record
        icon, title = DOCUMENT_TYPES.get(document.doc_type, ("description", document.doc_type))
        is_operation = document.doc_type == OPERATION_DOCUMENT_TYPE
        with ui.button(color=None).props('flat no-caps padding="0"').classes(
            "fnb-box rounded-lg border border-transparent text-[#ebf1f9]"
        ).style(
            f"position: absolute; top: 0.25rem; width: {TIMELINE_POINT_WIDTH_REM}rem; transform: translateX(-50%)"
        ) as point:
            title_classes = "font-bold text-cyan-300" if is_operation else "font-semibold text-[#ebf1f9]"
            with ui.column().classes("w-full items-center gap-0.5 py-1"):
                with ui.row().classes("h-11 items-center justify-center"):
                    symbol = ui.icon(icon, size="24px" if is_operation else "18px")
                ui.label(title).classes(f"w-full truncate px-1 text-center text-xs {title_classes}")
                caption = ui.label().classes("whitespace-nowrap text-[11px] leading-4 text-[#b3c3d9]")
            tooltip = ui.tooltip().props("delay=350")
        point.props["aria-pressed"] = "false"
        timeline_point = TimelinePoint(point, symbol, caption, tooltip)
        point.on_click(lambda: open_document(entry, timeline_point))
        update_timeline_point(entry, timeline_point)
        points.append(timeline_point)
        return point

    def update_patient_view() -> None:
        added = len(patient.documents)
        timeline_nav.set_visibility(bool(added))
        plot_centers, extent = timeline_positions(patient.documents, patient.spacing_by_time)
        scroller.props["data-timeline-zoomable"] = str(patient.spacing_by_time and len(set(plot_centers)) > 1).lower()
        reset_zoom.style(f"visibility: {'visible' if patient.spacing_by_time and zoom_width_rem > 0 else 'hidden'}")
        minimum_width_rem = extent * TIMELINE_POINT_WIDTH_REM
        track.style(f"min-width: max({minimum_width_rem}rem, var(--timeline-zoom-width, 0px))")
        plot_positions = [center / extent for center in plot_centers]
        step = TIMELINE_POINT_WIDTH_REM / max(minimum_width_rem, viewport_width_rem, zoom_width_rem)
        icon_positions = place_timeline_icons(plot_positions, step)
        left_inset, right_inset = min(icon_positions, default=0.5), 1 - max(icon_positions, default=0.5)
        connector.style(f"left: {100 * left_inset}%; right: {100 * right_inset}%")
        chart.options["xAxis"]["max"] = extent
        manual_floor = None
        chart_data = []
        plot_guides.clear()
        icon_guides.clear()
        for entry, timeline_point, icon_position, plot_center in zip(
            patient.documents, points, icon_positions, plot_centers, strict=True
        ):
            point = timeline_point.button
            icon_x = f"{100 * icon_position}%"
            plot_position = plot_center / extent
            point.style(f"left: {icon_x}")
            point.props["data-timeline-x"] = plot_position
            record = entry.record
            score = entry.score
            filled = score is not None and not entry.class_probs
            if filled:
                source = "doplněný stupeň"
            elif score is not None and entry.class_probs:
                source = f"AI {entry.class_probs[DINDO_MODEL_CLASSES[score]]:.1%}"
            else:
                source = "bez predikce"
            if entry.manual_score is not None:
                manual_floor = score = entry.manual_score
                source = "ručně"
            elif manual_floor is not None and (score is None or score < manual_floor):
                score = manual_floor
                source = "ruční minimum"
                filled = False

            sample: dict[str, object] = {
                "name": f"{record.date_start or 'Datum neuvedeno'} · {record.doc_type} · {source}",
                "value": [plot_center, score],
            }
            is_operation = record.doc_type == OPERATION_DOCUMENT_TYPE
            if is_operation:
                sample["symbolSize"] = 18
                sample["itemStyle"] = {"color": DAY0_COLOR, "borderColor": "#cffafe", "borderWidth": 2}
            elif entry.manual_score is not None:
                sample.update(symbol="diamond", symbolSize=16)
            elif filled:
                sample["symbol"] = "emptyCircle"
            chart_data.append(sample)

            if score is not None and abs(plot_position - icon_position) > 1e-9:
                plot_x = f"{100 * plot_position}%"
                plot_y = f"{100 * (1 - score / DINDO_MAX_SCORE)}%"
                anchor = f'data-timeline-x="{plot_position}"'
                with plot_guides:
                    ui.element("line").props(f'{anchor} x1="{plot_x}" x2="{plot_x}" y1="{plot_y}" y2="100%"')
                with icon_guides:
                    ui.element("line").props(f'{anchor} x1="{plot_x}" x2="{icon_x}" y1="0%" y2="100%"')

        chart.options["series"][0]["data"] = chart_data
        chart.update()
        ui.run_javascript(
            "requestAnimationFrame(() => globalThis.timelinePan.refreshVisibility("
            f'document.getElementById("{scroller.html_id}")))'
        )

    def set_viewport_width(event: events.GenericEventArguments) -> None:
        nonlocal viewport_width_rem, zoom_width_rem
        if not isinstance(event.args, dict):
            return
        width = event.args.get("widthRem")
        zoom = event.args.get("zoomWidthRem")
        if not all(isinstance(size, (int, float)) and isfinite(size) for size in (width, zoom)):
            return
        if width > 0 and zoom >= 0 and (width, zoom) != (viewport_width_rem, zoom_width_rem):
            viewport_width_rem, zoom_width_rem = width, zoom
            update_patient_view()

    def apply_manual_score(entry: TimelineDocument, score: int | None) -> None:
        entry.manual_score = score
        update_patient_view()
        if entry is selected_document and selected_point is not None:
            show_document(entry, selected_point)

    def open_score_dialog(entry: TimelineDocument) -> None:
        nonlocal score_target
        score_target = entry
        record = entry.record
        title = DOCUMENT_TYPES.get(record.doc_type, ("description", record.doc_type))[1]
        score_document.set_text(f"Zpráva č. {record.index} · {title} · {record.date_start or 'Datum neuvedeno'}")
        score_dialog.open()

    def open_chart_score(event: events.EChartPointClickEventArguments) -> None:
        if 0 <= event.data_index < len(patient.documents):
            open_score_dialog(patient.documents[event.data_index])

    def confirm_score(score: int) -> None:
        if score_target is not None:
            apply_manual_score(score_target, score)
            score_dialog.close()

    def set_spacing(event: events.ValueChangeEventArguments) -> None:
        nonlocal zoom_width_rem
        patient.spacing_by_time = event.value == "time"
        if not patient.spacing_by_time:
            zoom_width_rem = 0.0
            ui.run_javascript(
                "requestAnimationFrame(() => globalThis.timelinePan.resetZoom("
                f'document.getElementById("{scroller.html_id}")))'
            )
        update_patient_view()

    detail = ui.column().classes("w-full flex-1 min-h-0 gap-0")

    with timeline_panel:
        with ui.dialog() as score_dialog, ui.card().classes("w-80 gap-3 bg-[#314056] text-[#ebf1f9] border border-[#68b5f0]/50"):
            ui.label("Ruční stupeň Clavien–Dindo").classes("font-semibold")
            score_document = ui.label().classes("text-xs text-[#b3c3d9]")
            with ui.grid(columns=4).classes("w-full gap-1.5"):
                for score, (grade, color) in enumerate(zip(DINDO_GRADES, DINDO_COLORS, strict=True)):
                    ui.button(grade, color=None, on_click=lambda s=score: confirm_score(s)).props(
                        "flat dense no-caps"
                    ).classes("grade-btn py-1.5 rounded-md border text-xs font-semibold").style(
                        f"--grade-color:{color}; border-color:{color}66; background-color:{color}16; color:{color};"
                    )
            ui.button("Zavřít", color=None, on_click=score_dialog.close).props("flat no-caps").classes(
                "self-end text-xs text-[#b3c3d9]"
            )

        with ui.element("div").classes(
            "fnb-box w-full rounded-xl border border-[#4d617e] bg-[#314056] px-4 py-2.5 flex flex-col gap-2"
        ):
            with ui.row().classes("w-full items-center justify-between gap-2"):
                ui.label("Časová osa & Skóre Clavien–Dindo").classes("text-xs font-semibold text-[#ebf1f9]")
                with ui.row().classes("items-center gap-2"):
                    reset_zoom = ui.button("Zrušit zoom", icon="zoom_out_map", color=None).props(
                        "dense flat no-caps"
                    ).classes("text-xs text-[#68b5f0]")
                    ui.toggle(
                        {"order": "Podle pořadí", "time": "Podle času"},
                        value="time" if patient.spacing_by_time else "order",
                        on_change=set_spacing,
                    ).props('dense unelevated no-caps toggle-color="primary" color="grey-9" text-color="grey-4"')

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
                scroller.on("resize", set_viewport_width, js_handler="(event) => emit(event.detail)")
                scroller.on("scroll.passive", js_handler="(event) => globalThis.timelinePan.refreshVisibility(event.currentTarget)")
                for event_name in (
                    "pointerdown", "pointermove", "pointerup", "pointercancel",
                    "lostpointercapture", "wheel", "click", "contextmenu",
                ):
                    scroller.on(f"{event_name}.capture", js_handler=f"(event) => globalThis.timelinePan.{event_name}(event)")

                with ui.column().classes("timeline-track relative w-full gap-0") as track:
                    ui.element("div").classes(
                        "timeline-zoom-band pointer-events-none absolute inset-y-0 z-10 border-x border-sky-400 bg-sky-400/20"
                    ).props('aria-hidden="true"').style("display: none")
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
                                "textStyle": {"color": "#ebf1f9", "fontSize": 12},
                                ":valueFormatter": DINDO_GRADE_FORMATTER,
                            },
                            "xAxis": {"type": "value", "min": 0, "max": 1, "show": False},
                            "yAxis": {
                                "type": "value", "min": 0, "max": DINDO_MAX_SCORE, "interval": 1,
                                "axisLabel": {"show": False},
                                "splitLine": {"lineStyle": {"color": "#3a4b64", "width": 1}},
                            },
                            "visualMap": {
                                "type": "continuous", "show": False, "dimension": 1, "min": 0, "max": DINDO_MAX_SCORE,
                                "inRange": {"color": DINDO_COLORS},
                            },
                            "series": [{
                                "type": "line", "name": "Skóre", "data": [],
                                "encode": {"x": 0, "y": 1, "tooltip": [1]},
                                "symbol": "circle", "symbolSize": 11, "clip": False,
                                "lineStyle": {"width": 3},
                                "itemStyle": {"borderColor": "#243042", "borderWidth": 1.5},
                            }],
                        }, on_point_click=open_chart_score, renderer="svg").classes(f"w-full {CHART_HEIGHT_CLASSES}")
                        guide_classes = "pointer-events-none absolute inset-x-0 w-full opacity-40"
                        guide_props = 'aria-hidden="true" stroke="#68b5f0" stroke-width="1" stroke-dasharray="2 3"'
                        plot_guides = ui.element("svg").classes(guide_classes).props(guide_props).style(
                            f"top: {CHART_VERTICAL_PADDING}px; height: calc(100% - {2 * CHART_VERTICAL_PADDING}px)"
                        )
                        icon_guides = ui.element("svg").classes(guide_classes).props(guide_props).style(
                            f"top: calc(100% - {CHART_VERTICAL_PADDING}px); "
                            f"height: calc({CHART_VERTICAL_PADDING}px + {TIMELINE_ICON_CENTER_REM}rem)"
                        )
                    with ui.element("nav").classes("w-full").props('aria-label="Časová osa dokumentů"') as timeline_nav:
                        with ui.element("div").classes("relative h-24 w-full") as timeline:
                            connector = ui.element("div").classes(
                                "pointer-events-none absolute h-0.5 bg-[#4d617e]"
                            ).style(f"top: {TIMELINE_ICON_CENTER_REM}rem")
                            for entry in patient.documents:
                                add_timeline_point(entry)

    reset_zoom.on(
        "click", js_handler=f'() => globalThis.timelinePan.resetZoom(document.getElementById("{scroller.html_id}"))'
    )
    update_patient_view()
    # Select the most informative document (first with highlights, else operation, else last)
    initial_idx = next(
        (i for i, d in enumerate(patient.documents) if d.spans),
        next(
            (i for i, d in enumerate(patient.documents) if d.record.doc_type == OPERATION_DOCUMENT_TYPE),
            len(patient.documents) - 1,
        ),
    )
    open_document(patient.documents[initial_idx], points[initial_idx])
    ui.run_javascript(
        "requestAnimationFrame(() => globalThis.timelinePan.observeViewport("
        f'document.getElementById("{scroller.html_id}")))'
    )


@ui.page("/")
def home() -> None:
    ui.add_css(PAGE_CSS)
    ui.add_head_html(f"<script>{TIMELINE_PAN_JS}</script>")
    ui.add_head_html(f"<script>{DOCUMENT_HIGHLIGHTS_JS}</script>")

    cases: list[CaseItem] = discover_cases()
    patients_cache: dict[str, TimelinePatient] = {}
    current_patient: TimelinePatient | None = None
    active_step: Literal["load", "workspace"] = "load"
    is_loading = False

    def get_next_case() -> CaseItem | None:
        if not cases:
            return None
        if current_patient is None:
            return cases[0]
        ids = [c.case_id for c in cases]
        if current_patient.case_id not in ids:
            return cases[0]
        idx = ids.index(current_patient.case_id)
        return cases[(idx + 1) % len(cases)]

    def update_chrome() -> None:
        has_data = current_patient is not None
        patient_dot.style(f"background-color: {'#4ade80' if has_data else '#fbbf24'}")
        if current_patient is not None:
            patient_pill_text.set_text(f"{current_patient.case_id} · {len(current_patient.documents)} zpráv")
            patient_pill_text.classes(replace="text-[#ebf1f9] font-medium")
            patient_pill_tooltip.set_text("Kliknutím se vrátíte na krok 1 pro výběr jiného pacienta.")
            sidebar_source_path.set_text("lokální XML" if current_patient.source_kind == "xml" else "data / server")
        else:
            patient_pill_text.set_text("Pacient nenačten")
            patient_pill_text.classes(replace="text-[#b3c3d9] font-medium")
            patient_pill_tooltip.set_text("Vyberte pacienta ze seznamu v kroku 1 nebo nahrajte lokální XML soubory.")
            sidebar_source_path.set_text("data / server")

        sidebar_sync_time.set_text(datetime.now().strftime("%H:%M"))
        sidebar_state_badge.set_text("Krok 1" if active_step == "load" else "Krok 2")
        sidebar_state_badge.style(f"color: {'#4ade80' if has_data else '#fbbf24'}")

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

    async def run_batch_inference(patient: TimelinePatient) -> None:
        """Run Gemma2 Spanner once across all loaded documents of the patient."""
        non_empty = [entry for entry in patient.documents if entry.record.content.strip()]
        if not non_empty:
            return
        if not CHECKPOINT.is_file():
            # shortcut: model checkpoint missing locally, allow UI inspection without inference; upgrade when checkpoint is deployed
            LOGGER.warning("Checkpoint %s not found; skipping batch inference", CHECKPOINT)
            return
        try:
            batch_stage.set_text("Načítání AI modelu…")
            model = await run.io_bound(get_model)
            batch_stage.set_text("Výpočet predikcí Clavien–Dindo pro celý případ…")
            result, spans_by_doc = await run.io_bound(
                predict_patient, [entry.record for entry in patient.documents], model
            )
        except Exception:
            LOGGER.exception("Batch inference failed for case %s", patient.case_id)
            ui.notify("AI predikce se nezdařila — zprávy byly načteny bez predikce.", type="warning")
            return

        score = DINDO_MODEL_CLASSES.index(result.predicted_class) if result.predicted_class is not None else None
        latest_text = next(
            (i for i in range(len(patient.documents) - 1, -1, -1) if patient.documents[i].record.content.strip()),
            len(patient.documents) - 1,
        )
        for idx, (entry, spans) in enumerate(zip(patient.documents, spans_by_doc, strict=True)):
            entry.score = score
            entry.class_probs = result.class_probs if idx == latest_text else {}
            entry.predicted_spans = spans

    async def open_patient_batch(
        case_id: str,
        records: list[DocumentRecord],
        source_kind: Literal["server", "xml"],
    ) -> None:
        nonlocal current_patient, is_loading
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
                patients_cache[case_id] = patient

            current_patient = patient
            workspace_host.clear()
            timeline_panel.clear()
            with workspace_host:
                render_patient(patient, timeline_panel)
            select_step("workspace")
        finally:
            is_loading = False
            batch_progress_box.set_visibility(False)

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
                with ui.row(wrap=False).classes(
                    "w-full items-center justify-between gap-3 px-4 py-2.5 border-b border-[#4d617e]/60 hover:bg-[#3a4b64] transition-colors"
                ):
                    with ui.row(wrap=False).classes("items-center gap-4 min-w-0 flex-1"):
                        ui.label(item.case_id).classes("font-mono text-xs font-semibold text-[#ebf1f9] w-44 truncate")
                        ui.label(item.doc_count_hint).classes("text-xs text-[#b3c3d9] w-24 shrink-0")
                        ui.label(item.source_label).classes("text-xs text-[#b3c3d9] truncate")
                    ui.button(
                        "Načíst pacienta",
                        color=None,
                        on_click=lambda _, c=item: load_case_item(c),
                    ).props("unelevated dense no-caps").classes(
                        "px-3 py-1 rounded-md bg-[#68b5f0] text-[#0c1220] text-xs font-semibold shrink-0"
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
        manual_count = sum(1 for d in current_patient.documents if d.manual_score is not None)
        next_case = get_next_case()
        save_modal_desc.set_text(
            f"Případ {current_patient.case_id} uložen do {saved_path.name} "
            f"({f'{manual_count} ruční úpravy' if manual_count else 'ponechány AI predikce'}). "
            "Chcete načíst dalšího pacienta?"
        )
        save_next_id.set_text(next_case.case_id if next_case else "—")
        save_next_box.set_visibility(next_case is not None)
        save_next_btn.set_visibility(next_case is not None)
        save_dialog.open()

    async def load_next_from_modal() -> None:
        next_case = get_next_case()
        save_dialog.close()
        if next_case is None:
            return
        select_step("load")
        await load_case_item(next_case)

    # =========================================================
    # TOP BAR
    # =========================================================
    with ui.element("header").classes(
        "w-full h-14 px-4 border-b border-[#4d617e] bg-[#314056] flex items-center justify-between gap-3 shrink-0"
    ):
        with ui.row(wrap=False).classes("items-center gap-3 min-w-0"):
            with ui.element("div").classes(
                "w-8 h-8 rounded-md bg-[#0b2265] border border-[#68b5f0]/40 flex items-center justify-center shrink-0"
            ):
                ui.icon("add", size="18px").classes("text-[#68b5f0] font-bold")
            with ui.column().classes("gap-0 leading-tight min-w-0"):
                ui.label("Komplikace mezi řádky").classes("font-semibold text-sm text-[#ebf1f9] truncate")
                ui.label("FN Brno · Fakultní nemocnice Brno").classes("text-xs text-[#b3c3d9] truncate")

        with ui.button(color=None, on_click=lambda: select_step("load")).props("flat dense no-caps").classes(
            "fnb-box flex items-center px-3 py-1.5 rounded-full border border-[#4d617e] bg-[#243042] text-xs"
        ):
            patient_dot = ui.element("span").classes("mr-2 h-2 w-2 shrink-0 rounded-full")
            patient_pill_text = ui.label("Pacient nenačten").classes("text-[#b3c3d9] font-medium")
            patient_pill_tooltip = ui.tooltip().props("delay=350")

    # =========================================================
    # MAIN SHELL: FLOATING ROUNDED SIDEBAR + CONTENT
    # =========================================================
    with ui.element("div").classes("w-full flex flex-1 min-h-0 flex-col lg:flex-row no-wrap p-4 gap-4"):
        # LEFT FLOATING SIDEBAR (Steps 1, 2, 3 + Server FN Brno card)
        with ui.element("aside").classes(
            "fnb-box w-full lg:w-56 rounded-xl border border-[#4d617e] bg-[#2a374b] p-3 flex flex-col justify-between gap-4 shrink-0"
        ):
            with ui.column().classes("w-full gap-4"):
                with ui.row().classes("w-full items-center justify-between px-2 pt-1"):
                    ui.label("Postup").classes("text-xs font-semibold uppercase tracking-wider text-[#b3c3d9]")
                    sidebar_state_badge = ui.label("Krok 1").classes("text-xs font-semibold")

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
                            "Uloží aktuální stupně Clavien–Dindo a anotace a nabídne načtení dalšího pacienta."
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
                        with ui.row(wrap=False).classes(
                            "sticky top-0 z-10 w-full items-center justify-between px-4 py-2 border-b border-[#4d617e] bg-[#243042] text-xs font-medium text-[#b3c3d9]"
                        ):
                            with ui.row(wrap=False).classes("items-center gap-4 flex-1"):
                                ui.label("Pacient").classes("w-44")
                                ui.label("Dokumenty").classes("w-24")
                                ui.label("Zdroj")
                            ui.label("Akce")
                        case_list_container = ui.column().classes("w-full gap-0")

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

    # SAVE CONFIRMATION MODAL (asks whether to load next patient)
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

        with ui.row().classes(
            "w-full items-center justify-between p-3 rounded-lg border border-[#4d617e] bg-[#243042] text-xs"
        ) as save_next_box:
            ui.label("Další pacient v seznamu:").classes("text-[#b3c3d9]")
            save_next_id = ui.label("—").classes("font-mono font-semibold text-[#68b5f0]")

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
            save_next_btn = ui.button(
                "Načíst dalšího pacienta →",
                color=None,
                on_click=load_next_from_modal,
            ).props("unelevated dense no-caps").classes(
                "px-3.5 py-1.5 rounded-lg bg-[#68b5f0] text-[#0c1220] text-xs font-semibold"
            )

    render_case_rows()
    update_chrome()


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(host="127.0.0.1", port=8080, title="Komplikace mezi řádky · FN Brno")
