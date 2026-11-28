import json
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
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
    from src.inference.inferencer_modified import InferenceResult, Inferencer

DATA_DIR = REPO_ROOT / "data"
CHECKPOINT = REPO_ROOT / "models" / "gemma2_spanner.pth"
LOGGER = logging.getLogger(__name__)
MODEL_LOAD_LOCK = Lock()
DOCUMENT_TEXT_STYLE = "white-space: pre-wrap; overflow-wrap: anywhere"
PAGE_CSS = """
.nicegui-layout {
    background-color: #e5e7eb;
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
    background-color: #fde68a;
    --highlight-underline: #92400e;
    --highlight-line-style: solid;
}

.document-highlight--manual {
    background-color: #bfdbfe;
    --highlight-underline: #1e40af;
    --highlight-line-style: dashed;
}

.document-content mark {
    color: #0f172a;
    text-decoration: underline;
    text-decoration-color: var(--highlight-underline);
    text-decoration-style: var(--highlight-line-style);
    text-decoration-thickness: 0.12em;
    text-underline-offset: 0.16em;
    border-radius: 0.15em;
    box-decoration-break: clone;
    cursor: context-menu;
}

.document-highlight-menu {
    position: fixed;
    inset: 0 auto auto 0;
    margin: 0;
    padding: 0.25rem;
    border: 1px solid #cbd5e1;
    border-radius: 0.5rem;
    background: #fff;
    color: #0f172a;
    box-shadow: 0 4px 12px #0f172a26;
}

.document-highlight-menu:popover-open {
    display: flex;
    gap: 0.25rem;
}

.document-highlight-menu button {
    padding: 0.25rem 0.5rem;
    border-radius: 0.25rem;
    font-size: 0.875rem;
    cursor: pointer;
}

.document-highlight-menu button:hover {
    background: #e2e8f0;
}

.document-highlight-menu button:first-child {
    color: #991b1b;
}
"""
TIMELINE_PAN_JS = Path(__file__).with_name("timeline_pan.js").read_text(encoding="utf-8")
DOCUMENT_HIGHLIGHTS_JS = Path(__file__).with_name("document_highlights.js").read_text(encoding="utf-8")
OPERATION_DOCUMENT_TYPE = "OPE.Protokol"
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
SPAN_GLOW = "box-shadow: 0 0 0 3px #fde68a, 0 0 14px 4px #fbbf24a6"
TIMELINE_POINT_WIDTH_REM = 7
TIMELINE_ICON_CENTER_REM = 2.5
CHART_BACKGROUND = "#bdccdb"
CHART_HEIGHT_CLASSES = "h-40 sm:h-44 min-h-32 max-h-[28vh]"
CHART_VERTICAL_PADDING = 18
DINDO_GRADES = ("0", "I", "II", "IIIa", "IIIb", "IVa", "IVb", "V")
DINDO_MODEL_CLASSES = ("NO ISSUE", *DINDO_GRADES[1:])
DINDO_MAX_SCORE = len(DINDO_GRADES) - 1
DINDO_GRADE_FORMATTER = f'value => {json.dumps(DINDO_GRADES)}[value] ?? ""'
DINDO_COLORS = [
    "#166534", "#15803d", "#4d7c0f", "#a16207",
    "#b45309", "#c2410c", "#dc2626", "#991b1b",
]
IMPROVEMENT_LABELS = {
    "no improvement": "Bez zlepšení",
    "better": "Zlepšení",
    "worse": "Zhoršení",
}


@dataclass
class TimelineDocument:
    record: DocumentRecord
    score: int | None = None
    class_probs: dict[str, float] = field(default_factory=dict)
    predicted_spans: tuple[tuple[int, int, float], ...] = ()
    manual_spans: list[tuple[int, int]] = field(default_factory=list)
    removed_spans: list[tuple[int, int]] = field(default_factory=list)
    manual_score: int | None = None
    predicted_improvement: str | None = None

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
    source_documents: Sequence[DocumentRecord | Path]
    documents: list[TimelineDocument] = field(default_factory=list)
    spacing_by_time: bool = False
    inference_state: Literal["waiting_for_operation", "paused", "running"] = "waiting_for_operation"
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
    from src.inference.inferencer_modified import Inferencer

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
            source, title = "predicted", f"Predikce modelu · jistota {100 * probability:.0f} %"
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
    # Preserve the time view's track width and reserve slots for undated reports.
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
    # Removing each icon's reserved slot turns the spacing constraint into ordered offsets.
    offsets = [center - position * step for position, center in enumerate(centers)]
    left_limit = step / 2
    right_limit = max(left_limit, 1 - (count - 0.5) * step)
    tolerance = 1e-9

    # Find the longest feasible chain of fixed icons, favoring isolated icons in a tie.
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


def render_prediction(entry: TimelineDocument) -> None:
    with ui.card().classes("w-full min-w-0 gap-2 rounded-xl border border-slate-300 bg-slate-50 p-4 shadow-none"):
        ui.label("Predikce Clavien–Dindo").classes("text-sm font-semibold text-slate-700")
        if not entry.class_probs:
            ui.label(f"Doplněný stupeň · {DINDO_GRADES[entry.score]}").classes("text-sm text-slate-600")
            return

        grades = [round(entry.class_probs[label] * 100, 2) for label in DINDO_MODEL_CLASSES]
        if entry.score is not None:
            with ui.row().classes("w-full items-baseline justify-between gap-2"):
                ui.label(f"Stupeň {DINDO_GRADES[entry.score]}").classes("text-xl font-semibold").style(
                    f"color: {DINDO_COLORS[entry.score]}"
                )
                ui.label(f"{grades[entry.score]:.1f} %").classes("text-lg font-semibold tabular-nums text-slate-700")
        ui.echart({
            "animation": False,
            "grid": {"left": 40, "right": 6, "top": 12, "bottom": 25},
            "aria": {"enabled": True, "label": {"description": " · ".join(
                f"Stupeň {grade} {probability:.1f} %" for grade, probability in zip(DINDO_GRADES, grades, strict=True)
            )}},
            "tooltip": {
                "trigger": "axis", "axisPointer": {"type": "shadow"}, "confine": True,
                ":valueFormatter": 'value => value.toFixed(1) + " %"',
            },
            "xAxis": {
                "type": "category", "data": list(DINDO_GRADES),
                "axisLabel": {"interval": 0, "fontSize": 11},
                "axisLine": {"lineStyle": {"color": "#94a3b8"}}, "axisTick": {"show": False},
            },
            "yAxis": {
                "type": "value", "min": 0, "max": 100, "interval": 25,
                "axisLabel": {"formatter": "{value} %", "fontSize": 10},
                "splitLine": {"lineStyle": {"color": "#dbe3ec"}},
            },
            "series": [{
                "type": "bar", "name": "Pravděpodobnost", "barMaxWidth": 22,
                "itemStyle": {"borderRadius": [4, 4, 0, 0]},
                "data": [
                    {"value": probability, "itemStyle": {"color": color}}
                    for probability, color in zip(grades, DINDO_COLORS, strict=True)
                ],
            }],
        }, renderer="svg").classes("prediction-chart h-48 w-full")


def render_document_text(entry: TimelineDocument, on_highlights_changed: Callable[[], None]) -> None:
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

    with ui.card().classes("w-full gap-4 rounded-xl border border-slate-300 p-5 shadow-none").style(
        "background-color: #f3f4f6"
    ):
        with ui.row().classes("w-full flex-wrap items-center gap-2 text-sky-900"):
            ui.icon(icon, size="sm")
            ui.label(title).classes("text-xl font-semibold")
        with ui.row().classes("w-full flex-wrap items-center gap-x-4 gap-y-1 text-sm text-slate-600"):
            ui.label(document.doc_type)
            ui.label(f"Začátek · {document.date_start or 'Datum neuvedeno'}")
            if document.date_end:
                ui.label(f"Konec · {document.date_end}")
            if entry.predicted_improvement is not None:
                ui.label(f"Vývoj stavu podle modelu · {IMPROVEMENT_LABELS[entry.predicted_improvement]}").classes(
                    "font-semibold text-slate-700"
                )
        ui.separator()
        if document.content.strip():
            ui.label(
                "Pravým kliknutím na zvýraznění otevřete nabídku pro odebrání. "
                "Novou pasáž označte a klikněte na výběr pravým tlačítkem."
            ).classes("text-base text-slate-700")
            content = ui.html(highlight_document_text(document.content, entry.spans)).style(
                DOCUMENT_TEXT_STYLE
            ).classes("document-content w-full text-lg leading-relaxed text-slate-900")
            for event_type in ("contextmenu", "keydown"):
                content.on(event_type, edit_highlight, js_handler="event => globalThis.documentHighlights.handle(event, emit)")
        else:
            ui.label("Dokument nemá textový obsah.").classes("text-sm font-medium text-amber-900")

        if document.note:
            ui.label(document.note).style(DOCUMENT_TEXT_STYLE).classes("text-base")
        if document.metadata:
            with ui.expansion("Metadata").classes("w-full rounded-lg border border-slate-200"):
                for key, value in document.metadata.items():
                    ui.label(f"{key} · {value}").style(DOCUMENT_TEXT_STYLE).classes("text-sm")


def render_document(entry: TimelineDocument, on_highlights_changed: Callable[[], None]) -> None:
    if not entry.class_probs and entry.score is None:
        render_document_text(entry, on_highlights_changed)
        return
    with ui.element("div").classes("grid w-full items-start gap-4 lg:grid-cols-[minmax(0,1fr)_19rem]"):
        render_document_text(entry, on_highlights_changed)
        render_prediction(entry)


def render_patient(
    patient: TimelinePatient,
    report_controls: ui.row,
    inference_controls: ui.row,
    footer: ui.footer,
    set_inference_status: Callable[[str, bool], None],
) -> None:
    total = len(patient.source_documents)
    if not total:
        ui.label("Tento případ neobsahuje žádné dokumenty.")
        return

    selected_point: TimelinePoint | None = None
    selected_document: TimelineDocument | None = None
    score_target: TimelineDocument | None = None
    points: list[TimelinePoint] = []
    loading = False
    viewport_width_rem = 0.0
    zoom_width_rem = 0.0

    def show_document(entry: TimelineDocument, point: TimelinePoint) -> None:
        detail.clear()
        with detail:
            render_document(entry, lambda: update_timeline_point(entry, point))

    def open_document(entry: TimelineDocument, point: TimelinePoint) -> None:
        nonlocal selected_point, selected_document
        if selected_point is not None:
            selected_point.button.props["aria-pressed"] = "false"
            selected_point.button.classes(remove="bg-sky-100")
        selected_point = point
        selected_document = entry
        point.button.props["aria-pressed"] = "true"
        point.button.classes("bg-sky-100")

        show_document(entry, point)
        ui.run_javascript("window.scrollTo(0, 0)")

    def update_timeline_point(entry: TimelineDocument, point: TimelinePoint) -> None:
        document = entry.record
        caption = document.date_start.partition(" ")[0].partition("T")[0] or "—"
        description = f"{document.doc_type} · {document.date_start or 'Datum neuvedeno'}"
        icon_colors = "border-sky-200 bg-white text-sky-900"
        if entry.spans:
            caption += " · Zvýrazněno"
            description += " · Obsahuje zvýrazněné pasáže"
            icon_colors = "border-amber-400 bg-amber-50 text-amber-950"
        elif not document.content.strip():
            caption += " · Bez textu"
            description += " · Bez textového obsahu"
            icon_colors = "border-slate-300 bg-slate-100 text-slate-600"

        icon_size = "size-[3.25rem]" if document.doc_type == OPERATION_DOCUMENT_TYPE else "size-9"
        point.icon.classes(replace=f"{icon_size} justify-center rounded-full border {icon_colors}")
        point.icon.style(SPAN_GLOW if entry.spans else "box-shadow: none")
        point.caption.set_text(caption)
        point.button.props["aria-label"] = description
        point.tooltip.set_text(f"{description} · Kliknutím otevřít zprávu")

    def add_timeline_point(entry: TimelineDocument) -> ui.button:
        document = entry.record
        icon, title = DOCUMENT_TYPES.get(document.doc_type, ("description", document.doc_type))
        is_operation = document.doc_type == OPERATION_DOCUMENT_TYPE
        with ui.button(color=None).props('flat no-caps padding="0"').classes(
            "rounded-lg text-slate-800"
        ).style(
            f"position: absolute; top: 0.5rem; width: {TIMELINE_POINT_WIDTH_REM}rem; transform: translateX(-50%)"
        ) as point:
            title_classes = "font-semibold"
            if is_operation:
                point.classes("ring-2 ring-inset ring-violet-500")
                title_classes = "font-bold text-violet-900"
            with ui.column().classes("w-full items-center gap-1 py-1.5"):
                with ui.row().classes("h-[3.25rem] items-center justify-center"):
                    symbol = ui.icon(icon, size="29px" if is_operation else "20px")
                ui.label(title).classes(f"w-full truncate px-1 text-center text-xs {title_classes}")
                caption = ui.label().classes("whitespace-nowrap text-[11px] leading-4 text-slate-600")
            tooltip = ui.tooltip()
        point.props["aria-pressed"] = "false"
        timeline_point = TimelinePoint(point, symbol, caption, tooltip)
        point.on_click(lambda: open_document(entry, timeline_point))
        update_timeline_point(entry, timeline_point)
        points.append(timeline_point)
        return point

    async def infer_documents(entries: list[TimelineDocument], start: int) -> bool:
        nonlocal loading
        load_error.set_visibility(False)
        loading = True
        update_add_controls()
        try:
            if load_model.cache_info().currsize:
                model = load_model()
            else:
                set_inference_status("Načítání modelu…", True)
                model = await run.io_bound(get_model)
                if timeline.is_deleted:
                    return False
            device = "CPU" if model.device.type == "cpu" else "GPU"
            set_inference_status(f"Probíhá predikce · {device}", True)
            result, spans_by_document = await run.io_bound(
                predict_patient, [entry.record for entry in entries], model
            )
        except Exception:
            LOGGER.exception("Model inference failed through report %s", entries[-1].record.index)
            if not timeline.is_deleted:
                set_inference_status("Predikce se nezdařila", False)
                load_error.set_text("Predikce se nezdařila. Zkuste to znovu.")
                load_error.set_visibility(True)
            return False
        finally:
            loading = False
            if not timeline.is_deleted:
                update_add_controls()
        if timeline.is_deleted:
            return False

        score = DINDO_MODEL_CLASSES.index(result.predicted_class) if result.predicted_class is not None else None
        latest_text = next(
            index for index in range(len(entries) - 1, start - 1, -1)
            if entries[index].record.content.strip()
        )
        previous_score = entries[start - 1].score if start else None
        # The catch-up run gives one grade for the newest available history.
        filled_score = previous_score if previous_score is not None else score
        for index, (entry, spans) in enumerate(zip(entries, spans_by_document, strict=True)):
            if index >= start:
                entry.score = score if index >= latest_text else filled_score
                entry.class_probs = result.class_probs if index >= latest_text else {}
                entry.predicted_improvement = result.predicted_improvement if index == latest_text else None
            previous_spans = entry.spans
            entry.predicted_spans = spans
            spans_changed = previous_spans != entry.spans
            if spans_changed and index < len(points):
                update_timeline_point(entry, points[index])
            if entry is selected_document and selected_point is not None and (spans_changed or index >= start):
                show_document(entry, selected_point)
        set_inference_status(f"Predikce dokončena · {device}", False)
        return True

    def show_paused_status() -> None:
        message = "Pozastaveno do operace" if patient.inference_state == "waiting_for_operation" else "Predikce pozastavena"
        if patient.pending_from is not None:
            message += f" · čeká {len(patient.documents) - patient.pending_from}"
        set_inference_status(message, False)

    async def resume_inference(entries: list[TimelineDocument], start: int | None) -> bool:
        if start is not None:
            if not await infer_documents(entries, start):
                return False
        else:
            set_inference_status("Model čeká na zprávu", False)
        patient.pending_from = None
        patient.inference_state = "running"
        return True

    async def toggle_inference() -> None:
        if loading:
            return
        if patient.inference_paused:
            if not await resume_inference(patient.documents, patient.pending_from):
                return
        else:
            patient.inference_state = "paused"
            show_paused_status()
        update_patient_view()

    async def add_next_document() -> None:
        index = len(patient.documents)
        if loading or index >= total:
            return
        source = patient.source_documents[index]
        if isinstance(source, Path):
            try:
                document, = parse_patient_xml(source.read_bytes(), source.name).documents
            except (OSError, ParseError, ValueError):
                LOGGER.exception("Failed to load XML report %s", source)
                load_error.set_text(f"Nepodařilo se načíst zprávu {source.name}.")
                load_error.set_visibility(True)
                return
            document.index = index + 1
        else:
            document = source
        load_error.set_visibility(False)
        entry = TimelineDocument(record=document)
        has_text = bool(document.content.strip())
        if patient.inference_state == "waiting_for_operation" and document.doc_type == OPERATION_DOCUMENT_TYPE:
            start = patient.pending_from
            if start is None and has_text:
                start = index
            if not await resume_inference([*patient.documents, entry], start):
                return
        elif has_text and not patient.inference_paused:
            if not await infer_documents([*patient.documents, entry], index):
                return
        else:
            if has_text and patient.pending_from is None:
                patient.pending_from = index
            if patient.documents:
                previous = patient.documents[-1]
                entry.score = previous.score
                if patient.pending_from is None:
                    entry.class_probs = previous.class_probs

        patient.documents.append(entry)
        with timeline:
            point = add_timeline_point(entry)
        update_patient_view()
        if patient.inference_paused:
            show_paused_status()
        ui.run_javascript(
            "requestAnimationFrame(() => "
            f'document.getElementById("{point.html_id}")'
            '?.scrollIntoView({block: "nearest", inline: "nearest"}))'
        )

    def update_add_controls() -> None:
        added = len(patient.documents)
        progress.set_text(f"Přidáno {added} z {total} dokumentů")
        add_button.set_enabled(not loading and added < total)
        inference_button.set_enabled(not loading)
        inference_button.set_text("Obnovit predikci" if patient.inference_paused else "Pozastavit predikci")
        inference_button.set_icon("play_arrow" if patient.inference_paused else "pause")

    def update_patient_view() -> None:
        update_add_controls()
        added = len(patient.documents)
        score_picker.set_enabled(bool(added))
        timeline_nav.set_visibility(bool(added))
        plot_centers, extent = timeline_positions(patient.documents, patient.spacing_by_time)
        scroller.props["data-timeline-zoomable"] = str(patient.spacing_by_time and len(set(plot_centers)) > 1).lower()
        reset_zoom.set_visibility(patient.spacing_by_time and zoom_width_rem > 0)
        minimum_width_rem = extent * TIMELINE_POINT_WIDTH_REM
        track.style(f"min-width: max({minimum_width_rem}rem, var(--timeline-zoom-width, 0px))")
        plot_positions = [center / extent for center in plot_centers]
        step = TIMELINE_POINT_WIDTH_REM / max(minimum_width_rem, viewport_width_rem, zoom_width_rem)
        icon_positions = place_timeline_icons(plot_positions, step)
        left_inset, right_inset = min(icon_positions, default=0.5), 1 - max(icon_positions, default=0.5)
        connector.style(f"left: {100 * left_inset}%; right: {100 * right_inset}%")
        chart.options["xAxis"]["max"] = extent
        manual_floor = None
        manual_summary = "Predikce modelu"
        chart_data = []
        plot_guides.clear()
        icon_guides.clear()
        for index, (entry, timeline_point, icon_position, plot_center) in enumerate(zip(
            patient.documents, points, icon_positions, plot_centers, strict=True
        )):
            point = timeline_point.button
            icon_x = f"{100 * icon_position}%"
            plot_position = plot_center / extent
            point.style(f"left: {icon_x}")
            point.props["data-timeline-x"] = plot_position
            record = entry.record
            score = entry.score
            filled = score is not None and not entry.class_probs
            if patient.pending_from is not None and index >= patient.pending_from:
                source = "čeká na predikci"
            elif filled:
                source = "doplněný stupeň"
            elif score is not None:
                source = f"model {entry.class_probs[DINDO_MODEL_CLASSES[score]]:.1%}"
            else:
                source = "bez predikce"
            if entry.manual_score is not None:
                manual_floor = score = entry.manual_score
                manual_start = record.date_start or f"dokumentu č. {record.index}"
                manual_summary = f"Ručně {DINDO_GRADES[score]} od {manual_start}"
                source = "ručně"
            elif manual_floor is not None and (score is None or score < manual_floor):
                score = manual_floor
                source = "ruční minimum"
                filled = False
            sample = {
                "name": f"{record.date_start or 'Datum neuvedeno'} · {record.doc_type} · {source}",
                "value": [plot_center, score],
            }
            is_operation = record.doc_type == OPERATION_DOCUMENT_TYPE
            if entry.manual_score is not None:
                sample.update(symbol="diamond", symbolSize=31 if is_operation else 28)
            else:
                if filled:
                    sample["symbol"] = "emptyCircle"
                if is_operation:
                    sample["symbolSize"] = 23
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
        score_source.set_text(manual_summary)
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

    def apply_manual_score(entry: TimelineDocument, score: int) -> None:
        entry.manual_score = score
        update_patient_view()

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

    def set_manual_score(event: events.ValueChangeEventArguments) -> None:
        if patient.documents and event.value is not None:
            apply_manual_score(patient.documents[-1], event.value)
            score_picker.value = None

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

    load_error = ui.label().classes("text-sm text-negative").props('role="alert"')
    load_error.set_visibility(False)
    with ui.column().classes("w-full") as detail:
        ui.label("Otevřete přidaný dokument kliknutím na jeho ikonu.").classes("text-slate-600")

    with report_controls:
        add_button = ui.button("Přidat další dokument", icon="add", on_click=add_next_document).props(
            "unelevated no-caps"
        )
        progress = ui.label().classes("text-xs text-slate-600")
    with inference_controls:
        inference_button = ui.button(on_click=toggle_inference).props("outline no-caps")

    with footer:
        with ui.dialog() as score_dialog, ui.card().classes("w-80 gap-3"):
            ui.label("Ruční stupeň Clavien–Dindo").classes("font-semibold")
            score_document = ui.label().classes("text-sm")
            with ui.grid(columns=4).classes("w-full gap-2"):
                for score, grade in enumerate(DINDO_GRADES):
                    ui.button(grade, on_click=lambda score=score: confirm_score(score)).props("outline no-caps")
            ui.button("Zavřít", on_click=score_dialog.close).props("flat no-caps").classes("self-end")
        with ui.row().classes("w-full items-center justify-between gap-2 px-4 pb-1"):
            with ui.column().classes("gap-0"):
                ui.label("Skóre Clavien–Dindo").classes("text-sm font-semibold")
                score_source = ui.label().classes("text-xs text-slate-600")
            with ui.row().classes("items-center gap-2"):
                reset_zoom = ui.button("Zrušit zoom", icon="zoom_out_map").props("dense flat no-caps")
                score_picker = ui.select(
                    dict(enumerate(DINDO_GRADES)), label="Ruční stupeň",
                    on_change=set_manual_score,
                ).props("dense outlined").classes("w-32")
                score_picker.tooltip("Platí od naposledy přidané zprávy.")
                ui.toggle(
                    {"order": "Podle pořadí", "time": "Podle času"},
                    value="time" if patient.spacing_by_time else "order",
                    on_change=set_spacing,
                ).props('dense unelevated no-caps aria-label="Rozestupy časové osy"')
        with ui.row(wrap=False).classes("w-full items-start gap-0") as plot_row:
            with ui.element("aside").classes(
                f"relative w-11 shrink-0 select-none {CHART_HEIGHT_CLASSES}"
            ).props('aria-label="Stupnice Clavien–Dindo"').style(f"background-color: {CHART_BACKGROUND}"):
                with ui.element("div").classes("absolute inset-x-0 border-r border-slate-500").style(
                    f"top: {CHART_VERTICAL_PADDING}px; bottom: {CHART_VERTICAL_PADDING}px"
                ):
                    for score in reversed(range(len(DINDO_GRADES))):
                        top = 100 * (1 - score / DINDO_MAX_SCORE)
                        ui.label(DINDO_GRADES[score]).classes(
                            "absolute w-full -translate-y-1/2 text-center text-xs font-semibold"
                        ).style(f"top: {top}%")
        with plot_row, ui.element("div").classes(
            "min-w-0 flex-1 select-none overflow-x-auto overflow-y-hidden"
        ) as scroller:
            scroller.on("resize", set_viewport_width, js_handler="(event) => emit(event.detail)")
            scroller.on("scroll.passive", js_handler="(event) => globalThis.timelinePan.refreshVisibility(event.currentTarget)")
            for event in (
                "pointerdown", "pointermove", "pointerup", "pointercancel",
                "lostpointercapture", "wheel", "click", "contextmenu",
            ):
                scroller.on(f"{event}.capture", js_handler=f"(event) => globalThis.timelinePan.{event}(event)")
            with ui.column().classes("timeline-track relative w-full gap-0") as track:
                ui.element("div").classes(
                    "timeline-zoom-band pointer-events-none absolute inset-y-0 z-10 border-x border-sky-500 bg-sky-500/20"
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
                            "trigger": "item", "confine": True,
                            ":valueFormatter": DINDO_GRADE_FORMATTER,
                        },
                        "xAxis": {"type": "value", "min": 0, "max": 1, "show": False},
                        "yAxis": {
                            "type": "value", "min": 0, "max": DINDO_MAX_SCORE, "interval": 1,
                            "axisLabel": {"show": False},
                            "splitLine": {"lineStyle": {"color": "#96a9bd", "width": 1}},
                        },
                        "visualMap": {
                            "type": "continuous", "show": False, "dimension": 1, "min": 0, "max": DINDO_MAX_SCORE,
                            "inRange": {"color": DINDO_COLORS},
                        },
                        "series": [{
                            "type": "line", "name": "Skóre", "data": [],
                            "encode": {"x": 0, "y": 1, "tooltip": [1]},
                            "symbol": "circle", "symbolSize": 13, "clip": False,
                            "lineStyle": {"width": 3},
                            "itemStyle": {"borderColor": "#ffffff", "borderWidth": 1},
                        }],
                    }, on_point_click=open_chart_score, renderer="svg").classes(f"w-full {CHART_HEIGHT_CLASSES}")
                    guide_classes = "pointer-events-none absolute inset-x-0 w-full opacity-40"
                    guide_props = 'aria-hidden="true" stroke="#64748b" stroke-width="1" stroke-dasharray="2 3"'
                    plot_guides = ui.element("svg").classes(guide_classes).props(guide_props).style(
                        f"top: {CHART_VERTICAL_PADDING}px; height: calc(100% - {2 * CHART_VERTICAL_PADDING}px)"
                    )
                    icon_guides = ui.element("svg").classes(guide_classes).props(guide_props).style(
                        f"top: calc(100% - {CHART_VERTICAL_PADDING}px); "
                        f"height: calc({CHART_VERTICAL_PADDING}px + {TIMELINE_ICON_CENTER_REM}rem)"
                    )
                with ui.element("nav").classes("w-full").props(
                    'aria-label="Časová osa dokumentů"'
                ) as timeline_nav:
                    with ui.element("div").classes("relative h-28 w-full") as timeline:
                        connector = ui.element("div").classes(
                            "pointer-events-none absolute h-0.5 bg-slate-200"
                        ).style(f"top: {TIMELINE_ICON_CENTER_REM}rem")
                        for entry in patient.documents:
                            add_timeline_point(entry)
    reset_zoom.on(
        "click", js_handler=f'() => globalThis.timelinePan.resetZoom(document.getElementById("{scroller.html_id}"))'
    )
    update_patient_view()
    if patient.inference_paused:
        show_paused_status()
    footer.show()
    ui.run_javascript(
        "requestAnimationFrame(() => globalThis.timelinePan.observeViewport("
        f'document.getElementById("{scroller.html_id}")))'
    )


@ui.page("/")
def home() -> None:
    ui.add_css(PAGE_CSS)
    ui.add_head_html(f"<script>{TIMELINE_PAN_JS}</script>")
    ui.add_head_html(f"<script>{DOCUMENT_HIGHLIGHTS_JS}</script>")
    folders: dict[str, dict[str, Path]] = {}
    for path in sorted(DATA_DIR.glob("*/*.parquet")):
        if path.is_file():
            folders.setdefault(path.parent.name, {})[path.stem] = path
    xml_cases = {
        path.name: path for path in sorted((DATA_DIR / "original_split").glob("*"))
        if path.is_dir()
    }
    patients: dict[Path, TimelinePatient] = {}

    def set_inference_status(message: str, busy: bool) -> None:
        inference_label.set_text(message)
        inference_bar.set_visibility(busy)

    def available_cases() -> dict[str, Path]:
        if source_mode.value == "xml":
            return xml_cases
        return folders.get(folder_picker.value, {})

    def show_case() -> None:
        xml_mode = source_mode.value == "xml"
        cases = available_cases()
        path = cases.get(case_picker.value)
        report_controls.clear()
        inference_controls.clear()
        patient_view.clear()
        footer.hide()
        footer.clear()
        set_inference_status("Model čeká na zprávu", False)
        with patient_view:
            if path is None:
                if cases:
                    ui.label("Vyberte pacienta." if xml_mode else "Vyberte soubor Parquet.")
                elif xml_mode:
                    ui.label("Ve složce data/original_split nebyly nalezeny žádné složky pacientů.")
                else:
                    ui.label("Ve složkách pod data nebyly nalezeny žádné soubory Parquet.")
                return

            if path not in patients:
                documents: Sequence[DocumentRecord | Path]
                try:
                    if xml_mode:
                        documents = sorted(report for report in path.glob("*.xml") if report.is_file())
                    else:
                        bundle = parse_patient_parquet(path.read_bytes(), path.name)
                        documents = sorted(bundle.documents, key=lambda document: document.sort_key)
                except (OSError, TypeError, ValueError):
                    LOGGER.exception("Failed to load case %s", path.name)
                    ui.label("Případ se nepodařilo načíst.").classes("text-negative")
                    return

                patients[path] = TimelinePatient(source_documents=documents)

            render_patient(patients[path], report_controls, inference_controls, footer, set_inference_status)

    def refresh_case_options() -> None:
        xml_mode = source_mode.value == "xml"
        folder_picker.set_visibility(not xml_mode)
        case_picker.set_label("Pacient" if xml_mode else "Soubor Parquet")
        cases = available_cases()
        had_selection = case_picker.value is not None
        case_picker.set_options(list(cases), value=None)
        case_picker.set_enabled(bool(cases))
        if not had_selection:
            show_case()

    with ui.column().classes("w-full max-w-6xl mx-auto gap-4 px-4 py-5"):
        with ui.row().classes("w-full items-center justify-between gap-x-4 gap-y-2"):
            ui.label("Komplikace mezi řádky").classes("text-3xl font-semibold")
            with ui.row().classes("ml-auto items-center justify-end gap-2"):
                inference_controls = ui.row().classes("items-center")
                with ui.column().classes("w-56 max-w-full gap-1 rounded-lg border border-slate-300 bg-slate-100 px-3 py-2"):
                    with ui.row(wrap=False).classes("items-center gap-2 text-slate-700").props(
                        'role="status" aria-atomic="true"'
                    ):
                        ui.icon("memory", size="xs").props('aria-hidden="true"')
                        inference_label = ui.label().classes("text-sm font-medium")
                    inference_bar = ui.linear_progress(show_value=False).classes("w-full").props(
                        'indeterminate aria-label="Průběh predikce"'
                    )
        default_folder = "parquet_martin" if "parquet_martin" in folders else next(iter(folders), None)
        with ui.row().classes("w-full items-center gap-x-3 gap-y-2"):
            source_mode = ui.toggle(
                {"parquet": "Parquet", "xml": "XML po zprávách"},
                value="parquet" if folders else "xml",
            ).props('dense unelevated no-caps aria-label="Zdroj dokumentů"')
            folder_picker = ui.select(list(folders), label="Datová složka", value=default_folder).classes(
                "w-full sm:w-48"
            )
            case_picker = ui.select(
                [], with_input=True, clearable=True,
            ).classes("w-full sm:w-52")
            report_controls = ui.row().classes("items-center gap-x-2 gap-y-1")
        patient_view = ui.column().classes("w-full gap-4")

    footer = ui.footer(value=False, bordered=True, elevated=True).classes(
        "gap-0 px-0 pt-2 pb-0 text-slate-900"
    ).style("background-color: #dce5ef")
    source_mode.on_value_change(refresh_case_options)
    folder_picker.on_value_change(refresh_case_options)
    case_picker.on_value_change(show_case)
    refresh_case_options()


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(host="127.0.0.1", port=8080, title="Komplikace mezi řádky")
