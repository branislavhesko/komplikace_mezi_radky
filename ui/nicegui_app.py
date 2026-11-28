import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from random import randint
from xml.etree.ElementTree import ParseError

from nicegui import events, ui

REPO_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(REPO_ROOT))

from data.patient_records import (
    ANNOTATION_RE,
    REL_TIME_RE,
    DocumentRecord,
    highlight_annotated_text,
    parse_patient_parquet,
    parse_patient_xml,
    parse_relative_time,
)

DATA_DIR = REPO_ROOT / "data"
LOGGER = logging.getLogger(__name__)
DOCUMENT_TEXT_STYLE = "white-space: pre-wrap; overflow-wrap: anywhere"
MIN_SPAN_PROBABILITY = 50
# The HTML sanitizer preserves the tooltip title on each mark.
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

.document-content mark {
    background-color: rgb(245 158 11 / calc(0.06 + 0.18 * var(--span-strength, 0)));
    color: inherit;
    text-decoration: underline;
    text-decoration-color: rgb(146 64 14 / calc(0.35 + 0.5 * var(--span-strength, 0)));
    text-decoration-thickness: 0.09em;
    text-underline-offset: 0.16em;
    border-radius: 0.15em;
    box-decoration-break: clone;
}
""" + "\n".join(
    f'.document-content mark[title$=" {probability} %"] '
    f'{{ --span-strength: {(probability - MIN_SPAN_PROBABILITY) / (100 - MIN_SPAN_PROBABILITY):.2f}; }}'
    for probability in range(MIN_SPAN_PROBABILITY, 101)
)
TIMELINE_PAN_JS = Path(__file__).with_name("timeline_pan.js").read_text(encoding="utf-8")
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
DINDO_MAX_SCORE = len(DINDO_GRADES) - 1
DINDO_GRADE_FORMATTER = f'value => {json.dumps(DINDO_GRADES)}[value] ?? ""'
DINDO_COLORS = [
    "#166534", "#15803d", "#4d7c0f", "#a16207",
    "#b45309", "#c2410c", "#dc2626", "#991b1b",
]


@dataclass
class SimulatedDocument:
    record: DocumentRecord
    score: int
    span_probabilities: tuple[int, ...]
    manual_score: int | None = None


@dataclass
class SimulatedPatient:
    source_documents: Sequence[DocumentRecord | Path]
    documents: list[SimulatedDocument] = field(default_factory=list)
    spacing_by_time: bool = False


def timeline_positions(documents: list[SimulatedDocument], by_time: bool) -> tuple[list[float], float]:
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


def render_document(entry: SimulatedDocument) -> None:
    document = entry.record
    has_content = document.has_content
    icon, title = DOCUMENT_TYPES.get(document.doc_type, ("description", document.doc_type))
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
        ui.separator()
        if entry.span_probabilities:
            ui.label("Jistotu uvidíte po najetí na pasáž.").classes("text-sm text-slate-600")
            annotated_html = highlight_annotated_text(document.content_annotated, entry.span_probabilities)
            ui.html(annotated_html).style(DOCUMENT_TEXT_STYLE).classes(
                "document-content w-full leading-relaxed"
            )
        elif has_content:
            text = document.content if document.content.strip() else document.content_annotated
            ui.label(text).style(DOCUMENT_TEXT_STYLE).classes("w-full leading-relaxed")
        else:
            ui.label("Dokument nemá textový obsah.").classes("text-sm font-medium text-amber-900")

        if document.note:
            ui.label(document.note).style(DOCUMENT_TEXT_STYLE)
        if document.metadata:
            with ui.expansion("Metadata").classes("w-full rounded-lg border border-slate-200"):
                for key, value in document.metadata.items():
                    ui.label(f"{key} · {value}").style(DOCUMENT_TEXT_STYLE).classes("text-sm")


def render_patient(patient: SimulatedPatient, controls: ui.row, footer: ui.footer) -> None:
    total = len(patient.source_documents)
    if not total:
        ui.label("Tento případ neobsahuje žádné dokumenty.")
        return

    selected_point: ui.button | None = None
    score_target: SimulatedDocument | None = None
    points: list[ui.button] = []
    viewport_width_rem = 0.0
    zoom_width_rem = 0.0

    def open_document(entry: SimulatedDocument, point: ui.button) -> None:
        nonlocal selected_point
        if selected_point is not None:
            selected_point.props["aria-pressed"] = "false"
            selected_point.classes(remove="bg-sky-100")
        selected_point = point
        point.props["aria-pressed"] = "true"
        point.classes("bg-sky-100")

        detail.clear()
        with detail:
            render_document(entry)
        ui.run_javascript("window.scrollTo(0, 0)")
        open_score_dialog(entry)

    def add_timeline_point(entry: SimulatedDocument) -> ui.button:
        document = entry.record
        icon, title = DOCUMENT_TYPES.get(document.doc_type, ("description", document.doc_type))
        is_operation = document.doc_type == OPERATION_DOCUMENT_TYPE
        has_spans = bool(entry.span_probabilities)
        day = document.date_start.partition(" ")[0].partition("T")[0] or "—"
        caption = day
        icon_colors = "border-sky-200 bg-white text-sky-900"
        if has_spans:
            caption += " · Zvýrazněno"
            icon_colors = "border-amber-400 bg-amber-50 text-amber-950"
        elif not document.has_content:
            caption += " · Bez textu"
            icon_colors = "border-slate-300 bg-slate-100 text-slate-600"

        description = f"{document.doc_type} · {document.date_start or 'Datum neuvedeno'}"
        if has_spans:
            description += " · Obsahuje zvýrazněné pasáže"
        elif not document.has_content:
            description += " · Bez textového obsahu"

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
                    icon_size = "size-[3.25rem]" if is_operation else "size-9"
                    symbol = ui.icon(icon, size="29px" if is_operation else "20px").classes(
                        f"{icon_size} justify-center rounded-full border {icon_colors}"
                    )
                    if has_spans:
                        symbol.style(SPAN_GLOW)
                ui.label(title).classes(f"w-full truncate px-1 text-center text-xs {title_classes}")
                ui.label(caption).classes("whitespace-nowrap text-[11px] leading-4 text-slate-600")
        point.props["aria-label"] = description
        point.props["aria-haspopup"] = "dialog"
        point.props["aria-pressed"] = "false"
        point.tooltip(f"{description} · Kliknutím otevřít zprávu a upravit stupeň")
        point.on_click(lambda: open_document(entry, point))
        points.append(point)
        return point

    def add_next_document() -> None:
        index = len(patient.documents)
        if index >= total:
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
        entry = SimulatedDocument(
            record=document,
            score=randint(1, 7),
            span_probabilities=tuple(
                randint(MIN_SPAN_PROBABILITY, 100)
                for _ in ANNOTATION_RE.finditer(document.content_annotated)
            ),
        )
        patient.documents.append(entry)
        with timeline:
            point = add_timeline_point(entry)
        update_patient_view()
        ui.run_javascript(
            "requestAnimationFrame(() => "
            f'document.getElementById("{point.html_id}")'
            '?.scrollIntoView({block: "nearest", inline: "nearest"}))'
        )

    def update_patient_view() -> None:
        added = len(patient.documents)
        progress.set_text(f"Přidáno {added} z {total} dokumentů")
        add_button.set_enabled(added < total)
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
        manual_summary = "Simulace"
        chart_data = []
        plot_guides.clear()
        icon_guides.clear()
        for entry, point, icon_position, plot_center in zip(
            patient.documents, points, icon_positions, plot_centers, strict=True
        ):
            icon_x = f"{100 * icon_position}%"
            plot_position = plot_center / extent
            point.style(f"left: {icon_x}")
            point.props["data-timeline-x"] = plot_position
            record = entry.record
            score = entry.score
            source = "simulace"
            if entry.manual_score is not None:
                manual_floor = score = entry.manual_score
                manual_start = record.date_start or f"dokumentu č. {record.index}"
                manual_summary = f"Ručně {DINDO_GRADES[score]} od {manual_start}"
                source = "ručně"
            elif manual_floor is not None and score < manual_floor:
                score = manual_floor
                source = "ruční minimum"
            sample = {
                "name": f"{record.date_start or 'Datum neuvedeno'} · {record.doc_type} · {source}",
                "value": [plot_center, score],
            }
            is_operation = record.doc_type == OPERATION_DOCUMENT_TYPE
            if entry.manual_score is not None:
                sample.update(symbol="diamond", symbolSize=31 if is_operation else 28)
            elif is_operation:
                sample["symbolSize"] = 23
            chart_data.append(sample)

            if abs(plot_position - icon_position) > 1e-9:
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

    def apply_manual_score(entry: SimulatedDocument, score: int) -> None:
        entry.manual_score = score
        update_patient_view()

    def open_score_dialog(entry: SimulatedDocument) -> None:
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
        ui.label("Otevřete přidaný dokument kliknutím na časovou osu.").classes("text-slate-600")

    with controls:
        add_button = ui.button("Přidat další dokument", icon="add", on_click=add_next_document).props(
            "unelevated no-caps"
        )
        progress = ui.label().classes("text-xs text-slate-600")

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
    footer.show()
    ui.run_javascript(
        "requestAnimationFrame(() => globalThis.timelinePan.observeViewport("
        f'document.getElementById("{scroller.html_id}")))'
    )


@ui.page("/")
def home() -> None:
    ui.add_css(PAGE_CSS)
    ui.add_head_html(f"<script>{TIMELINE_PAN_JS}</script>")
    folders: dict[str, dict[str, Path]] = {}
    for path in sorted(DATA_DIR.glob("*/*.parquet")):
        if path.is_file():
            folders.setdefault(path.parent.name, {})[path.stem] = path
    xml_cases = {
        path.name: path for path in sorted((DATA_DIR / "original_split").glob("*"))
        if path.is_dir()
    }
    patients: dict[Path, SimulatedPatient] = {}

    def available_cases() -> dict[str, Path]:
        if source_mode.value == "xml":
            return xml_cases
        return folders.get(folder_picker.value, {})

    def show_case() -> None:
        xml_mode = source_mode.value == "xml"
        cases = available_cases()
        path = cases.get(case_picker.value)
        controls.clear()
        patient_view.clear()
        footer.hide()
        footer.clear()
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

                patients[path] = SimulatedPatient(source_documents=documents)

            render_patient(patients[path], controls, footer)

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

    with ui.column().classes("w-full max-w-4xl mx-auto gap-4 px-4 py-6"):
        ui.label("Komplikace mezi řádky").classes("text-3xl font-semibold")
        source_mode = ui.toggle(
            {"parquet": "Parquet", "xml": "XML po zprávách"},
            value="parquet" if folders else "xml",
        ).props('dense unelevated no-caps aria-label="Zdroj dokumentů"')
        default_folder = "parquet_martin" if "parquet_martin" in folders else next(iter(folders), None)
        with ui.row().classes("w-full flex-wrap items-center gap-3"):
            folder_picker = ui.select(list(folders), label="Datová složka", value=default_folder).classes(
                "w-full sm:w-48"
            )
            case_picker = ui.select(
                [], with_input=True, clearable=True,
            ).classes("w-full sm:w-52")
            controls = ui.row().classes("items-center gap-x-3 gap-y-1")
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
