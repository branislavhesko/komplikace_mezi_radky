import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from random import randint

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
DOCUMENT_TYPES = {
    "OPE.Protokol": ("healing", "Operace"),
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
CHART_BACKGROUND = "#bdccdb"
DINDO_GRADES = ("0", "I", "II", "IIIa", "IIIb", "IVa", "IVb", "V")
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
    source_documents: list[DocumentRecord]
    documents: list[SimulatedDocument] = field(default_factory=list)
    spacing_by_time: bool = False


def timeline_positions(documents: list[SimulatedDocument], by_time: bool) -> list[float]:
    centers = [index + 0.5 for index in range(len(documents))]
    if not by_time or len(documents) < 2:
        return centers

    timestamps: list[int] = []
    for document in documents:
        date = document.record.date_start
        if REL_TIME_RE.match(date.strip()):
            day, hour, minute, second = parse_relative_time(date)
            timestamps.append(((day * 24 + hour) * 60 + minute) * 60 + second)
        else:
            timestamps.append(timestamps[-1] if timestamps else 0)

    start = timestamps[0]
    duration = timestamps[-1] - start
    if duration <= 0:
        return centers
    # Keep neighboring labels clear while adding space proportional to each time gap.
    return [
        center + (timestamp - start) / duration * (len(centers) - 1)
        for center, timestamp in zip(centers, timestamps, strict=True)
    ]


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
    points: list[ui.button] = []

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

    def add_timeline_point(entry: SimulatedDocument) -> ui.button:
        document = entry.record
        icon, title = DOCUMENT_TYPES.get(document.doc_type, ("description", document.doc_type))
        is_operation = document.doc_type == "OPE.Protokol"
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
                symbol = ui.icon(icon, size="20px").classes(
                    f"size-9 justify-center rounded-full border {icon_colors}"
                )
                if has_spans:
                    symbol.style(SPAN_GLOW)
                ui.label(title).classes(f"w-full truncate px-1 text-center text-xs {title_classes}")
                ui.label(caption).classes("whitespace-nowrap text-[11px] leading-4 text-slate-600")

        point.props["aria-label"] = description
        point.props["aria-pressed"] = "false"
        point.tooltip(description)
        point.on_click(lambda: open_document(entry, point))
        points.append(point)
        return point

    def add_next_document() -> None:
        index = len(patient.documents)
        if index >= total:
            return
        document = patient.source_documents[index]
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
        centers = timeline_positions(patient.documents, patient.spacing_by_time)
        extent = centers[-1] + 0.5 if centers else 1
        track.style(f"min-width: {extent * TIMELINE_POINT_WIDTH_REM}rem")
        line_inset = 50 / extent
        connector.style(f"left: {line_inset}%; right: {line_inset}%")
        for point, center in zip(points, centers, strict=True):
            point.style(f"left: {100 * center / extent}%")
        chart.options["xAxis"]["max"] = extent
        highest_score = None
        manual_summary = "Simulace"
        chart_data = []
        for entry, center in zip(patient.documents, centers, strict=True):
            record = entry.record
            score = entry.score
            source = "simulace"
            if entry.manual_score is not None:
                highest_score = score = entry.manual_score
                manual_start = record.date_start or f"dokumentu č. {record.index}"
                manual_summary = f"Ručně {DINDO_GRADES[score]} od {manual_start}"
                source = "ručně"
            elif highest_score is not None:
                if score < highest_score:
                    source = "dosavadní maximum"
                highest_score = score = max(highest_score, score)
            sample = {
                "name": f"{record.date_start or 'Datum neuvedeno'} · {record.doc_type} · {source}",
                "value": [center, score],
            }
            if entry.manual_score is not None:
                sample.update(symbol="diamond", symbolSize=17)
            chart_data.append(sample)
        chart.options["series"][0]["data"] = chart_data
        score_source.set_text(manual_summary)

    def set_manual_score(event: events.ValueChangeEventArguments) -> None:
        if patient.documents and event.value is not None:
            patient.documents[-1].manual_score = event.value
            score_picker.value = None
            update_patient_view()

    def set_spacing(event: events.ValueChangeEventArguments) -> None:
        patient.spacing_by_time = event.value == "time"
        update_patient_view()

    with ui.column().classes("w-full") as detail:
        ui.label("Otevřete přidaný dokument kliknutím na časovou osu.").classes("text-slate-600")

    with controls:
        add_button = ui.button("Přidat další dokument", icon="add", on_click=add_next_document).props(
            "unelevated no-caps"
        )
        progress = ui.label().classes("text-xs text-slate-600")

    with footer:
        with ui.row().classes("w-full items-center justify-between gap-2 px-4 pb-1"):
            with ui.column().classes("gap-0"):
                ui.label("Skóre Clavien–Dindo").classes("text-sm font-semibold")
                score_source = ui.label().classes("text-xs text-slate-600")
            with ui.row().classes("items-center gap-2"):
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
        with ui.element("div").classes("w-full min-w-0 select-none overflow-x-auto overflow-y-hidden") as scroller:
            for event in (
                "pointerdown", "pointermove", "pointerup", "pointercancel",
                "lostpointercapture", "wheel", "click",
            ):
                scroller.on(f"{event}.capture", js_handler=f"(event) => globalThis.timelinePan.{event}(event)")
            with ui.column().classes("w-full gap-0") as track:
                chart = ui.echart({
                    "animation": False,
                    "backgroundColor": CHART_BACKGROUND,
                    "grid": {"left": 0, "right": 0, "top": 14, "bottom": 14},
                    "tooltip": {
                        "trigger": "item", "confine": True,
                        ":valueFormatter": DINDO_GRADE_FORMATTER,
                    },
                    "xAxis": {"type": "value", "min": 0, "max": 1, "show": False},
                    "yAxis": {
                        "type": "value", "min": 0, "max": 7, "interval": 1,
                        "axisLabel": {
                            "inside": True, ":formatter": DINDO_GRADE_FORMATTER,
                            "color": "#334155", "fontSize": 10, "fontWeight": 600,
                            "backgroundColor": CHART_BACKGROUND, "padding": [0, 4], "margin": 4,
                        },
                        "splitLine": {"lineStyle": {"color": "#96a9bd", "width": 1}},
                    },
                    "visualMap": {
                        "type": "continuous", "show": False, "dimension": 1, "min": 0, "max": 7,
                        "inRange": {"color": DINDO_COLORS},
                    },
                    "series": [{
                        "type": "line", "name": "Skóre", "data": [],
                        "encode": {"x": 0, "y": 1, "tooltip": [1]},
                        "symbol": "circle", "symbolSize": 13, "clip": False,
                        "lineStyle": {"width": 3},
                        "itemStyle": {"borderColor": "#ffffff", "borderWidth": 1},
                    }],
                }, renderer="svg").classes("w-full h-40 sm:h-44 min-h-28 max-h-[28vh]")
                with ui.element("nav").classes("w-full").props(
                    'aria-label="Časová osa dokumentů"'
                ) as timeline_nav:
                    with ui.element("div").classes("relative h-24 w-full") as timeline:
                        connector = ui.element("div").classes(
                            "pointer-events-none absolute top-8 h-0.5 bg-slate-200"
                        )
                        for entry in patient.documents:
                            add_timeline_point(entry)
    update_patient_view()
    footer.show()


@ui.page("/")
def home() -> None:
    ui.add_css(PAGE_CSS)
    ui.add_head_html(f"<script>{TIMELINE_PAN_JS}</script>")
    folders: dict[str, dict[str, Path]] = {}
    for path in sorted(DATA_DIR.glob("*/*.parquet")):
        if path.is_file():
            folders.setdefault(path.parent.name, {})[path.stem] = path
    patients: dict[Path, SimulatedPatient] = {}

    def show_case(event: events.ValueChangeEventArguments) -> None:
        path = folders[folder_picker.value].get(event.value)
        controls.clear()
        patient_view.clear()
        footer.hide()
        footer.clear()
        with patient_view:
            if path is None:
                ui.label("Vyberte případ pro simulaci přidávání dokumentů.")
                return

            if path not in patients:
                try:
                    bundle = parse_patient_parquet(path.read_bytes(), path.name)
                except (OSError, TypeError, ValueError):
                    LOGGER.exception("Failed to load case %s", path.name)
                    ui.label("Případ se nepodařilo načíst.").classes("text-negative")
                    return

                documents = sorted(bundle.documents, key=lambda document: document.sort_key)
                patients[path] = SimulatedPatient(source_documents=documents)

            render_patient(patients[path], controls, footer)

    with ui.column().classes("w-full max-w-4xl mx-auto gap-4 px-4 py-6"):
        ui.label("Komplikace mezi řádky").classes("text-3xl font-semibold")
        if not folders:
            ui.label("Ve složkách pod data nebyly nalezeny žádné soubory Parquet.")
            return

        default_folder = "parquet_martin" if "parquet_martin" in folders else next(iter(folders))
        with ui.row().classes("w-full flex-wrap items-center gap-3"):
            folder_picker = ui.select(list(folders), label="Datová složka", value=default_folder).classes(
                "w-full sm:w-48"
            )
            case_picker = ui.select(
                list(folders[default_folder]), label="Soubor Parquet", with_input=True, clearable=True,
            ).classes("w-full sm:w-52")
            controls = ui.row().classes("items-center gap-x-3 gap-y-1")
        with ui.column().classes("w-full gap-4") as patient_view:
            ui.label("Vyberte případ pro simulaci přidávání dokumentů.")

    footer = ui.footer(value=False, bordered=True, elevated=True).classes(
        "gap-0 px-0 pt-2 pb-0 text-slate-900"
    ).style("background-color: #dce5ef")
    folder_picker.on_value_change(
        lambda event: case_picker.set_options(list(folders[event.value]), value=None)
    )
    case_picker.on_value_change(show_case)


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(host="127.0.0.1", port=8080, title="Komplikace mezi řádky")
