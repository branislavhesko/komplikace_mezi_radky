import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

from nicegui import events, ui

REPO_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(REPO_ROOT))

from data.patient_records import ANNOTATION_RE, DocumentRecord, highlight_annotated_text, parse_patient_parquet

CASES_DIR = REPO_ROOT / "data" / "parquet_martin"
LOGGER = logging.getLogger(__name__)
DOCUMENT_TEXT_STYLE = "white-space: pre-wrap; overflow-wrap: anywhere"


@dataclass
class SimulatedPatient:
    source_documents: list[DocumentRecord]
    documents: list[DocumentRecord] = field(default_factory=list)


def render_document(document: DocumentRecord) -> None:
    has_content = document.has_content
    caption = document.date_start or "Datum neuvedeno"
    colors = "border-slate-200"
    if not has_content:
        caption = f"{caption} · Bez textového obsahu"
        colors = "border-amber-300 bg-amber-50"

    with ui.expansion(document.doc_type, caption=caption, icon="description").classes(
        f"w-full rounded-lg border {colors}"
    ):
        with ui.column().classes("w-full gap-3 p-4"):
            if document.date_end:
                ui.label(f"Konec · {document.date_end}").classes("text-sm")
            if ANNOTATION_RE.search(document.content_annotated):
                annotated_html = highlight_annotated_text(document.content_annotated)
                ui.html(annotated_html).style(DOCUMENT_TEXT_STYLE).classes("w-full")
                ui.label("Zvýraznění pochází z testovacích dat.").classes("text-sm text-slate-600")
            elif has_content:
                text = document.content if document.content.strip() else document.content_annotated
                ui.label(text).style(DOCUMENT_TEXT_STYLE).classes("w-full")
            else:
                ui.label("Dokument nemá textový obsah.").classes("text-slate-600")

            if document.note:
                ui.label(document.note).style(DOCUMENT_TEXT_STYLE)
            if document.metadata:
                ui.label("Metadata").classes("font-medium")
                for key, value in document.metadata.items():
                    ui.label(f"{key} · {value}").style(DOCUMENT_TEXT_STYLE).classes("text-sm")


def render_patient(patient: SimulatedPatient) -> None:
    total = len(patient.source_documents)
    if not total:
        ui.label("Tento případ neobsahuje žádné dokumenty.")
        return

    def add_next_document() -> None:
        index = len(patient.documents)
        if index >= total:
            return
        document = patient.source_documents[index]
        patient.documents.append(document)
        with timeline:
            render_document(document)
        update_controls()

    def update_controls() -> None:
        added = len(patient.documents)
        progress.set_text(f"Přidáno {added} z {total} dokumentů")
        add_button.set_enabled(added < total)

    with ui.row().classes("w-full items-center justify-between gap-3"):
        add_button = ui.button("Přidat další dokument", icon="add", on_click=add_next_document)
        progress = ui.label().classes("text-sm text-slate-600")
    update_controls()

    with ui.column().classes("w-full gap-2") as timeline:
        ui.label("Časová osa dokumentů").classes("text-xl font-medium")
        for document in patient.documents:
            render_document(document)


@ui.page("/")
def home() -> None:
    cases = {path.stem: path for path in sorted(CASES_DIR.glob("*.parquet")) if path.is_file()}
    patients: dict[str, SimulatedPatient] = {}

    def show_case(event: events.ValueChangeEventArguments) -> None:
        case_id = event.value
        path = cases.get(case_id)
        patient_view.clear()
        with patient_view:
            if path is None:
                ui.label("Vyberte případ pro simulaci přidávání dokumentů.")
                return

            if case_id not in patients:
                try:
                    bundle = parse_patient_parquet(path.read_bytes(), path.name)
                except (OSError, TypeError, ValueError):
                    LOGGER.exception("Failed to load case %s", path.name)
                    ui.label("Případ se nepodařilo načíst.").classes("text-negative")
                    return

                documents = sorted(bundle.documents, key=lambda document: document.sort_key)
                patients[case_id] = SimulatedPatient(source_documents=documents)

            render_patient(patients[case_id])

    with ui.column().classes("w-full max-w-4xl mx-auto gap-4 px-4 py-6"):
        ui.label("Komplikace mezi řádky").classes("text-3xl font-semibold")
        if not cases:
            ui.label("Ve složce data/parquet_martin nebyly nalezeny žádné případy.")
            return

        case_picker = ui.select(list(cases), label="Testovací případ", with_input=True, clearable=True)
        case_picker.classes("w-full max-w-sm")
        with ui.column().classes("w-full gap-4") as patient_view:
            ui.label("Vyberte případ pro simulaci přidávání dokumentů.")
        case_picker.on_value_change(show_case)


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(host="127.0.0.1", port=8080, title="Komplikace mezi řádky")
