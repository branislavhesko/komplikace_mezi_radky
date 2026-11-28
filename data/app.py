"""Jednoduchý Streamlit prehliadač syntetických zdravotníckych XML a Parquet dokumentov."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import streamlit as st

if __package__:
    from .patient_records import (
        ANNOTATION_RE,
        DocumentRecord,
        PatientBundle,
        highlight_annotated_text,
        parse_patient_parquet,
    )
else:
    from patient_records import (
        ANNOTATION_RE,
        DocumentRecord,
        PatientBundle,
        highlight_annotated_text,
        parse_patient_parquet,
    )

DOC_ICONS: dict[str, str] = {
    "OPE.Protokol": "🔪",
    "INP.ZaverecnaZprava": "📋",
    "INP.Epikriza": "🩺",
    "INP.PrijmaciZprava": "🏥",
    "INP.HospZprava": "🗂️",
    "AMB.Zaznam": "📝",
    "AMB.Karta": "📁",
    "PAC.Anamneza": "📖",
    "PAC.Alergie": "⚠️",
    "RIS.Nalez": "🩻",
    "RIS.Zadanka": "🧾",
    "RIS.Vysetreni": "🔎",
    "LAB.Metoda": "🧪",
    "LAB.Zadanka": "🧾",
    "RCP.Lek": "💊",
    "RCP.Hlavicka": "💊",
}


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


def parse_source_file(data: bytes, source_name: str) -> PatientBundle:
    """Rozparsuje XML alebo Parquet súbor podľa prípony."""
    suffix = Path(source_name).suffix.lower()
    if suffix == ".parquet":
        return parse_patient_parquet(data, source_name)
    if suffix == ".xml":
        return parse_patient_xml(data, source_name)
    raise ValueError(f"Nepodporovaný typ súboru: {suffix or 'bez prípony'}")


def filter_documents(
    documents: list[DocumentRecord],
    selected_types: list[str],
    only_with_content: bool,
    search_query: str,
    sort_chronologically: bool,
) -> list[DocumentRecord]:
    """Vyfiltruje a voliteľne zoradí zoznam dokumentov podľa kritérií používateľa."""
    query = search_query.strip().lower()
    filtered: list[DocumentRecord] = []
    for doc in documents:
        if selected_types and doc.doc_type not in selected_types:
            continue
        if only_with_content and not doc.has_content:
            continue
        if query:
            content = doc.content
            if doc.content_annotated.strip():
                content = ANNOTATION_RE.sub(r"\1", doc.content_annotated)
            haystack = "\n".join(
                [
                    doc.doc_type,
                    doc.date_start,
                    doc.reason,
                    doc.note,
                    content,
                    *(f"{k}: {v}" for k, v in doc.metadata.items()),
                ]
            ).lower()
            if query not in haystack:
                continue
        filtered.append(doc)

    if sort_chronologically:
        filtered.sort(key=lambda d: d.sort_key)
    return filtered


def list_source_files(directory: Path) -> list[Path]:
    """Vráti zoradený zoznam XML a Parquet súborov v zadanom priečinku."""
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in {".xml", ".parquet"}
    )


def render_overview(bundle: PatientBundle) -> None:
    """Zobrazí súhrnné informácie o pacientovi a operácii."""
    op = bundle.operation_attrs
    rc = bundle.redcap_attrs
    with_text = sum(1 for d in bundle.documents if d.has_content)

    cols = st.columns(5)
    cols[0].metric("Diagnóza (REDCap)", rc.get("dg", "—") or "—")
    cols[1].metric("Operácia (D+0)", f"{op.get('op_start', '—')}".replace("D+0 ", ""))
    cols[2].metric("Prijatie", op.get("DTPrijeti", "—") or "—")
    cols[3].metric("Prepustenie", op.get("DTPropusteni", "—") or "—")
    cols[4].metric("Dokumenty (s textom)", f"{len(bundle.documents)} ({with_text})")

    with st.expander("Detail pacienta a operácie", expanded=False):
        detail_cols = st.columns(3 if bundle.patient_attrs else 2)
        with detail_cols[0]:
            st.caption("Operation")
            st.json(op)
        with detail_cols[1]:
            st.caption("REDCap")
            st.json(rc)
        if bundle.patient_attrs:
            with detail_cols[2]:
                st.caption("Pacientské údaje")
                st.json(bundle.patient_attrs)


def render_document(doc: DocumentRecord, expanded: bool, search_query: str) -> None:
    """Vykreslí jeden dokument ako rozbaľovací blok s obsahom a metadátami."""
    icon = DOC_ICONS.get(doc.doc_type, "📄")
    status_badge = "" if doc.has_content else " · *(len metadáta)*"
    title = f"{icon} **{doc.date_start or '—'}** | `{doc.doc_type}` | {doc.reason}{status_badge}"

    with st.expander(title, expanded=expanded):
        info_cols = st.columns(3)
        info_cols[0].markdown(f"**DateStart:** `{doc.date_start or '—'}`")
        info_cols[1].markdown(f"**DateEnd:** `{doc.date_end or '—'}`")
        info_cols[2].markdown(f"**Note:** `{doc.note or '—'}`")

        if doc.has_content:
            st.markdown("#### Obsah dokumentu")
            if doc.content_annotated.strip():
                annotated_html = highlight_annotated_text(doc.content_annotated)
                st.html(f'<div style="white-space: pre-wrap; overflow-wrap: anywhere">{annotated_html}</div>')
            elif search_query.strip():
                st.text(doc.content)
            else:
                st.code(doc.content, language=None)
        else:
            st.info(f"Dokument neobsahuje textový obsah ({doc.note or 'bez prílohy'}).")

        if doc.metadata:
            with st.expander("Metadáta", expanded=not doc.has_content):
                rows = [{"Kľúč": k, "Hodnota": v} for k, v in doc.metadata.items()]
                st.dataframe(rows, hide_index=True)

        if doc.raw_xml:
            with st.expander("Surové XML", expanded=False):
                st.code(doc.raw_xml, language="xml")


def main() -> None:
    """Hlavný vstupný bod Streamlit aplikácie."""
    st.set_page_config(
        page_title="Prehliadač dokumentov",
        page_icon="🩺",
        layout="wide",
    )
    st.title("🩺 Prehliadač klinických dokumentov")

    base_dir = Path(__file__).resolve().parent
    parquet_dir = base_dir / "parquet"
    default_dir = parquet_dir if parquet_dir.is_dir() else base_dir

    with st.sidebar:
        st.header("Zdroj dát")
        input_mode = st.radio(
            "Spôsob načítania",
            ["Priečinok so súbormi", "Nahrať súbor"],
            horizontal=True,
        )

        source_bytes: bytes | None = None
        source_name = ""

        if input_mode == "Nahrať súbor":
            uploaded = st.file_uploader("Vyberte XML alebo Parquet súbor", type=["xml", "parquet"])
            if uploaded is not None:
                source_bytes = uploaded.getvalue()
                source_name = uploaded.name
        else:
            dir_input = st.text_input("Priečinok so zdrojovými súbormi", value=str(default_dir))
            source_files = list_source_files(Path(dir_input))
            if not source_files:
                st.warning("V zadanom priečinku sa nenašli žiadne `.xml` alebo `.parquet` súbory.")
            else:
                file_filter = st.text_input("Filtrovať názov súboru", placeholder="napr. 0021")
                matching_files = [
                    p for p in source_files if not file_filter.strip() or file_filter.strip().lower() in p.name.lower()
                ]
                if not matching_files:
                    st.warning("Žiadny súbor nezodpovedá filtru.")
                else:
                    selected_path = st.selectbox(
                        f"Súbor ({len(matching_files)} / {len(source_files)})",
                        options=matching_files,
                        format_func=lambda p: p.name,
                    )
                    source_bytes = selected_path.read_bytes()
                    source_name = selected_path.name

    if source_bytes is None:
        st.info("Vyberte alebo nahrajte XML/Parquet súbor v ľavom paneli.")
        return

    try:
        bundle = parse_source_file(source_bytes, source_name)
    except ET.ParseError as exc:
        st.error(f"Chyba pri parsovaní XML `{source_name}`: {exc}")
        return
    except Exception as exc:
        st.error(f"Chyba pri načítaní súboru `{source_name}`: {exc}")
        return

    st.subheader(f"Pacient / súbor: `{bundle.source_name}`")
    render_overview(bundle)

    all_types = sorted({d.doc_type for d in bundle.documents})

    with st.sidebar:
        st.divider()
        st.header("Filtre dokumentov")
        search_query = st.text_input("Hľadať v texte a metadátach", placeholder="napr. FiS, histologie, CRP")
        selected_types = st.multiselect("Typ dokumentu", options=all_types, default=[])
        only_with_content = st.checkbox("Len dokumenty s textovým obsahom", value=True)
        sort_chronologically = st.checkbox("Zoradiť chronologicky (D-N → D+N)", value=True)
        expand_all = st.checkbox("Rozbaliť všetky zobrazené dokumenty", value=False)

    filtered_docs = filter_documents(
        documents=bundle.documents,
        selected_types=selected_types,
        only_with_content=only_with_content,
        search_query=search_query,
        sort_chronologically=sort_chronologically,
    )

    st.markdown(f"### Dokumenty ({len(filtered_docs)} z {len(bundle.documents)})")
    if not filtered_docs:
        st.warning("Aktuálnemu filtru nezodpovedá žiadny dokument.")
        return

    for doc in filtered_docs:
        default_expanded = expand_all or doc.doc_type in {"OPE.Protokol", "INP.ZaverecnaZprava"}
        render_document(doc, expanded=default_expanded, search_query=search_query)


if __name__ == "__main__":
    main()
