"""One pre-final-report timeline per patient for decision-model training."""

from dataclasses import dataclass, field
from pathlib import Path
import re

import pandas as pd

from src.datasets.dataset import CLASS_IGNORE_INDEX, parse_day_offset, resolve_class_label, resolve_parquet_paths


FINAL_REPORT = "INP.ZaverecnaZprava"
ORIGINAL_PARQUETS = "data/parquet"
SHARED_VALIDATION_PARQUETS = "data/parquet_validation"
TEST_PATIENTS = Path("data/decision_test_patients.txt")
SYNTHETIC_PARQUETS = ("data/parquet_martin", "data/parquet_synth_vaclav1", "data/parquet_martin_severe")
DATE_HEADER = re.compile(r"^<date>([^<]+)</date>\s*$", re.MULTILINE)


@dataclass(frozen=True)
class DecisionExample:
    patient_id: str
    timeline: str
    class_id: int
    cutoff_timelines: dict[int, str] = field(default_factory=dict)


def has_postoperative_notes(timeline: str) -> bool:
    """Require at least one nonempty note dated after operation day."""
    sections = DATE_HEADER.split(timeline)
    return any((parse_day_offset(day) or 0) > 0 and text.strip()
               for day, text in zip(sections[1::2], sections[2::2]))


def render_timeline(notes: list[tuple[str, str]]) -> str:
    parts = []
    previous_day = None
    for day, text in notes:
        parts.append(text if day == previous_day else f"<date>{day}</date>\n{text}")
        previous_day = day
    return "\n\n".join(parts)


def load_decision_examples(paths: list[str], *, cutoff_days: tuple[int, ...] = ()) -> list[DecisionExample]:
    examples: dict[str, DecisionExample] = {}
    for path in resolve_parquet_paths(paths):
        rows = pd.read_parquet(path).sort_values("doc_index", kind="stable")
        report_positions = rows["typ_dokumentu"].eq(FINAL_REPORT).to_numpy().nonzero()[0]
        if not len(report_positions):
            continue

        first = rows.iloc[0]
        class_id = resolve_class_label(first.get("grade"), first.get("dindo_clavien"))
        if class_id == CLASS_IGNORE_INDEX:
            continue

        report_position = report_positions[0]
        report_day = parse_day_offset(rows.iloc[report_position]["D-X"])
        notes = []
        pre_report = rows.iloc[:report_position].reindex(columns=["D-X", "date_end", "content"])
        for day, end, content in pre_report.itertuples(index=False, name=None):
            if not isinstance(content, str) or not content.strip():
                continue
            day = str(day).strip() if pd.notna(day) else "unknown"
            offset = 0 if day == "D0" else parse_day_offset(day)
            end_offset = parse_day_offset(end)
            available_day = max(offset, end_offset) if offset is not None and end_offset is not None else offset
            notes.append((day, content.strip(), available_day))
        if not notes:
            continue

        patient_id = first.get("pseudonym")
        patient_id = str(patient_id).strip() if pd.notna(patient_id) else ""
        patient_id = patient_id or path.stem
        timeline = render_timeline([(day, text) for day, text, _ in notes])
        cutoffs = {}
        for cutoff in cutoff_days:
            if report_day is None or report_day <= cutoff:
                continue
            prefix = render_timeline([(day, text) for day, text, available in notes
                                      if available is not None and available <= cutoff])
            if prefix != timeline and has_postoperative_notes(prefix):
                cutoffs[cutoff] = prefix
        example = DecisionExample(patient_id, timeline, class_id, cutoffs)
        if patient_id in examples and examples[patient_id] != example:
            raise ValueError(f"Multiple distinct records for patient {patient_id}: {path}")
        examples[patient_id] = example
    return sorted(examples.values(), key=lambda example: example.patient_id)


def load_decision_splits(
    synthetic_paths: list[str], *, cutoff_days: tuple[int, ...] = (),
) -> tuple[list[DecisionExample], list[DecisionExample], list[DecisionExample]]:
    """Use the shared original validation cohort and the checked-in original test IDs."""
    original = load_decision_examples([ORIGINAL_PARQUETS], cutoff_days=cutoff_days)
    validation = load_decision_examples([SHARED_VALIDATION_PARQUETS], cutoff_days=cutoff_days)
    for directory, rows in ((ORIGINAL_PARQUETS, original), (SHARED_VALIDATION_PARQUETS, validation)):
        expected_ids = {path.stem for path in Path(directory).glob("*.parquet")}
        if not expected_ids or {row.patient_id for row in rows} != expected_ids:
            raise ValueError(f"{directory} must contain labeled Parquets with matching patient IDs and final reports.")

    original_by_id = {row.patient_id: row for row in original}
    validation_ids = {row.patient_id for row in validation}
    test_ids = [
        line for line in map(str.strip, TEST_PATIENTS.read_text(encoding="utf-8").splitlines())
        if line and not line.startswith("#")
    ]
    if not test_ids or len(test_ids) != len(set(test_ids)) or set(test_ids) - original_by_id.keys():
        raise ValueError(f"{TEST_PATIENTS} must list unique patients from {ORIGINAL_PARQUETS}.")
    if original_by_id.keys() & validation_ids:
        raise ValueError("The original training pool and shared validation folder contain the same patient.")

    held_out = [original_by_id[patient_id] for patient_id in test_ids]
    reserved_ids = validation_ids | set(test_ids)
    training_by_id = {row.patient_id: row for row in original if row.patient_id not in reserved_ids}
    for row in load_decision_examples(synthetic_paths, cutoff_days=cutoff_days):
        if row.patient_id in reserved_ids:
            raise ValueError(f"Training input contains reserved patient {row.patient_id}.")
        existing = training_by_id.get(row.patient_id)
        if existing is not None and existing != row:
            raise ValueError(f"Training inputs contain distinct records for patient {row.patient_id}.")
        training_by_id[row.patient_id] = row

    train = sorted(training_by_id.values(), key=lambda row: row.patient_id)
    for cutoff in (None, *cutoff_days):
        train_text, val_text, test_text = (
            {text for row in rows if (text := row.timeline if cutoff is None else row.cutoff_timelines.get(cutoff))}
            for rows in (train, validation, held_out)
        )
        if val_text & test_text or (val_text | test_text) & train_text:
            raise ValueError("Identical timelines occur in different decision-model splits.")
    return train, validation, held_out
