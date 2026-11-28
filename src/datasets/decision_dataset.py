"""One pre-final-report timeline per patient for decision-model training."""

from collections import defaultdict
from dataclasses import dataclass
import random

import pandas as pd

from src.datasets.dataset import CLASS_IGNORE_INDEX, resolve_class_label, resolve_parquet_paths


FINAL_REPORT = "INP.ZaverecnaZprava"


@dataclass(frozen=True)
class DecisionExample:
    patient_id: str
    timeline: str
    class_id: int


def load_decision_examples(paths: list[str]) -> list[DecisionExample]:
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

        notes = []
        current_day = None
        for day, content in rows.iloc[:report_positions[0]][["D-X", "content"]].itertuples(index=False, name=None):
            if not isinstance(content, str) or not content.strip():
                continue
            day = str(day).strip() if pd.notna(day) else "unknown"
            if day != current_day:
                notes.append(f"<date>{day}</date>\n{content.strip()}")
                current_day = day
            else:
                notes.append(content.strip())
        if not notes:
            continue

        patient_id = first.get("pseudonym")
        patient_id = str(patient_id).strip() if pd.notna(patient_id) else ""
        patient_id = patient_id or path.stem
        example = DecisionExample(patient_id, "\n\n".join(notes), class_id)
        if patient_id in examples and examples[patient_id] != example:
            raise ValueError(f"Multiple distinct records for patient {patient_id}: {path}")
        examples[patient_id] = example
    return sorted(examples.values(), key=lambda example: example.patient_id)


def split_decision_examples(
    examples: list[DecisionExample], held_out_ratio: float = 0.15, seed: int = 42
) -> tuple[list[DecisionExample], list[DecisionExample]]:
    """Hold out patients by grade, keeping at least one training patient per grade."""
    if not 0 < held_out_ratio < 1:
        raise ValueError("Held-out ratio must be between 0 and 1.")

    by_grade = defaultdict(list)
    for example in examples:
        by_grade[example.class_id].append(example)

    rng = random.Random(seed)
    train, held_out = [], []
    for grade in sorted(by_grade):
        patients = by_grade[grade]
        rng.shuffle(patients)
        count = min(len(patients) - 1, max(1, round(len(patients) * held_out_ratio)))
        held_out.extend(patients[:count])
        train.extend(patients[count:])
    if not held_out:
        raise ValueError("A disjoint held-out set needs at least two eligible patients in one grade.")
    rng.shuffle(train)
    return train, held_out
