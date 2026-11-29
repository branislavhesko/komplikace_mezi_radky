"""Extract structured surgical method/device cohorts from OPE.Protokol metadata and aggregate CDC grades."""

from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path

DINDO_GRADES = ("0", "I", "II", "IIIa", "IIIb", "IVa", "IVb", "V")
UNSPECIFIED = "neuvedeno"

# Regexes matched against planned OPE.Protokol <Item Key="OperacniNalez">.
# shortcut: tuned to FN Brno synthetic OPE.Protokol templates; real free-text protocols need broader synonyms + unmatched review.
FIELD_REGEXES: dict[str, re.Pattern[str]] = {
    "transection_tool": re.compile(
        r"transekce pankreatu[^.\n]*?(harmonickým skalpelem|elektrokauterem|skalpelem|staplerem|ligasure)",
        re.IGNORECASE,
    ),
    "reconstruction": re.compile(r"Rekonstrukce:\s*([^,\r\n.]+)"),
    "incision": re.compile(r"(bisubkostální laparotomie|horní střední laparotomie)", re.IGNORECASE),
    "drains": re.compile(r"Drény:\s*([^\r\n.]+)"),
    "pancreas_texture": re.compile(r"Charakter pankreatu:\s*([^\r\n]+)"),
    "skin_closure": re.compile(r"kůže\s+([^\r\n.]+)"),
}


@dataclass(frozen=True)
class DimensionSpec:
    key: str
    label: str
    source: str


COHORT_DIMENSIONS: tuple[DimensionSpec, ...] = (
    DimensionSpec("transection_tool", "Nástroj transekce pankreatu", "regex: OperacniNalez"),
    DimensionSpec("procedure", "Typ operace", "XML: OperaceNazev"),
    DimensionSpec("reconstruction", "Rekonstrukce (anastomóza)", "regex: OperacniNalez → Rekonstrukce"),
    DimensionSpec("incision", "Operační přístup (řez)", "regex: OperacniNalez"),
    DimensionSpec("drains", "Drenáž", "regex: OperacniNalez → Drény"),
    DimensionSpec("pancreas_texture", "Charakter pankreatu", "regex: OperacniNalez → Charakter pankreatu"),
    DimensionSpec("dg", "Diagnóza (MKN-10)", "XML: REDCap/@dg"),
)
DIMENSIONS_BY_KEY = {spec.key: spec for spec in COHORT_DIMENSIONS}

METRIC_SPECS: dict[str, tuple[str, tuple[int, ...]]] = {
    "iiib": ("Stupeň IIIb", (4,)),
    "severe": ("Závažné (≥ IIIa)", (3, 4, 5, 6, 7)),
    "any": ("Jakákoliv komplikace (≥ I)", (1, 2, 3, 4, 5, 6, 7)),
}

METRIC_LABELS_EN: dict[str, str] = {
    "iiib": "Grade IIIb",
    "severe": "Severe (≥ IIIa)",
    "any": "Any complication (≥ I)",
}


@dataclass(frozen=True)
class CohortCase:
    case_id: str
    grade_score: int
    dg: str
    procedure: str
    transection_tool: str
    reconstruction: str
    incision: str
    drains: str
    pancreas_texture: str
    skin_closure: str

    def value_for(self, dimension: str) -> str:
        return str(getattr(self, dimension, UNSPECIFIED) or UNSPECIFIED)


@dataclass(frozen=True)
class GroupStats:
    value: str
    n: int
    grade_counts: tuple[int, ...]
    no_comp_pct: float
    any_comp_pct: float
    severe_pct: float
    iiib_pct: float

    def metric_pct(self, metric_key: str) -> float:
        if metric_key == "iiib":
            return self.iiib_pct
        if metric_key == "severe":
            return self.severe_pct
        return self.any_comp_pct


def _extract_regex(text: str, key: str) -> str:
    match = FIELD_REGEXES[key].search(text)
    if not match:
        return UNSPECIFIED
    value = match.group(1).strip()
    if key in ("transection_tool", "incision", "skin_closure"):
        value = value.lower()
    return value or UNSPECIFIED


def _load_labels(labels_path: Path) -> dict[str, int]:
    if not labels_path.is_file():
        return {}
    out: dict[str, int] = {}
    with labels_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            pid = (row.get("pseudonym") or "").strip()
            raw = (row.get("dindo_clavien") or "").strip()
            if pid and raw.isdigit():
                out[pid] = int(raw)
    return out


def _load_saved_review_overrides(saved_reviews_dir: Path | None) -> dict[str, int]:
    if saved_reviews_dir is None or not saved_reviews_dir.is_dir():
        return {}
    grade_to_score = {label: idx for idx, label in enumerate(DINDO_GRADES)}
    overrides: dict[str, int] = {}
    for path in saved_reviews_dir.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        case_id = str(payload.get("case_id") or path.stem).strip()
        grade = str(payload.get("final_case_grade") or "").strip()
        if case_id and grade in grade_to_score:
            overrides[case_id] = grade_to_score[grade]
    return overrides


@cache
def _load_base_cases(data_dir_str: str) -> tuple[CohortCase, ...]:
    data_dir = Path(data_dir_str)
    xml_dir = data_dir / "original"
    labels = _load_labels(data_dir / "labels.csv")
    if not xml_dir.is_dir():
        return ()

    cases: list[CohortCase] = []
    for xml_path in sorted(xml_dir.glob("*.xml")):
        case_id = xml_path.stem.removesuffix("_documents_content")
        score = labels.get(case_id)
        if score is None or not (0 <= score < len(DINDO_GRADES)):
            continue
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            continue

        op_el = root.find("Operation")
        rc_el = op_el.find("REDCap") if op_el is not None else root.find("REDCap")
        dg = (rc_el.attrib.get("dg", "") if rc_el is not None else "").strip() or UNSPECIFIED
        docs = op_el.findall("Document") if op_el is not None else root.findall(".//Document")

        procedure = UNSPECIFIED
        nalez = ""
        for doc in docs:
            if doc.attrib.get("TypDokumentu") != "OPE.Protokol":
                continue
            meta_el = doc.find("Metadata")
            if meta_el is None:
                continue
            meta = {it.attrib.get("Key", ""): (it.text or "").strip() for it in meta_el.findall("Item")}
            if meta.get("OperaceTyp") == "plánovaná":
                procedure = meta.get("OperaceNazev") or UNSPECIFIED
                nalez = meta.get("OperacniNalez") or ""
                break

        cases.append(
            CohortCase(
                case_id=case_id,
                grade_score=score,
                dg=dg,
                procedure=procedure,
                transection_tool=_extract_regex(nalez, "transection_tool"),
                reconstruction=_extract_regex(nalez, "reconstruction"),
                incision=_extract_regex(nalez, "incision"),
                drains=_extract_regex(nalez, "drains"),
                pancreas_texture=_extract_regex(nalez, "pancreas_texture"),
                skin_closure=_extract_regex(nalez, "skin_closure"),
            )
        )
    return tuple(cases)


def load_cohort_cases(data_dir: Path, saved_reviews_dir: Path | None = None) -> list[CohortCase]:
    base = _load_base_cases(str(data_dir.resolve()))
    overrides = _load_saved_review_overrides(saved_reviews_dir)
    if not overrides:
        return list(base)
    return [
        CohortCase(
            case_id=c.case_id,
            grade_score=overrides.get(c.case_id, c.grade_score),
            dg=c.dg,
            procedure=c.procedure,
            transection_tool=c.transection_tool,
            reconstruction=c.reconstruction,
            incision=c.incision,
            drains=c.drains,
            pancreas_texture=c.pancreas_texture,
            skin_closure=c.skin_closure,
        )
        for c in base
    ]


def filter_cohort_cases(cases: list[CohortCase], filters: dict[str, str | None]) -> list[CohortCase]:
    active = {k: v for k, v in filters.items() if v}
    if not active:
        return list(cases)
    return [c for c in cases if all(c.value_for(k) == v for k, v in active.items())]


def summarize_dimension(cases: list[CohortCase], dimension: str) -> list[GroupStats]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for case in cases:
        buckets[case.value_for(dimension)].append(case.grade_score)

    rows: list[GroupStats] = []
    for value, scores in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        n = len(scores)
        counts = tuple(sum(1 for s in scores if s == idx) for idx in range(len(DINDO_GRADES)))
        rows.append(
            GroupStats(
                value=value,
                n=n,
                grade_counts=counts,
                no_comp_pct=counts[0] / n * 100.0,
                any_comp_pct=sum(counts[1:]) / n * 100.0,
                severe_pct=sum(counts[3:]) / n * 100.0,
                iiib_pct=counts[4] / n * 100.0,
            )
        )
    return rows


def format_comparison(
    group_a: GroupStats,
    group_b: GroupStats,
    metric_key: str,
    lang: str = "cs",
) -> tuple[str, float]:
    """Return headline comparing group A vs group B and signed diff (A - B) in percentage points."""
    pct_a = group_a.metric_pct(metric_key)
    pct_b = group_b.metric_pct(metric_key)
    diff = pct_a - pct_b
    abs_diff = abs(diff)
    if lang == "en":
        metric_label = METRIC_LABELS_EN[metric_key]
        if abs_diff < 0.05:
            relation = "the same complication rate"
        elif diff < 0:
            relation = f"{abs_diff:.1f} pp fewer complications"
        else:
            relation = f"{abs_diff:.1f} pp more complications"
        text = (
            f'"{group_a.value}" had {relation} ({metric_label}) than "{group_b.value}" '
            f"({pct_a:.1f}% vs. {pct_b:.1f}%; n = {group_a.n} vs. {group_b.n})."
        )
        return text, diff

    metric_label = METRIC_SPECS[metric_key][0]
    if abs_diff < 0.05:
        relation = "stejný podíl komplikací"
    elif diff < 0:
        relation = f"o {abs_diff:.1f} p. b. méně komplikací"
    else:
        relation = f"o {abs_diff:.1f} p. b. více komplikací"
    text = (
        f"„{group_a.value}“ měla {relation} ({metric_label}) než „{group_b.value}“ "
        f"({pct_a:.1f} % vs. {pct_b:.1f} %; n = {group_a.n} vs. {group_b.n})."
    )
    return text, diff


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]
    loaded = load_cohort_cases(repo_root / "data")
    assert len(loaded) == 500, f"Expected 500 cases, got {len(loaded)}"
    tools = summarize_dimension(loaded, "transection_tool")
    assert sum(g.n for g in tools) == 500
    assert all(g.value != UNSPECIFIED for g in tools), f"Unexpected unspecified tools: {tools}"
    procs = summarize_dimension(loaded, "procedure")
    assert len(procs) == 3 and sum(g.n for g in procs) == 500
    headline, delta = format_comparison(tools[0], tools[1], "iiib")
    assert "p. b." in headline or "stejný" in headline
    print("OK:", len(loaded), "cases |", headline)
