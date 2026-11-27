"""Generate `content_annotated` decision-token spans for patient Parquet files using Ollama (`gemma4:31b`) or Google Gemini.

Reads each patient Parquet file independently, sends its postoperative clinical documents to the
configured LLM with structured JSON output, wraps the exact verbatim decision tokens responsible
for the patient's `dindo_clavien` grade in `<span>...</span>` markup, verifies character-level
fidelity and tag balance, and writes the `content_annotated` (`string`) column back to Parquet.

Usage examples:
    # Preview the constructed prompt for one patient without calling the model:
    uv run python data/generate_spans.py data/parquet/SYN-0101.parquet --dry-run

    # Annotate using Ollama gemma4:31b (uses OLLAMA_HOST / OLLAMA_PORT configured below):
    uv run python data/generate_spans.py data/parquet/SYN-0101.parquet --output-dir /tmp/annotated_test

    # Override Ollama host/port on the command line:
    uv run python data/generate_spans.py --ollama-host 192.168.1.50 --ollama-port 11434 --limit 5

    # Annotate all remaining Parquet files missing `content_annotated` (e.g. SYN-0101..SYN-0500):
    uv run python data/generate_spans.py --parquet-dir data/parquet

    # Use Google Gemini API instead of Ollama:
    export GEMINI_API_KEY="your-key"
    uv run python data/generate_spans.py --provider gemini --model gemini-2.5-flash

    # Verify all Parquet files in data/parquet:
    uv run python data/generate_spans.py --verify-only
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

# =============================================================================
# Ollama & Model Settings (edit IP/port here or override via CLI flags)
# =============================================================================
OLLAMA_HOST = "10.10.10.77"
OLLAMA_PORT = 11434
OLLAMA_TIMEOUT = 600  # seconds per patient request
OLLAMA_NUM_CTX = 65535  # context window (patient prompts are ~7k-12k tokens)
OLLAMA_THINK: bool | None = None  # set True/False to force Ollama thinking mode, or None for server default

DEFAULT_PROVIDER = "ollama"  # "ollama" or "gemini"
DEFAULT_OLLAMA_MODEL = "gemma4:31b"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

SPAN_OPEN = "<span>"
SPAN_CLOSE = "</span>"
SPAN_TAG_RE = re.compile(r"</?span>", re.IGNORECASE)
DAY_RE = re.compile(r"^D([+-]\d+)")

SYSTEM_PROMPT = """\
You are an expert surgical clinical NLP annotator specializing in Czech electronic health records (EHR) and Clavien-Dindo postoperative complication grading.

Your task is to read a single patient's clinical documents and identify the exact verbatim text spans (`<span>...</span>` targets) that serve as **decision evidence** for the patient's `dindo_clavien` postoperative complication grade.

IMPORTANT: **NEVER return an empty `annotations` list.** Every single patient — including Grade `0` (`dc=0`, uncomplicated) cases — MUST have at least one annotated span supporting the assigned grade.

## Clavien-Dindo Grade Definitions
- **0 (`dc=0`) — Uncomplicated postoperative course**: No postoperative complication requiring intervention.
  - You MUST annotate **postoperative** uncomplicated-course statements (e.g., `bez komplikací`, `nekomplikovaný`, `bez závažnějších komplikací`, `bez známek komplikace`) in postoperative `INP.ZaverecnaZprava`, `RIS.Nalez`, or `INP.Epikriza`.
  - NEVER annotate intraoperative statements such as `peroperačně bez komplikací` (only the postoperative course statement, e.g., `Pooperační průběh bez komplikací` → span `bez komplikací` with context `Pooperační průběh bez komplikací`).
- **I (`dc=1`)**: Any deviation from the normal postoperative course without pharmacological treatment (other than antiemetics, antipyretics, analgesics, diuretics, electrolytes, physiotherapy) or surgical/endoscopic/radiological intervention. Includes bedside wound opening for seroma/infection, repeated NGS insertion for PONV/ileus, transient fever/subfebrilia treated with antipyretics and negative blood cultures, or biochemical pancreatic leak with prolonged drainage.
- **II (`dc=2`)**: Pharmacological treatment with drugs other than those allowed for Grade I (e.g., antibiotics, therapeutic somatostatin/octreotide, oral vancomycin for *C. difficile*, antiarrhythmics like amiodarone, therapeutic anticoagulation), postoperative blood transfusions (`erymasa`), or parenteral nutrition for a complication (e.g., Grade B pancreatic fistula).
- **IIIa (`dc=3`)**: Surgical, endoscopic, or radiological intervention **not** under general anesthesia (e.g., CT-guided percutaneous drainage under local anesthesia `v LA`, chest tube / `hrudní drenáž v LA`, endoscopic hemostasis / acute GFS with clips/adrenaline, ERCP).
- **IIIb (`dc=4`)**: Surgical, endoscopic, or radiological intervention **under general anesthesia (`v CA`)** (e.g., emergency relaparotomy `v CA`, surgical hemostasis, anastomotic resuture, lavage/drainage).
- **IVa (`dc=5`)**: Life-threatening complication requiring ICU/ORIM management with **single-organ dysfunction** (e.g., acute renal failure requiring `CVVHDF`, respiratory failure requiring intubation and `UPV`).
- **IVb (`dc=6`)**: Life-threatening complication requiring ICU/ORIM management with **multi-organ dysfunction (MODS)** (e.g., septic or hemorrhagic shock requiring vasopressors + `UPV` + `CVVHDF`).
- **V (`dc=7`)**: Death of the patient (`exitus letalis`, `Nemocný ZEMŘEL`, fatal septic shock / MODS).

## Critical Annotation Rules
1. **Highest-Grade Exclusivity**: Annotate ONLY the complication(s) responsible for the patient's assigned `dindo_clavien` grade. Strictly EXCLUDE concurrent lower-grade complications (e.g., if grade is `IIIb` due to postoperative hemorrhage and relaparotomy, exclude a concurrent Grade II wound infection; if grade is `II` due to anemia/transfusion or Grade B fistula, exclude a concurrent Grade I paralytic ileus or wound seroma).
2. **Exclude Preoperative & Index-Operation Boilerplate**:
   - NEVER annotate preoperative documents (`D-X` with negative day).
   - NEVER annotate the planned primary index surgery on `D+0` (`OPE.Protokol` for the index resection, `peroperačně bez komplikací`, or routine intraoperative transfusion like `Peroperačně podána 1 TU erymasy`).
   - DO annotate postoperative re-intervention protocols (`OPE.Protokol` for relaparotomy/revision on `D+1`+ or acute postoperative re-operation) and postoperative ICU/ORIM transfer admission notes (`INP.PrijmaciZprava` on `D+1`+).
3. **Exclude Clinical Distractors**:
   - Routine postoperative care: `Peroperačně podána 1 TU erymasy`, `Glykemie vyšší, korekce inzulinem dle schématu`, routine `Doplňková PN` (unless explicitly part of Grade B pancreatic fistula/complication management), `Diuréza nižší, po doplnění tekutin upravena`.
   - Untreated mild symptoms: `nauzeu, bez zvracení, bez nutnosti terapie`, `subfebrilie ... bez terapie`, `mírná nauzea, odezněla spontánně`.
   - Negative diagnostic/microbiology distractors unrelated to the grade-defining complication (e.g., routine negative urine or blood cultures when another complication determines the grade). Exception: for Grade I postoperative fever/subfebrilia without infectious focus, DO annotate the blood culture workup and negative blood culture resolution (`hemokultury odebrány`, `hemokultury negativní`) as they establish the Grade I non-infectious fever diagnosis.
   - In Grade I+ cases, do NOT annotate boilerplate summary phrases like `Pooperační průběh bez závažnějších komplikací` or `Pooperační průběh bez chirurgických komplikací` that precede the actual complication description.
4. **Across-Stay Continuity**:
   - Mark the decision tokens across EVERY relevant postoperative document where the grade-defining complication is documented:
     - `INP.Epikriza`: daily onset, key symptoms/vitals/labs/drain findings, treatment initiation, ongoing course, and resolution/termination of therapy.
     - `RIS.Nalez`: postoperative radiology findings confirming the complication (or `bez známek komplikace` in Grade 0).
     - `OPE.Protokol`: postoperative re-intervention name, urgency (`akutní`), anesthesia (`v CA`), intraoperative findings, and surgical hemostasis/repair.
     - `INP.PrijmaciZprava`: postoperative ICU/ORIM transfer note documenting organ failure and organ-support initiation.
     - `INP.ZaverecnaZprava`: discharge summary complication description, intervention, and outcome (e.g., `Nemocný ZEMŘEL` for Grade V).
5. **Exact Verbatim Substrings & Granularity**:
   - Every `text` MUST be an **exact, character-for-character verbatim substring** of that document's `content` (exact Czech diacritics, casing, spaces, punctuation, units such as `µkat/l` or `86 %`). Do NOT include `<span>` or `</span>` tags inside `text`.
   - Use the exact integer `doc_index` shown in `=== DOCUMENT doc_index=<N> | ... ===`.
   - Never span across a newline (`\\n`).
   - Keep spans concise and clinical (typically 1–15 words): capture the specific clinical finding/symptom/lab and/or the specific treatment/intervention/outcome rather than whole paragraphs.
   - Spans within the same document must NOT overlap or nest.
   - **Disambiguation (`context`)**: Whenever `text` could appear more than once in the same document (especially `bez komplikací`, `septický šok`, `fluidothorax`, `ATB`, `drén ponechán`), ALWAYS include `context`: a short verbatim snippet (from the same line) containing `text` so the exact occurrence is uniquely identified.

## Few-Shot Reference Examples (from gold-annotated dataset)

### Example 1: Grade `I` (`dc=1`, PONV + NGS + antiemetics) — inspired by `SYN-0001`
- `D+5 | INP.Epikriza` text: `"Od noci nauzea, 2x zvracela, opětovně zavedena NGS, odvedeno 300 ml stagnační sekrece, antiemetika (Degan, Torecan)."`
  → spans: `["nauzea, 2x zvracela", "opětovně zavedena NGS", "antiemetika (Degan, Torecan)"]`
- `D+6 | INP.Epikriza` text: `"Z NGS klesající odpady (300 ml), nauzea ustupuje, antiemetika dle potřeby."`
  → spans: `["Z NGS klesající odpady (300 ml)", "nauzea ustupuje", "antiemetika dle potřeby"]`
- `D+11 | INP.ZaverecnaZprava` text: `"Pooperační průběh bez chirurgických komplikací, D+5 nauzea a zvracení, opakované zavedení NGS, antiemetika."`
  → spans: `["nauzea a zvracení", "opakované zavedení NGS", "antiemetika"]`

### Example 2: Grade `0` (`dc=0`, uncomplicated) — inspired by `SYN-0081` / `SYN-0003`
- `D+7 | RIS.Nalez` text: `"Závěr: Stav po resekci pankreatu bez známek komplikace."`
  → spans: `[{"text": "bez známek komplikace", "context": "bez známek komplikace"}]`
- `D+14 | INP.ZaverecnaZprava` text: `"Dne D+0 provedena pylorus šetřící pankreatoduodenektomie, peroperačně bez komplikací. Pooperační průběh bez komplikací, D+2 mírná nauzea, odezněla spontánně."`
  → spans: `[{"text": "bez komplikací", "context": "Pooperační průběh bez komplikací"}]` (note: intraoperative `peroperačně bez komplikací` and untreated `D+2 mírná nauzea, odezněla spontánně` are excluded).

### Example 3: Grade `IIIb` (`dc=4`, hemorrhage + relaparotomy in CA; excludes concurrent Grade II wound infection) — inspired by `SYN-0088`
- `D+8 | INP.Epikriza` → spans: `["Pokles TK na 84/48, tachykardie 137/min, z drénů 450 ml krve, Hb 82 g/l", "akutní relaparotomie"]`
- `D+8 | RIS.Nalez` → spans: `["Hyperdenzní tekutina v DB, aktivní extravazace kontrastní látky v oblasti pahýlu a. gastroduodenalis", "aktivní krvácení"]`
- `D+8 | OPE.Protokol` → spans: `["Relaparotomia, haemostasis, lavage, drainage", "akutní", "Relaparotomie původním řezem v CA", "800 ml krve a koagul", "Zdrojem krvácení z větve a. mesenterica sup., ošetřeno opichem"]`
- `D+9..D+11 | INP.Epikriza` → spans: `["relaparotomii a hemostáze"]`
- `D+19 | INP.ZaverecnaZprava` → spans: `["pooperační krvácení", "relaparotomie v CA", "hemostáza"]`

### Example 4: Grade `IVa` (`dc=5`, acute renal failure + ORIM + CVVHDF) — inspired by `SYN-0002`
- `D+6 | INP.PrijmaciZprava` → spans: `["Oligurie, kreatinin 281 µmol/l", "bez odpovědi na volumoterapii a diuretika", "Překlad na ORIM, zahájena CVVHDF"]`
- `D+7..D+15 | INP.Epikriza` → spans: `["CVVHDF", "kreatinin 472"]` (each day's value)
- `D+16 | INP.Epikriza` → spans: `["CVVHDF ukončena"]`
- `D+22 | INP.ZaverecnaZprava` → spans: `["akutní renální selhání", "překlad na ORIM", "CVVHDF"]`

Return ONLY valid JSON conforming to the requested schema. Include ONLY documents (`doc_index`) that have at least one span, and ALWAYS annotate at least one document for the patient.
"""

# Character-class equivalents used ONLY during fallback matching (original slice is always preserved).
_CHAR_EQUIV: dict[str, str] = {
    "\u00b5": "[\u00b5\u03bc]",  # micro sign µ <-> Greek mu μ
    "\u03bc": "[\u00b5\u03bc]",
    "-": "[-\u2010\u2011\u2012\u2013\u2014]",
    "\u2013": "[-\u2010\u2011\u2012\u2013\u2014]",
    "\u2014": "[-\u2010\u2011\u2012\u2013\u2014]",
    '"': '["\u201c\u201d\u201e]',
    "\u201c": '["\u201c\u201d\u201e]',
    "\u201d": '["\u201c\u201d\u201e]',
    "\u201e": '["\u201c\u201d\u201e]',
    "'": "['\u2018\u2019]",
    "\u2018": "['\u2018\u2019]",
    "\u2019": "['\u2018\u2019]",
}


@dataclass(frozen=True)
class SpanSpec:
    """Single verbatim span returned by the model for a document."""

    text: str
    context: str | None = None


@dataclass
class ApplyResult:
    """Result of applying spans to a single document's content."""

    annotated: str
    matched_count: int
    unmatched: list[str] = field(default_factory=list)


@dataclass
class PatientProcessResult:
    """Summary of processing a single patient Parquet file."""

    path: Path
    pseudonym: str
    grade: str
    dc: int | None
    status: str  # "annotated", "skipped", "dry_run", "error"
    annotated_rows: int = 0
    total_spans: int = 0
    unmatched_spans: list[tuple[int, str]] = field(default_factory=list)
    error: str | None = None
    elapsed_sec: float = 0.0
    attempts: int = 1


def load_dotenv_file(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE pairs from a local .env file without overriding existing env vars."""
    candidates = [env_path] if env_path else [Path.cwd() / ".env", Path(__file__).resolve().parent.parent / ".env"]
    for path in candidates:
        if path is None or not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
        break


def parse_day_offset(dx: object) -> int | None:
    """Parse signed day offset from a 'D-X' string (e.g. 'D-3' -> -3, 'D+5' -> 5)."""
    if dx is None:
        return None
    m = DAY_RE.match(str(dx).strip())
    return int(m.group(1)) if m else None


def has_content_annotated_column(path: Path) -> bool:
    """Quickly check Parquet footer schema without reading row data."""
    return "content_annotated" in pq.read_schema(path).names


def select_candidate_rows(rows: list[dict[str, Any]], include_preop: bool = False) -> list[dict[str, Any]]:
    """Select non-empty clinical documents to send to the LLM."""
    selected: list[dict[str, Any]] = []
    for row in rows:
        content = row.get("content") or ""
        if not content.strip():
            continue
        day = parse_day_offset(row.get("D-X"))
        if not include_preop and day is not None and day < 0:
            continue
        selected.append(row)
    return selected


def build_user_prompt(
    rows: list[dict[str, Any]],
    *,
    include_preop: bool = False,
    hide_raw_label: bool = False,
    blind: bool = False,
) -> str:
    """Build the patient-level prompt containing patient metadata and clinical documents."""
    first = rows[0] if rows else {}
    pseudonym = first.get("pseudonym", "UNKNOWN")
    dg = first.get("dg", "")
    sex = first.get("sex", "")
    age = first.get("age_at_op", "")
    dt_in = first.get("dt_prijeti", "")
    dt_out = first.get("dt_propusteni", "")
    dc = first.get("dindo_clavien")
    grade = first.get("grade")
    dc_raw = first.get("dindo_clavien_raw")

    header_lines = [
        f"Patient: {pseudonym} | Sex: {sex} | Age at op: {age} | Primary dg: {dg}",
        f"Hospitalization: {dt_in} -> {dt_out}",
    ]
    if not blind:
        header_lines.append(f"Target Dindo-Clavien grade: grade='{grade}', dindo_clavien={dc}")
        if not hide_raw_label and dc_raw:
            header_lines.append(f"Ground-truth clinical summary (dindo_clavien_raw): {dc_raw}")
        if dc == 0 or str(grade) == "0":
            header_lines.append(
                "Task: This is an UNCOMPLICATED (Grade 0) case. You MUST annotate the postoperative "
                "uncomplicated-course statement(s) (e.g., `bez komplikací`, `nekomplikovaný`, "
                "`bez závažnějších komplikací`, `bez známek komplikace`) in postoperative documents "
                "(e.g., `INP.ZaverecnaZprava`, `RIS.Nalez`), excluding intraoperative `peroperačně bez komplikací` "
                "and routine distractors. Do NOT return an empty list."
            )
        else:
            header_lines.append(
                "Task: Identify all exact verbatim decision-token spans across the postoperative documents below "
                "that support this exact target grade (and exclude lower-grade complications and distractors). "
                "Do NOT return an empty list."
            )
    else:
        header_lines.append(
            "Task: Determine the highest postoperative Clavien-Dindo grade from the documents below and "
            "identify all exact verbatim decision-token spans supporting that grade. Do NOT return an empty list."
        )

    candidates = select_candidate_rows(rows, include_preop=include_preop)
    doc_blocks: list[str] = []
    for r in candidates:
        doc_idx = r["doc_index"]
        dx = r.get("D-X", "")
        doc_type = r.get("typ_dokumentu", "")
        date_start = r.get("date_start", "")
        content = r.get("content") or ""
        doc_blocks.append(
            f"=== DOCUMENT doc_index={doc_idx} | {dx} | {doc_type} | {date_start} ===\n"
            f"{content}\n"
            f"=== END DOCUMENT doc_index={doc_idx} ==="
        )

    return "\n".join(header_lines) + "\n\n" + "\n\n".join(doc_blocks)


def _clean_span_text(text: str) -> str:
    """Remove accidental <span> tags and surrounding whitespace from model-returned span text."""
    return SPAN_TAG_RE.sub("", text).strip()


def _find_all_occurrences(haystack: str, needle: str) -> list[tuple[int, int]]:
    """Find all non-overlapping exact occurrences of needle in haystack."""
    if not needle:
        return []
    matches: list[tuple[int, int]] = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            break
        matches.append((idx, idx + len(needle)))
        start = idx + len(needle)
    return matches


def _build_tolerant_pattern(needle: str) -> str:
    """Build a single-line regex tolerating minor horizontal whitespace & Unicode lookalikes."""
    # Allow optional horizontal spaces before % and ° (e.g. "86%" matching "86 %", "38,6°C" matching "38,6 °C").
    parts: list[str] = []
    i = 0
    s = needle.strip()
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in " \t\xa0":
            while i < n and s[i] in " \t\xa0":
                i += 1
            parts.append(r"[ \t\xa0]+")
            continue
        if ch in "%°":
            if parts and parts[-1] == r"[ \t\xa0]+":
                parts[-1] = r"[ \t\xa0]*"
            else:
                parts.append(r"[ \t\xa0]*")
            parts.append(re.escape(ch))
            i += 1
            continue
        if ch in _CHAR_EQUIV:
            parts.append(_CHAR_EQUIV[ch])
        else:
            parts.append(re.escape(ch))
        i += 1
    return "".join(parts)


def _find_tolerant_occurrences(
    haystack: str,
    needle: str,
    *,
    ignore_case: bool = False,
) -> list[tuple[int, int]]:
    """Fallback matcher allowing whitespace and Unicode lookalike differences on the same line."""
    s = needle.strip()
    if not s or "\n" in s:
        return []
    pattern = _build_tolerant_pattern(s)
    flags = re.IGNORECASE if ignore_case else 0
    return [(m.start(), m.end()) for m in re.finditer(pattern, haystack, flags=flags)]


def _find_best_occurrences(haystack: str, needle: str) -> list[tuple[int, int]]:
    """Find occurrences with progressive fallbacks: exact -> tolerant -> case-insensitive tolerant."""
    occ = _find_all_occurrences(haystack, needle)
    if occ:
        return occ
    occ = _find_tolerant_occurrences(haystack, needle, ignore_case=False)
    if occ:
        return occ
    return _find_tolerant_occurrences(haystack, needle, ignore_case=True)


def _overlaps_any(interval: tuple[int, int], existing: list[tuple[int, int]]) -> bool:
    """Return True if [start, end) overlaps any interval in existing."""
    s, e = interval
    return any(not (e <= es or s >= ee) for es, ee in existing)


def _choose_occurrence_by_context(
    content: str,
    occurrences: list[tuple[int, int]],
    context: str | None,
    used_intervals: list[tuple[int, int]],
) -> tuple[int, int]:
    """Select the best occurrence of a span using optional verbatim context."""
    if len(occurrences) == 1:
        return occurrences[0]

    if context:
        ctx_clean = _clean_span_text(context)
        if ctx_clean:
            ctx_matches = _find_best_occurrences(content, ctx_clean)
            for ctx_start, ctx_end in ctx_matches:
                for occ_start, occ_end in occurrences:
                    if ctx_start <= occ_start and occ_end <= ctx_end:
                        if not _overlaps_any((occ_start, occ_end), used_intervals):
                            return (occ_start, occ_end)
            for ctx_start, ctx_end in ctx_matches:
                for occ_start, occ_end in occurrences:
                    if ctx_start <= occ_start and occ_end <= ctx_end:
                        return (occ_start, occ_end)

    for occ in occurrences:
        if not _overlaps_any(occ, used_intervals):
            return occ
    return occurrences[0]


def apply_spans_to_content(content: str, spans: list[SpanSpec]) -> ApplyResult:
    """Deterministically wrap matched verbatim spans in <span>...</span> without altering content."""
    if not content or not spans:
        return ApplyResult(annotated=content, matched_count=0)

    intervals: list[tuple[int, int]] = []
    unmatched: list[str] = []

    expanded_specs: list[SpanSpec] = []
    for spec in spans:
        cleaned = _clean_span_text(spec.text)
        if not cleaned:
            continue
        # If the model returned a multi-line span, split into non-empty single-line segments.
        if "\n" in cleaned:
            for line_part in cleaned.splitlines():
                part = line_part.strip()
                if part:
                    expanded_specs.append(SpanSpec(text=part, context=None))
        else:
            expanded_specs.append(SpanSpec(text=cleaned, context=spec.context))

    for spec in expanded_specs:
        occurrences = _find_best_occurrences(content, spec.text)
        if not occurrences:
            # One more gentle retry: strip accidental trailing period/comma/semicolon if model added punctuation.
            trimmed = spec.text.rstrip(".,;:")
            if trimmed and trimmed != spec.text:
                occurrences = _find_best_occurrences(content, trimmed)
        if not occurrences:
            unmatched.append(spec.text)
            continue

        chosen = _choose_occurrence_by_context(content, occurrences, spec.context, intervals)
        if not _overlaps_any(chosen, intervals):
            intervals.append(chosen)

    if not intervals:
        return ApplyResult(annotated=content, matched_count=0, unmatched=unmatched)

    intervals.sort(key=lambda iv: iv[0])
    pieces: list[str] = []
    cursor = 0
    for start, end in intervals:
        pieces.append(content[cursor:start])
        pieces.append(SPAN_OPEN)
        pieces.append(content[start:end])
        pieces.append(SPAN_CLOSE)
        cursor = end
    pieces.append(content[cursor:])

    annotated = "".join(pieces)
    return ApplyResult(annotated=annotated, matched_count=len(intervals), unmatched=unmatched)


def validate_annotated_content(original: str, annotated: str) -> list[str]:
    """Validate fidelity, balance, non-nesting, and non-emptiness of <span> markup."""
    errors: list[str] = []
    stripped = annotated.replace(SPAN_OPEN, "").replace(SPAN_CLOSE, "")
    if stripped != original:
        errors.append("Stripped content_annotated does not match original content exactly.")

    depth = 0
    last_open_end = -1
    for m in re.finditer(r"</?span>", annotated):
        tag = m.group(0)
        if tag == SPAN_OPEN:
            depth += 1
            if depth > 1:
                errors.append(f"Nested <span> tag detected at offset {m.start()}.")
            last_open_end = m.end()
        else:
            if depth == 0:
                errors.append(f"Unmatched </span> tag at offset {m.start()}.")
            else:
                if m.start() == last_open_end:
                    errors.append(f"Empty <span></span> tag at offset {m.start()}.")
                depth -= 1
    if depth != 0:
        errors.append(f"Unclosed <span> tag(s): remaining depth={depth}.")
    return errors


OLLAMA_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["annotations"],
    "properties": {
        "annotations": {
            "type": "array",
            "description": "Non-empty list of documents that contain at least one decision-token span.",
            "items": {
                "type": "object",
                "required": ["doc_index", "spans"],
                "properties": {
                    "doc_index": {
                        "type": "integer",
                        "description": "The exact integer doc_index from `=== DOCUMENT doc_index=<N> ===`.",
                    },
                    "spans": {
                        "type": "array",
                        "description": "Ordered list of non-overlapping verbatim spans within this document.",
                        "items": {
                            "type": "object",
                            "required": ["text"],
                            "properties": {
                                "text": {
                                    "type": "string",
                                    "description": "Exact verbatim single-line substring from the document content to wrap in <span>...</span>.",
                                },
                                "context": {
                                    "type": "string",
                                    "description": "Optional verbatim single-line snippet containing `text` to disambiguate repeated phrases.",
                                },
                            },
                        },
                    },
                },
            },
        },
    },
}


@dataclass(frozen=True)
class OllamaClient:
    """Lightweight HTTP client for Ollama's /api/chat endpoint (stdlib only)."""

    host: str = OLLAMA_HOST
    port: int = OLLAMA_PORT
    timeout: int = OLLAMA_TIMEOUT
    num_ctx: int = OLLAMA_NUM_CTX
    think: bool | None = OLLAMA_THINK

    @property
    def base_url(self) -> str:
        host = self.host.strip()
        if host.startswith(("http://", "https://")):
            return host.rstrip("/")
        return f"http://{host}:{self.port}"

    def chat(self, model: str, system_prompt: str, user_prompt: str) -> str:
        """Send a non-streaming structured-output chat completion request to Ollama."""
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "format": OLLAMA_RESPONSE_SCHEMA,
            "options": {
                "temperature": 0.0,
                "num_ctx": self.num_ctx,
            },
        }
        if self.think is not None:
            payload["think"] = self.think

        url = f"{self.base_url}/api/chat"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Ollama HTTP {exc.code} from {url}: {err_body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach Ollama at {url}: {exc.reason}") from exc

        data = json.loads(raw)
        if data.get("error"):
            raise RuntimeError(f"Ollama error: {data['error']}")
        message = data.get("message") or {}
        content = message.get("content") or ""
        if not content.strip():
            raise ValueError(
                f"Ollama returned empty message.content (done_reason={data.get('done_reason')!r})."
            )
        return content


def build_response_schema() -> Any:
    """Build the Gemini structured-output JSON schema using google.genai.types.Schema."""
    from google.genai import types

    return types.Schema(
        type=types.Type.OBJECT,
        required=["annotations"],
        properties={
            "annotations": types.Schema(
                type=types.Type.ARRAY,
                description="Non-empty list of documents that contain at least one decision-token span.",
                items=types.Schema(
                    type=types.Type.OBJECT,
                    required=["doc_index", "spans"],
                    properties={
                        "doc_index": types.Schema(
                            type=types.Type.INTEGER,
                            description="The exact integer doc_index from `=== DOCUMENT doc_index=<N> ===`.",
                        ),
                        "spans": types.Schema(
                            type=types.Type.ARRAY,
                            description="Ordered list of non-overlapping verbatim spans within this document.",
                            items=types.Schema(
                                type=types.Type.OBJECT,
                                required=["text"],
                                properties={
                                    "text": types.Schema(
                                        type=types.Type.STRING,
                                        description="Exact verbatim single-line substring from the document content to wrap in <span>...</span>.",
                                    ),
                                    "context": types.Schema(
                                        type=types.Type.STRING,
                                        nullable=True,
                                        description="Optional verbatim single-line snippet containing `text` to disambiguate repeated phrases.",
                                    ),
                                },
                            ),
                        ),
                    },
                ),
            ),
        },
    )


def build_genai_client(api_key: str | None = None) -> Any:
    """Initialize the Google GenAI client."""
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "The 'google-genai' package is required to call the Gemini API. "
            "Install it with: uv sync  (or: pip install google-genai)"
        ) from exc

    resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "No Gemini API key found. Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment/.env "
            "or pass --api-key."
        )
    return genai.Client(api_key=resolved_key)


def parse_model_response(raw_text: str) -> dict[int, list[SpanSpec]]:
    """Parse JSON model output into a mapping of doc_index -> list[SpanSpec]."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        # Recover if a local model wraps the JSON object in stray prose.
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            payload = json.loads(text[start : end + 1])
        else:
            raise
    annotations = payload.get("annotations", []) if isinstance(payload, dict) else []
    result: dict[int, list[SpanSpec]] = {}
    for entry in annotations:
        if not isinstance(entry, dict):
            continue
        doc_index = entry.get("doc_index")
        if doc_index is None:
            continue
        try:
            doc_idx_int = int(doc_index)
        except (TypeError, ValueError):
            continue
        spans: list[SpanSpec] = []
        for sp in entry.get("spans", []) or []:
            if isinstance(sp, str):
                if sp.strip():
                    spans.append(SpanSpec(text=sp))
            elif isinstance(sp, dict):
                sp_text = str(sp.get("text") or "")
                sp_ctx = sp.get("context")
                if sp_text.strip():
                    spans.append(
                        SpanSpec(
                            text=sp_text,
                            context=str(sp_ctx) if sp_ctx is not None and str(sp_ctx).strip() else None,
                        )
                    )
        if spans:
            result.setdefault(doc_idx_int, []).extend(spans)
    return result


def call_ollama_for_patient(
    client: OllamaClient,
    model: str,
    user_prompt: str,
    *,
    max_retries: int = 5,
    base_delay: float = 2.0,
) -> dict[int, list[SpanSpec]]:
    """Call local/remote Ollama /api/chat with structured JSON output and retries."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            raw_text = client.chat(
                model=model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
            return parse_model_response(raw_text)
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            sleep_s = base_delay * (2 ** (attempt - 1)) + random.uniform(0.0, 1.0)
            print(
                f"  [retry {attempt}/{max_retries - 1}] Ollama call failed ({type(exc).__name__}: {exc}); "
                f"retrying in {sleep_s:.1f}s...",
                file=sys.stderr,
            )
            time.sleep(sleep_s)

    raise RuntimeError(f"Ollama API call failed after {max_retries} attempts: {last_exc}") from last_exc


def call_gemini_for_patient(
    client: Any,
    model: str,
    user_prompt: str,
    *,
    max_retries: int = 5,
    base_delay: float = 2.0,
) -> dict[int, list[SpanSpec]]:
    """Call Google Gemini API with structured JSON output and exponential backoff retries."""
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=build_response_schema(),
    )

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=config,
            )
            raw_text = response.text
            if not raw_text:
                finish = None
                if getattr(response, "candidates", None):
                    finish = getattr(response.candidates[0], "finish_reason", None)
                raise ValueError(f"Gemini API returned empty response text (finish_reason={finish}).")
            return parse_model_response(raw_text)
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            sleep_s = base_delay * (2 ** (attempt - 1)) + random.uniform(0.0, 1.0)
            print(
                f"  [retry {attempt}/{max_retries - 1}] Gemini call failed ({type(exc).__name__}: {exc}); "
                f"retrying in {sleep_s:.1f}s...",
                file=sys.stderr,
            )
            time.sleep(sleep_s)

    raise RuntimeError(f"Gemini API call failed after {max_retries} attempts: {last_exc}") from last_exc


def call_model_for_patient(
    client: Any,
    model: str,
    user_prompt: str,
    *,
    max_retries: int = 5,
    base_delay: float = 2.0,
) -> dict[int, list[SpanSpec]]:
    """Dispatch patient annotation call to Ollama or Gemini based on client type."""
    if isinstance(client, OllamaClient):
        return call_ollama_for_patient(
            client=client,
            model=model,
            user_prompt=user_prompt,
            max_retries=max_retries,
            base_delay=base_delay,
        )
    return call_gemini_for_patient(
        client=client,
        model=model,
        user_prompt=user_prompt,
        max_retries=max_retries,
        base_delay=base_delay,
    )


def _apply_patient_spans(
    rows: list[dict[str, Any]],
    eligible_doc_indices: set[int],
    spans_by_doc: dict[int, list[SpanSpec]],
    file_name: str,
) -> tuple[list[str], int, int, list[tuple[int, str]], list[int]]:
    """Apply returned spans across all rows of a patient and collect diagnostics."""
    annotated_values: list[str] = []
    annotated_rows = 0
    total_spans = 0
    unmatched_spans: list[tuple[int, str]] = []
    invalid_doc_indices = sorted(idx for idx in spans_by_doc if idx not in eligible_doc_indices)

    for r in rows:
        content = r.get("content") or ""
        doc_idx = int(r["doc_index"])
        doc_spans = spans_by_doc.get(doc_idx, []) if doc_idx in eligible_doc_indices else []
        res = apply_spans_to_content(content, doc_spans)
        validation_errors = validate_annotated_content(content, res.annotated)
        if validation_errors:
            raise ValueError(f"Validation failed for {file_name} doc_index={doc_idx}: {validation_errors}")
        annotated_values.append(res.annotated)
        if res.matched_count > 0:
            annotated_rows += 1
            total_spans += res.matched_count
        for bad in res.unmatched:
            unmatched_spans.append((doc_idx, bad))

    return annotated_values, annotated_rows, total_spans, unmatched_spans, invalid_doc_indices


def _build_retry_feedback(
    grade: str,
    dc: int | None,
    eligible_doc_indices: set[int],
    spans_by_doc: dict[int, list[SpanSpec]],
    unmatched_spans: list[tuple[int, str]],
    invalid_doc_indices: list[int],
) -> str:
    """Build corrective instructions when a Gemini call yielded zero matched spans."""
    reasons: list[str] = []
    if not spans_by_doc:
        reasons.append("Your previous JSON response returned an empty `annotations` list.")
    if invalid_doc_indices:
        reasons.append(
            f"You referenced invalid/ineligible doc_index values {invalid_doc_indices}. "
            f"Valid postoperative doc_index values are: {sorted(eligible_doc_indices)}."
        )
    if unmatched_spans:
        preview = "; ".join(f"doc_index={idx}: {txt!r}" for idx, txt in unmatched_spans[:8])
        reasons.append(f"None of the returned spans matched verbatim text in their documents ({preview}).")

    grade_hint = (
        "For Grade 0 (dc=0), you MUST mark postoperative uncomplicated-course phrases such as "
        "`bez komplikací`, `nekomplikovaný`, `bez závažnějších komplikací`, or `bez známek komplikace` "
        "(e.g., in `INP.ZaverecnaZprava` or `RIS.Nalez`)."
        if (dc == 0 or grade == "0")
        else f"Copy exact verbatim single-line substrings supporting grade='{grade}' (dc={dc}) from the documents above."
    )
    return (
        "\n\n=== CORRECTION REQUIRED ===\n"
        + " ".join(reasons)
        + f" {grade_hint} Return a non-empty `annotations` list using exact `doc_index` integers and exact verbatim substrings."
    )


def write_annotated_parquet(
    table: pa.Table,
    annotated_values: list[str],
    output_path: Path,
) -> None:
    """Write Parquet table with `content_annotated` column atomically."""
    col_array = pa.array(annotated_values, type=pa.string())
    if "content_annotated" in table.column_names:
        col_idx = table.column_names.index("content_annotated")
        updated = table.set_column(col_idx, "content_annotated", col_array)
    else:
        updated = table.append_column("content_annotated", col_array)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_path.stem}.", suffix=".tmp.parquet", dir=output_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pq.write_table(updated, tmp_path, compression="snappy")
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def process_parquet_file(
    path: Path,
    *,
    client: Any | None,
    model: str,
    output_dir: Path | None = None,
    overwrite: bool = False,
    include_preop: bool = False,
    hide_raw_label: bool = False,
    blind: bool = False,
    dry_run: bool = False,
    max_retries: int = 5,
    zero_span_retries: int = 2,
    allow_empty: bool = False,
) -> PatientProcessResult:
    """Process a single patient Parquet file independently."""
    t0 = time.monotonic()
    table = pq.read_table(path)
    rows = table.to_pylist()
    first = rows[0] if rows else {}
    pseudonym = str(first.get("pseudonym") or path.stem)
    grade = str(first.get("grade") or "")
    dc = first.get("dindo_clavien")

    out_path = (output_dir / path.name) if output_dir else path
    already_done = (
        ("content_annotated" in table.column_names)
        if output_dir is None
        else (out_path.is_file() and has_content_annotated_column(out_path))
    )
    if already_done and not overwrite and not dry_run:
        return PatientProcessResult(
            path=out_path,
            pseudonym=pseudonym,
            grade=grade,
            dc=dc,
            status="skipped",
            elapsed_sec=time.monotonic() - t0,
        )

    user_prompt = build_user_prompt(
        rows,
        include_preop=include_preop,
        hide_raw_label=hide_raw_label,
        blind=blind,
    )

    if dry_run:
        print(f"\n==================== DRY RUN: {path.name} (grade={grade}, dc={dc}) ====================")
        print(f"System prompt chars: {len(SYSTEM_PROMPT)} | User prompt chars: {len(user_prompt)}")
        print("--- USER PROMPT PREVIEW (first 2500 chars) ---")
        print(user_prompt[:2500])
        if len(user_prompt) > 2500:
            print(f"... [truncated {len(user_prompt) - 2500} chars] ...")
        return PatientProcessResult(
            path=path,
            pseudonym=pseudonym,
            grade=grade,
            dc=dc,
            status="dry_run",
            elapsed_sec=time.monotonic() - t0,
        )

    if client is None:
        raise RuntimeError("LLM client is not initialized.")

    try:
        eligible_doc_indices = {
            int(r["doc_index"]) for r in select_candidate_rows(rows, include_preop=include_preop)
        }

        prompt_to_send = user_prompt
        annotated_values: list[str] = []
        annotated_rows = 0
        total_spans = 0
        unmatched_spans: list[tuple[int, str]] = []
        invalid_doc_indices: list[int] = []
        attempts = 0

        for attempt in range(1, zero_span_retries + 2):
            attempts = attempt
            spans_by_doc = call_model_for_patient(
                client=client,
                model=model,
                user_prompt=prompt_to_send,
                max_retries=max_retries,
            )
            (
                annotated_values,
                annotated_rows,
                total_spans,
                unmatched_spans,
                invalid_doc_indices,
            ) = _apply_patient_spans(rows, eligible_doc_indices, spans_by_doc, path.name)

            if total_spans > 0:
                break

            if attempt <= zero_span_retries:
                feedback = _build_retry_feedback(
                    grade=grade,
                    dc=dc,
                    eligible_doc_indices=eligible_doc_indices,
                    spans_by_doc=spans_by_doc,
                    unmatched_spans=unmatched_spans,
                    invalid_doc_indices=invalid_doc_indices,
                )
                print(
                    f"  [retry-empty {attempt}/{zero_span_retries}] {path.name} (grade={grade}) "
                    f"yielded 0 matched spans (raw_docs={len(spans_by_doc)}, invalid_docs={invalid_doc_indices}, "
                    f"unmatched={len(unmatched_spans)}); retrying with corrective prompt...",
                    file=sys.stderr,
                )
                prompt_to_send = user_prompt + feedback

        if total_spans == 0 and not allow_empty:
            details = []
            if invalid_doc_indices:
                details.append(f"invalid doc_index={invalid_doc_indices}")
            if unmatched_spans:
                details.append(f"unmatched={unmatched_spans[:5]}")
            detail_str = f" ({'; '.join(details)})" if details else " (model returned empty annotations)"
            return PatientProcessResult(
                path=path,
                pseudonym=pseudonym,
                grade=grade,
                dc=dc,
                status="error",
                unmatched_spans=unmatched_spans,
                error=f"0 spans matched after {attempts} attempt(s){detail_str}; file NOT written (pass --allow-empty to force).",
                elapsed_sec=time.monotonic() - t0,
                attempts=attempts,
            )

        write_annotated_parquet(table, annotated_values, out_path)

        return PatientProcessResult(
            path=out_path,
            pseudonym=pseudonym,
            grade=grade,
            dc=dc,
            status="annotated",
            annotated_rows=annotated_rows,
            total_spans=total_spans,
            unmatched_spans=unmatched_spans,
            elapsed_sec=time.monotonic() - t0,
            attempts=attempts,
        )
    except Exception as exc:
        return PatientProcessResult(
            path=path,
            pseudonym=pseudonym,
            grade=grade,
            dc=dc,
            status="error",
            error=str(exc),
            elapsed_sec=time.monotonic() - t0,
        )


def verify_parquet_file(path: Path) -> tuple[bool, list[str], int, int]:
    """Verify `content_annotated` column integrity in a Parquet file."""
    errors: list[str] = []
    table = pq.read_table(path)
    if "content_annotated" not in table.column_names:
        return False, ["Missing 'content_annotated' column"], 0, 0

    rows = table.to_pylist()
    annotated_rows = 0
    total_spans = 0
    for r in rows:
        content = r.get("content")
        annotated = r.get("content_annotated")
        doc_idx = r.get("doc_index")
        if content is None:
            content = ""
        if annotated is None:
            errors.append(f"doc_index={doc_idx}: content_annotated is NULL")
            continue
        row_errs = validate_annotated_content(content, annotated)
        for err in row_errs:
            errors.append(f"doc_index={doc_idx}: {err}")
        n_spans = annotated.count(SPAN_OPEN)
        if n_spans > 0:
            annotated_rows += 1
            total_spans += n_spans

    return (len(errors) == 0), errors, annotated_rows, total_spans


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate `content_annotated` decision-token <span>...</span> markup for each patient "
            "Parquet file independently using Ollama (gemma4:31b) or Google Gemini."
        )
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="Specific .parquet files to process (default: all *.parquet in --parquet-dir).",
    )
    parser.add_argument(
        "--parquet-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "parquet",
        help="Directory containing per-patient .parquet files (default: data/parquet).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write annotated Parquet files (default: update in-place atomically).",
    )
    parser.add_argument(
        "--provider",
        choices=("ollama", "gemini"),
        default=DEFAULT_PROVIDER,
        help=f"LLM backend provider (default: {DEFAULT_PROVIDER}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            f"Model name (default: '{DEFAULT_OLLAMA_MODEL}' for ollama, "
            f"'{DEFAULT_GEMINI_MODEL}' for gemini)."
        ),
    )
    parser.add_argument(
        "--ollama-host",
        type=str,
        default=OLLAMA_HOST,
        help=f"Ollama server IP or hostname (default: {OLLAMA_HOST}).",
    )
    parser.add_argument(
        "--ollama-port",
        type=int,
        default=OLLAMA_PORT,
        help=f"Ollama server port (default: {OLLAMA_PORT}).",
    )
    parser.add_argument(
        "--ollama-num-ctx",
        type=int,
        default=OLLAMA_NUM_CTX,
        help=f"Ollama context window size `num_ctx` (default: {OLLAMA_NUM_CTX}).",
    )
    parser.add_argument(
        "--ollama-timeout",
        type=int,
        default=OLLAMA_TIMEOUT,
        help=f"Ollama HTTP request timeout in seconds (default: {OLLAMA_TIMEOUT}).",
    )
    think_group = parser.add_mutually_exclusive_group()
    think_group.add_argument(
        "--think",
        dest="ollama_think",
        action="store_const",
        const=True,
        default=OLLAMA_THINK,
        help="Explicitly enable Ollama thinking mode (`think: true`).",
    )
    think_group.add_argument(
        "--no-think",
        dest="ollama_think",
        action="store_const",
        const=False,
        help="Explicitly disable Ollama thinking mode (`think: false`).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Google Gemini API key when using --provider gemini (default: GEMINI_API_KEY / GOOGLE_API_KEY).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N eligible (unannotated, unless --overwrite) files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-annotate files that already have a `content_annotated` column (default: skip them).",
    )
    parser.add_argument(
        "--include-preop",
        action="store_true",
        help="Include preoperative (D-) documents in the prompt (default: postoperative D+0+ only).",
    )
    parser.add_argument(
        "--hide-raw-label",
        action="store_true",
        help="Omit `dindo_clavien_raw` from the prompt (still passes `grade` and `dindo_clavien`).",
    )
    parser.add_argument(
        "--blind",
        action="store_true",
        help="Omit all ground-truth label columns (`dindo_clavien`, `grade`, `dindo_clavien_raw`) from prompt.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Maximum API retry attempts per patient on transient errors (default: 5).",
    )
    parser.add_argument(
        "--zero-span-retries",
        type=int,
        default=2,
        help="Corrective retry attempts when the model returns 0 matched spans (default: 2).",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Write Parquet even if 0 spans matched after retries (default: treat 0-span patient as error and do not write).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and preview prompts without calling the model or writing files.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify `content_annotated` integrity across selected Parquet files without calling the model.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    load_dotenv_file()
    args = parse_args(argv)

    all_files = sorted(args.files) if args.files else sorted(args.parquet_dir.glob("*.parquet"))
    if not all_files:
        print(f"No .parquet files found (dir: {args.parquet_dir}).", file=sys.stderr)
        return 1

    if args.verify_only:
        parquet_files = all_files[: args.limit] if args.limit is not None else all_files
        ok_count = 0
        fail_count = 0
        zero_span_files: list[str] = []
        total_rows = 0
        total_spans = 0
        for p in parquet_files:
            ok, errs, ann_rows, spans = verify_parquet_file(p)
            if ok:
                ok_count += 1
                total_rows += ann_rows
                total_spans += spans
                if spans == 0:
                    zero_span_files.append(p.name)
            else:
                fail_count += 1
                print(f"FAIL {p.name}: {'; '.join(errs[:5])}", file=sys.stderr)
        print(
            f"Verification complete: {ok_count}/{len(parquet_files)} passed "
            f"({fail_count} failed, {total_rows} annotated rows, {total_spans} total spans)."
        )
        if zero_span_files:
            print(
                f"Warning: {len(zero_span_files)} file(s) have 0 <span> tags: {', '.join(zero_span_files[:20])}",
                file=sys.stderr,
            )
        return 0 if fail_count == 0 else 1

    # Filter out already-annotated files BEFORE applying --limit so `--limit 5` processes 5 unannotated files.
    pre_skipped = 0
    if not args.overwrite:
        parquet_files: list[Path] = []
        for p in all_files:
            if args.dry_run and args.files:
                parquet_files.append(p)
                continue
            out_target = (args.output_dir / p.name) if args.output_dir else p
            if (args.output_dir is None and has_content_annotated_column(p)) or (
                args.output_dir is not None and out_target.is_file() and has_content_annotated_column(out_target)
            ):
                pre_skipped += 1
                continue
            # Also skip already-annotated source files when scanning --parquet-dir into --output-dir
            # unless the user explicitly listed specific files on the CLI.
            if not args.files and has_content_annotated_column(p):
                pre_skipped += 1
                continue
            parquet_files.append(p)
        if pre_skipped:
            print(f"Skipping {pre_skipped} file(s) that already have `content_annotated` (use --overwrite to re-run).")
    else:
        parquet_files = all_files

    if args.limit is not None:
        parquet_files = parquet_files[: args.limit]

    if not parquet_files:
        print("Nothing to process (all selected files already have `content_annotated`; pass --overwrite to re-run).")
        return 0

    model = args.model or (DEFAULT_OLLAMA_MODEL if args.provider == "ollama" else DEFAULT_GEMINI_MODEL)

    if args.dry_run:
        client = None
    elif args.provider == "ollama":
        client = OllamaClient(
            host=args.ollama_host,
            port=args.ollama_port,
            timeout=args.ollama_timeout,
            num_ctx=args.ollama_num_ctx,
            think=args.ollama_think,
        )
        print(f"Using Ollama model '{model}' at {client.base_url} (num_ctx={client.num_ctx})")
    else:
        client = build_genai_client(args.api_key)
        print(f"Using Gemini model '{model}'")

    results: list[PatientProcessResult] = []
    for p in parquet_files:
        res = process_parquet_file(
            p,
            client=client,
            model=model,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
            include_preop=args.include_preop,
            hide_raw_label=args.hide_raw_label,
            blind=args.blind,
            dry_run=args.dry_run,
            max_retries=args.max_retries,
            zero_span_retries=args.zero_span_retries,
            allow_empty=args.allow_empty,
        )
        results.append(res)
        _log_result(res)

    if args.dry_run:
        print(
            f"\nDry run complete: previewed {len(results)} file(s) for provider={args.provider}, model={model} "
            "without calling the API or writing Parquet files. Remove --dry-run to generate annotations."
        )
        return 0

    annotated = sum(1 for r in results if r.status == "annotated")
    skipped = pre_skipped + sum(1 for r in results if r.status == "skipped")
    errors = sum(1 for r in results if r.status == "error")
    total_spans = sum(r.total_spans for r in results)
    unmatched_total = sum(len(r.unmatched_spans) for r in results)
    zero_span_patients = [r.pseudonym for r in results if r.status == "annotated" and r.total_spans == 0]

    print(
        f"\nDone: {annotated} annotated ({total_spans} spans, {unmatched_total} unmatched), "
        f"{skipped} skipped, {errors} errors."
    )
    if zero_span_patients:
        print(f"Warning: 0 spans matched for: {', '.join(zero_span_patients)}", file=sys.stderr)
    return 0 if errors == 0 else 1


def _log_result(res: PatientProcessResult) -> None:
    """Print concise per-file progress line."""
    if res.status == "annotated":
        retry_note = f" [attempt {res.attempts}]" if res.attempts > 1 else ""
        warn = ""
        if res.unmatched_spans:
            sample = ", ".join(f"doc {idx}:{txt!r}" for idx, txt in res.unmatched_spans[:3])
            warn = f" | unmatched={len(res.unmatched_spans)} ({sample})"
        print(
            f"[OK]   {res.path.name} (grade={res.grade}, dc={res.dc}) -> "
            f"{res.annotated_rows} rows / {res.total_spans} spans ({res.elapsed_sec:.1f}s){retry_note}{warn}"
        )
    elif res.status == "skipped":
        print(f"[SKIP] {res.path.name} (already has content_annotated)")
    elif res.status == "error":
        print(f"[ERR]  {res.path.name}: {res.error}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
