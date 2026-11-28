# Martin synthetic dataset rules

## Files and schema

- Keep one Snappy-compressed Parquet file per fictional Czech patient. Name it `MARTIN-SYN-XXXX.parquet` and use the filename stem as `pseudonym`.
- Match the original final schema and column order. Use `int32` for `doc_index`, `dindo_clavien`, and `age_at_op`. Use strings for the other columns.

  ```text
  pseudonym, D-X, doc_index, typ_dokumentu, date_start, date_end, content,
  metadata_json, dg, dt_prijeti, dt_propusteni, dindo_clavien, grade,
  dindo_clavien_raw, sex, age_at_op, content_annotated
  ```

- Keep each case self-contained in its Parquet file. Store the highest complication grade in `dindo_clavien`, `grade`, and `dindo_clavien_raw`, and store evidence in `content_annotated`. Later procedures stay in the same file.
- Keep the case-level fields constant across rows. Use `muž` or `žena` for `sex` and write Czech with matching grammatical gender. Use an uppercase, dotless MKN-10 code in `dg`.

## Case timeline and variability

- Use `D+0` for the primary operation. Store signed relative timestamps with seconds, for example `D-2 09:30:00` or `D+3 10:15:00`. Readers must accept a space or `T` separator. Set `D-X` from `date_start`. Sort by parsed timestamp and number rows consecutively from 1. Require `date_end >= date_start` and a positive operative duration.
- Place the initial admission before the primary operation and final discharge after it. For Martin, `dt_propusteni` is final discharge or death, including in transfer cases. Put the initial hospital report, diagnostics, inpatient progress notes, and operations before the discharge report. After it, allow outpatient follow-up and same-day prescription records. Stop at the death report in Grade V.
- Use historical cards to start the record. Keep them preoperative and early in document position. Preserve the gaps between established history, the perioperative cluster, the inpatient course, and any outpatient follow-up. Document enough postoperative assessments to explain changes and the outcome. A scheduled date without an assessment can remain empty on the timeline.
- Use the 500 originals as a cohort reference for document conventions, timing ranges, and treatment patterns. Author each patient independently. Choose demographics, vitals, timeline, complication, and follow-up as a coherent case. Compare several examples across the cohort and review variety among patients with the same diagnosis or complication grade.
- Build each case around its own indication, findings, clinical decisions, recovery milestones, and outcome. Across cases with similar diagnoses or grades, vary the clinical details that drive decisions, the sequence of events, and the aspects of recovery that need follow-up.
- Record the clinical question before the test and place a decision that uses the result after it is available. Check chronology of interventions, transfer, recovery, and complications. Carry forward significant findings into subsequent notes and the discharge report. Describe documented findings and actions. Reuse conventional labels, placeholders, and short expressions such as `neguje`.
- Give each progress note a clinical reason for its date. Include relevant changes, reassessments, and decisions during an active complication or transition of care. Ground added notes in the case's documented course and preserve the time at which supporting information became available.
- When a progress note refers back to an earlier finding, cite the date of the original finding and identify what the current assessment adds.
- Review repeated assessment and plan sentences across patients. Shared headings, short terms, and brief routine observations are normal. Longer statements should describe this patient's findings, their change since the last assessment, or the reasoning for the next step.
- Document most postoperative inpatient days from early recovery through the day before discharge. Use an assessment and a next step suited to the current phase of care. During an acute change, prioritize the new problem and its workup. In routine recovery, document the relevant trends in pain, intake, mobility, wound, or drainage.

## Document types

Use all 16 types across the cohort. Include the admission report, primary operative protocol, postoperative epikríza, and discharge report in every case. Use optional types where the timeline and content support them.

| Type | Required order and relationships | Czech content convention |
|---|---|---|
| `AMB.Karta` | Open each case with a card and keep the cards early and preoperative. Other early records can occur between cards. Keep `DateTimeofDocument` empty, `DTPrvni` on the card day, and `DTPosledni` at or after the card start and first activity. | Empty narrative. |
| `AMB.Zaznam` | Date the outpatient encounter or inpatient consult when it happened. Any outpatient follow-up comes after discharge. | Begin with an encounter-specific heading or the clinical narrative. Examples are `Počátek vyšetření:` and `Zápis z multioborové komise`. Use `PharmDr.` for an anonymized pharmacy signature. |
| `PAC.Alergie` | Before the initial admission report and before `PAC.Anamneza` when both occur. Check against the medications and tests in the story. | One brief line such as `neguje`, `PNC - exantém`, or `Algifen`. Match spelling and case to the entry. |
| `PAC.Anamneza` | Before the initial admission report. A paired history can use a shared timestamp. | `Základní anamnéza:` or a direct section lead such as `RA:`. Keep details relevant to this patient. |
| `INP.PrijmaciZprava` | Initial admission before the index operation. A later ORIM/ICU report accompanies the actual transfer. | Routine preoperative reports open with `Váha:`, then `TK`, `Tep`, and `Teplota` when available. Put height and BMI on a second line if recorded and close with `MUDr.`. ORIM reports use an admission narrative and can open with `Příjem na ORIM`. |
| `INP.HospZprava` | Register the stay or transfer. When it links to another record, use that record's identity and time. | Empty narrative. |
| `OPE.Protokol` | Primary operation on D+0. Put later procedures at their own time. `DTOperace` and `DTOperaceKonec` describe the actual procedure interval. | Open with `O P E R A Č N Í   P R O T O K O L`. Record diagnosis, operation, procedure, and anesthesia when known. |
| `INP.Epikriza` | Assessments belong during the stay and before the discharge report. A preoperative assessment can describe preparation after admission, including earlier on D+0. Every case needs a postoperative assessment. | Use the `EPIKRÍZA: D±…`, `Zákl. dg:`, and `Epikríza:` conventions. Vary focus with surgery, observation, intervention, or recovery. |
| `LAB.Zadanka` | Immediately before `LAB.Metoda`; shared order key and result timestamp. `DTOdberu` can be earlier. | Empty narrative. |
| `LAB.Metoda` | Follow its order at the same timestamp. Record sample collection day and time consistently. | Open with `Odebráno: D+N-HH:MM`. Give the result and specimen as available. |
| `RIS.Zadanka` | First of an adjacent request, examination, and finding triplet. Share `CisloZadanky` and the finding timestamp. | Empty narrative. |
| `RIS.Vysetreni` | Second in the triplet. Keep the relevant modality and separate actual examination time when recorded. | Empty narrative. |
| `RIS.Nalez` | Last in the triplet. Require `DatumVysetreni <= DatumNalezu == date_start` when those fields are recorded. Match `Indikace` across the group when present. | Open with the exam name. Follow with findings, a separate `Závěr:` line and the anonymized `MUDr.` footer. Keep suspicion and confirmation distinct. |
| `INP.ZaverecnaZprava` | One final report. Align its date with the final discharge or death day. | `ZÁVĚREČNÁ ZPRÁVA`, dates and diagnosis, course (often `PRŮBĚH HOSPITALIZACE:`), and disposition. Record the actual destination or death. Standard gendered dispositions and natural narrative are both acceptable. |
| `RCP.Hlavicka` | Immediately before its medication items at the same timestamp on discharge day. Include the group for a documented prescription or a formal discharge medication order. | Empty narrative. |
| `RCP.Lek` | After its header or a preceding item in the same group. Match the recorded drug, dose, and code where available. | Empty narrative. |

- In radiology, let the clinical question determine the study. Original examples include chest RTG for line position or respiratory symptoms, CT for postoperative collections or leaks, CT angiography for active bleeding, and ultrasound for focused follow-up. Distinguish review of existing imaging, a new acquisition, and image-guided intervention. Apply `RDG-RTG`, `RDG-CT`, or `RDG-UZ` only when supported.
- Store `metadata_json` as a valid JSON object string with type-appropriate, string-valued keys. For each document type, look up the keys used in the originals. Emit the applicable original keys in lexicographic order, then append any additional clinical keys in lexicographic order. For example, an epikríza starts with `DG`, an operative protocol with `DGOperacni`, a card with `DTPosledni`, a radiology finding with `CisloNalezu`, and an allergy or history entry with `DateTimeofDocument`. Omit unknown fields and accept any key order when reading.
- For Martin, set `DateTimeofDocument` to `date_start`, with an empty value on cards. Synchronize dates, diagnosis keys, vitals and units, the operation interval, radiology groups, and linked-document dates with the row and narrative.
- Use the case pseudonym in the filename and the `pseudonym` column. Use neutral, case-local identifiers such as `RIS-01`, `LAB-01`, and `RCP-01` in document metadata, with the same identifier shared by each group. Use anonymized placeholders such as `[ID]` and `MUDr.`. Keep clinical text and document metadata clear of dataset names, case pseudonyms, source filenames, and generation details.
- Keep the provenance of a home medication in the history or encounter that documents it.
- For a surviving fictional patient, author the discharge medication decision as part of the case. Record each issued order consistently in the report and the medication group. Distinguish routine postoperative medication and continuation of existing treatment from therapy for a complication. Record a numeric dose only when the case establishes one.
- Use the operative report to record the indication, documented findings, operative interval, procedure, and relevant details of reconstruction or closure. Base the discharge course on the same patient's dated admission, operation, important findings, response to treatment, and disposition. Summarize active discharge orders with the recorded medication details. Use comparable note lengths as a review signal when the case has substantial detail.

## Labels and evidence

| `dindo_clavien` | `grade` | Evidence for the highest postoperative grade |
|---:|---|---|
| 0 | 0 | Explicitly uncomplicated postoperative recovery. |
| 1 | I | Deviation managed with compatible measures such as antiemetics, electrolyte replacement, antipyretics, or bedside wound care. |
| 2 | II | Grade-defining medication, transfusion, or parenteral nutrition for the complication. |
| 3 | IIIa | Intervention without general anesthesia. |
| 4 | IIIb | Intervention under general anesthesia. |
| 5 | IVa | One organ failure with intensive-care support. |
| 6 | IVb | Multiple organ failures with intensive-care support. |
| 7 | V | Death and the complication leading to it. |

- Set `dindo_clavien_raw` to `bez komplikací` for Grade 0. For other grades, start the label with the Roman grade and describe what happened. Keep grade codes and benchmark labels out of clinical content and document metadata.
- Mark exact wording with plain `<span>…</span>` in `content_annotated`, including clear evidence in the discharge report. Removing only those tags must reproduce `content` exactly. Keep spans balanced, nonempty, non-overlapping, and within a line. Include the onset, decisive finding, treatment, or outcome where each provides evidence. For Grade 0, select a statement about postoperative recovery. Use unmarked `content` as the model input.

## Review against the 500 originals

Use these as cohort review signals. Investigate outliers in their clinical context.

| Pattern | Observed in the originals |
|---|---|
| Timeline edges | First record D−230 to D−25, median D−203. Final record D+13 to D+41, median D+25. First card 24–229 days before initial admission. |
| Main hospitalization | Admission D−6 to D−1. Discharge report D+8 to D+41. Severe cases generally have longer stays, and early death can shorten the timeline. When documented, follow-up usually comes 10–18 days after discharge. |
| Document mix | 24–63 records per case, with median 37. `AMB.Karta` appears first in all 500 and stays within the first 40% of document positions. Post-discharge follow-up is present in 381 cases. |
| Progress notes | 456 of 500 cases (91.2%) have an epikríza on every day from D+0 through the day before discharge. Also review the share of postoperative days covered within each case. Some originals have gaps, particularly during transfers. |
| Discharge medication | 498 of 500 cases (99.6%) have discharge medication records. Both cases ending in death have none. |
| Narrative length | Median epikríza 583 characters, operative protocol 1,893, and discharge report 2,378, measured after trimming surrounding whitespace. Read short and long examples for clinical completeness. |
| Other records | Allergy entries are typically one to three words. LAB pairs appear in all 137 Grade II or higher cases. RIS modality and timing depend on the clinical question. |
| Spans | Per-grade medians are 1, 12, 18, 27, 22, 17, 45, and 16 in grade order. Review the meaning of spans and the spread in each grade before using counts as a quality signal. |

## Acceptance checks

1. Open each Parquet file with PyArrow. Verify the requested case count, unique pseudonyms, schema, valid row order, positive operative duration, and consistent case fields and grades across rows.
2. Validate the document table including core types, metadata-only content, timestamps, lab and RIS grouping, and card order. Read each case in sequence and check grade evidence against its decisions and outcome.
3. Verify spans with `python data/generate_spans.py --verify-only --parquet-dir data/parquet_martin` from the repository root.
4. Compare the batch with the originals using median records per case, first and last days, daily epikríza, median within-case progress coverage, discharge medication coverage, and note lengths. Also review grade mix, optional document types, and evidence. Look at documentation length by grade to identify unintended shortcuts, and include relevant recovery details and follow-up in uncomplicated cases.
5. Check for reused whole notes across cohorts and recurring long sentences across patients. Normalize whitespace, case IDs, and capitalization for whole-note comparisons. For repeated-sentence review, remove the standard headings and relative timestamps. Inspect the most frequently repeated assessments and plans, and review near-duplicate cases for genuinely distinct findings, decisions, and outcomes.
