# Prompt for generating Martin cases

Attach [DATA_GENERATION_RULES_M.md](DATA_GENERATION_RULES_M.md) and use the [original Parquet cohort](../parquet) or a cross-section of its records. The standard Martin batch has 100 patient files.

```text
Write {case_count, default 100} independently authored fictional Czech surgical
cases for the Martin synthetic dataset. Apply DATA_GENERATION_RULES_M.md.

ASSIGNMENT
- Cohort reference: {aggregate statistics and examples from the originals}
- Run type: {fresh batch or regenerate the current batch}
- Case IDs: {available Martin identifiers, or existing IDs for regeneration}
- Generation seed: {optional, for reproducible timing or measurements}
- Additional team rules or grade assignments: {optional}

1. Read across the reference cohort to learn document conventions and variation
   in timing and course. Use aggregate observations to plan a mix of diagnoses,
   major operations, recovery courses, and complication severities. Use an
   assigned grade if one is supplied. Construct the patient briefs independently
   of individual reference records.
2. For each patient, define the surgical indication, important history,
   operation, distinct postoperative milestones, care decisions, and outcome.
   Select dates, age, vitals, and document mix from that brief. For two cases
   with the same operation and grade, vary the findings, what they prompt,
   recovery milestones, and follow-up. Give each case its own clinical sequence.
   For regeneration, keep the requested identifiers and use fresh briefs.
3. Write each case in Czech, in date order. Use the document-type table for
   structure, short entries, headers, and administrative records. Document
   clinical indications for tests and the findings behind subsequent care.
   Preserve chronology through transfers, interventions, and discharge.
   Give progress notes a clinical purpose. Build enough of the patient's record
   to support a detailed operative protocol and a dated discharge course.
   Cover most postoperative days with current assessment and an appropriate
   next step. Follow the patient's ward or intensive-care trajectory.
   Author a coherent discharge medication plan for the surviving patient.
   Summarize the issued orders with matching medication rows and recorded doses.
   Write a note from that day's assessment and decision. If it refers to an
   earlier observation, use the date of the original finding and show what the
   current note adds. Reuse standard headings and short chart terms. Write each
   longer assessment and plan in the context of its own patient.
   Document meaningful recovery milestones in uncomplicated cases. Compare
   discharge-report lengths across grades when reviewing the batch.
4. For each row supply the 17-column contract and follow the original metadata
   key order for its document type. Use neutral case-local IDs for links in
   document metadata. Keep the case identifier in the filename and pseudonym
   column and keep the grade in its designated Parquet columns.
   Include optional documents where relevant and time requests and results as
   specified. Mark exact postoperative evidence spans for the assigned grade,
   with clear supporting language in the discharge report.
5. Use PyArrow to serialize one self-contained Snappy Parquet per case and
   reopen it for validation. For regeneration, verify the whole set before
   replacing the current files. The patient files, this prompt, and the rules
   are the durable deliverables.
6. Run the acceptance checks. Compare whole notes across cohorts and check
   recurring long assessment or plan sentences across patient IDs. Read the
   most frequently repeated sentences and the most similar patient courses.
   Rework shared prose by using the cases' distinct observations and decisions.
   Report case count, grade mix, document types, evidence counts, cohort
   differences, and the seed if one was used.
```

A seed can repeat configured sampling of dates and measurements. The authored Czech prose can vary between runs. Keep the validated Parquet files for exact reuse.

## Severe-grade training supplement

```text
Apply the Martin generation rules and write 34 new fictional Czech surgical
cases: 6 IVa, 11 IVb, and 17 V. Use MARTIN-SYN-0121 through MARTIN-SYN-0154,
writing one Parquet per patient to data/parquet_martin_severe. These cases are
for training. Keep data/parquet_validation and the original patients listed
in data/decision_test_patients.txt reserved for evaluation.

Write each clinical course independently. Vary the surgical indication,
timing of deterioration, underlying complication, organ support, and outcome.
Use IVa when one dysfunctional organ requires intensive care, IVb when two
or more organs fail, and V for death from a postoperative complication.
Include operations and interventions in the record when they occurred.
Vary onset before and after D+3. In early notes, use only observations and
decisions available by that date. Keep the final case grade in the label
columns and mark the exact evidence in the annotated clinical text.

Give survivors a coherent discharge destination and documented medication
plan. End fatal cases at the final report. Check time order, the 17-column
schema, exact span round trips, and distinct notes and timelines. Report
the final grade counts and the number of cases with notes available by D+3.
```

The next run uses Braňo’s 100 original validation cases and 100 separate
original test cases. With the remaining originals and all synthetic cohorts
in training, this supplement brings the training counts to 25 patients
each for grades IIIb, IVa, IVb, and V.
