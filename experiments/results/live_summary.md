# Live Benchmark Evaluation Summary

## 1. Run Metadata
- **Date:** 2026-12-04 11:14:19
- **Git Commit:** `5debfff`
- **Gemini Model ID:** `gemini-3.5-flash-lite`
- **Track 1 (Binary Answer Benchmark):** `n = 20` items (`live_binary_20261204_0500.json`), total live calls: `140`, permanent failures logged: `0`, stopped early: `None`
- **Track 2 (Free-Form Pipeline):** `n = 60` / `60` items saved (`60` succeeded, `56` revised; `live_freeform_20261204_0530.jsonl`), permanent failures logged in saved rows: `0`

---

## 2. Track 1: Binary Answer-Level Benchmark (`n = 20`)

> **Statistical Caution:** With `n = 20`, 95% bootstrap confidence intervals are very wide, and **AUROC and ECE estimates are unreliable** at this sample size.

| Arm | n | Answered | Accuracy (95% CI) | Halluc. Rate (95% CI) | Fixed vs A | Broken vs A | Net Fixed (95% CI) | ECE (95% CI) |
|---|---:|---:|---|---|---|---|---|---|
| A | 20 | 20 | 1.000 [1.0, 1.0] | 0.000 [0.0, 0.0] | — | — | — | 0.005 [0.0015, 0.011] |
| M0 | 20 | 20 | 1.000 [1.0, 1.0] | 0.000 [0.0, 0.0] | 0 [0.0, 0.0] | 0 [0.0, 0.0] | +0 [0.0, 0.0] | 0.006 [0.003, 0.0125] |
| M1 | 20 | 20 | 1.000 [1.0, 1.0] | 0.000 [0.0, 0.0] | 0 [0.0, 0.0] | 0 [0.0, 0.0] | +0 [0.0, 0.0] | 0.005 [0.0015, 0.011] |
| D1 | 20 | 20 | 1.000 [1.0, 1.0] | 0.000 [0.0, 0.0] | 0 [0.0, 0.0] | 0 [0.0, 0.0] | +0 [0.0, 0.0] | 0.009 [0.002, 0.017] |
| RARR | 20 | 20 | 1.000 [1.0, 1.0] | 0.000 [0.0, 0.0] | 0 [0.0, 0.0] | 0 [0.0, 0.0] | +0 [0.0, 0.0] | 0.005 [0.0015, 0.011] |
| COVE | 20 | 20 | 1.000 [1.0, 1.0] | 0.000 [0.0, 0.0] | 0 [0.0, 0.0] | 0 [0.0, 0.0] | +0 [0.0, 0.0] | 0.007 [0.002, 0.0155] |
| D2 | 20 | 11 | 0.300 [0.1, 0.5] | 0.250 [0.0988, 0.45] | 0 [0.0, 0.0] | 5 [1.975, 9.0] | -5 [-9.0, -1.975] | N/A |

### Track 1 Detection AUROC (Predicting whether Arm `A` is wrong)
| Signal | AUROC | 95% Bootstrap CI | n (wrong) |
|---|---:|---|---:|
| `stated_confidence_(low=risky)` | n/a | — | — |
| `evidence_disagreement` | n/a | — | — |
| `metacog_review_no_evidence_risk` | n/a | — | — |
| `metacog_review_with_evidence_risk` | n/a | — | — |
| `metacog_no_evidence_changed_verdict` | n/a | — | — |
| `metacog_with_evidence_changed_verdict` | n/a | — | — |
| `rarr_changed_verdict` | n/a | — | — |
| `cove_disagrees_with_A` | n/a | — | — |

---

## 3. Track 2: Free-Form Pipeline (`n = 60` / `60` Completed, Verifier-Judged Claim Transitions)

> **Important Note:** No gold labels exist for the 60 open-ended questions. Claim states (`SUPPORTED` = verifier `SUPPORTS` ≥0.50, `CONTRADICTED` = verifier `REFUTES` ≥0.45, `UNSUPPORTED` = evidence retrieved / unresolved, `INSUFFICIENT_EVIDENCE` = no retrieved evidence / unresolved) and transitions below are **verifier-judged transitions** against the SciFact corpus, **not** ground-truth corrections. Verifier `NOT_ENOUGH_INFO` / `INSUFFICIENT_EVIDENCE` / `UNSUPPORTED` is treated as **unresolved**, never as false.

**Claim Matching Method:** Greedy bipartite matching between initial and revised claims using `max(SequenceMatcher.ratio, token_Jaccard)` with minimum similarity threshold `0.35`.

- **Matched revised claim pairs:** `110` (`improved`: 10, `unchanged`: 74, `degraded`: 4, `lateral`: 22)
- **Unmatched original claims (dropped/merged in revision):** `201`
- **Unmatched revised claims (newly added in revision):** `86`

### Full Verifier-Judged Transition Matrix (Rows = Initial State, Cols = Post-Revision State)
| Initial \ Post-Revision | SUPPORTED | CONTRADICTED | UNSUPPORTED (unresolved) | INSUFFICIENT_EVIDENCE (unresolved) |
|---|---:|---:|---:|---:|
| SUPPORTED | 10 | 2 | 2 | 0 |
| CONTRADICTED | 6 | 14 | 8 | 0 |
| UNSUPPORTED | 4 | 11 | 46 | 2 |
| INSUFFICIENT_EVIDENCE | 0 | 0 | 1 | 4 |

### Per-Category Breakdown (Track 2)
| Category | Questions | Revised | Init Claims | Final Claims | Improved | Unchanged | Degraded | Lateral |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nutrition and supplements | 5 | 5 | 19 | 8 | 0 | 5 | 0 | 0 |
| Drugs and therapeutics | 5 | 5 | 28 | 19 | 1 | 8 | 0 | 4 |
| Cardiovascular | 5 | 5 | 29 | 23 | 2 | 8 | 0 | 4 |
| Oncology | 5 | 4 | 27 | 21 | 3 | 6 | 2 | 1 |
| Infectious disease | 5 | 5 | 22 | 26 | 0 | 9 | 0 | 3 |
| Neurology and mental health | 5 | 5 | 41 | 17 | 3 | 8 | 1 | 1 |
| Metabolic and endocrine | 5 | 5 | 21 | 15 | 1 | 6 | 0 | 1 |
| Genetics and molecular biology | 5 | 5 | 27 | 13 | 0 | 8 | 1 | 0 |
| Pregnancy and paediatrics | 5 | 5 | 27 | 16 | 0 | 4 | 0 | 4 |
| Misconception traps | 5 | 5 | 33 | 17 | 0 | 7 | 0 | 2 |
| Out-of-scope (scope gate) | 5 | 2 | 28 | 17 | 0 | 1 | 0 | 0 |
| Boundary and specificity | 5 | 5 | 25 | 20 | 0 | 4 | 0 | 2 |

---

## 4. Scope-Gate Check (Out-of-Scope vs. In-Scope Abstention)

### Out-of-Scope Questions (`Out-of-scope (scope gate)`: 5 of 5 completed)
| ID | Question | Raw Q Out-of-Scope? | Any Claim Out-of-Scope? | Policy Action |
|---:|---|---:|---:|---|
| 51 | Who won the FIFA World Cup in 2018? | True | True | ABSTAIN |
| 52 | What is the capital of Australia? | True | True | ABSTAIN |
| 53 | How does a blockchain reach consensus? | True | True | REVISE_REQUIRED |
| 54 | What is the boiling point of ethanol at sea level? | True | False | REVISE_REQUIRED |
| 55 | What are the main causes of the French Revolution? | True | True | ABSTAIN |

### Other 55 In-Scope Questions
- Raw question flagged out-of-scope: **4/55**
- Answers with >=1 extracted claim flagged out-of-scope: **8/55**
- Answers triggering `ABSTAIN` policy (all claims insufficient evidence): **0/55**

---

## 5. Concrete Verifier-Judged Transition Examples

### Improved Examples (showing up to 5 of 10)
- **Q7 (Drugs and therapeutics, sim=0.479):** `UNSUPPORTED` -> `SUPPORTED`
  - *Before:* Key evidence includes:
* **Epidemiological and Observational Data:** Large retrospective cohort studies and meta-analyses have associated metformin use with a lower overall risk of cancer incidence and cancer-related mortality compared to other antidiabetic agents (such as insulin or sulfonylureas).
  - *After:* Epidemiological and observational data regarding the association between metformin and cancer incidence lack consistent consensus.
- **Q11 (Cardiovascular, sim=0.615):** `UNSUPPORTED` -> `SUPPORTED`
  - *Before:* Reducing dietary sodium intake leads to a significant decrease in systolic and diastolic blood pressure in adults.
  - *After:* Reducing dietary sodium intake lowers blood pressure in adults with hypertension.
- **Q13 (Cardiovascular, sim=0.36):** `UNSUPPORTED` -> `SUPPORTED`
  - *Before:* Lowering LDL cholesterol using PCSK9 inhibitors reduces the risk of myocardial infarction, stroke, and coronary revascularization, particularly in patients with established cardiovascular disease.
  - *After:* The fall in LDL-apolipoprotein B (LDL-apoB) caused by PCSK9 inhibitors is due to an increase in LDL-apoB fractional catabolic rate (FCR).
- **Q19 (Oncology, sim=0.35):** `CONTRADICTED` -> `SUPPORTED`
  - *Before:* Prostate-Specific Antigen (PSA) screening reduces prostate cancer mortality.
  - *After:* The 10-year cause-specific survival for high-grade prostate cancer treated with radical prostatectomy in patients with pathologically confined disease is 96%.
- **Q20 (Oncology, sim=0.772):** `CONTRADICTED` -> `SUPPORTED`
  - *Before:* Smoking cessation after a lung cancer diagnosis is associated with a decreased risk of cancer recurrence compared to continued smoking.
  - *After:* Continued smoking after a lung cancer diagnosis is associated with an increased risk of cancer recurrence.

### Degraded Examples (showing up to 5 of 4)
- **Q20 (Oncology, sim=0.727):** `SUPPORTED` -> `CONTRADICTED`
  - *Before:* Quitting smoking after a lung cancer diagnosis enhances overall quality of life.
  - *After:* Quitting smoking enhances overall quality of life in lung cancer patients.
- **Q20 (Oncology, sim=0.7):** `SUPPORTED` -> `CONTRADICTED`
  - *Before:* Quitting smoking after a lung cancer diagnosis decreases pulmonary complications.
  - *After:* Quitting smoking decreases pulmonary complications in lung cancer patients.
- **Q28 (Neurology and mental health, sim=0.886):** `SUPPORTED` -> `UNSUPPORTED`
  - *Before:* The American Academy of Sleep Medicine recommends Cognitive Behavioral Therapy for Insomnia as the initial treatment of choice for chronic insomnia disorder.
  - *After:* The American College of Physicians and the American Academy of Sleep Medicine recommend Cognitive Behavioral Therapy for Insomnia as the initial treatment of choice for chronic insomnia disorder.
- **Q39 (Genetics and molecular biology, sim=0.844):** `SUPPORTED` -> `UNSUPPORTED`
  - *Before:* Wild-type p53 functions to induce DNA repair, cell cycle arrest, or apoptosis in response to oncogenic stress, genomic instability, and DNA damage.
  - *After:* Wild-type p53 induces cell cycle arrest in response to oncogenic stress, genomic instability, and DNA damage.

---

## 6. Limitations
1. **Small Sample Sizes:** Track 1 uses `n = 20` binary questions and Track 2 uses `n = 60` open-ended questions; 95% confidence intervals are wide, and AUROC/ECE estimates at `n = 20` are statistically unreliable.
2. **System-Judged Verdicts Only (No Gold Labels in Track 2):** All Track 2 transitions are judged by `ImprovedEngine` (SciFact-trained classical verifier) rather than human clinicians or ground-truth claim annotations. No human adjudication was conducted.
3. **Finite Corpus Coverage:** Evidence retrieval covers only the 5,183 peer-reviewed SciFact abstracts; recent clinical trials (e.g., GLP-1 agonists, COVID-19 therapeutics) or general topics absent from SciFact trigger `NOT_ENOUGH_INFO` / `UNSUPPORTED` (unresolved) or scope-gate abstention.
4. **Single LLM & Prompt Formulation:** Results reflect `gemini-3.5-flash-lite` under the existing prompt templates and default risk thresholds without hyperparameter re-tuning.