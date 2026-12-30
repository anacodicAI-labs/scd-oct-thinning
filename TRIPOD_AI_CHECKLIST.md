# TRIPOD+AI checklist status

Checked against TRIPOD+AI (Collins et al., BMJ 2024;385:e078378), the
reporting standard for studies that develop or evaluate a clinical
prediction model using regression or machine learning. Item descriptions
below are paraphrased, not the guideline's exact wording (copyright);
the authoritative checklist is at tripod-statement.org or the BMJ paper.

This project is both D (we trained/selected models) and E (we evaluated
them, including externally, cross-cohort). Status: DONE / PARTIAL / NOT DONE.

| Item | Section | D/E | Paraphrased item | Status | Where / what's missing |
|---|---|---|---|---|---|
| 1 | Title | D;E | State the study develops and/or evaluates a prediction model, target population, outcome | PARTIAL | No single manuscript title yet; README states this clearly |
| 2 | Abstract | D;E | Structured abstract per TRIPOD+AI-for-Abstracts | NOT DONE | No manuscript/abstract written yet |
| 3a-c | Introduction | D;E | Clinical context, target population and intended use, known health-equity gaps | PARTIAL | README/deck cover context; health-equity gaps across sociodemographic groups not analyzed |
| 4 | Introduction | D;E | State objectives (develop, evaluate, or both) | DONE | README states this is a replication + corrected evaluation |
| 5a-b | Methods | D;E | Data sources, rationale, representativeness, collection dates | PARTIAL | Two cohorts documented (README); exact collection date ranges not written up |
| 6a-c | Methods | D;E | Setting, number/location of centres, eligibility, how treatments handled | PARTIAL | Two centres (Cornell, BCH) named; formal eligibility criteria not written as a standalone section |
| 7 | Methods | D;E | Data pre-processing and QC, consistency across groups | DONE | QC pipeline (qc_pass columns), segmentation QC overlays, plausibility filters all in code + README |
| 8a-c | Methods | D;E | Outcome definition, assessment method/timing, assessor blinding | PARTIAL | Outcome = per-eye-visit Normal/Abnormal grading; assessor quals/blinding not documented (Ashley confirmed per-location/per-grader grading will never exist) |
| 9a-c | Methods | D;E | Predictor selection and definition, measurement, blinding | DONE | Thickness/region features fully defined in code (features.py, cropped_bscan.py); automated, not subjective |
| 10 | Methods | D;E | Sample size justification | NOT DONE | No formal power/sample-size calculation; sample is "what we have" (55 + 87 patients) |
| 11 | Methods | D;E | Missing data handling | DONE | Median imputation in pipeline (SimpleImputer); QC-fail exclusion documented |
| 12a-c | Methods | D | Data partitioning, predictor handling, model type/tuning/internal validation | DONE | StratifiedGroupKFold, nested grid search, patient-level splits -- documented in train.py docstring + README |
| 12d | Methods | D;E | Heterogeneity across clusters (e.g. sites) | PARTIAL | Two cohorts reported separately + cross-cohort validation; no formal heterogeneity statistic |
| 12e | Methods | D;E | Performance measures/plots, rationale | DONE | AUC, accuracy, sensitivity, specificity, calibration curve, Brier score, bootstrap CIs |
| 12f-g | Methods | E | Model updating; how evaluation predictions were calculated | DONE (12g) / N/A (12f) | No model updating step performed; evaluation prediction method is in evaluate.py |
| 13 | Methods | D;E | Class imbalance handling | DONE | Oversampling arm (B_patient_split_os) implemented and compared in ab_test.py |
| 14 | Methods | D;E | Fairness approaches | NOT DONE | No fairness/subgroup-equity analysis performed (e.g. by age, sex, genotype) despite age/sex/genotype being in the Dec 11 label sheet |
| 15 | Methods | D | Model output and threshold justification | DONE (this session) | Youden's-J threshold added via scd_oct.calibration, explicitly flagged as NOT a locked clinical cutoff |
| 16 | Methods | D;E | Differences between development and evaluation data | DONE | README explicitly documents preprocessing differences between the two cohorts (calibration, edge-trim, feature sets) |
| 17 | Methods | D;E | Ethics approval / consent | DONE | Confirmed 2026-12-30: Ashley/Dr. Pinsky approve this reanalysis under the original study's IRB coverage. Still needs the exact protocol number/wording written up for a manuscript methods section, but the approval question itself is resolved |
| 18a-f | Open science | D;E | Funding, COI, protocol, registration, data/code availability | PARTIAL | Code is on GitHub (private repo + public talks deck); no funding/COI statement drafted; no pre-registration; patient data itself correctly NOT shared publicly |
| 19 | PPI | D;E | Patient/public involvement statement | NOT DONE | No patient/public involvement in this project's design |
| 20a-c | Results | D;E | Participant flow, characteristics, comparison of distributions across data sources | PARTIAL | Image/patient counts documented per cohort; no side-by-side predictor-distribution comparison table |
| 21 | Results | D;E | N participants / outcome events per analysis | DONE | Reported per-config in cv_metrics.csv / ab_summary.csv (n_patients, n_abnormal) |
| 22 | Results | D | Full model spec for reuse (formula/code/API, access restrictions) | PARTIAL | Code is the model spec (joblib-dumped models + feature lists); not packaged as a standalone reusable artifact; repo is private |
| 23a-b | Results | D;E | Performance with CIs (incl. subgroups), heterogeneity across clusters | DONE | Bootstrap 95% CIs throughout; per-cohort breakdown; no finer subgroup (age/sex/genotype) breakdown yet |
| 24 | Results | E | Model updating results | N/A | No model updating performed |
| 25 | Discussion | D;E | Overall interpretation, including fairness | PARTIAL | Interpretation is thorough (README, deck); fairness/equity interpretation not written since item 14 wasn't done |
| 26 | Discussion | D;E | Limitations, effect on bias/uncertainty/generalisability | DONE | README + deck + memory extensively document limitations (small n, grading granularity, calibration caveats, preprocessing mismatch) |
| 27a-c | Discussion | D | Data-quality handling in deployment; required user expertise; next research steps | PARTIAL | "Next steps" slide exists; formal deployment-readiness guidance not written |

## What this means in plain terms

**Solidly covered:** data pre-processing/QC, predictor definition, model
training protocol (grouped CV, nested tuning), class-imbalance handling,
performance reporting with confidence intervals, calibration (new this
session), differences between the two cohorts, and limitations.

**Real, not-yet-closed gaps, in priority order for anyone who wants to
publish this as a validation study:**
1. **No fairness/subgroup analysis** (item 14) -- age, sex, and genotype
   are already in Ashley's Dec 11 spreadsheet and unused for this.
2. **No sample-size justification** (item 10) -- would need to state
   plainly that this is a convenience sample, not a powered study.
3. ~~Ethics approval status unconfirmed~~ -- RESOLVED 2026-12-30:
   Ashley/Dr. Pinsky confirmed this reanalysis is approved under the
   original study's IRB coverage.
4. **No manuscript yet** (items 1, 2, 18c-d) -- this checklist is most
   useful once a manuscript is being drafted, to catch gaps before
   submission rather than after.

This is a living document -- update the Status column as each gap closes.
