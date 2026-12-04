# Decision log

Short, dated record of design choices that the final report must state explicitly.

## 2026-11-14 · Hyperparameter tuning mode: nested (patient-grouped)

- **Decision:** keep `evaluation.tuning.mode: nested` for every reported result.
- **Meaning:** inside each LOSO fold, hyperparameters are chosen by `GridSearchCV` with
  `GroupKFold` over the *training* patients only (3 inner splits, scoring ROC-AUC), so the
  held-out patient never influences model selection (leakage rule L4).
- **Why not `fixed`:** Milestone 1 fold times were about 2–3 s (SVM) and 24–34 s (RF), so
  nested tuning stays affordable on the full cohort. `fixed` remains only a fast fallback
  for debugging, never for reported numbers.
- **Report:** state "nested, patient-grouped, 3 inner folds" in the methodology and check
  that the Milestone 1 numbers were produced with this mode before reusing them.

## 2026-11-15 · Adaptive stage design approved

- **Decision:** NLMS and RLS run as per-channel temporal predictors (output = prediction
  error); a Kalman log-amplitude gain tracker is the third method. State is kept per case
  and carried across files in time order, with a 60 s warm start. Settings are chosen on
  chb01-chb05 only and frozen before scoring chb06 onwards.
- **Details:** see docs/adaptive_design.md.

## 2026-11-17 · Treatment of chb06

- **Decision:** chb06 stays in every reported result. The primary comparison is also
  reported without chb06 as a sensitivity analysis.
- **Evidence:** within-patient direction agreement 0.376 vs 0.85-0.98 for others; its seizures
  barely move the strongest consensus features. This is a missing shared signature, not a
  baseline shift, so it is reported as a failure case of any cross-subject model.
- **Rule:** no patient is excluded or added after seeing adaptive-filter results.
- Kalman q/r pilot grid extended to 1e-5, 3e-5, 1e-4, 1e-3, 1e-2 after a synthetic burst test showed only q/r ≤ 1e-4 keeps at least half of a 30 s burst’s power contrast. (That criterion was later replaced; see 2026-11-21.)

## 2026-11-21 · Seizure-preservation criterion changed (design note section 5)

- **Change:** the synthetic screen passes a setting if it keeps at least 85% of the burst's
  feature separability (window features, 15/30/60 s bursts, spike-wave and rhythmic, 2x
  amplitude), instead of 50% of broadband power contrast.
- **Why:** on synthetic bursts, whitening filters (NLMS/RLS) lose broadband power contrast
  by design while the burst stays separable in features, so power contrast wrongly penalised
  them. Feature separability is closer to what the classifier uses. Power contrast is still
  reported as a diagnostic.
- **Scope:** the screen removes clearly destructive settings only; the real-data pilot on
  chb01-chb05 selects among the survivors.

## 2026-11-22 · Warm start and pilot staging

- Warm start stays 60 s: a 600 s warm start reduced the NLMS first-file output/input RMS
  ratio only from 0.088 to 0.076 (chb01) and 0.104 to 0.085 (chb21), and changed nothing later.
- NLMS (mu 0.005) shows a first-hour convergence transient (ratio 0.09-0.10 in the first
  file, 0.02-0.05 later); mu 0.02 reduces ratios 25-40% but keeps the pattern. RLS L8 lam
  0.9999 shows no first-file transient (ratio 0.008). Recorded as a risk for NLMS.
- Pilot runs in two stages on chb01-chb05: (A) cheap window features, M1/M2 for all screen
  survivors, no classifier; (B) full features + LOSO for the top 2-3 settings only.

## 2026-11-22 · Pilot stage A result and stage B candidates

- Stage A (chb01-05, cheap features): kalman q/r 3e-5 and 1e-4 pass the gate (M1 improved, M2 >=
  0.9 of raw). NLMS (L16 mu 0.02; L8 mu 0.005) and RLS (L8 lam 0.9999) fail the M2 floor (0.82,
  0.79, 0.75) but cut patient variance most (M1 ratio 0.61, 0.57, 0.40) and raise direction
  agreement (0.86, 0.89, 0.97). Whitening filters lose shape features (relative band powers,
  spectral entropy, Hjorth), not amplitude features.
- Stage B runs the two passing Kalman settings plus rls_L8_lam0.9999 as a documented waiver of
  the M2 floor (decided before any classifier result). NLMS is left out of stage B to save time.
- The M2 floor is a screening heuristic, not a statistical test. The cheap-feature diagnostics
  cannot rank an adaptive arm against per-patient standardisation; only LOSO results can.

## 2026-11-23 · Adaptive setting frozen; evaluation plan fixed before scoring chb06-chb10

- Dev results (chb01-05, nested LOSO, window AUC): kalman q/r 3e-5 SVM 0.977 / RF 0.989 vs
  standardised 0.942 / 0.942 vs raw 0.773 / 0.891; RLS L8 0.837 / 0.870. Milestone 1 numbers
  were reproduced exactly (nested tuning confirmed).
- FROZEN: kalman, block 1 s, q/r 3e-5, r 1, warm start 60 s, state per case. No further tuning.
- Primary evaluation: window AUC of adaptive_kalman_qr3e-05_blk1 vs subject_standardised on
  chb06-chb10 (LOSO over all 10 patients, nested tuning), RF and SVM reported separately.
- Secondary: raw as reference; event-level sensitivity/FA per hour/latency; the
  same comparison without chb06; the paired test on all 10 patients.
- NLMS L8 mu 0.005 will be run for completeness (all three methods reported) but cannot
  change the frozen choice.
- Controls before trusting the result: label-shuffle check on the Kalman features;
  event-level report.

## 2026-11-23 · Primary evaluation result (chb06-chb10), frozen kalman q/r 3e-5

- Primary endpoint (window AUC, Kalman vs subject_standardised, chb06-10): RF 0.867 vs 0.860
  (+0.007, 95% CI -0.033 to 0.070, Kalman better on 2/5); SVM 0.809 vs 0.763 (+0.047,
  CI -0.111 to 0.204, 2/5). No evidence of a difference.
- Without chb06 (4 patients): RF 0.939 vs 0.962 (-0.023, CI -0.036 to -0.006, Kalman better
  on 1/4); SVM 0.878 vs 0.884.
- The development advantage (chb01-05) did not replicate: expected selection effect.
- Event level (59 seizures): Kalman RF 48 detected / 20.9 FA/h; standardised RF 46 / 23.9;
  raw RF 49 / 36.1; Kalman SVM 53 / 57.6; standardised SVM 48 / 39.9; raw SVM 53 / 80.8.
- Report as: Kalman beats raw on dev patients and lowers false alarms vs raw, but does not
  beat per-patient standardisation on unseen patients. NLMS/RLS gave no gain. chb06 remains a
  failure case for every arm.
- chb01-chb10 are now all seen. Any further design change must be judged on patients not yet
  used (chb11 onwards).

## 2026-11-25 · NLMS and RLS 10-patient results (completeness arms)

- Nested LOSO on chb01-chb10, mean window AUC, SVM / RF: NLMS L8 mu 0.005 0.831 / 0.847
  (with standardisation 0.834 / 0.883); RLS L8 lam 0.9999 0.852 / 0.862 (with standardisation
  0.768 / 0.870). Both are below subject-standardised (0.832 / 0.910) for RF and none is better
  than the frozen Kalman arm (0.885 / 0.926).
- These arms were run for completeness and do not change the frozen choice (2026-11-23).
- Event-level metrics for the RLS and NLMS arms are not yet computed.

## 2026-11-26 · Fresh test cohort (chb11-chb24): protocol fixed before any result exists

- **Why:** chb01-chb10 are all "seen" (2026-11-23), so they cannot settle Kalman vs per-patient
  standardisation. chb11-chb24 have not been downloaded, indexed, filtered or scored. The date of
  this entry precedes all of that.
- **Cohort size (chosen to limit compute):** 8 new patients. With an exact two-sided Wilcoxon,
  the smallest reachable p is 0.0156 at n=7 and 0.0078 at n=8, so n<7 could never reach the
  pre-set 0.025. Eight leaves room for one mechanical failure.
- **Selection rule (metadata only, fixed now, no outcome used):** rank chb11-chb24 (chb21 is
  chb01, excluded) by number of seizure-bearing files in RECORDS-WITH-SEIZURES, fewest first,
  ties by patient number. Selected: chb11, chb17, chb19, chb22, chb23 (3 files each), chb16,
  chb18, chb20 (6 each). If a selected patient fails the existing cohort rules in
  `configs/config.yaml` (18 channels readable by name, usable seizure file, 10 min calibration
  before the first seizure), it is replaced by the next in this order: chb14, chb13, chb24,
  chb12, chb15. The reason is logged. No patient is added or dropped after any model output
  exists for it.
- **Limitation to state in the report:** the subset favours patients with few seizures, so it
  is a smaller and less varied test than the full cohort; per-patient AUCs are noisier. The
  remaining patients (chb12-15, chb24) are listed as untested.
- **Frozen, unchanged:** Kalman q/r 3e-5, block 1 s, r 1, warm start 60 s, state per case;
  preprocessing, windows, 576 features, classifier grids, 5:1 sampling, 2 h seizure-free cap,
  10 min calibration. No retuning on the new patients.
- **Arms:** raw, subject_standardised, adaptive_kalman_qr3e-05_blk1 (primary comparison).
  Exploratory only: Kalman + standardised. RLS and NLMS are not rerun (no gain on chb01-10).
- **Training/evaluation:** nested, patient-grouped LOSO over all patients (chb01-chb10 plus the
  8 new ones). The 10-patient LOSO already reported stays in the report as the earlier analysis;
  the all-patient LOSO is the final one, and any difference between the two is stated.
- **Primary test:** window-level AUC, Kalman minus standardised, on the new patients only,
  RF and SVM separately; exact Wilcoxon across patients plus bootstrap CI resampling patients.
  Two primary tests, so the pre-set significance level is 0.025 each. Anything else is secondary.
- **Secondary:** raw as reference; event level (59 seizures before, more now); the same
  comparison without chb06 and pooled over all patients; per-patient pattern (chb04-type
  gains vs chb07/08/10-type losses); label-shuffle check on the new Kalman features.
- **Order of work:** (1) event post-processing settings chosen on chb01-chb05 and frozen
  (min_consecutive, merge gap, refractory); (2) download, index, preprocess, filter, features
  for chb11+; (3) LOSO; (4) analysis. No step is repeated because of how a result looks.
- **Change control:** a bug that affects chb11+ is fixed and all arms are rerun together, with
  a dated entry saying what changed and why.
- **How the outcome will be reported:** whichever way it goes. No difference on the new
  patients is a valid result and will be stated as such.

## 2026-11-26 · Event post-processing frozen (chosen on chb01-chb05 only)

- **Rule, fixed before the sweep was run:** one common setting for all arms and both models;
  minimise mean event-level false alarms per hour (pooled over raw, subject_standardised and
  Kalman q/r 3e-5, RF and SVM) subject to keeping at least 85% of the seizures the unsmoothed
  setting detects; ties go to the simpler setting (smaller min_consecutive, refractory, gap).
- **Data:** held-out predictions of chb01-chb05 from the 10-patient nested LOSO (not the
  `*_dev5` runs, which train on only 4 patients and are less like the final regime). 30 seizures
  per arm/model cell, 180 pooled.
- **Grid:** min_consecutive {1,2,3,4,6} x merge gap {default, 8, 30 s} x refractory {0, 60, 300 s}.
- **FROZEN:** min_consecutive 3, merge gap 8 s, refractory 0 s. Pooled: 150 of 180 detected
  (unsmoothed 166), mean FA/h 10.5 (unsmoothed 37.4), median latency 10.5 s (unsmoothed 4 s).
  In every arm/model cell FA/h fell 3-4x and detections fell by 1-4 of 30.
- **Cost, to be stated in the report:** latency rises from about 4 s to about 10 s.
- Applied unchanged to chb06-chb10 and to the chb11+ cohort. The unsmoothed (1, default, 0)
  numbers stay in the report as the raw event-level result.

## 2026-11-26 · Event-level results with frozen post-processing (secondary result, user-run)

- Setting: min_consecutive 3, merge gap 8 s, refractory 0 (see entry above). Source:
  `results/tables/event_per_patient_pp_frozen.csv`, run by the user on 2026-11-26.
- **All 10 patients (59 seizures)**, detected / mean FA per hour / median latency:
  Kalman RF 43 / 4.9 / 12 s, SVM 46 / 13.8 / 11 s; standardised RF 45 / 7.8 / 11 s, SVM 41 / 11.1 /
  10 s; raw RF 43 / 12.6 / 14 s, SVM 47 / 26.3 / 10 s; RLS RF 32 / 9.3, SVM 43 / 17.4;
  NLMS RF 30 / 6.0 / 25 s, SVM 45 / 21.6.
- **Evaluation patients chb06-chb10 (29 seizures):** Kalman RF 16 / 5.5, SVM 19 / 17.1;
  standardised RF 18 / 3.4, SVM 15 / 5.6; raw RF 23 / 20.7, SVM 24 / 37.7; RLS RF 17 / 12.9,
  SVM 24 / 24.7; NLMS RF 18 / 8.6, SVM 22 / 27.0.
- **Reading (descriptive, no test run):** Kalman lowers false alarms about 4x against raw but does
  not beat per-patient standardisation on the evaluation patients (RF: fewer detections and more
  false alarms; SVM: more detections at about 3x the false alarms). The chb01-05 false-alarm
  advantage of Kalman over standardisation (RF 4.2 vs 12.2 per hour) did not replicate on chb06-10,
  consistent with the selection effect already noted on 2026-11-23.
- The earlier unsmoothed event table (2026-11-23) stays in the report as the unprocessed result.
- Event-level conclusions remain provisional until the chb11+ cohort is scored.

## 2026-11-26 · Config clean-up: one adaptive block, defaults match the frozen primary

- `configs/config.yaml` held four concatenated `adaptive:` blocks (duplicate keys; the YAML loader
  silently kept the last). The effective Kalman default was q/r 1e-4, not the frozen 3e-5, so a run
  of `02b_adaptive.py --method kalman` without an explicit `--param` would have produced a
  different setting.
- **Change:** a single `adaptive:` block with `method: kalman` and `kalman.q_over_r: 3e-5` (block 1 s,
  r 1, warm start 60 s). NLMS and RLS defaults are unchanged. No design decision changes: this only
  aligns the file with the 2026-11-23 freeze. Existing result files carry the full setting in their
  names, so none depends on these defaults.
- The full unit suite (457 tests) passes with the new file.

## 2026-11-26 · New cohort indexed: all eight selected patients passed, no replacement used

- A first run of `01_download_and_index.py` was interrupted by a network failure. Seven EDF
  downloads failed (reason `download_failed`) and the run excluded chb23 for "no usable seizure
  file". A failed download is not one of the cohort rules fixed on this date, so it does not trigger
  the replacement order. The command was rerun and all seven files downloaded.
- **Final cohort (rerun, 20:24 local):** chb11, chb16, chb17, chb18, chb19, chb20, chb22, chb23;
  50 files, 57.21 h, 33 seizure-bearing files, about 3.8 GB of preprocessed cache. No file failed
  the channel check. None of the replacement patients (chb14, 13, 24, 12, 15) is used.
- No model output exists for any of these patients.

## 2026-11-27 · Fresh-cohort analysis script fixed before the 18-patient LOSO is scored

- `tools/fresh_cohort_report.py` (with `tests/test_fresh_cohort_report.py`) implements the primary
  test exactly as fixed on 2026-11-26: Kalman minus standardised window AUC on chb11, 16, 17, 18, 19,
  20, 22, 23; RF and SVM separately; exact two-sided Wilcoxon across patients; 10,000-resample
  patient bootstrap; level 0.025 each. Secondary rows: Kalman vs raw and raw vs standardised.
- **Verdict rule (fixed here):** if the smallest attainable p at the observed number of non-zero
  pairs exceeds 0.025, the test is reported as unable to reach significance; otherwise p < 0.025
  gives a directional "significant" statement and anything else "no evidence of a difference".
- The 18-patient LOSO is to be run with a tag (e.g. `--tag all18`) so the existing ten-patient
  tables are not overwritten; the script takes the tag as `--suffix`.
- Check on seen data: run on chb06-chb10 it reproduces the `compare_arms` evaluation rows (RF +0.007,
  p 0.812; SVM +0.047, p 0.812).
- Per-patient reading of those seen data: the Kalman AUC advantage on chb06-chb10 comes from chb06
  (+0.129 RF, +0.256 SVM) and, for the SVM, chb09 (+0.264); it is negative on chb07, chb08 and
  chb10 for both classifiers. This is stated in advance so that the fresh-cohort result is read
  against it.

## 2026-11-27 · Fresh cohort processed; one data property noted before any model output

- Preprocessing (50 of 50 files), the Kalman filter at the frozen setting (`kalman_qr3e-05_blk1`, 50 of
  50 files), windowing and raw and Kalman features all completed without failures.
- **Windows:** 102,797 in total, 1,264 ictal (fraction 0.0123). Per patient (windows / ictal): chb11
  10,414 / 399; chb16 14,366 / 29; chb17 9,000 / 143; chb18 13,713 / 148; chb19 8,858 / 113; chb20
  15,069 / 135; chb22 8,983 / 96; chb23 22,394 / 201.
- **Observation:** chb16 has 10 annotated seizures but only 29 ictal windows (0.2%). A window counts
  as ictal only if it lies fully inside a seizure, so very short seizures give few or no ictal windows,
  and event-level detection under the frozen post-processing (three consecutive windows, a span of
  8 s) may be close to impossible for them.
- **Decision (made before any model output exists):** chb16 stays in the cohort, as the cohort rule
  requires. Its per-patient AUC rests on 29 ictal windows and its event-level result may be
  uninformative; both are stated as limitations in the report. A sensitivity analysis without chb16
  is reported next to the primary test, and the primary test itself is not changed.

## 2026-11-27 · Fresh-cohort primary result (test fixed on 2026-11-26)

- **Primary (Kalman minus standardised window AUC, chb11, 16, 17, 18, 19, 20, 22, 23; exact Wilcoxon,
  patient bootstrap, level 0.025):** RF -0.023 (95% CI -0.075 to +0.023, p 0.547, Kalman better in
  4 of 8); SVM -0.031 (-0.128 to +0.070, p 0.641, better in 3 of 8). Smallest attainable p was 0.008.
  Verdict by the fixed rule: **no evidence of a difference** for either classifier.
- **Sensitivity without chb16 (7 patients):** RF -0.014 (p 0.938), SVM 0.000 (p 1.0): same verdict.
- **Per-patient AUC difference (RF / SVM):** chb11 -0.164 / -0.196; chb16 -0.090 / -0.250; chb17
  -0.048 / -0.101; chb18 +0.070 / +0.226; chb19 +0.005 / -0.003; chb20 +0.042 / +0.051; chb22
  +0.004 / +0.039; chb23 -0.007 / -0.014.
- **Secondary (8 patients):** Kalman vs raw RF -0.006 (p 0.945), SVM -0.037 (p 0.641); raw vs
  standardised RF -0.017 (p 0.383), SVM +0.006 (p 0.742). None significant.
- **All 18 patients, Kalman minus standardised (exploratory, same tables):** RF -0.002 (-0.037 to
  +0.036, p 0.671); SVM -0.027 (-0.089 to +0.031, p 0.495). Without chb06 (17 patients): RF -0.013
  (p 0.378), SVM -0.037 (p 0.329). In these tables `compare_arms` labels every patient outside
  chb01-05 as "eval" (13 patients: chb06-10 and the eight fresh patients); this is not the original
  evaluation set and must not be described as such in the report.
- **Event level, 18 patients (102 seizures), frozen post-processing, detected / mean FA per hour /
  median latency:** Kalman RF 74 / 6.6 / 9 s, SVM 80 / 14.2 / 9 s; standardised RF 72 / 6.2 / 13 s,
  SVM 68 / 7.6 / 10 s; raw RF 67 / 11.9 / 14 s, SVM 78 / 18.2 / 8 s.
- **Reading:** the confirmatory test does not support the hypothesis that the Kalman stage improves
  on per-patient standardisation on unseen patients. With eight patients the intervals are wide, so
  neither a modest gain nor a loss of the size seen can be excluded. The claim made in the report is
  therefore comparability without calibration, not superiority.

## 2026-11-27 · Label-shuffle on the 18-patient Kalman features: two draws far below 0.5

- Run: `check_label_shuffle.py --setting kalman_qr3e-05_blk1 --seeds 10 11 12` (three held-out patients
  per draw). AUC: SVM 0.394 / 0.243 / 0.445, RF 0.398 / 0.302 / 0.493. Seed 11 (held-out chb03, chb19,
  chb22) gave SVM 0.243 and RF 0.302 and the tool flagged both.
- **All 18 draws so far** (development run on raw and Kalman, plus these): range 0.24-0.61, mean 0.447,
  none above 0.61; 15 of 18 inside the pre-set band, the 3 outside all far below chance; 13 of 18
  below 0.5 (two-sided sign test p 0.096).
- **Interpretation, fixed before further runs:** leakage would raise the AUC above 0.5, and no draw
  does. The downward tendency is weak and is not explained. A hypothesis, not a finding: a model
  trained on shuffled labels is arbitrary, and because seizure windows are extreme in
  amplitude-related features, an arbitrary direction can score far from 0.5 on a few held-out
  patients in either direction.
- **Control to run (background):** the same seeds on raw features, `check_label_shuffle.py --seeds 10
  11 12`. If the same held-out patients score low on raw features, the effect belongs to those
  patients and to shuffled-label models, not to the Kalman features. All draws are reported.

## 2026-11-27 · Event-level results on the fresh patients alone (secondary, descriptive)

- Frozen post-processing (3 windows, 8 s merge, no refractory period), chb11, 16, 17, 18, 19, 20, 22,
  23, 43 seizures; detected / mean FA per hour / median latency: Kalman RF 29 / 7.8 / 8 s, SVM 30 /
  11.9 / 9 s; standardised RF 27 / 7.2 / 18 s, SVM 24 / 9.3 / 10 s; raw RF 21 / 1.7 / 16.5 s, SVM 24 /
  6.0 / 17 s.
- Kalman detects the most seizures and alarms earliest (median 8 s is the structural minimum for
  three consecutive windows); raw features raise the fewest alarms but detect the fewest seizures.
  No test was run; the differences are two to six seizures out of 43 and do not change the verdict
  of the primary window-level test (no evidence of a difference).

## 2026-11-28 · Raw-feature control for the label-shuffle check; a small downward offset is confirmed

- Run: `check_label_shuffle.py --seeds 10 11 12` on raw features, the same held-out patients as the Kalman
  run (seed 10: chb05, chb22, chb17; seed 11: chb03, chb19, chb22; seed 12: chb05, chb10, chb23).
  AUC: SVM 0.324 (flagged) / 0.461 / 0.419; RF 0.485 / 0.530 / 0.500.
- **The hypothesis written on 2026-11-27 is not supported:** the very low seed-11 values of the Kalman
  features (SVM 0.243, RF 0.302) were not reproduced with raw features (0.461, 0.530), so they do not
  belong to those held-out patients alone.
- **All 24 draws (12 raw, 12 Kalman):** mean 0.449, SD 0.09, range 0.24-0.61, none above 0.61; 4 outside
  the 0.35-0.65 band, all below; 17 of 23 below 0.5 (one tie), two-sided sign test p 0.035 (optimistic,
  because draws share patients). Raw features: mean 0.474, 7 of 12 below 0.5; Kalman features: mean
  0.423, 10 of 12 below. The difference between the two feature sets was not tested (12 draws each).
- **Interpretation:** no draw is inflated, so there is no sign of leakage. A small downward offset of
  the chance-level AUC (about 0.05) exists in this pipeline for both feature sets and is not
  explained; it is larger with the Kalman features. It can matter for the primary conclusion only if it
  differs between the Kalman and the standardised arm by an amount comparable to the confidence
  interval of the primary test (RF -0.075 to +0.023).
- **Check added:** `check_label_shuffle.py --arm subject_standardised` (default unchanged). To run on
  seeds 10-12 for the same-draw comparison. **Reading rule, fixed before the run:** if the standardised
  arm's mean null AUC on these seeds lies within 0.05 of the Kalman value (0.379), no arm-specific
  offset is claimed; if it is higher by more than 0.05, the report states a possible bias against the
  Kalman arm of that size. The primary result is reported unchanged in either case.

## 2026-11-29 · The first standardised-arm label-shuffle run was invalid; the check is fixed and rerun

- **What happened:** `check_label_shuffle.py --arm subject_standardised --seeds 10 11 12` returned
  SVM 0.324 / 0.461 / 0.419 and RF 0.485 / 0.530 / 0.500, identical to three decimals to the raw-feature run
  of the same seeds. Cause: `run_loso` only uses `arm` as a label for its output tables, and the new
  `--arm` option passed the label without applying the arm's normalisation, so the "standardised" run was
  the raw run under another name. It says nothing about the standardised arm and must not be quoted.
- **By-product:** identical numbers for identical seeds confirm that the check is deterministic.
- **Fix:** for any arm other than raw, `label_shuffle_check` now passes the features through
  `apply_arm` (calibration windows marked and excluded, per-patient standardisation) before `run_loso`;
  the raw default is unchanged. A new flag `--exclude-calibration` applies the same marking to the raw
  arm so that two arms can be compared on identical scored windows. A regression test checks that the
  features really change with the arm.
- **Clean-up:** the six rows with `arm = subject_standardised` that this run appended to
  `results/tables/label_shuffle.csv` are removed before the rerun.
- **Reading rule of 2026-11-28 stands.** One caveat is added: the standardised arm now excludes the
  calibration windows (the first 300 interictal windows) from scoring, whereas the earlier raw and
  Kalman draws scored all windows, so the comparison is approximate; the margin of 0.05 is read with
  that in mind.

## 2026-11-30 · Standardised-arm label-shuffle result and the reading rule applied

- Valid rerun (`--arm subject_standardised --seeds 10 11 12`; the standardised features differ from the raw
  ones, as they must): SVM 0.400 / 0.458 / 0.435, RF 0.423 / 0.589 / 0.456; mean 0.460. All within the
  0.35-0.65 band. The log has 24 + 6 rows and no duplicates.
- **Same seeds 10-12, mean null AUC:** raw 0.453, Kalman 0.379, standardised 0.460.
- **Reading rule of 2026-11-28 applied:** the standardised mean is 0.081 above the Kalman mean, i.e. more than
  0.05, so a possible bias against the Kalman arm of that size is stated in the report.
- **Detail that goes with it:** the whole gap comes from seed 11 (held-out chb03, chb19, chb22), where the
  Kalman features gave 0.243 (SVM) and 0.302 (RF) against 0.458 / 0.589 for standardised and 0.461 / 0.530
  for raw features. In the other four draws the arms differ by -0.037 to +0.025, and without seed 11 the
  means are raw 0.432, Kalman 0.432, standardised 0.428. On chb03, chb19 and chb22 the real-label AUC
  differences between Kalman and standardised are within 0.04 of zero (chb19 +0.005 RF / -0.003 SVM, chb22
  +0.004 / +0.039), so the real data give no sign of a disadvantage on those patients.
- **All 30 draws:** mean 0.451, SD 0.085, range 0.24-0.61, none above 0.61; 4 outside the band, all below
  0.5; 22 of 29 below 0.5 (one tie), two-sided sign test p 0.008 (optimistic, because draws share patients).
  By arm: raw 0.474 (12 draws), Kalman 0.423 (12), standardised 0.460 (6). The downward offset is present in
  all three arms; its cause is unknown. Caveat: the standardised arm excludes its calibration windows from
  scoring, whereas the raw and Kalman draws scored all windows.
- **Conclusion for the report:** no inflation (no sign of leakage); a small unexplained downward offset of the
  chance-level AUC in every arm; a possible bias against the Kalman arm of up to about 0.08, caused by a
  single draw. The primary result is reported unchanged.
