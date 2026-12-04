# Baseline seizure-detection report (Milestone 1)

> **Status: final.** The numbers below are from the real five-patient run (chb01-chb05, nested LOSO, 20
> held-out evaluations) and match Section 5 of the project report. The earlier synthetic placeholder run
> that this file used to contain has been removed. Milestone 2 (adaptive filtering, ten and then eighteen
> patients) is documented in `docs/decisions.md`, `docs/adaptive_design.md` and the final report.

## 1. Method summary

Leave-one-subject-out (LOSO) evaluation of window-level seizure detection on the CHB-MIT scalp EEG cohort,
with two classifiers (RBF SVM, Random Forest) and two arms on **identical windows and folds**:

- **`raw`**: features as extracted.
- **`subject_standardised`**: each patient's own first ten minutes (n = 300) of interictal windows are used to
  z-score that patient's features; every patient uses its own statistics only. This is the stronger reference
  that any adaptive method has to beat.

Calibration windows of the held-out patient are excluded from scoring in **both** arms. Hyperparameters are
chosen by nested, patient-grouped cross-validation inside each training set (`GroupKFold`). Class imbalance is
handled by balanced class weights and training-only 5:1 subsampling; the held-out patient is scored at its
natural class balance. Features: 32 per channel x 18 channels = 576 per 4 s window (50% overlap).

The five patients give **83,819 scored windows, of which 1,033 are ictal (1.23%)**.

## 2. Results (mean +/- SD across the five held-out patients)

| Arm | Model | Sensitivity | Specificity | F1 | AUC | False alarms / hour |
|---|---|---|---|---|---|---|
| Raw | SVM | 0.48 +/- 0.26 | 0.79 +/- 0.22 | 0.15 +/- 0.21 | 0.773 +/- 0.203 | 378 +/- 390 |
| Raw | RF | 0.63 +/- 0.30 | 0.87 +/- 0.24 | 0.30 +/- 0.19 | 0.891 +/- 0.111 | 235 +/- 425 |
| Standardised | SVM | 0.62 +/- 0.27 | 0.95 +/- 0.04 | 0.28 +/- 0.13 | 0.942 +/- 0.049 | 83 +/- 67 |
| Standardised | RF | 0.76 +/- 0.30 | 0.97 +/- 0.03 | 0.44 +/- 0.25 | 0.942 +/- 0.099 | 52 +/- 51 |

Per-patient AUC (raw / standardised):

| Patient | Ictal / total windows | RF | SVM |
|---|---|---|---|
| chb01 | 305 / 22,113 | 0.909 / 0.957 | 0.729 / 0.933 |
| chb02 | 82 / 7,366 | 0.980 / 0.996 | 0.891 / 0.988 |
| chb03 | 192 / 15,996 | 0.983 / 0.990 | 0.951 / 0.931 |
| chb04 | 183 / 26,062 | 0.873 / 0.768 | 0.856 / 0.871 |
| chb05 | 271 / 12,282 | 0.712 / 0.998 | 0.440 / 0.988 |

## 3. Observations

- Per-patient standardisation raised the mean AUC (SVM 0.773 -> 0.942, RF 0.891 -> 0.942) and cut the
  window-level false-alarm rate about 4.5-fold, from 378 to 83 per hour (SVM) and from 235 to 52 (RF).
- The benefit is not uniform: chb04 is the exception for the Random Forest (0.873 raw, 0.768 standardised),
  and the raw SVM on chb05 is below chance (0.440), which the standardised arm repairs (0.988).
- Standard deviations are large (for example 0.203 for the raw SVM AUC), so five patients support only
  descriptive statements. The later ten- and eighteen-patient evaluations use paired tests and patient-level
  bootstrap intervals.

## 4. Limitations

- **Window-level rates are not clinical rates.** False alarms per hour are computed on windows; consecutive
  false windows would merge into fewer events. Event-level metrics are reported in Milestone 2.
- **Capped seizure-free data** (at most two hours per patient, except where the cohort policy says otherwise)
  makes the false-alarm estimate a research comparison, not a deployment figure.
- **Calibration windows are assumed seizure-free by construction.** They are the first ten minutes of
  labelled interictal windows before a patient's first seizure; this cannot rule out sub-clinical activity.
  In deployment the calibration period would have to be confirmed seizure-free by a human.
- **Five patients** is a small cohort; one individual (chb04) changes the Random Forest conclusion.

## 5. Regenerating the tables

```bash
python scripts/05_run_baseline.py --patients chb01 chb02 chb03 chb04 chb05 --tag dev5
python scripts/06_make_report.py
```

Before trusting any LOSO result, run the leakage review of the README: patient (not case) is used for all
grouping (L1), `tools/check_label_shuffle.py` lands near AUC 0.5 with no inflation (L8), and any nearly
perfect per-patient AUC is investigated as a possible bug. The label-shuffle results over 30 draws (no
inflation; a small unexplained downward offset) are reported in Section 4.5 of the project report.
