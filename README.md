# eeg-seizure-loso

## Cross-Subject Generalisation of EEG Signals Using Adaptive Filtering for Epileptic Seizure Detection

**B.Tech Final Year Project: Department of Electronics and Communication Engineering, Delhi Technological University**
**Batch:** 2023-2027 | **Guide:** Dr. Sonal Singh

---

## What this repository is

A reproducible, leakage-controlled, DSP-first pipeline for **cross-subject EEG seizure detection** on the
[CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/), evaluated with strict
**leave-one-patient-out (LOSO)** cross-validation. It contains

- **Milestone 1:** a complete non-adapted baseline (preprocessing, windowing, 576 features, SVM and Random
  Forest, raw and per-patient standardised arms);
- **Milestone 2:** a causal, label-free **adaptive stage** (Kalman gain tracker, NLMS, RLS), a synthetic
  seizure-preservation screen, event-level scoring, statistics, a pre-specified confirmatory test on eight
  fresh patients, and a compute and latency study.

The dataset is **not** included (it is downloaded by `scripts/01_download_and_index.py`). Result tables and
report figures are committed under `results/`.

## Main findings (18 patients, 102 seizures)

| Question | Result |
|---|---|
| Does per-patient standardisation help over raw features? (5 patients) | Mean AUC SVM 0.773 -> 0.942, RF 0.891 -> 0.942; window-level false alarms fall about 4.5-fold |
| Which adaptive filter is best? | The Kalman gain tracker (q/r = 3e-5, frozen on the development patients). NLMS and RLS whitening filters lower Random Forest AUC |
| **Confirmatory test** (8 fresh patients, protocol fixed beforehand): Kalman minus standardised AUC | RF **-0.023** (95% interval -0.075 to +0.023, p = 0.55); SVM **-0.031** (-0.128 to +0.070, p = 0.64): **no evidence of a difference** |
| Same comparison over all 18 patients | RF -0.002, SVM -0.027 (not significant) |
| Event level, 18 patients, frozen post-processing | Kalman RF: 74 of 102 seizures, 6.6 false alarms per hour; standardised 72, 6.2; raw 67, 11.9 |
| Cost | Kalman stage: 5 operations per sample and channel, 40 bytes of state (the 931-tap band-pass in front of it costs 1,861 operations) |

**Supported conclusion: comparability, not superiority.** A causal, label-free gain tracker reaches accuracy
that cannot be distinguished from per-patient standardisation (which needs a ten-minute seizure-free
calibration segment). The confidence intervals are wide, the false-alarm rates are far above clinical use, and
the evaluated preprocessing is non-causal. See `docs/decisions.md` for every dated decision and
`docs/baseline_report.md` for the Milestone 1 baseline.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Python 3.13
pip install -r requirements.txt && pip install -e .
python -m pytest -q -m "not integration and not needs_data"   # about 480 unit tests, synthetic data only
python -m pytest -q -m integration                            # full chain on synthetic EDFs
ruff check src tests scripts tools
```

`make setup`, `make test`, `make lint` and `make integration` do the same. On Windows run `make` in Git Bash
or WSL, or run the Python commands directly.

## Reproducing the results

All commands are run from the repository root. `PATIENTS` below is the 18-patient list:
`chb01 chb02 chb03 chb04 chb05 chb06 chb07 chb08 chb09 chb10 chb11 chb16 chb17 chb18 chb19 chb20 chb22 chb23`.

```bash
# 1. download metadata and the cohort EDFs, build the annotation and file indexes
python scripts/01_download_and_index.py --patients <PATIENTS> --workers 2
# 2. preprocess (60 Hz notch, 0.5-45 Hz Kaiser FIR)
python scripts/02_preprocess.py --patients <PATIENTS> --workers 2
# 3. adaptive stage: the frozen primary setting (Kalman, q/r = 3e-5, block 1 s)
python scripts/02b_adaptive.py --method kalman --param q_over_r=3e-5 --param block_s=1.0 --param r=1.0 \
       --patients <PATIENTS> --workers 2
# 4. windows and features (raw, then Kalman)
python scripts/03_make_windows.py --patients <PATIENTS>
python scripts/04_extract_features.py --patients <PATIENTS>
python scripts/04_extract_features.py --patients <PATIENTS> --setting kalman_qr3e-05_blk1
# 5. nested LOSO, tagged so results are never overwritten (about 6.5 h on a laptop)
python scripts/05_run_baseline.py --tag all18
python scripts/05_run_baseline.py --setting kalman_qr3e-05_blk1 --arms raw --tag all18
# 6. analysis
python tools/fresh_cohort_report.py --suffix _all18                       # pre-specified primary test
python tools/event_report.py --arms raw_all18 subject_standardised_all18 adaptive_kalman_qr3e-05_blk1_all18 \
       --min-consecutive 3 --merge-gap-s 8 --refractory-s 0 --tag all18_pp_frozen
python tools/compare_arms.py --reference subject_standardised_all18 \
       --arms raw_all18 adaptive_kalman_qr3e-05_blk1_all18
python tools/check_label_shuffle.py --setting kalman_qr3e-05_blk1 --seeds 10 11 12   # leakage sanity gate
python tools/hardware_table.py                                                        # cost and latency
# 7. figures
python scripts/07_make_figures.py
```

The same steps as `make` targets: `make reproduce PATIENTS="chb01 ..."` (see the `Makefile`). A
**one-command check of the whole chain on synthetic data** needs no download: `make integration`.

The ten-patient comparison of the report (Section 5.8) was produced the same way on chb01-chb10 with the untagged arm names (`raw`, `subject_standardised`, `adaptive_kalman_qr3e-05_blk1`, ...); the runs restricted to the development patients carry the tag `dev5`. `results/tables/arm_comparison_10patient.csv` and `arm_comparison_all18.csv` hold the two comparisons.

## Pipeline

| Stage | Script | Output |
|---|---|---|
| Download, index | `01_download_and_index.py` | `data/interim/annotations.csv`, `file_index.csv` |
| Preprocess | `02_preprocess.py` | filtered float32 arrays (18 channels at 256 Hz) |
| Adaptive stage | `02b_adaptive.py` | `data/interim/preprocessed_adaptive/<setting>/` |
| Windows | `03_make_windows.py` | 4 s windows, 50% overlap, ictal only if fully inside a seizure |
| Features | `04_extract_features.py` | 32 features per channel, 576 per window (time, frequency, nonlinear, wavelet) |
| LOSO | `05_run_baseline.py` | `results/tables/per_patient_*.csv`, `results/predictions/*.parquet` |
| Report tables | `06_make_report.py` | `summary_all.csv` and per-patient figures |
| Figures | `07_make_figures.py` | `results/figures/report/*.png` |

Arms: **raw**; **subject_standardised** (each patient's own first 10 minutes of interictal windows are used for
z-scoring); **adaptive** (features from the adaptive stage). Classifiers: RBF SVM and Random Forest, each behind
`StandardScaler -> SelectKBest(k=100)` inside the pipeline, with nested patient-grouped hyperparameter tuning.

## Evaluation protocol and leakage controls

Eight rules (L1-L8) are enforced in code and tested: patient-level splits (chb21 is the same patient as chb01);
everything fitted inside training folds; no resampling of the held-out patient; patient-grouped inner CV; only
the patient's own calibration windows for standardisation; per-window features only; fixed seeds; and a
**label-shuffle sanity gate** (`tools/check_label_shuffle.py`). Calibration windows are excluded from scoring in
**every** arm so all arms are scored on identical windows and folds.

**Pre-specification.** `docs/decisions.md` is a dated log written before the results it affects wherever
possible. The fresh-cohort protocol (selection rule, frozen setting, arms, primary endpoint at level 0.025,
verdict wording) was fixed before any fresh patient was downloaded, and its analysis script
(`tools/fresh_cohort_report.py`) was tested on synthetic data first. Only that test is confirmatory.

## Repository layout

```
configs/config.yaml        all parameters (one adaptive: block; the frozen primary setting is the default)
src/eegpipe/               io, preprocessing, segmentation, features, models, adaptive, evaluation, utils
scripts/                   01-07: one entry point per stage (plus 02b for the adaptive stage)
tools/                     analysis and diagnostics (below)
tests/                     unit and integration tests on synthetic data
docs/                      decisions.md (decision log), adaptive_design.md, baseline_report.md, feature_catalog.md
notebooks/demo_alarms.ipynb  alarm timelines for a held-out patient (runs offline on saved predictions)
results/                   tables, predictions, report figures (committed); data/ is not
```

| Tool | Purpose |
|---|---|
| `fresh_cohort_report.py` | Pre-specified primary test on the fresh cohort |
| `compare_arms.py`, `per_patient_view.py` | Paired comparisons and patient x arm tables from saved results |
| `event_report.py` | Event-level metrics and post-processing from saved predictions |
| `check_label_shuffle.py` | L8 gate, for the raw, standardised or Kalman features |
| `screen_adaptive.py`, `pilot_stage_a.py` | Synthetic preservation screen and the cheap pilot on development patients |
| `hardware_table.py`, `benchmark_adaptive.py` | Operation counts, memory, latency budget and measured speed |
| `demo_alarms.py` | Alarm timeline figure for one patient |
| `export_report_tables.py` | Per-patient AUC and event tables for report appendices |
| `feature_direction.py`, `adaptive_ratio.py` | Diagnostics (chb06 analysis; filter convergence) |

## Limitations

- Eight fresh patients: wide intervals, so neither a modest gain nor a modest loss of the Kalman stage can be
  excluded. Differences between arms are driven by a few patients (chb06 behaves differently in every arm).
- Event-level false alarms are computed on capped seizure-free data (at most two hours per patient) and are
  research rates, far above any clinical use.
- Preprocessing is zero-phase (non-causal); a causal implementation adds 1.8 s of group delay.
- Label-shuffle gate: no inflation, but a small unexplained downward offset of the chance-level AUC in every
  arm (mean 0.45 over 30 draws).
- Five patients (chb12-chb15, chb24) were not used; one public dataset of paediatric recordings only.
- Not done (future work): feature-group and channel ablations, importances, quantisation, chb04 calibration
  study, deployment on hardware.

## Data and citation

Data: CHB-MIT Scalp EEG Database, PhysioNet (Shoeb, 2009; Goldberger et al., 2000). Please cite the original
sources when using the data. This repository contains code and derived result tables only.
