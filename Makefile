# eeg-seizure-loso pipeline. On Windows run make in Git Bash/WSL, or run the python commands directly.
PYTHON ?= python

.PHONY: setup test lint download preprocess windows features baseline report all integration filter-plot \
	adaptive features-adaptive baseline-all baseline-adaptive fresh-test events compare figures hardware export-tables reproduce

setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

test:
	$(PYTHON) -m pytest -q -m "not integration and not needs_data"

lint:
	ruff check src tests scripts tools

download:
	$(PYTHON) scripts/01_download_and_index.py $(PAT)

preprocess:
	$(PYTHON) scripts/02_preprocess.py $(PAT)

windows:
	$(PYTHON) scripts/03_make_windows.py $(PAT)

features:
	$(PYTHON) scripts/04_extract_features.py $(PAT)

baseline:
	$(PYTHON) scripts/05_run_baseline.py

report:
	$(PYTHON) scripts/06_make_report.py

all: download preprocess windows features baseline report

integration:
	$(PYTHON) -m pytest -q -m integration

filter-plot:         # regenerate docs/figures/A_fir_response.png
	$(PYTHON) -m eegpipe.preprocessing.filters

# ---- Milestone 2 (adaptive stage and final analysis) ------------------------------------------
# Usage:  make reproduce PATIENTS="chb01 chb02 ... chb23"      (see README, "Reproducing the results")
PATIENTS ?=
PAT := $(if $(PATIENTS),--patients $(PATIENTS),)
SETTING ?= kalman_qr3e-05_blk1
TAG ?= all18
KALMAN := --method kalman --param q_over_r=3e-5 --param block_s=1.0 --param r=1.0
ARMS := raw_$(TAG) subject_standardised_$(TAG) adaptive_$(SETTING)_$(TAG)

adaptive:            # frozen primary setting
	$(PYTHON) scripts/02b_adaptive.py $(KALMAN) $(PAT)

features-adaptive:
	$(PYTHON) scripts/04_extract_features.py $(PAT) --setting $(SETTING)

baseline-all:        # raw and standardised arms, tagged so earlier tables are not overwritten
	$(PYTHON) scripts/05_run_baseline.py --tag $(TAG)

baseline-adaptive:
	$(PYTHON) scripts/05_run_baseline.py --setting $(SETTING) --arms raw --tag $(TAG)

fresh-test:          # pre-specified primary test (docs/decisions.md, 2026-11-26)
	$(PYTHON) tools/fresh_cohort_report.py --suffix _$(TAG)

events:              # event metrics with the frozen post-processing
	$(PYTHON) tools/event_report.py --arms $(ARMS) --min-consecutive 3 --merge-gap-s 8 --refractory-s 0 --tag $(TAG)_pp_frozen

compare:
	$(PYTHON) tools/compare_arms.py --reference subject_standardised_$(TAG) --arms raw_$(TAG) adaptive_$(SETTING)_$(TAG)

figures:
	$(PYTHON) scripts/07_make_figures.py

hardware:            # operation counts, memory, latency budget (time it on an idle machine)
	$(PYTHON) tools/hardware_table.py

export-tables:       # per-patient AUC and event tables for the report appendices
	$(PYTHON) tools/export_report_tables.py --suffix _$(TAG)

reproduce: download preprocess adaptive windows features features-adaptive baseline-all baseline-adaptive fresh-test events compare figures
