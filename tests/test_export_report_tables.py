"""Report-table export (synthetic tables only)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "export_report_tables", Path(__file__).resolve().parents[1] / "tools" / "export_report_tables.py"
)
ert = importlib.util.module_from_spec(_SPEC)
sys.modules["export_report_tables"] = ert
_SPEC.loader.exec_module(ert)

PATIENTS = ["chb01", "chb06", "chb11", "chb23"]
KAL = "adaptive_kalman_qr3e-05_blk1"


def _tables(suffix=""):
    rng = np.random.default_rng(0)
    out = {}
    for arm in ("raw", "subject_standardised", KAL):
        for model in ("rf", "svm"):
            out[(arm + suffix, model)] = pd.DataFrame(
                {"auc": rng.uniform(0.6, 0.99, len(PATIENTS))}, index=pd.Index(PATIENTS, name="patient"))
    return out


def test_auc_table_has_sets_columns_and_mean_row():
    table = ert.per_patient_auc_table(_tables("_all18"), "_all18")
    assert list(table["Patient"]) == PATIENTS + ["mean"]
    assert list(table["Set"][:4]) == ["development", "evaluation", "fresh", "fresh"]
    assert {"Raw RF", "Standardised SVM", "Kalman RF"} <= set(table.columns)
    assert table.loc[table["Patient"] == "mean", "Kalman RF"].iloc[0] == pytest.approx(
        table.loc[:3, "Kalman RF"].mean())


def test_missing_arm_is_explained():
    with pytest.raises(KeyError, match="no per-patient table"):
        ert.per_patient_auc_table(_tables(""), "_all18")


def test_event_table_formats_detected_false_alarms_and_latency():
    rows = []
    for patient in PATIENTS:
        for arm in ("raw", "subject_standardised", KAL):
            for model in ("rf", "svm"):
                rows.append({"patient": patient, "arm": arm, "model": model, "n_seizures": 3, "n_detected": 2,
                             "fa_per_hour_event": 1.25, "median_latency_s": 9.0 if model == "rf" else np.nan})
    table = ert.per_patient_event_table(pd.DataFrame(rows))
    assert list(table["Patient"]) == PATIENTS
    assert table.loc[0, "Kalman RF"] == "2/3, 1.2/h, 9 s" or table.loc[0, "Kalman RF"] == "2/3, 1.3/h, 9 s"
    assert table.loc[0, "Kalman SVM"].endswith("n/a")


def test_markdown_rendering():
    md = ert.to_markdown(pd.DataFrame({"a": [1.23456, 2.0], "b": ["x", "y"]}), decimals=2)
    assert md.splitlines()[0] == "| a | b |" and "| 1.23 | x |" in md


def test_cli_writes_files(tmp_path, monkeypatch):
    from eegpipe import config as cfg_module

    cfg = cfg_module.load_config()
    cfg["paths"] = {**cfg["paths"], "tables": str(tmp_path)}
    for (arm, model), table in _tables("_all18").items():
        table.reset_index().to_csv(tmp_path / f"per_patient_{arm}__{model}.csv", index=False)
    monkeypatch.setattr(ert, "load_config", lambda _path=None: cfg)
    assert ert.main(["--suffix", "_all18"]) == 0
    assert (tmp_path / "report_tables" / "per_patient_auc_all18.csv").exists()
    assert (tmp_path / "report_tables" / "per_patient_auc_all18.md").exists()
