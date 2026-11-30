"""Verdict rule and paired comparison of tools/fresh_cohort_report.py (synthetic tables only)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "fresh_cohort_report", Path(__file__).resolve().parents[1] / "tools" / "fresh_cohort_report.py"
)
fcr = importlib.util.module_from_spec(_SPEC)
sys.modules["fresh_cohort_report"] = fcr
_SPEC.loader.exec_module(fcr)

OLD = [f"chb{i:02d}" for i in range(1, 11)]


def _tables(kalman_gain: float, n_new: int = 8, suffix: str = "", noise: float = 0.01):
    """Tables for the three arms with a known Kalman gain over the standardised arm."""
    rng = np.random.default_rng(0)
    patients = OLD + fcr.FRESH_PATIENTS[:n_new]
    base = rng.uniform(0.6, 0.9, len(patients))
    tables = {}
    for model in ("rf", "svm"):
        gains = {fcr.BASE_REFERENCE: 0.0, fcr.BASE_PRIMARY: kalman_gain, fcr.BASE_RAW: -0.02}
        for arm, gain in gains.items():
            auc = base + gain + rng.normal(0, noise, len(patients)) * (gain != 0.0 or arm == fcr.BASE_PRIMARY)
            tables[(arm + suffix, model)] = pd.DataFrame({"patient": patients, "auc": auc}).set_index("patient")
    return tables


def test_verdict_rule():
    assert "cannot reach" in fcr.verdict(0.03, n_nonzero=6, mean_diff=0.1)  # smallest p at n=6 is 0.031
    assert fcr.verdict(0.0078, 8, 0.1) == "arm higher than reference (significant)"
    assert fcr.verdict(0.0078, 8, -0.1) == "reference higher than arm (significant)"
    assert fcr.verdict(0.4, 8, 0.02) == "no evidence of a difference"


def test_consistent_gain_is_significant_on_eight_patients():
    report, per_patient = fcr.build_report(_tables(0.05), fcr.FRESH_PATIENTS, n_boot=500)
    primary = report[report["role"] == "primary"]
    assert set(primary["model"]) == {"rf", "svm"}
    assert (primary["n_patients"] == 8).all() and (primary["n_arm_greater"] == 8).all()
    assert (primary["p_value"] < fcr.ALPHA_PRIMARY).all()  # exact p = 2 / 2**8 = 0.0078
    assert (primary["mean_diff"] > 0.04).all()
    assert list(per_patient["patient"]) == fcr.FRESH_PATIENTS


def test_only_the_fresh_patients_are_used():
    tables = _tables(0.0)
    for table in tables.values():  # make the seen patients wildly different: they must not leak in
        table.loc[OLD, "auc"] = 0.1
    report, _ = fcr.build_report(tables, fcr.FRESH_PATIENTS, n_boot=200)
    assert (report["n_patients"] == 8).all()
    assert (report.loc[report["role"] == "primary", "mean_reference"] > 0.5).all()


def test_six_patients_cannot_reach_the_level():
    report, _ = fcr.build_report(_tables(0.05, n_new=6), fcr.FRESH_PATIENTS[:6], n_boot=200)
    primary = report[report["role"] == "primary"]
    assert (primary["min_possible_p"] > fcr.ALPHA_PRIMARY).all()
    assert primary["verdict"].str.contains("cannot reach").all()


def test_no_difference_gives_no_evidence():
    tables = _tables(0.0, noise=0.05)
    report, _ = fcr.build_report(tables, fcr.FRESH_PATIENTS, n_boot=200)
    primary = report[report["role"] == "primary"]
    assert not primary["verdict"].str.contains("significant").any()


def test_suffix_selects_tagged_arms_and_missing_arm_is_explained():
    tables = _tables(0.05, suffix="_all18")
    report, _ = fcr.build_report(tables, fcr.FRESH_PATIENTS, suffix="_all18", n_boot=200)
    assert report["arm"].str.endswith("_all18").all()
    with pytest.raises(KeyError, match="Known arms"):
        fcr.build_report(tables, fcr.FRESH_PATIENTS, suffix="", n_boot=200)


def test_missing_patient_is_reported():
    tables = _tables(0.05, n_new=6)
    with pytest.raises(KeyError, match="chb22|chb23"):
        fcr.build_report(tables, fcr.FRESH_PATIENTS, n_boot=200)


def test_cli_writes_files_named_by_label(tmp_path, monkeypatch):
    from eegpipe import config as cfg_module

    cfg = cfg_module.load_config()
    cfg["paths"] = {**cfg["paths"], "tables": str(tmp_path)}
    suffix = "_all18"
    for (arm, model), table in _tables(0.05, suffix=suffix).items():
        table.reset_index().to_csv(tmp_path / f"per_patient_{arm}__{model}.csv", index=False)
    monkeypatch.setattr(fcr, "load_config", lambda _path=None: cfg)
    assert fcr.main(["--suffix", suffix, "--n-boot", "200"]) == 0
    assert (tmp_path / "fresh_cohort_primary_all18.csv").exists()
    patients = [p for p in fcr.FRESH_PATIENTS if p != "chb16"]
    assert fcr.main(["--suffix", suffix, "--label", "all18_no_chb16", "--patients", *patients, "--n-boot", "200"]) == 0
    first = pd.read_csv(tmp_path / "fresh_cohort_primary_all18.csv")
    second = pd.read_csv(tmp_path / "fresh_cohort_primary_all18_no_chb16.csv")
    assert (first.loc[first["role"] == "primary", "n_patients"] == 8).all()
    assert (second.loc[second["role"] == "primary", "n_patients"] == 7).all()
