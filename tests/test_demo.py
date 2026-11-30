"""Alarm timeline demo (synthetic predictions only)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eegpipe.evaluation import demo

FS, WIN, STEP = 256.0, 4.0, 2.0
ARMS = ["raw", "subject_standardised", "adaptive_kalman_qr3e-05_blk1"]


def _preds(seed: int = 0) -> dict[str, pd.DataFrame]:
    """One patient, two files; seizure in windows 40-59 of file A, none in file B."""
    rng = np.random.default_rng(seed)
    frames = {}
    for arm in ARMS:
        rows = []
        for file, n, seizure in (("chb99_01.edf", 120, range(40, 60)), ("chb99_02.edf", 80, range(0))):
            for i in range(n):
                ictal = int(i in seizure)
                score = float(np.clip(0.2 + 0.6 * ictal + rng.normal(0, 0.05), 0, 1))
                rows.append({"patient": "chb99", "case": "chb99", "file": file, "start_sample": int(i * STEP * FS),
                             "y_true": ictal, "y_score": score, "y_pred": int(score > 0.5), "arm": arm, "model": "rf"})
        frames[arm] = pd.DataFrame(rows)
    return frames


def test_pick_demo_file_prefers_the_file_with_ictal_windows():
    assert demo.pick_demo_file(_preds()["raw"], "chb99") == "chb99_01.edf"
    with pytest.raises(ValueError):
        demo.pick_demo_file(_preds()["raw"], "chb00")


def test_timeline_detects_the_seizure_and_writes_png(tmp_path):
    out, summary = demo.fig_alarm_timeline(_preds(), "chb99", "chb99_01.edf", "rf", tmp_path / "t" / "a.png",
                                           fs=FS, window_s=WIN, step_s=STEP)
    assert out.exists() and out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert list(summary["arm"]) == ARMS
    assert (summary["seizures"] == 1).all() and (summary["detected"] == 1).all()
    assert (summary["false_alarms"] == 0).all()


def test_postprocessing_can_be_overridden(tmp_path):
    preds = _preds()
    for table in preds.values():  # a single isolated positive window in the seizure-free file
        table.loc[(table["file"] == "chb99_02.edf") & (table["start_sample"] == int(30 * STEP * FS)), "y_pred"] = 1
    _, strict = demo.fig_alarm_timeline(preds, "chb99", "chb99_02.edf", "rf", tmp_path / "s.png",
                                        fs=FS, window_s=WIN, step_s=STEP)
    _, loose = demo.fig_alarm_timeline(preds, "chb99", "chb99_02.edf", "rf", tmp_path / "l.png",
                                       fs=FS, window_s=WIN, step_s=STEP, min_consecutive=1)
    assert (strict["false_alarms"] == 0).all() and (loose["false_alarms"] == 1).all()


def test_missing_window_and_missing_arm_are_explained(tmp_path):
    with pytest.raises(ValueError, match="no windows"):
        demo.fig_alarm_timeline(_preds(), "chb99", "nope.edf", "rf", tmp_path / "x.png", fs=FS, window_s=WIN, step_s=STEP)
    with pytest.raises(FileNotFoundError, match="known arms"):
        demo.load_arm_predictions(tmp_path, "raw", "rf")


def test_cli_runs_on_saved_predictions(tmp_path, monkeypatch):
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    for arm, table in _preds().items():
        table.to_parquet(pred_dir / f"{arm}__rf.parquet")
    spec = importlib.util.spec_from_file_location("demo_alarms", Path(__file__).resolve().parents[1] / "tools" / "demo_alarms.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["demo_alarms"] = module
    spec.loader.exec_module(module)
    from eegpipe import config as cfg_module
    cfg = cfg_module.load_config()
    cfg["paths"] = {**cfg["paths"], "predictions": str(pred_dir), "figures": str(tmp_path / "figs")}
    monkeypatch.setattr(module, "load_config", lambda _path=None: cfg)
    assert module.main(["--patient", "chb99"]) == 0
    assert (tmp_path / "figs" / "demo" / "alarms_chb99_rf.png").exists()
