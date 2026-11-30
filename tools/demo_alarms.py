"""Alarm timeline demo for one held-out patient: raw vs standardised vs Kalman (roadmap 8.2).

Runs offline from the saved predictions. Examples (from the repo root):
    python tools/demo_alarms.py --patient chb04
    python tools/demo_alarms.py --patient chb11 --model svm --suffix _all18
"""

from __future__ import annotations

import argparse
from pathlib import Path

from eegpipe.config import load_config
from eegpipe.evaluation.demo import fig_alarm_timeline, load_arm_predictions, pick_demo_file

BASE_ARMS = ["raw", "subject_standardised", "adaptive_kalman_qr3e-05_blk1"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--model", choices=["rf", "svm"], default="rf")
    parser.add_argument("--suffix", type=str, default="", help="tag appended to arm names, e.g. _all18")
    parser.add_argument("--file", type=str, default=None, help="recording to show (default: most ictal windows)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    pred_dir = Path(cfg["paths"]["predictions"])
    arms = [arm + args.suffix for arm in BASE_ARMS]
    preds = {arm: load_arm_predictions(pred_dir, arm, args.model) for arm in arms}
    file = args.file or pick_demo_file(preds[arms[0]], args.patient)
    seg = cfg["segmentation"]
    window_s = float(seg["window_s"])
    out = Path(cfg["paths"]["figures"]) / "demo" / f"alarms_{args.patient}_{args.model}{args.suffix}.png"
    path, summary = fig_alarm_timeline(preds, args.patient, file, args.model, out,
                                       fs=float(cfg["dataset"]["fs"]), window_s=window_s,
                                       step_s=window_s * (1.0 - float(seg["overlap"])))
    print(summary.round(1).to_string(index=False))
    print(f"\nWrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
