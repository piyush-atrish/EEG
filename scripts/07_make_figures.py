"""Regenerate every report figure from the saved result tables (chunk 8.1).

Reads results/tables and results/logs, writes PNGs to results/figures/report/. A figure whose input
tables do not exist yet is skipped with a message, so the script can be run at any stage.

Usage (from the repo root):
    python scripts/07_make_figures.py
    python scripts/07_make_figures.py --out-dir results/figures/report --dev-arms raw_dev5 ...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from eegpipe.config import load_config
from eegpipe.evaluation import figures as fg
from eegpipe.evaluation.compare import load_per_patient_tables
from eegpipe.utils.logging_utils import get_logger

DEV_ARMS = ["raw_dev5", "subject_standardised_dev5", "adaptive_kalman_qr3e-05_blk1_dev5",
            "adaptive_rls_L8_lam0.9999_dev5"]
PRIMARY_ARM = "adaptive_kalman_qr3e-05_blk1"
EVAL_ARMS = ["raw", "subject_standardised", "adaptive_kalman_qr3e-05_blk1",
             "adaptive_rls_L8_lam0.9999", "adaptive_nlms_L8_mu0.005"]  # arms without results are skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--dev-arms", nargs="+", default=DEV_ARMS)
    parser.add_argument("--eval-arms", nargs="+", default=EVAL_ARMS)
    parser.add_argument("--diff-tags", nargs="+", default=["", "_all18"],
                        help="arm-name suffixes for the per-patient difference figure (one figure per tag found)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    logger = get_logger("07_make_figures")
    tables = Path(cfg["paths"]["tables"])
    logs = Path(cfg["paths"]["logs"])
    out_dir = Path(args.out_dir) if args.out_dir else Path(cfg["paths"]["figures"]) / "report"

    def read(path: Path, **kw) -> pd.DataFrame | None:
        if not path.exists():
            logger.warning("Missing %s", path)
            return None
        return pd.read_csv(path, **kw)

    per_patient = load_per_patient_tables(tables)
    jobs = []
    screen = read(tables / "adaptive_screen_summary.csv")
    if screen is not None:
        jobs.append(("fig_screen", lambda: fg.fig_screen(screen, out_dir / "screen.png")))
    status = read(logs / "adaptive_status.csv")
    if status is not None:
        jobs.append(("fig_convergence", lambda: fg.fig_convergence(status, out_dir / "convergence.png")))
    stage_a = read(tables / "pilot_stage_a.csv")
    if stage_a is not None:
        by_feature = read(tables / "pilot_stage_a_by_feature.csv", index_col=0)
        jobs.append(("fig_stage_a", lambda: fg.fig_stage_a(stage_a, by_feature, out_dir / "stage_a.png")))
    for name, arms, label in (("dev5_auc", args.dev_arms, "Development patients (chb01-05)"),
                              ("eval10_auc", args.eval_arms, "All 10 patients (nested LOSO)")):
        present = [a for a in arms if any(a == key[0] for key in per_patient)]
        if present:
            jobs.append((f"fig_per_patient_{name}", lambda p=present, n=name, t=label:
                         fg.fig_per_patient_auc(per_patient, p, out_dir / f"{n}.png", t)))
    fresh_arms = [f"{a}_all18" for a in ("raw", "subject_standardised", PRIMARY_ARM)]
    if all(any(a == key[0] for key in per_patient) for a in fresh_arms):
        jobs.append(("fig_per_patient_fresh", lambda: fg.fig_per_patient_auc(
            per_patient, fresh_arms, out_dir / "fresh_auc.png",
            "Fresh test cohort (nested LOSO over 18 patients)", patients=fg.FRESH_PATIENTS)))
    # The 10-patient and the 18-patient comparisons are saved under different names so one never
    # overwrites the other (copy arm_comparison.csv after each compare_arms run).
    ten = read(tables / "arm_comparison_10patient.csv")
    if ten is None:
        ten = read(tables / "arm_comparison.csv")
    if ten is not None:
        jobs.append(("fig_forest", lambda: fg.fig_forest(ten, out_dir / "forest_auc.png",
                                                         subsets=("all", "dev", "eval"))))
    all18 = read(tables / "arm_comparison_all18.csv")
    if all18 is not None:
        jobs.append(("fig_forest_all18", lambda: fg.fig_forest(
            all18, out_dir / "forest_auc_all18.png", subsets=("all", "dev", "eval"),
            subset_names={"eval": "non-dev"})))
    for tag in args.diff_tags:
        arm, ref = f"{PRIMARY_ARM}{tag}", f"subject_standardised{tag}"
        if any(key[0] == arm for key in per_patient) and any(key[0] == ref for key in per_patient):
            name = f"patient_diff{tag}.png"
            jobs.append((f"fig_patient_differences{tag}", lambda a=arm, r=ref, n=name:
                         fg.fig_patient_differences(per_patient, a, r, out_dir / n)))
    hardware = read(tables / "hardware_table.csv")
    if hardware is not None:
        jobs.append(("fig_cost", lambda: fg.fig_cost(hardware, out_dir / "cost.png")))
    # Two event tables: the unsmoothed one and the one with the frozen post-processing
    # (tools/event_report.py --tag pp_frozen). Their titles say which is which, so they are never mixed up.
    for table_name, fig_name, title in (
        ("event_per_patient.csv", "event_tradeoff.png",
         "Event-level trade-off, no post-processing\n(upper left is better)"),
        ("event_per_patient_pp_frozen.csv", "event_tradeoff_frozen.png",
         "Event-level trade-off, frozen post-processing\n(3 windows, 8 s merge; upper left is better)"),
    ):
        event = read(tables / table_name)
        if event is not None:
            jobs.append((f"fig_event_tradeoff[{table_name}]",
                         lambda e=event, n=fig_name, t=title: fg.fig_event_tradeoff(e, out_dir / n, title=t)))
    event18 = read(tables / "event_per_patient_all18_pp_frozen.csv")
    if event18 is not None:
        jobs.append(("fig_event_tradeoff_all18", lambda: fg.fig_event_tradeoff(
            event18, out_dir / "event_tradeoff_all18_frozen.png",
            title="Event-level trade-off, 18 patients, frozen post-processing\n(upper left is better)")))
        fresh_only = event18[event18["patient"].isin(fg.FRESH_PATIENTS)]
        jobs.append(("fig_event_tradeoff_fresh", lambda: fg.fig_event_tradeoff(
            fresh_only, out_dir / "event_tradeoff_fresh_frozen.png",
            title="Event-level trade-off, fresh cohort (43 seizures)\nfrozen post-processing; upper left is better")))
    direction = read(tables / "feature_direction_summary.csv", index_col=0)
    if direction is not None:
        jobs.append(("fig_direction", lambda: fg.fig_direction(direction, out_dir / "direction.png")))

    failed = 0
    for name, job in jobs:
        try:
            logger.info("%s -> %s", name, job())
        except Exception as exc:  # one bad table must not stop the other figures
            failed += 1
            logger.error("%s failed: %s: %s", name, type(exc).__name__, exc)
    logger.info("Wrote %d figure(s), %d failed, to %s", len(jobs) - failed, failed, out_dir)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
