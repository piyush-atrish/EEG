"""Export per-patient tables for the report appendices from the saved results (no retraining).

Writes, in ``results/tables/report_tables/``:
  * ``per_patient_auc<suffix>.csv`` and ``.md``: window-level AUC per patient for raw, standardised and
    Kalman arms and both classifiers, with the patient set (development, evaluation, fresh) and a mean row;
  * ``per_patient_events<suffix>.csv`` and ``.md``: seizures, detections, false alarms per hour and median
    latency per patient, arm and classifier (from the event report made with the frozen post-processing).

Usage (from the repo root), after the 18-patient run:
    python tools/export_report_tables.py --suffix _all18
    python tools/export_report_tables.py --suffix _all18 --event-table event_per_patient_all18_pp_frozen.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from eegpipe.config import load_config
from eegpipe.evaluation.compare import load_per_patient_tables
from eegpipe.evaluation.figures import patient_group

BASE_ARMS = {"raw": "Raw", "subject_standardised": "Standardised", "adaptive_kalman_qr3e-05_blk1": "Kalman"}
SET_NAMES = {"dev": "development", "eval": "evaluation", "fresh": "fresh"}


def per_patient_auc_table(tables: dict, suffix: str = "", metric: str = "auc") -> pd.DataFrame:
    """Patients x (arm, model) table of ``metric`` with the patient set and a final mean row."""
    columns = {}
    for model, model_label in (("rf", "RF"), ("svm", "SVM")):
        for arm, arm_label in BASE_ARMS.items():
            key = (arm + suffix, model)
            if key not in tables:
                raise KeyError(f"no per-patient table for arm '{arm + suffix}' and model '{model}'")
            columns[f"{arm_label} {model_label}"] = tables[key][metric]
    out = pd.DataFrame(columns).sort_index()
    out.insert(0, "Set", [SET_NAMES[patient_group(p)] for p in out.index])
    mean = out.drop(columns="Set").mean().to_frame("mean").T
    mean.insert(0, "Set", "")
    return pd.concat([out, mean]).rename_axis("Patient").reset_index()


def per_patient_event_table(event: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """One row per patient: 'detected/seizures, false alarms per hour, median latency' per arm and model."""
    rows = []
    wanted = {arm + suffix: label for arm, label in BASE_ARMS.items()}
    event = event[event["arm"].isin(wanted)]
    for patient, group in event.groupby("patient"):
        row = {"Patient": patient, "Set": SET_NAMES[patient_group(patient)]}
        for model, model_label in (("rf", "RF"), ("svm", "SVM")):
            for arm, label in wanted.items():
                sel = group[(group["arm"] == arm) & (group["model"] == model)]
                if sel.empty:
                    continue
                r = sel.iloc[0]
                latency = "n/a" if pd.isna(r["median_latency_s"]) else f"{r['median_latency_s']:.0f} s"
                row[f"{label} {model_label}"] = (f"{int(r['n_detected'])}/{int(r['n_seizures'])}, "
                                                 f"{r['fa_per_hour_event']:.1f}/h, {latency}")
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Patient").reset_index(drop=True)


def to_markdown(df: pd.DataFrame, decimals: int = 3) -> str:
    def fmt(v):
        return f"{v:.{decimals}f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--suffix", type=str, default="", help="tag appended to arm names, e.g. _all18")
    parser.add_argument("--event-table", type=str, default=None,
                        help="event table in results/tables (e.g. event_per_patient_all18_pp_frozen.csv)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    table_dir = Path(cfg["paths"]["tables"])
    out_dir = table_dir / "report_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.suffix.strip("_") or "untagged"

    auc = per_patient_auc_table(load_per_patient_tables(table_dir), args.suffix)
    auc.to_csv(out_dir / f"per_patient_auc_{tag}.csv", index=False)
    (out_dir / f"per_patient_auc_{tag}.md").write_text(to_markdown(auc), encoding="utf-8")
    print(to_markdown(auc))

    if args.event_table:
        events = per_patient_event_table(pd.read_csv(table_dir / args.event_table), args.suffix)
        events.to_csv(out_dir / f"per_patient_events_{tag}.csv", index=False)
        (out_dir / f"per_patient_events_{tag}.md").write_text(to_markdown(events), encoding="utf-8")
        print(to_markdown(events))
    print(f"Wrote tables to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
