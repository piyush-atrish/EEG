"""Alarm timeline for a held-out patient (roadmap 8.2): scores, true seizures and alarms per arm.

Works from the saved predictions only (``results/predictions/<arm>__<model>.parquet``), so it runs
offline and needs no EEG files. The post-processing defaults are the frozen ones (docs/decisions.md,
2026-11-26): three consecutive windows, 8 s merge gap, no refractory period.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from eegpipe.evaluation.events import event_metrics  # noqa: E402
from eegpipe.evaluation.figures import arm_color, pretty_arm  # noqa: E402

FROZEN_POSTPROCESSING = {"min_consecutive": 3, "merge_gap_s": 8.0, "refractory_s": 0.0}


def load_arm_predictions(pred_dir: str | Path, arm: str, model: str) -> pd.DataFrame:
    path = Path(pred_dir) / f"{arm}__{model}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; known arms: "
                                f"{sorted({p.name.split('__')[0] for p in Path(pred_dir).glob('*__*.parquet')})}")
    return pd.read_parquet(path)


def pick_demo_file(pred: pd.DataFrame, patient: str) -> str:
    """The recording of ``patient`` with the most ictal windows (the most informative one to show)."""
    sub = pred[pred["patient"] == patient]
    if sub.empty:
        raise ValueError(f"patient {patient} not in the predictions")
    ictal = sub[sub["y_true"] == 1].groupby("file").size()
    return str(ictal.idxmax()) if len(ictal) else str(sub["file"].iloc[0])


def fig_alarm_timeline(
    preds: dict[str, pd.DataFrame],
    patient: str,
    file: str,
    model: str,
    out: str | Path,
    fs: float = 256.0,
    window_s: float = 4.0,
    step_s: float = 2.0,
    **postprocessing,
) -> tuple[Path, pd.DataFrame]:
    """One row per arm: window score over time, true seizures shaded, alarms as vertical lines.

    Returns the saved path and a small summary table (seizures detected, false alarms per arm).
    """
    options = {**FROZEN_POSTPROCESSING, **postprocessing}
    fig, axes = plt.subplots(len(preds), 1, sharex=True, figsize=(10.0, 1.7 * len(preds) + 1.3), squeeze=False)
    rows = []
    for ax, (arm, table) in zip(axes[:, 0], preds.items(), strict=True):
        sub = table[(table["patient"] == patient) & (table["file"] == file)].sort_values("start_sample")
        if sub.empty:
            raise ValueError(f"no windows for {patient} / {file} in arm {arm}")
        result = event_metrics(sub, fs, window_s, step_s, **options)
        centre = (sub["start_sample"].to_numpy() + window_s * fs / 2) / fs / 60.0
        ax.plot(centre, sub["y_score"].to_numpy(), lw=0.8, color=arm_color(arm))
        for seizure in result.seizures.itertuples():
            ax.axvspan(seizure.onset_sample / fs / 60.0, seizure.end_sample / fs / 60.0, color="red", alpha=0.2)
        for alarm in result.alarms.itertuples():
            ax.axvline(alarm.raise_sample / fs / 60.0, color="green" if alarm.in_seizure else "black",
                       ls="-" if alarm.in_seizure else "--", lw=1.2)
        detected, total = int(result.summary["n_detected"]), int(result.summary["n_seizures"])
        false_alarms = int(result.summary["n_false_alarms"])
        ax.text(0.995, 0.93, f"{detected}/{total} seizures detected, {false_alarms} false alarm(s)",
                ha="right", va="top", transform=ax.transAxes, fontsize=7)
        ax.set_ylabel(pretty_arm(arm), fontsize=8, rotation=0, ha="right", va="center")
        rows.append({"arm": arm, "seizures": total, "detected": detected, "false_alarms": false_alarms,
                     "median_latency_s": result.summary["median_latency_s"]})
    axes[-1, 0].set_xlabel("time in recording (minutes)")
    fig.suptitle(f"{patient}, {file} ({model.upper()}): window score, seizures (red), "
                 f"alarms (green = hit, dashed black = false)", fontsize=9)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out, pd.DataFrame(rows)
