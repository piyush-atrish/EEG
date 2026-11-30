"""Pre-specified analysis of the fresh test cohort (docs/decisions.md, 2026-11-26).

Primary endpoint: window-level AUC of the frozen Kalman arm minus the per-patient standardised arm,
on the fresh patients only, for each classifier separately, exact two-sided Wilcoxon across patients
plus a bootstrap CI that resamples patients. Two primary tests, so the significance level is 0.025
each. Everything else this tool reports is secondary.

Usage (from the repo root), after the 18-patient LOSO has been run with a tag, e.g. ``--tag all18``:
    python tools/fresh_cohort_report.py --suffix _all18
    python tools/fresh_cohort_report.py --suffix _all18 --label all18_no_chb16 --patients chb11 chb17 chb18 chb19 chb20 chb22 chb23

The suffix is appended to every arm name (raw_all18, subject_standardised_all18, ...). Nothing in this
file depends on the results: the verdict rule is fixed here, before any fresh-cohort number exists.

Outputs in results/tables: fresh_cohort_primary_<tag>.csv (primary and secondary rows) and
fresh_cohort_per_patient_<tag>.csv (AUC difference Kalman - standardised for each patient).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from eegpipe.config import load_config
from eegpipe.evaluation.compare import load_per_patient_tables
from eegpipe.evaluation.stats import min_possible_p, paired_bootstrap_ci, paired_wilcoxon

FRESH_PATIENTS = ["chb11", "chb16", "chb17", "chb18", "chb19", "chb20", "chb22", "chb23"]
ALPHA_PRIMARY = 0.025  # two primary tests (RF and SVM), fixed on 2026-11-26
BASE_REFERENCE = "subject_standardised"
BASE_PRIMARY = "adaptive_kalman_qr3e-05_blk1"
BASE_RAW = "raw"


def verdict(p_value: float, n_nonzero: int, mean_diff: float, alpha: float = ALPHA_PRIMARY) -> str:
    """Fixed wording rule for a primary test (the arm is compared with the reference)."""
    if min_possible_p(n_nonzero) > alpha:
        return f"cannot reach significance at level {alpha} with {n_nonzero} non-zero pairs"
    if p_value < alpha:
        return "arm higher than reference (significant)" if mean_diff > 0 else "reference higher than arm (significant)"
    return "no evidence of a difference"


def compare_pair(
    tables: dict[tuple[str, str], pd.DataFrame],
    model: str,
    arm: str,
    reference: str,
    patients: list[str],
    metric: str = "auc",
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict:
    """Paired comparison ``arm - reference`` of ``metric`` over ``patients`` for one model."""
    for name in (arm, reference):
        if (name, model) not in tables:
            known = sorted({a for a, m in tables if m == model})
            raise KeyError(f"no per-patient table for arm '{name}' and model '{model}'. Known arms: {known}")
    a_table, r_table = tables[(arm, model)], tables[(reference, model)]
    missing = [p for p in patients if p not in a_table.index or p not in r_table.index]
    if missing:
        raise KeyError(f"patients missing from the tables for {model}: {missing}")
    a = a_table.loc[patients, metric].to_numpy(dtype=float)
    r = r_table.loc[patients, metric].to_numpy(dtype=float)
    test = paired_wilcoxon(a, r)
    ci = paired_bootstrap_ci(a, r, n_boot=n_boot, seed=seed)
    return {
        "model": model,
        "arm": arm,
        "reference": reference,
        "n_patients": test["n_pairs"],
        "n_nonzero": test["n_nonzero"],
        "mean_reference": float(r.mean()),
        "mean_arm": float(a.mean()),
        "mean_diff": test["mean_diff"],
        "ci_low": ci["low"],
        "ci_high": ci["high"],
        "n_arm_greater": test["n_a_greater"],
        "n_reference_greater": test["n_b_greater"],
        "p_value": test["p_value"],
        "min_possible_p": test["min_possible_p"],
    }


def build_report(
    tables: dict[tuple[str, str], pd.DataFrame],
    patients: list[str],
    suffix: str = "",
    models: tuple[str, ...] = ("rf", "svm"),
    n_boot: int = 10_000,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (primary and secondary rows, per-patient AUC differences)."""
    reference, primary, raw = (name + suffix for name in (BASE_REFERENCE, BASE_PRIMARY, BASE_RAW))
    rows, per_patient = [], []
    for model in models:
        row = compare_pair(tables, model, primary, reference, patients, n_boot=n_boot, seed=seed)
        row["role"] = "primary"
        row["verdict"] = verdict(row["p_value"], row["n_nonzero"], row["mean_diff"])
        rows.append(row)
        for arm, ref, role in ((primary, raw, "secondary: Kalman vs raw"), (raw, reference, "secondary: raw vs standardised")):
            if (arm, model) in tables and (ref, model) in tables:
                extra = compare_pair(tables, model, arm, ref, patients, n_boot=n_boot, seed=seed)
                extra["role"], extra["verdict"] = role, ""
                rows.append(extra)
        diff = tables[(primary, model)].loc[patients, "auc"] - tables[(reference, model)].loc[patients, "auc"]
        per_patient.append(diff.rename(f"auc_diff_{model}"))
    return pd.DataFrame(rows), pd.concat(per_patient, axis=1).rename_axis("patient").reset_index()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--suffix", type=str, default="", help="tag appended to arm names, e.g. _all18")
    parser.add_argument("--patients", nargs="+", default=FRESH_PATIENTS)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--label", type=str, default=None,
                        help="name used in the output files (default: the tag), e.g. all18_no_chb16 for a sensitivity run")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    table_dir = Path(cfg["paths"]["tables"])
    tables = load_per_patient_tables(table_dir)
    report, per_patient = build_report(tables, args.patients, suffix=args.suffix, n_boot=args.n_boot)

    tag = args.label or args.suffix.strip("_") or "untagged"
    report.to_csv(table_dir / f"fresh_cohort_primary_{tag}.csv", index=False)
    per_patient.to_csv(table_dir / f"fresh_cohort_per_patient_{tag}.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    show = ["role", "model", "n_patients", "mean_reference", "mean_arm", "mean_diff", "ci_low", "ci_high",
            "n_arm_greater", "n_reference_greater", "p_value", "min_possible_p"]
    print(report[show].round(3).to_string(index=False))
    print()
    print(report.loc[report["role"] == "primary", ["model", "verdict"]].to_string(index=False))
    print("\nPer-patient AUC difference (Kalman - standardised):")
    print(per_patient.round(3).to_string(index=False))
    print(f"\nWrote fresh_cohort_primary_{tag}.csv and fresh_cohort_per_patient_{tag}.csv in {table_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
