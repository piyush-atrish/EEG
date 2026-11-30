"""Report figures: every function draws a non-empty PNG from small synthetic tables."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eegpipe.evaluation import figures as fg

PATIENTS = [f"chb{i:02d}" for i in range(1, 6)]
KALMAN = "adaptive_kalman_qr3e-05_blk1"


def per_patient_tables():
    base = np.linspace(0.6, 0.95, 5)
    tables = {}
    for arm, shift in (("raw", 0.0), ("subject_standardised", 0.03), (KALMAN, 0.05)):
        for model in ("rf", "svm"):
            tables[(arm, model)] = pd.DataFrame(
                {"auc": base + shift}, index=pd.Index(PATIENTS, name="patient"))
    return tables


def assert_png(path):
    path = Path(path)
    assert path.exists() and path.stat().st_size > 1_000 and path.read_bytes()[:4] == b"\x89PNG"


def test_pretty_arm_names_and_colors():
    assert fg.pretty_arm("raw") == "Raw"
    assert fg.pretty_arm("raw_dev5") == "Raw"
    assert fg.pretty_arm("subject_standardised_dev5") == "Per-patient standardised"
    assert fg.pretty_arm("adaptive_kalman_qr3e-05_blk1_dev5") == "Kalman q/r 3e-05"
    assert fg.pretty_arm("adaptive_kalman_qr3e-05_blk1_standardised") == "Kalman q/r 3e-05 + standardised"
    assert fg.pretty_arm("adaptive_rls_L8_lam0.9999") == "RLS L8 λ=0.9999"
    assert fg.pretty_arm("adaptive_nlms_L16_mu0.02") == "NLMS L16 μ=0.02"
    assert fg.pretty_arm("something_else") == "something_else"
    assert fg.arm_color("adaptive_kalman_x") == fg.COLORS["kalman"]
    assert fg.arm_color("raw") == fg.COLORS["raw"]


def test_screen_and_convergence_figures(tmp_path):
    summary = pd.DataFrame({"method": ["nlms", "nlms", "rls"], "tag": ["nlms_a", "nlms_b", "rls_a"],
                            "worst_kept": [0.93, 0.80, 0.91], "passes": [True, False, True]})
    assert_png(fg.fig_screen(summary, tmp_path / "screen.png"))
    status = pd.DataFrame([
        {"setting": s, "case": c, "file": f"{c}_{n:02d}.edf", "status": "success",
         "rms_in": 40.0, "rms_out": 40.0 * (0.1 / (n + 1) + 0.02)}
        for s in ("nlms_a", "rls_a") for c in ("chb01", "chb21") for n in range(1, 5)])
    assert_png(fg.fig_convergence(status, tmp_path / "conv.png"))


def test_label_placement_avoids_overlaps():
    import matplotlib.pyplot as plt

    xs = np.array([0.90, 0.905, 0.91, 0.5])
    ys = np.array([0.30, 0.302, 0.304, 0.1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(xs, ys)
    fg.place_labels(ax, xs, ys, ["aa", "bb", "cc", "dd"])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in ax.texts]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            assert not boxes[i].overlaps(boxes[j]), f"labels {i} and {j} overlap"
    plt.close(fig)


def test_convergence_draws_only_settings_available_for_every_case():
    rows = []
    for setting, cases in (("a", ("chb01", "chb02")), ("b", ("chb01", "chb02")), ("only_chb01", ("chb01",))):
        for case in cases:
            rows.append({"setting": setting, "case": case, "file": f"{case}_01.edf", "status": "success",
                         "rms_in": 1.0, "rms_out": 0.1})
    status = pd.DataFrame(rows)
    assert fg.convergence_settings(status, ["chb01", "chb02"]) == ["a", "b"]  # the chb01-only line is dropped
    assert fg.convergence_settings(status, ["chb01"]) == ["a", "b", "only_chb01"]
    assert fg.convergence_settings(status, ["chb01", "chb02"], settings=["b", "zzz"]) == ["b"]


def test_standardised_adaptive_variants_are_recognised():
    assert fg.is_standardised_variant("adaptive_kalman_qr3e-05_blk1_standardised")
    assert fg.is_standardised_variant("adaptive_kalman_qr3e-05_blk1_standardised_dev5")
    assert not fg.is_standardised_variant("adaptive_kalman_qr3e-05_blk1")
    assert not fg.is_standardised_variant("subject_standardised")  # a baseline arm, not an adaptive one


def test_stage_a_figure_with_and_without_the_feature_table(tmp_path):
    stage_a = pd.DataFrame({"setting": ["raw", "adaptive_kalman_qr3e-05_blk1", "adaptive_rls_L8_lam0.9999"],
                            "m1_ratio": [1.0, 0.78, 0.40], "m2_ratio": [1.0, 0.97, 0.75]})
    by_feature = pd.DataFrame(np.random.default_rng(0).random((4, 3)),
                              index=["logvar", "linelength", "specentropy", "mobility"],
                              columns=stage_a["setting"])
    assert_png(fg.fig_stage_a(stage_a, by_feature, tmp_path / "a.png"))
    assert_png(fg.fig_stage_a(stage_a, None, tmp_path / "b.png"))


def test_per_patient_auc_forest_event_and_direction_figures(tmp_path):
    tables = per_patient_tables()
    assert_png(fg.fig_per_patient_auc(tables, ["raw", "subject_standardised", KALMAN], tmp_path / "auc.png", "t"))
    comparison = pd.DataFrame([
        {"model": m, "arm": KALMAN, "reference": "subject_standardised", "subset": s, "metric": "auc",
         "n_patients": 5, "mean_diff": d, "ci_low": d - 0.05, "ci_high": d + 0.06}
        for m in ("rf", "svm") for s, d in (("dev", 0.03), ("eval", -0.01))])
    assert_png(fg.fig_forest(comparison, tmp_path / "forest.png"))
    event = pd.DataFrame([
        {"arm": a, "model": m, "patient": p, "n_seizures": 3, "n_detected": 2, "fa_per_hour_event": 10.0 + i}
        for i, a in enumerate(("raw", "subject_standardised", KALMAN)) for m in ("rf", "svm") for p in PATIENTS[:3]])
    assert_png(fg.fig_event_tradeoff(event, tmp_path / "event.png"))
    assert_png(fg.fig_event_tradeoff(event, tmp_path / "event2.png", title="custom title"))
    direction = pd.DataFrame({"separability": [0.3, 0.2, 0.3, 0.25, 0.14], "agreement": [0.9, 0.95, 0.9, 0.85, 0.4]},
                             index=pd.Index(PATIENTS, name="patient"))
    assert_png(fg.fig_direction(direction, tmp_path / "dir.png"))


def test_script_makes_the_available_figures_and_skips_the_rest(tmp_cfg, tmp_path, write_cfg):
    cfg = tmp_cfg
    tables, logs = Path(cfg["paths"]["tables"]), Path(cfg["paths"]["logs"])
    tables.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    for (arm, model), table in per_patient_tables().items():
        table.reset_index().to_csv(tables / f"per_patient_{arm}__{model}.csv", index=False)
    pd.DataFrame({"method": ["nlms"], "tag": ["nlms_a"], "worst_kept": [0.9], "passes": [True]}).to_csv(
        tables / "adaptive_screen_summary.csv", index=False)
    pd.DataFrame({"patient": PATIENTS, "separability": 0.3, "agreement": 0.9}).to_csv(
        tables / "feature_direction_summary.csv", index=False)
    spec = importlib.util.spec_from_file_location(
        "make_figures", Path(__file__).resolve().parents[1] / "scripts" / "07_make_figures.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out_dir = tmp_path / "figs"
    cfg_path = write_cfg(cfg, tmp_path / "cfg.yaml")
    assert script.main(["--config", str(cfg_path), "--out-dir", str(out_dir)]) == 0
    made = {p.name for p in out_dir.glob("*.png")}
    assert {"screen.png", "direction.png", "eval10_auc.png"} <= made
    assert "stage_a.png" not in made and "event_tradeoff.png" not in made  # no input tables: skipped


def test_tagged_arm_names_are_pretty_and_colored():
    assert fg.pretty_arm("raw_all18") == "Raw"
    assert fg.pretty_arm("subject_standardised_all18") == "Per-patient standardised"
    assert fg.pretty_arm("adaptive_kalman_qr3e-05_blk1_all18") == "Kalman q/r 3e-05"
    assert fg.pretty_arm("adaptive_kalman_qr3e-05_blk1_standardised_all18") == "Kalman q/r 3e-05 + standardised"
    assert fg.is_standardised_variant("adaptive_kalman_qr3e-05_blk1_standardised_all18")
    assert not fg.is_standardised_variant("adaptive_kalman_qr3e-05_blk1_all18")


def test_patient_group_assignment():
    assert fg.patient_group("chb03") == "dev"
    assert fg.patient_group("chb06") == "eval"
    assert fg.patient_group("chb11") == "fresh"


def test_patient_differences_figure(tmp_path):
    patients = PATIENTS + ["chb06", "chb11"]
    tables = {}
    rng = np.random.default_rng(1)
    for arm in ("subject_standardised", KALMAN):
        for model in ("rf", "svm"):
            tables[(arm, model)] = pd.DataFrame(
                {"auc": rng.uniform(0.6, 0.95, len(patients))}, index=pd.Index(patients, name="patient"))
    assert_png(fg.fig_patient_differences(tables, KALMAN, "subject_standardised", tmp_path / "d.png"))
    assert_png(fg.fig_patient_differences(tables, KALMAN, "subject_standardised", tmp_path / "d2.png",
                                          patients=["chb11", "chb06", "missing"]))
    with pytest.raises(ValueError):
        fg.fig_patient_differences(tables, "nope", "subject_standardised", tmp_path / "x.png")


def test_cost_figure(tmp_path):
    hardware = pd.DataFrame({
        "stage": ["Kalman gain tracker (frozen primary)", "NLMS L=8", "RLS L=16", "Preprocessing: FIR"],
        "ops_per_sample_as_implemented": [5.0, 52.0, 1201.0, 1861.0],
        "state_bytes_per_channel_f64": [40, 128, 2304, 7440],
    })
    assert_png(fg.fig_cost(hardware, tmp_path / "c.png"))


def test_forest_subset_names_relabel_groups(tmp_path):
    rows = []
    for subset, n in (("all", 18), ("dev", 5), ("eval", 13)):
        rows.append({"model": "rf", "arm": KALMAN, "reference": "subject_standardised", "metric": "auc",
                     "subset": subset, "n_patients": n, "mean_diff": 0.01, "ci_low": -0.02, "ci_high": 0.04})
    comparison = pd.DataFrame(rows)
    assert_png(fg.fig_forest(comparison, tmp_path / "f.png", subsets=("all", "dev", "eval"),
                             subset_names={"eval": "non-dev"}))


def test_per_patient_auc_can_be_restricted_to_a_patient_set(tmp_path):
    patients = PATIENTS + ["chb11", "chb16"]
    rng = np.random.default_rng(2)
    tables = {}
    for arm in ("raw", "subject_standardised"):
        for model in ("rf", "svm"):
            tables[(arm, model)] = pd.DataFrame(
                {"auc": rng.uniform(0.6, 0.95, len(patients))}, index=pd.Index(patients, name="patient"))
    full = fg.per_patient_matrix(tables, "rf", "auc", ["raw", "subject_standardised"])
    sub = fg._restrict_matrix(full, ["chb11", "chb16", "chb99"])
    assert list(sub.index) == ["chb11", "chb16", "mean"]
    assert sub.loc["mean", "raw"] == pytest.approx(full.loc[["chb11", "chb16"], "raw"].mean())
    assert_png(fg.fig_per_patient_auc(tables, ["raw", "subject_standardised"], tmp_path / "b.png",
                                      "fresh", patients=["chb11", "chb16"]))


def test_patient_differences_stack_when_many_patients(tmp_path):
    patients = [f"chb{i:02d}" for i in range(1, 15)] + fg.FRESH_PATIENTS
    rng = np.random.default_rng(3)
    tables = {}
    for arm in ("subject_standardised", KALMAN):
        for model in ("rf", "svm"):
            tables[(arm, model)] = pd.DataFrame(
                {"auc": rng.uniform(0.6, 0.95, len(patients))}, index=pd.Index(patients, name="patient"))
    out = fg.fig_patient_differences(tables, KALMAN, "subject_standardised", tmp_path / "many.png")
    assert_png(out)
    from PIL import Image
    width, height = Image.open(out).size
    assert height > width / 3  # stacked, not a thin strip


def test_figure_script_has_no_literal_backslash_n_in_titles():
    """A title written as backslash-backslash-n prints a literal backslash and n instead of a line break."""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "scripts" / "07_make_figures.py").read_text()
    assert "\\\\n" not in text
