"""Symmetric-update control: refit B1 and M1 with data through 2024-12-31,
evaluate the 2025-26 test window once, compare against T1 re-initialized at
2025-01-01 (results/t1_reinit/verdicts_2025.csv).

Motivation (external review, 30-nov-2026): the fitted models were fit on
1975-2019 while T1@2025 starts from a 2025 state -- an information asymmetry
favouring T1. This control makes the comparison symmetric in INFORMATION AGE:
B1/M1 refit with knowledge through 2024 (50 years), T1 initialized at
2025-01-01 (state age ~1 day at test start). Both sides "update"; neither
sees the test window.

M1 refit protocol (declared before running): the stored v4 chosen config
(results/m1_v4/<body>.json: chosen_config, chosen_k, quadratic_trend) is
re-applied UNCHANGED on the 1975-2024 fit set: B1 is refit, the periodogram
is recomputed on the B1 residuals of the fit set with the same config
parameters (min_cycles, boundary exclusion), the top chosen_k frequencies
are taken, and the harmonic coefficients are re-fit by least squares. No
re-selection of (config, k): this measures "the deployed procedure, updated".

Run from the repo root:  python refit_2024.py
Output: results/refit2024/<body>.json, results/refit2024/verdicts.csv
"""

import csv
import json
import os

import numpy as np

from baselines import (load_body, fit_b1, predict, epsilon_stats,
                       FLOPS_B1, TRAIN_YEARS, VAL_YEARS, TEST_YEARS)
from m1_harmonic import (combined_top_peaks, fit_harmonic, eval_harmonic,
                         flops_m1, CONFIGS)

FIT_YEARS = TRAIN_YEARS + VAL_YEARS          # 1975-2024
BODIES = sorted(b for b in os.listdir("data/raw")
                if os.path.isdir(os.path.join("data/raw", b)))
OUTDIR = "results/refit2024"


def run_body(body):
    try:
        with open(f"results/m1_v7/{body}.json") as f:
            sel = json.load(f)
    except FileNotFoundError:
        with open(f"results/m1_v4/{body}.json") as f:
            sel = json.load(f)
    cfg_name = sel["chosen_config"]
    k = int(sel["chosen_k"])
    quadratic = bool(sel["quadratic_trend"])
    if k == 0:
        cfg = None          # B1-pure: no harmonic config to resolve
        min_cycles, excl = None, None
    else:
        cfg = next(c for c in CONFIGS if c[0] == cfg_name)
        _, _, min_cycles, excl = cfg

    fit_df = load_body(body, FIT_YEARS, "train")
    test_df = load_body(body, TEST_YEARS, "test")
    jd_fit = fit_df["jd"].to_numpy()
    r_true_fit = fit_df[["x", "y", "z"]].to_numpy()
    jd_test = test_df["jd"].to_numpy()
    r_true_test = test_df[["x", "y", "z"]].to_numpy()

    # --- B1 refit on 1975-2024 ---
    fit_b1_ = fit_b1(fit_df)
    t_ref = fit_b1_["t_ref"]

    def b1_predict(jd):
        return predict(fit_b1_, np.asarray(jd, dtype=float))

    r_b1_test = b1_predict(jd_test)
    b1_stats = epsilon_stats(r_b1_test, r_true_test)

    # --- M1 refit: recompute spectrum on the 50-year fit-set residuals ---
    # v7 semantics (Claude r6): if the final protocol selected k=0 on this
    # body (Saturn, Neptune, Pallas), M1 IS B1, so the symmetric update of
    # M1 is the B1 refit itself.
    if k == 0:
        m1_stats = b1_stats
        freqs = []
        flops = FLOPS_B1
    else:
        res_fit = r_true_fit - predict(fit_b1_, jd_fit)
        dt_days = float(np.median(np.diff(jd_fit)))
        peaks = combined_top_peaks(res_fit[:, 0], res_fit[:, 1], res_fit[:, 2],
                                   dt_days, kmax=k, min_cycles=min_cycles,
                                   exclude_boundary=excl)
        freqs = [f for f, _ in peaks][:k]
        t_fit = jd_fit - t_ref
        coefs = [fit_harmonic(t_fit, res_fit[:, ax], freqs, quadratic)
                 for ax in range(3)]

        def m1_predict(jd):
            jd = np.asarray(jd, dtype=float)
            t = jd - t_ref
            return predict(fit_b1_, jd) + np.column_stack(
                [eval_harmonic(t, coefs[ax], freqs, quadratic)
                 for ax in range(3)])

        m1_stats = epsilon_stats(m1_predict(jd_test), r_true_test)
        flops = flops_m1(len(freqs), quadratic) if freqs else FLOPS_B1

    # --- T1@2025 comparison (read from the stored re-init run) ---
    t1_med = None
    with open("results/t1_reinit/verdicts_2025.csv") as f:
        for row in csv.DictReader(f):
            if row["body"] == body:
                t1_med = float(row["test_median"])

    result = {
        "body": body, "model": "M1-refit-2024",
        "v4_config": cfg_name, "k": len(freqs), "quadratic_trend": quadratic,
        "flops_per_point": flops,
        "b1_refit_2024": {"test_median": b1_stats["median"],
                          "test_p95": b1_stats["p95"]},
        "m1_refit_2024": {"test_median": m1_stats["median"],
                          "test_p95": m1_stats["p95"]},
        "t1_reinit_2025": t1_med,
        "m1_vs_t1": (t1_med / m1_stats["median"]) if t1_med else None,
        "b1_vs_t1": (t1_med / b1_stats["median"]) if t1_med else None,
    }
    with open(os.path.join(OUTDIR, f"{body}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"{body:>9}  B1@2024={b1_stats['median']:.3e}  "
          f"M1@2024={m1_stats['median']:.3e}  T1@2025={t1_med:.3e}  "
          f"M1/T1={m1_stats['median']/t1_med:.2f}x")
    return result


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    results = [run_body(b) for b in BODIES]
    with open(os.path.join(OUTDIR, "verdicts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["body", "b1_2024", "m1_2024", "t1_2025",
                    "m1_over_t1", "b1_over_t1", "flops"])
        for r in results:
            w.writerow([r["body"],
                        f"{r['b1_refit_2024']['test_median']:.6e}",
                        f"{r['m1_refit_2024']['test_median']:.6e}",
                        f"{r['t1_reinit_2025']:.6e}",
                        f"{r['m1_refit_2024']['test_median']/r['t1_reinit_2025']:.4f}",
                        f"{r['b1_refit_2024']['test_median']/r['t1_reinit_2025']:.4f}",
                        r["flops_per_point"]])
    print(f"\nwritten: {OUTDIR}/verdicts.csv")


if __name__ == "__main__":
    main()
