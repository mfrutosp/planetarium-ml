"""M1 PSEUDO-TEST: the v7 protocol, frozen, evaluated once on a virgin window.

Motivation (external review round 4, 30-nov-2026): the paper's development ran
seven versions against the same 2025-2026 test window, and the k=0 candidate
was added after observing the version-4 test results. The paper discloses
this, but disclosure is defense, not evidence. This pseudo-test executes the
FROZEN v7 pipeline (same candidate grid incl. k=0, same CONFIGS, same K_GRID,
same contiguous-tail validation design, same selection rule) on a window the
development never touched:

    train 1975-2009   val 2010-2014   test 2015-2019   (single pass)

It measures the pipeline, not the published numbers: the paper's headline
results stay those of the main protocol on 2025-2026. Both sides of the
comparison (M1 vs best analytic baseline) are recomputed on this window with
its own fits, so the verdicts are internally consistent.

Preregistered predictions (declared before running, 30-nov-2026):
  P1: the interior bodies (Venus, Earth, Mars) keep their verdict: the
      harmonic rung improves the best analytic baseline.
  P2: the long-period bodies (Neptune, Eris) still do not improve; the
      mechanism (orbital period vs training window) is window-independent.
  P3: k=0 is selected roughly where v7 selected it (validation-driven,
      protocol stable): Saturn, Neptune, Pallas are candidates to tie.
  P4: Meliboea remains the integrator's: the fitted rung stays above the
      baselines and/or above one per cent.

Run from the repo root:  python m1_pseudo.py
Output: results/m1_pseudo/<body>.json + printed summary
"""

import json
import os

import numpy as np

from baselines import (load_body, fit_b0, fit_b1, predict, epsilon_stats,
                       FLOPS_B0, FLOPS_B1)
from m1_harmonic import (combined_top_peaks, fit_harmonic, eval_harmonic,
                         flops_m1, CONFIGS, K_GRID)

TRAIN = list(range(1975, 2010))   # 1975-2009
VAL = list(range(2010, 2015))    # 2010-2014
TEST = list(range(2015, 2020))   # 2015-2019

BODIES = sorted(b for b in os.listdir("data/raw")
                if os.path.isdir(os.path.join("data/raw", b)))


def run_body(body, outdir, kmax=48):
    print(f"=== {body} === (pseudo-test: v7 frozen, test 2015-2019)")
    train_df = load_body(body, TRAIN, "train")
    val_df = load_body(body, VAL, "train")
    test_df = load_body(body, TEST, "train")

    fit_b1_ = fit_b1(train_df)
    t_ref = fit_b1_["t_ref"]

    jd_tr = train_df["jd"].to_numpy()
    r_true_tr = train_df[["x", "y", "z"]].to_numpy()
    res_tr = r_true_tr - predict(fit_b1_, jd_tr)
    dt_days = float(np.median(np.diff(jd_tr)))
    jd_val = val_df["jd"].to_numpy()
    r_true_val = val_df[["x", "y", "z"]].to_numpy()
    r_b1_val = predict(fit_b1_, jd_val)
    t_tr = jd_tr - t_ref
    t_val = jd_val - t_ref

    candidates = []
    # --- k=0 candidate: PURE B1, no harmonic term, no trend correction ---
    stats_val = epsilon_stats(r_b1_val, r_true_val)
    candidates.append(("B1-pure", False, 0, [], None, False,
                       stats_val["median"]))
    print(f"  [B1-pure   ] val median={stats_val['median']:.3e}")

    for cfg_name, quadratic, min_cycles, excl in CONFIGS:
        peaks = combined_top_peaks(res_tr[:, 0], res_tr[:, 1], res_tr[:, 2],
                                   dt_days, kmax=kmax, min_cycles=min_cycles,
                                   exclude_boundary=excl)
        pool = [f for f, _ in peaks]
        for k in K_GRID:
            if k > len(pool):
                break
            freqs = pool[:k]
            coefs = [fit_harmonic(t_tr, res_tr[:, ax], freqs, quadratic)
                     for ax in range(3)]
            r_pred_val = r_b1_val + np.column_stack(
                [eval_harmonic(t_val, coefs[ax], freqs, quadratic)
                 for ax in range(3)])
            stats_val = epsilon_stats(r_pred_val, r_true_val)
            candidates.append((cfg_name, quadratic, k, freqs, coefs, quadratic,
                               stats_val["median"]))

    best = min(candidates, key=lambda c: c[6])
    cfg_name, quadratic, best_k, freqs, coefs, quad, val_median = best
    print(f"  chosen: {cfg_name}, k={best_k} (val median={val_median:.3e})")

    if best_k == 0:
        def m1_predict(jd):
            return predict(fit_b1_, np.asarray(jd, dtype=float))
        flops = FLOPS_B1
    else:
        def m1_predict(jd):
            jd = np.asarray(jd, dtype=float)
            t = jd - t_ref
            return predict(fit_b1_, jd) + np.column_stack(
                [eval_harmonic(t, coefs[ax], freqs, quad) for ax in range(3)])
        flops = flops_m1(best_k, quad)

    result = {
        "body": body, "model": "M1", "version": "v7-pseudo-test",
        "chosen_config": cfg_name, "chosen_k": best_k,
        "quadratic_trend": bool(quad), "flops_per_point": flops,
        "windows": {}, "baseline_comparison": {}, "verdict": {},
    }
    for win_name, df in (("train", train_df), ("val", val_df),
                         ("test", test_df)):
        r_pred = m1_predict(df["jd"].to_numpy())
        stats = epsilon_stats(r_pred, df[["x", "y", "z"]].to_numpy())
        result["windows"][win_name] = stats

    fit_b0_ = fit_b0(train_df)
    for bname, bfit, bflops in (("B0", fit_b0_, FLOPS_B0),
                                ("B1", fit_b1_, FLOPS_B1)):
        r_pred = predict(bfit, test_df["jd"].to_numpy())
        stats = epsilon_stats(r_pred, test_df[["x", "y", "z"]].to_numpy())
        result["baseline_comparison"][bname] = {
            "test_median": stats["median"], "test_p95": stats["p95"],
            "flops": bflops}
    b0_med = result["baseline_comparison"]["B0"]["test_median"]
    b1_med = result["baseline_comparison"]["B1"]["test_median"]
    m1_med = result["windows"]["test"]["median"]
    best_analytic = min(b0_med, b1_med)
    best_name = "B0" if b0_med <= b1_med else "B1"
    result["verdict"] = {
        "best_analytic": best_name,
        "improvement_vs_best_analytic": best_analytic / m1_med,
        "h1_passes": bool(m1_med < best_analytic),
        "h1_ties": bool(best_k == 0),
        "h3_passes": bool(m1_med <= 0.01),
        "flops": flops,
    }
    v = result["verdict"]
    print(f"  test median={m1_med:.3e} vs best analytic "
          f"{best_name} {best_analytic:.3e} -> "
          f"{'TIE (k=0)' if v['h1_ties'] else ('PASS' if v['h1_passes'] else 'FALLS')}"
          f"  H3={'PASS' if v['h3_passes'] else 'FALLS'}")

    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"{body}.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def main():
    outdir = "results/m1_pseudo"
    rows = []
    for body in BODIES:
        r = run_body(body, outdir)
        rows.append((body, r["chosen_config"], r["chosen_k"],
                     r["windows"]["test"]["median"],
                     r["verdict"]["h1_passes"], r["verdict"]["h1_ties"],
                     r["verdict"]["h3_passes"]))
    print("\n=== pseudo-test summary (v7 frozen, train-09/val-14/test-19) ===")
    n_pass = sum(1 for r in rows if r[4] and not r[5])
    n_tie = sum(1 for r in rows if r[5])
    n_fall = sum(1 for r in rows if not r[4] and not r[5])
    n_h3 = sum(1 for r in rows if r[6])
    print(f"harmonic wins: {n_pass}/16   ties (k=0): {n_tie}/16   "
          f"falls: {n_fall}/16   H3 (<=1%): {n_h3}/16")


if __name__ == "__main__":
    main()
