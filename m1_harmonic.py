#!/usr/bin/env python3
"""
PlanetariUM-ML: M1 = B1 (Kepler + secular) + harmonic regression of residuals
==============================================================================
The central ML rung of the cost-fidelity ladder. The physics carries the load
(B1 already captures the Keplerian orbit and its secular drifts); M1 learns
what is left: the quasi-periodic planetary perturbations in the residuals.

v4 — PER-BODY BASIS SELECTION ON VALIDATION. The v3 experiment falsified its
own preregistered prediction on Saturn (test x0.21 vs v2's x0.63): removing
the boundary tone without a proper replacement pushed the long-period content
(a fraction of the ~883-yr great inequality, seen through a 45-yr window) into
the quadratic trend term, and polynomials diverge when extrapolating an
oscillation. Validation had already flagged it (v3 val 6.0e-3 vs v2 val
2.2e-3): the mistake was not letting validation CHOOSE the basis. v4 therefore
treats the basis itself as a hyperparameter, selected per body together with
k on the validation window:

  configs = {
    lin-edge   linear trend, periods <= window/2, boundary tone allowed  (v2)
    lin-clean  linear trend, periods <= window/2, boundary band excluded
    quad-clean quadratic trend, periods <= window/2, boundary excluded    (v3)
    quad-open  quadratic trend, periods <= full window (min_cycles=1),
               long-period content modelled as sinusoids, which extrapolate
               smoothly instead of diverging like polynomials
  }

Declared lesson for the paper: no fixed functional basis wins across
dynamical regimes; the selection is a hyperparameter like k, chosen per body
on validation, and the test window is still touched exactly once.

Method:
  1. Fit B1 on TRAIN (1975-2019) exactly as in baselines.py.
  2. Compute vector residuals dr(t) = r_true(t) - r_B1(t) on TRAIN.
  3. For each basis config, detect the dominant spectral peaks of the
     COMBINED periodogram of the three residual axes (FFT + Hann taper +
     zero-padding for sub-bin frequency refinement; no hand-picked constants).
  4. For each candidate k in K_GRID, fit per-axis
     [1, t, (t^2 if quad), sin/cos per frequency] by least squares on TRAIN.
  5. Select (config, k) on VALIDATION (2020-2024) by median epsilon. This is
     the ONLY use of validation: M1 is a learning model with hyperparameters,
     so it pays the validation tax that the a-priori baselines do not.
  6. TEST (2025-2026): a single final pass, never used above.

EVALUATION PHILOSOPHY (decided with Moises, 28-nov-2026): the experiment is
not run to confirm the hypothesis at all costs. Each model is evaluated per
body with TWO declared criteria:
  - precision: median/p95 epsilon against JPL Horizons (the declared reference)
  - goodness: how much precision each extra unit of cost buys, computed as
      improvement = eps(best analytic, B0/B1) / eps(M1)      [dimensionless]
      cost_ratio = flops(M1) / flops(best analytic)          [dimensionless]
      goodness   = improvement / cost_ratio
A body FALSIFIES the hypothesis for M1 if eps(M1) >= eps(best analytic)
(i.e. improvement <= 1) while keeping eps <= 1%. Falsification per body is a
RESULT (the dynamical-regime taxonomy), not a failure.

FLOPs (H2, platform-independent): B1 cost + 3 axes x (2k trig evals + trend
terms) x ~15 flops per trig evaluation.

Usage:
  python m1_harmonic.py                     # all 16 bodies -> results/m1_v4
  python m1_harmonic.py --body saturn
  python m1_harmonic.py --body earth --outdir results/m1_v4_earth

Version history (all outputs preserved):
  results/m1      v2 (linear trend, zero-padding x16, boundary tone present)
  results/m1_v3   v3 (quadratic trend, boundary excluded, K_GRID<=48)
  results/m1_v4   v4 (per-body basis selection)   <- current
"""

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

from baselines import (
    load_body,
    fit_b0,
    fit_b1,
    predict,
    epsilon_stats,
    TRAIN_YEARS,
    VAL_YEARS,
    TEST_YEARS,
    FLOPS_B0,
    FLOPS_B1,
)


# ----------------------------------------------------------------------
# Split designs (v5: interleaved validation, preregistered 28-nov-2026)
# ----------------------------------------------------------------------

def jd_hour(jd):
    """Hour of day (0-23, UT) of a Julian Date array. JD .0 = 12:00 UT.

    Uses ROUND, not floor: the stored jd values are truncated to 9 decimals
    (e.g. 2442414.458333333), so a floor turns hour 23 into 22.999... -> 22,
    which empties the 23:00 slice and double-populates hour 22 (diagnosed on
    real data, 28-nov-2026)."""
    frac = np.asarray(jd) % 1.0
    return (np.round(((frac + 0.5) % 1.0) * 24.0).astype(int)) % 24


def load_split(body, mode="hour23"):
    """Return (train_df, val_df, test_df) for the declared split design.

    mode='years'  (v1-v4): train 1975-2019, val 2020-2024 (contiguous tail),
                          test 2025-2026.
    mode='hour23' (v5, preregistered change by Moises 28-nov-2026): train =
                          the 1975-2019 rows at hours 0-22, val = the 23:00
                          rows of 1975-2019 (INTERLEAVED validation spanning
                          the full 45 years, representative of the sample),
                          test 2025-2026 UNCHANGED.

    Rationale (experiment logbook 28-nov-2026): the contiguous val window was
    not representative of the train distribution and over-rewarded bases that
    did not transfer to test (val->test fragility found in v4). The test
    window is never touched by the split redesign. Preregistered predictions:
    (1) interleaved val is interpolation validation -> val medians drop
    sharply; (2) selection inflates toward richer bases; (3) the val->test gap
    widens, quantifying how much of the difficulty is pure extrapolation;
    (4) stable bodies (Earth, Venus, Mars) keep their test performance;
    (5) long-period bodies (Saturn, Uranus, TNOs) may switch config now that
    validation covers the early epochs too.
    mode='random' (v6, preregistered by Moises 28-nov-2026): val = a random
                          1/24 of the 1975-2019 rows (SAME proportion as
                          hour23, fixed declared seed for reproducibility),
                          train = the rest. Fully aperiodic interleave: the
                          strongest version of the "representative sample"
                          hypothesis. Completes the validation-design
                          spectrum: contiguous tail (v4, horizon = years) ->
                          periodic interleave (v5, horizon = 1 h) -> aperiodic
                          random (v6, horizon ~ 1 h, no structure). The test
                          window is UNCHANGED for all designs.
    """
    test_df = load_body(body, TEST_YEARS, "test")
    if mode == "years":
        return (load_body(body, TRAIN_YEARS, "train"),
                load_body(body, VAL_YEARS, "train"),
                test_df)
    full = load_body(body, TRAIN_YEARS, "train")
    if mode == "random":
        rng = np.random.default_rng(20261128)  # declared fixed seed (reproducible)
        n = len(full)
        n_val = n // 24  # same 1/24 proportion as hour23, for comparability
        perm = rng.permutation(n)
        val_mask = np.zeros(n, dtype=bool)
        val_mask[perm[:n_val]] = True
    else:  # hour23
        h = jd_hour(full["jd"].to_numpy())
        val_mask = h == 23
    if not val_mask.any():
        raise RuntimeError(
            f"{body}: split '{mode}' produced an empty validation set")
    return (full[~val_mask].reset_index(drop=True),
            full[val_mask].reset_index(drop=True),
            test_df)

TWOPI = 2.0 * math.pi
DAYS_PER_YEAR = 365.25
K_GRID = [2, 4, 6, 8, 12, 16, 24, 32, 48]
BOUNDARY_EXCLUSION = 1.05  # fraction above fmin excluded when applicable

# (name, quadratic_trend, min_cycles, exclude_boundary)
CONFIGS = [
    ("lin-edge", False, 2.0, False),   # v2 behaviour
    ("lin-clean", False, 2.0, True),
    ("quad-clean", True, 2.0, True),   # v3 behaviour
    ("quad-open", True, 1.0, False),   # long periods as sinusoids
]


# ----------------------------------------------------------------------
# Spectral peak detection (from the residuals themselves)
# ----------------------------------------------------------------------

def combined_top_peaks(res_x, res_y, res_z, dt_days, kmax, min_cycles=2.0,
                       pad=16, exclude_boundary=True):
    """Top spectral peaks of the combined 3-axis periodogram.

    Local maxima of the summed periodogram with a Hann taper and zero-padding
    `pad` for sub-bin frequency refinement (a half-bin frequency error
    accumulates ~2 rad of phase drift by test time and destroys extrapolation;
    diagnosed on Earth in v1). `min_cycles` sets the eligibility floor: peaks
    must complete that many cycles within the OBSERVED window (padding
    refines the grid, it does not create information). With
    `exclude_boundary`, the band just above the floor is removed: in v2 the
    strongest peak of almost every body sat exactly AT the floor and acted as
    a trend absorber (see the experiment logbook, 28-nov-2026).
    """
    n = len(res_x)
    window = np.hanning(n)
    npad = pad * n
    power = np.zeros(npad // 2 + 1)
    for res in (res_x, res_y, res_z):
        spec = np.abs(np.fft.rfft((res - res.mean()) * window, n=npad))
        power += spec ** 2
    freqs = np.fft.rfftfreq(npad, d=dt_days)
    power[0] = 0.0
    fmin = min_cycles / (n * dt_days)
    power[freqs < fmin] = 0.0
    if exclude_boundary:
        power[freqs < fmin * BOUNDARY_EXCLUSION] = 0.0
    peaks = []
    for i in range(1, len(power) - 1):
        if power[i] > power[i - 1] and power[i] >= power[i + 1] and power[i] > 0:
            peaks.append((freqs[i], power[i]))
    peaks.sort(key=lambda p: p[1], reverse=True)
    return peaks[:kmax]


# ----------------------------------------------------------------------
# Harmonic regression of residuals (per axis, shared frequencies)
# ----------------------------------------------------------------------

def design_matrix(t_days, freqs, quadratic=False):
    """Columns: [1, t_years, (t_years^2 if quadratic), sin/cos per freq]."""
    t_yr = t_days / DAYS_PER_YEAR
    cols = [np.ones_like(t_yr), t_yr]
    if quadratic:
        cols.append(t_yr * t_yr)
    for f in freqs:
        w = TWOPI * f * t_days
        cols.append(np.sin(w))
        cols.append(np.cos(w))
    return np.column_stack(cols)


def fit_harmonic(t_days, res, freqs, quadratic=False):
    A = design_matrix(t_days, freqs, quadratic)
    coef, *_ = np.linalg.lstsq(A, res, rcond=None)
    return coef


def eval_harmonic(t_days, coef, freqs, quadratic=False):
    return design_matrix(t_days, freqs, quadratic) @ coef


def flops_m1(k, quadratic=False):
    """B1 + 3 axes x (2k trig + trend terms), ~15 flops per trig eval."""
    return FLOPS_B1 + 3 * (2 * k * 15 + (5 if quadratic else 4))


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------

def run_body(body, outdir, kmax, split_mode="hour23"):
    print(f"=== {body} === (split={split_mode})")
    train_df, val_df, test_df = load_split(body, split_mode)

    fit_b1_ = fit_b1(train_df)
    t_ref = fit_b1_["t_ref"]

    # --- spectrum series: UNIFORM hourly 1975-2019 (all hours) ---
    # In the interleaved split the train set has a 23:00 gap every day; that
    # breaks uniform sampling and would plant a comb of spectral artifacts at
    # multiples of 1 cycle/day. The periodogram is therefore computed on the
    # full 1975-2019 series (uniform 1h), while the LEAST-SQUARES FIT uses
    # only the train rows (0-22h): validation rows never enter any fit. The
    # frequencies are hyperparameter candidates; validation filters them.
    if split_mode in ("hour23", "random"):
        spec_df = load_body(body, TRAIN_YEARS, "train")
    else:
        spec_df = train_df
    jd_spec = spec_df["jd"].to_numpy()
    r_b1_spec = predict(fit_b1_, jd_spec)
    res_spec = spec_df[["x", "y", "z"]].to_numpy() - r_b1_spec
    dt_days = float(np.median(np.diff(jd_spec)))

    # --- fitting series (train rows only) ---
    jd_tr = train_df["jd"].to_numpy()
    r_true_tr = train_df[["x", "y", "z"]].to_numpy()
    r_b1_tr = predict(fit_b1_, jd_tr)
    res_tr = r_true_tr - r_b1_tr
    jd_val = val_df["jd"].to_numpy()
    r_true_val = val_df[["x", "y", "z"]].to_numpy()
    r_b1_val = predict(fit_b1_, jd_val)

    t_tr = jd_tr - t_ref
    t_val = jd_val - t_ref

    # ---- select (config, k) on validation: the ONLY use of validation ----
    config_curves = {}
    best = None  # (val_median, config_name, k, freqs, coefs, quadratic)
    for cfg_name, quadratic, min_cycles, excl in CONFIGS:
        peaks = combined_top_peaks(res_spec[:, 0], res_spec[:, 1], res_spec[:, 2],
                                   dt_days, kmax=kmax,
                                   min_cycles=min_cycles,
                                   exclude_boundary=excl)
        pool = [f for f, _ in peaks]
        curve = []
        for k in K_GRID:
            if k > len(pool):
                break
            freqs = pool[:k]
            coefs = [fit_harmonic(t_tr, res_tr[:, ax], freqs, quadratic)
                     for ax in range(3)]
            r_pred_val = r_b1_val + np.column_stack(
                [eval_harmonic(t_val, coefs[ax], freqs, quadratic)
                 for ax in range(3)]
            )
            stats_val = epsilon_stats(r_pred_val, r_true_val)
            curve.append({"k": k, "val_median": stats_val["median"],
                          "val_p95": stats_val["p95"]})
            if best is None or stats_val["median"] < best[0]:
                best = (stats_val["median"], cfg_name, k, freqs, coefs,
                        quadratic)
        config_curves[cfg_name] = curve
        if curve:
            b = min(curve, key=lambda c: c["val_median"])
            print(f"  [{cfg_name:10s}] best k={b['k']:2d}  "
                  f"val median={b['val_median']:.3e}")

    val_median, cfg_name, best_k, freqs, coefs, quadratic = best
    print(f"  chosen: config={cfg_name}, k={best_k} "
          f"(val median={val_median:.3e})")

    # ---- final model, single test pass ----
    def m1_predict(jd):
        t = np.asarray(jd, dtype=float) - t_ref
        r_b1 = predict(fit_b1_, jd)
        return r_b1 + np.column_stack(
            [eval_harmonic(t, coefs[ax], freqs, quadratic) for ax in range(3)]
        )

    result = {
        "body": body,
        "model": "M1",
        "version": "v5",
        "split_mode": split_mode,
        "chosen_config": cfg_name,
        "quadratic_trend": quadratic,
        "chosen_k": best_k,
        "config_val_curves": config_curves,
        "frequencies_cpd": [float(f) for f in freqs],
        "period_days": [float(1.0 / f) if f > 0 else None for f in freqs],
        "flops_per_point": flops_m1(best_k, quadratic),
        # deployment: everything needed to answer "where is this body at
        # date F?" in O(1), without refitting (used by predict_at.py)
        "b1_fit": fit_b1_,
        "harmonic_coefs": [[float(c) for c in coef] for coef in coefs],
        "windows": {},
    }
    for win_name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        r_true = df[["x", "y", "z"]].to_numpy()
        r_pred = m1_predict(df["jd"].to_numpy())
        stats = epsilon_stats(r_pred, r_true)
        result["windows"][win_name] = stats
        print(f"  M1 {win_name:5s} median={stats['median']:.3e}  "
              f"p95={stats['p95']:.3e}  max={stats['max']:.3e}")

    # ---- comparison with the best analytic baseline ----
    fit_b0_ = fit_b0(train_df)
    result["baseline_comparison"] = {}
    for bname, bfit in (("B0", fit_b0_), ("B1", fit_b1_)):
        r_pred = predict(bfit, test_df["jd"].to_numpy())
        stats = epsilon_stats(r_pred, test_df[["x", "y", "z"]].to_numpy())
        result["baseline_comparison"][bname] = {
            "test_median": stats["median"], "test_p95": stats["p95"],
            "flops": FLOPS_B0 if bname == "B0" else FLOPS_B1,
        }
    best_b = min(("B0", "B1"),
                 key=lambda b: result["baseline_comparison"][b]["test_median"])
    eps_best = result["baseline_comparison"][best_b]["test_median"]
    flops_best = result["baseline_comparison"][best_b]["flops"]
    improvement = eps_best / result["windows"]["test"]["median"]
    cost_ratio = result["flops_per_point"] / flops_best
    result["verdict"] = {
        "best_analytic": best_b,
        "improvement_vs_best_analytic": float(improvement),
        "cost_ratio_vs_best_analytic": float(cost_ratio),
        "goodness": float(improvement / cost_ratio),
        "h1_passes": bool(result["windows"]["test"]["median"] < eps_best),
        "h3_passes": bool(result["windows"]["test"]["median"] <= 0.01),
        "falsifies_H": bool(result["windows"]["test"]["median"] >= eps_best
                            and result["windows"]["test"]["median"] <= 0.01),
    }
    print(f"  verdict: H1={'PASS' if result['verdict']['h1_passes'] else 'FALLS'} "
          f"vs {best_b} (x{improvement:.1f}), H3="
          f"{'PASS' if result['verdict']['h3_passes'] else 'FALLS'}, "
          f"goodness={result['verdict']['goodness']:.2f}")

    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"{body}.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def main():
    ap = argparse.ArgumentParser(description="M1: B1 + harmonic residual model (v4)")
    ap.add_argument("--bodies",
                    default=",".join(sorted(os.listdir("data/raw"))),
                    help="comma-separated body names")
    ap.add_argument("--body", default=None)
    ap.add_argument("--kmax", type=int, default=48,
                    help="max harmonics considered (peak pool)")
    ap.add_argument("--split", default="hour23", choices=["hour23", "years", "random"],
                    help="validation design: hour23 = periodic interleave v5 "
                         "(default), random = aperiodic 1/24 v6, "
                         "years = contiguous v1-v4")
    ap.add_argument("--outdir", default="results/m1_v5",
                    help="output dir (v2/v3/v4/v5 results preserved separately)")
    args = ap.parse_args()
    bodies = [args.body] if args.body else [
        b.strip() for b in args.bodies.split(",") if b.strip()
    ]

    outdir = args.outdir
    summary = []
    verdicts = []
    for body in bodies:
        res = run_body(body, outdir, args.kmax, split_mode=args.split)
        v = res["verdict"]
        for win in ("train", "val", "test"):
            s = res["windows"][win]
            summary.append({
                "body": body, "model": "M1", "window": win,
                "config": res["chosen_config"], "k": res["chosen_k"],
                "n": s["n"], "median": s["median"], "p95": s["p95"],
                "max": s["max"], "flops_per_point": res["flops_per_point"],
            })
        verdicts.append({
            "body": body, "config": res["chosen_config"], "k": res["chosen_k"],
            "test_median": res["windows"]["test"]["median"],
            "test_p95": res["windows"]["test"]["p95"],
            "best_analytic": v["best_analytic"],
            "improvement": v["improvement_vs_best_analytic"],
            "cost_ratio": v["cost_ratio_vs_best_analytic"],
            "goodness": v["goodness"],
            "h1_passes": v["h1_passes"], "h3_passes": v["h3_passes"],
            "falsifies_H": v["falsifies_H"],
        })
    df = pd.DataFrame(summary)
    dv = pd.DataFrame(verdicts)
    os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, "summary.csv"), index=False)
    dv.to_csv(os.path.join(outdir, "verdicts.csv"), index=False)
    print(f"\nSummary written to {outdir}/summary.csv")
    print(f"Verdicts (per body, both criteria) written to {outdir}/verdicts.csv")
    print(dv.to_string(index=False))


if __name__ == "__main__":
    main()
