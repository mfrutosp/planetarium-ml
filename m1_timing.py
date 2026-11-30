"""M1/B1 MEASURED EVALUATION TIME (Claude pre-submission round, 29-nov-2026).

"Declared estimates, not benchmarks" is the limitation a computing journal
is most likely to flag. This script adds one measured column next to the
declared FLOPs: wall-clock time of a SINGLE-QUERY evaluation of M1 (the
v7-selected configuration per body, rebuilt deterministically) and of B1,
on the machine that runs it. No embedded hardware claimed; the point is a
measured value alongside the declared one, same machine, same convention.

Per body it mirrors the make_fig_paper.py M1 recipe exactly: B1 fit on the
train split, spectrum of the residuals, harmonic fit at the stored k, and
times m1_predict / B1 predict on N single random queries (one jd per call,
array of length 1) drawn from the test span.

Run from the repo root:  python m1_timing.py
Output: results/m1_timing/timing.csv + printed table
"""

import json
import os
import platform
import time

import numpy as np
import pandas as pd

from baselines import load_body, fit_b1, predict
from m1_harmonic import CONFIGS, load_split, combined_top_peaks, \
    fit_harmonic, eval_harmonic

N_QUERIES = 2000
OUTDIR = "results/m1_timing"
BODIES = sorted(b for b in os.listdir("data/raw")
                if os.path.isdir(os.path.join("data/raw", b)))


def build_m1(body):
    """Rebuild M1 for `body` from the stored v7 selection (deterministic)."""
    with open(f"results/m1_v7/{body}.json") as f:
        sel = json.load(f)
    cfg_name, k, quadratic = (sel["chosen_config"], int(sel["chosen_k"]),
                               bool(sel["quadratic_trend"]))
    if k == 0:                      # B1-pure: M1 IS B1 (v7 semantics)
        return None, None, None, None
    cfg = next(c for c in CONFIGS if c[0] == cfg_name)
    _, _, min_cycles, exclude_boundary = cfg

    train_df, _, _ = load_split(body, mode="years")
    fit = fit_b1(train_df)
    t_ref = fit["t_ref"]
    jd_tr = train_df["jd"].to_numpy()
    res = train_df[["x", "y", "z"]].to_numpy() - predict(fit, jd_tr)
    dt_days = float(np.median(np.diff(jd_tr)))
    freqs = [f for f, _ in combined_top_peaks(
        res[:, 0], res[:, 1], res[:, 2], dt_days, kmax=k,
        min_cycles=min_cycles, exclude_boundary=exclude_boundary)][:k]
    t_days_tr = jd_tr - t_ref
    coefs = [fit_harmonic(t_days_tr, res[:, ax], freqs, quadratic)
             for ax in range(3)]
    return fit, t_ref, freqs, (coefs, quadratic)


def time_single(fn, jds, n=N_QUERIES):
    """Median wall-clock seconds per SINGLE-query call (array length 1)."""
    rng = np.random.default_rng(0)
    q = rng.choice(jds, size=n, replace=False)
    ts = []
    for jd in q:
        t0 = time.perf_counter()
        fn(np.array([jd], dtype=float))
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    print(platform.platform())
    print(f"{N_QUERIES} single queries per body, median per-call time\n")

    rows = []
    for body in BODIES:
        fit, t_ref, freqs, extra = build_m1(body)
        if fit is None:                      # k=0: time B1 only
            train_df, _, test_df = load_split(body, mode="years")
            fit = fit_b1(train_df)
            jds = test_df["jd"].to_numpy()
            t_b1 = time_single(lambda j: predict(fit, j), jds)
            rows.append({"body": body, "k": 0, "n_freq": 0,
                         "b1_us_per_query": t_b1 * 1e6,
                         "m1_us_per_query": t_b1 * 1e6})
            print(f"{body:>9}  k=0 (B1)   B1 {t_b1*1e6:8.2f} us/query")
            continue
        coefs, quadratic = extra
        _, _, test_df = load_split(body, mode="years")
        jds = test_df["jd"].to_numpy()

        def m1_predict(jd):
            t_days = np.asarray(jd, dtype=float) - t_ref
            H = np.column_stack([
                eval_harmonic(t_days, c, freqs, quadratic) for c in coefs])
            return predict(fit, jd) + H

        t_b1 = time_single(lambda j: predict(fit, j), jds)
        t_m1 = time_single(m1_predict, jds)
        rows.append({"body": body, "k": len(freqs), "n_freq": len(freqs),
                     "b1_us_per_query": t_b1 * 1e6,
                     "m1_us_per_query": t_m1 * 1e6})
        print(f"{body:>9}  k={len(freqs):<3}       B1 {t_b1*1e6:8.2f}"
              f"   M1 {t_m1*1e6:8.2f} us/query")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUTDIR, "timing.csv"), index=False)
    print(f"\nwritten: {OUTDIR}/timing.csv")


if __name__ == "__main__":
    main()
