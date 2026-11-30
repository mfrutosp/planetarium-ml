#!/usr/bin/env python3
"""
PlanetariUM-ML: T1 = REBOUND/IAS15, the high rung of the cost-fidelity ladder
==============================================================================
Integrates the 17-body system (Sun + the 16 experiment bodies) from the common
epoch t0 = 1975-01-01 00:00 UT, with initial conditions taken from the FROZEN
dataset (heliocentric states of the first row of each body's train_1975.csv,
converted to barycentric with declared masses). Everything downstream is pure
physics: no fitting, no validation, no test selection — the a-priori rung.

Accuracy vs Horizons (epsilon on the daily grid, every 30-day checkpoint for
50 years) and cost (declared FLOPs: steps x FLOPs/step) are reported per body
and per horizon. The error/horizon curve feeds the H2 figure.

DECLARED LIMITATION: T1's epsilon against Horizons includes the PHYSICAL
INCOMPLETENESS of the 17-body system (general relativity, moons, massive
asteroids outside the set), not only the numerical error of IAS15 (which is
negligible at this span). Preregistered consequence: Newtonian REBOUND cannot
transport the GR perihelion precession (43"/century), so T1 may LOSE to M1
on Mercury (see logbook, 28-nov-2026, prediction 4).

Cost model (H2, platform-independent declared estimate, conservative):
  FLOPs/step = FORCE_EVALS_PER_STEP x N(N-1)/2 pairs x ~50 FLOPs/pair
  with FORCE_EVALS_PER_STEP = 9 (7-stage Gauss collocation + extrapolation
  stages + error estimation, IAS15). Steps estimated from the MEAN ADAPTIVE
  STEP measured at each checkpoint. This is a theoretical-count protocol,
  consistent with the declared FLOPs of B0/B1/M1.

Usage:
  python t1_rebound.py                 # full run, ~50 yr integration
  python t1_rebound.py --dt-out 30     # checkpoint spacing in days

Requires: pip install rebound

Output:
  results/t1/error_curve.csv    body x checkpoint: horizon (yr), epsilon
  results/t1/verdicts.csv       test window stats per body (daily grid)
  results/t1/summary.json       FLOPs estimates, steps, wall time, constants
"""

import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import rebound

# ---------------------------------------------------------------------- 
# Declared constants
# ----------------------------------------------------------------------
T0 = 2442413.5  # 1975-01-01 00:00 UT

GM_SUN = 1.32712440018e11  # km^3/s^2 (IAU 2015)
# GM values (km^3/s^2), JPL SBDB / IAU 2015. TNO/asteroid masses are
# approximate; their perturbation on the rest is negligible at this span
# (they are integrated mainly to be propagated as members of the system).
GM = {
    "mercury": 2.203187e4,
    "venus": 3.24858599e5,
    "earth": 3.98600435e5,
    "mars": 4.2828375e4,
    "jupiter": 1.26686534e8,
    "saturn": 3.79311879e7,
    "uranus": 5.793939e6,
    "neptune": 6.836527e6,
    "pluto": 1.095e3,        # Pluto system
    "ceres": 62.6284,
    "pallas": 14.30,
    "vesta": 17.79,
    "meliboea": 0.23,
    "haumea": 305.0,
    "makemake": 480.0,
    "eris": 1108.0,
}

FORCE_EVALS_PER_STEP = 9
FLOPS_PER_PAIR = 50
N_BODIES_SYS = 17
FLOPS_PER_STEP = (FORCE_EVALS_PER_STEP
                  * (N_BODIES_SYS * (N_BODIES_SYS - 1) // 2) * FLOPS_PER_PAIR)


def daily_rows(body, kind):
    """Daily-grid rows (00:00 UT) of <kind>_<year>.csv.

    Note: the train files span 1975-2024 (the 2020-2024 validation years are
    stored as train_YYYY.csv, see baselines.py); test files are 2025-2026."""
    frames = []
    years = (range(1975, 2025) if kind == "train" else [2025, 2026])
    for y in years:
        path = f"data/raw/{body}/{kind}_{y}.csv"
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        frac = (df["jd"].to_numpy() % 1.0 + 0.5) % 1.0
        frames.append(df[(frac < 1e-6) | (frac > 1 - 1e-6)])
    return pd.concat(frames, ignore_index=True)


def truth_arrays(bodies):
    """Daily-grid truth: jd array + xyz array per body, sorted, 1975-2026."""
    truth = {}
    for b in bodies:
        df = pd.concat([daily_rows(b, "train"), daily_rows(b, "test")],
                       ignore_index=True).sort_values("jd")
        truth[b] = {
            "jd": df["jd"].to_numpy(),
            "xyz": df[["x", "y", "z"]].to_numpy(),
        }
    return truth


def build_simulation(bodies):
    """17-body barycentric IAS15 simulation initialized from the frozen set."""
    states = {}
    for b in bodies:
        df = pd.read_csv(f"data/raw/{b}/train_1975.csv", nrows=1)
        assert abs(df["jd"].iloc[0] - T0) < 1e-6, f"{b}: first row is not t0"
        states[b] = df[["x", "y", "z", "vx", "vy", "vz"]].iloc[0].to_numpy()
    # heliocentric -> barycentric (masses in solar masses via GM ratios)
    m = {b: GM[b] / GM_SUN for b in bodies}
    m_tot = 1.0 + sum(m.values())
    r_bary = np.zeros(3)
    v_bary = np.zeros(3)
    for b in bodies:
        r_bary += m[b] * states[b][:3]
        v_bary += m[b] * states[b][3:6]
    r_bary /= m_tot
    v_bary /= m_tot

    sim = rebound.Simulation()
    # G = k^2 with k = 0.01720209895 rad/day (Gaussian constant):
    # units AU^3 / (M_sun day^2); masses in M_sun, time in days.
    sim.G = 2.9591220828559115e-4
    sim.integrator = "ias15"
    sim.dt = 0.01  # initial step; IAS15 adapts
    # Sun at barycentric position -r_bary
    sim.add(m=1.0, x=-r_bary[0], y=-r_bary[1], z=-r_bary[2],
            vx=-v_bary[0], vy=-v_bary[1], vz=-v_bary[2])
    order = []
    for b in bodies:
        s = states[b]
        sim.add(m=m[b], x=s[0] - r_bary[0], y=s[1] - r_bary[1],
                z=s[2] - r_bary[2], vx=s[3] - v_bary[0], vy=s[4] - v_bary[1],
                vz=s[5] - v_bary[2])
        order.append(b)
    return sim, order


def epsilon_at(truth, t):
    """Relative position error vs Horizons nearest daily row at epoch t."""
    jds = truth["jd"]
    i = np.searchsorted(jds, t)
    i = min(max(i, 1), len(jds) - 1)
    if abs(jds[i] - t) > 1.0:  # no truth within 1 day
        return None, None
    r_true = truth["xyz"][i]
    return r_true, np.linalg.norm(r_true)


def main():
    ap = argparse.ArgumentParser(description="T1: REBOUND/IAS15 rung")
    ap.add_argument("--dt-out", type=float, default=30.0,
                    help="checkpoint spacing in days (default 30)")
    args = ap.parse_args()

    bodies = sorted(b for b in os.listdir("data/raw")
                    if os.path.isdir(os.path.join("data/raw", b)))
    assert set(bodies) == set(GM), f"bodies {bodies} != GM table"

    truth = truth_arrays(bodies)
    sim, order = build_simulation(bodies)

    t_end = max(truth[b]["jd"].max() for b in bodies)
    t_wall0 = time.time()

    rows = []
    dts = []
    eps_acc = {b: [] for b in bodies}      # (horizon_yr, eps) checkpoints
    test_pts = {b: [] for b in bodies}     # test-window (r_pred, r_true)

    t = T0
    ck = 0
    while t < t_end:
        t = min(t + args.dt_out, t_end)
        # REBOUND time starts at sim.t = 0, our epoch is T0: integrate in
        # RELATIVE time. (v0 bug, 28-nov-2026: passing the absolute JD made
        # the first checkpoint integrate ~2.4 million days = ~6700 years,
        # producing order-unity epsilons from random orbital phases.)
        sim.integrate(t - T0)
        dts.append(sim.dt)
        ck += 1
        # FRAME CONSISTENCY (design decision, 28-nov-2026): the integration is
        # barycentric (required for self-consistent N-body dynamics), but the
        # dataset reference frame is HELIOCENTRIC (Horizons center=Sun).
        # Output is converted back: r_helio = r_bary - r_sun_bary. Without
        # this the epsilon is dominated by the solar barycentric wobble
        # (~0.0075 AU, Jupiter-driven), scaling as 1/r per body and peaked
        # at the 12-yr Jupiter period — a frame offset, not dynamics.
        sun = sim.particles[0]
        r_sun = np.array([sun.x, sun.y, sun.z])
        for b in bodies:
            r_true, r_norm = epsilon_at(truth[b], t)
            if r_true is None:
                continue
            p = sim.particles[1 + order.index(b)]
            r_sim = np.array([p.x, p.y, p.z]) - r_sun
            eps = np.linalg.norm(r_sim - r_true) / r_norm
            horizon_yr = (t - T0) / 365.25
            eps_acc[b].append((horizon_yr, eps))
            if t > 2460676.5:  # 2025-01-01
                test_pts[b].append((r_sim, r_true))

    wall = time.time() - t_wall0

    # ---- outputs ----
    os.makedirs("results/t1", exist_ok=True)
    with open("results/t1/error_curve.csv", "w") as f:
        f.write("body,horizon_yr,epsilon\n")
        for b in bodies:
            for hy, e in eps_acc[b]:
                f.write(f"{b},{hy:.3f},{e:.6e}\n")

    verdicts = []
    for b in bodies:
        pts = test_pts[b]
        rp = np.array([p[0] for p in pts])
        rt = np.array([p[1] for p in pts])
        eps = np.linalg.norm(rp - rt, axis=1) / np.linalg.norm(rt, axis=1)
        verdicts.append({
            "body": b, "n_test": len(pts),
            "test_median": float(np.median(eps)),
            "test_p95": float(np.percentile(eps, 95)),
            "test_max": float(eps.max()),
            "eps_1yr": float(np.median([e for hy, e in eps_acc[b]
                                        if hy < 1.05])),
            "eps_10yr": float(np.median([e for hy, e in eps_acc[b]
                                         if 9.5 < hy < 10.5])),
            "eps_25yr": float(np.median([e for hy, e in eps_acc[b]
                                         if 24.5 < hy < 25.5])),
        })
    dv = pd.DataFrame(verdicts)
    dv.to_csv("results/t1/verdicts.csv", index=False)

    dt_eff = float(np.mean(dts))
    span_d = t_end - T0
    steps_total = span_d / dt_eff
    summary = {
        "model": "T1", "integrator": "ias15", "bodies": bodies,
        "t0_jd": T0, "t_end_jd": float(t_end), "span_days": float(span_d),
        "checkpoints": ck, "dt_out_days": args.dt_out,
        "mean_adaptive_dt_days": dt_eff,
        "steps_estimated_total": steps_total,
        "force_evals_per_step_declared": FORCE_EVALS_PER_STEP,
        "flops_per_step_declared": FLOPS_PER_STEP,
        "flops_full_span": float(steps_total * FLOPS_PER_STEP),
        "flops_per_horizon_yr": float(FLOPS_PER_STEP * 365.25 / dt_eff),
        "wall_seconds": wall,
        "cost_model_note": ("declared theoretical count; steps from mean "
                            "adaptive step; 9 force evals/step, 136 pairs, "
                            "50 flops/pair. Consistent with B0/B1/M1 "
                            "declared-cost protocol."),
    }
    with open("results/t1/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(dv.to_string(index=False))
    print(f"\nmean adaptive dt = {dt_eff:.4f} d  -> "
          f"~{steps_total:.0f} steps for {span_d/365.25:.1f} yr")
    print(f"declared cost: {FLOPS_PER_STEP} FLOPs/step, "
          f"{summary['flops_full_span']:.3e} FLOPs full span "
          f"({summary['flops_per_horizon_yr']:.2e} per year of horizon)")
    print(f"wall time: {wall:.1f} s")
    print("written: results/t1/error_curve.csv, verdicts.csv, summary.json")


if __name__ == "__main__":
    main()
