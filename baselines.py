#!/usr/bin/env python3
"""
PlanetariUM-ML: analytic baselines B0 (pure Kepler) and B1 (Kepler + secular)
==============================================================================
Computes the two lower rungs of the cost-fidelity ladder, per body:

  B0  Pure two-body Keplerian propagation. Orbital elements are taken from the
      first training state vector (epoch t_ref) and propagated with constant
      elements. This is the FLOOR of the paper's claim (weak baseline).

  B1  Kepler + secular drift. Osculating elements are sampled every
      --fit-every days across the TRAIN window (1975-2019 only); the secular
      angles (Omega, omega) and the mean anomaly M are unwrapped and fitted
      with a linear trend in time (least squares). At prediction time the
      elements drift linearly and Kepler is solved. This is the REAL baseline
      of hypothesis H1.

Windows (fixed BEFORE any model training, decision 28-nov-2026):
  TRAIN      1975-2019  (fit B0/B1 here, and nothing else)
  VALIDATION 2020-2024   (carved out of the raw "train_20xx" chunks; reported
                         for reference, not used to fit these baselines)
  TEST       2025-2026   (single final pass, NEVER used above)

Metrics: epsilon = |r_pred - r_true| / |r_true| against JPL Horizons
(the declared reference; never "observed real position"). Reported as
median and p95 per window, plus a horizon breakdown of the test window.

FLOPs: reported as analytic estimates per predicted point (see FLOPS_*),
consistent with the cost metric of hypothesis H2 (platform-independent).

Usage:
  python baselines.py                       # all 16 bodies
  python baselines.py --bodies earth,meliboea
  python baselines.py --body earth          # synonym of --bodies earth

Output:
  results/baselines/<body>.json   per-body metrics + fitted elements
  results/baselines/summary.csv   one row per body x model
"""

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

# Gaussian gravitational constant: k^2 = GM_sun in AU^3/day^2
K_GAUSS = 0.01720209895
MU_SUN = K_GAUSS * K_GAUSS

TWOPI = 2.0 * math.pi

# Windows, decided before training (see docstring)
TRAIN_YEARS = list(range(1975, 2020))    # fit window: 1975-2019
VAL_YEARS = list(range(2020, 2025))      # validation: 2020-2024 (report only)
TEST_YEARS = [2025, 2026]                # single final pass

# Analytic FLOP estimates per predicted point (H2 cost metric).
# B0: 1 Kepler solve (5 Newton iters x ~12 flops) + 2 rotations (~30) + setup
FLOPS_B0 = 5 * 12 + 30 + 20
# B1: B0 + 3 linear drift updates (3 x 2 flops) + angle wraps
FLOPS_B1 = FLOPS_B0 + 3 * 2 + 6

BODY_DIRS = sorted(
    d for d in os.listdir("data/raw") if os.path.isdir(os.path.join("data/raw", d))
) if os.path.isdir("data/raw") else []

# Horizons of the test-window breakdown (days since test start)
TEST_HORIZONS_DAYS = [1, 7, 30, 90, 180, 365, 730]


# ----------------------------------------------------------------------
# Two-body mechanics
# ----------------------------------------------------------------------

def state_to_elements(r, v, mu=MU_SUN):
    """State vector -> classical elements (a, e, i, Omega, omega, M)."""
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    rn = np.linalg.norm(r)
    vn = np.linalg.norm(v)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    # semi-major axis from vis-viva
    energy = 0.5 * vn * vn - mu / rn
    a = -mu / (2.0 * energy)
    # eccentricity vector
    ev = (np.cross(v, h) / mu) - r / rn
    e = np.linalg.norm(ev)
    # inclination
    i = math.acos(max(-1.0, min(1.0, h[2] / hn)))
    # node line
    nvec = np.array([-h[1], h[0], 0.0])
    nn = np.linalg.norm(nvec)
    if nn > 1e-12:
        Omega = math.atan2(nvec[1], nvec[0]) % TWOPI
    else:
        Omega = 0.0
    if e > 1e-9 and nn > 1e-12:
        omega = math.acos(max(-1.0, min(1.0, np.dot(nvec, ev) / (nn * e))))
        if ev[2] < 0:
            omega = TWOPI - omega
    else:
        omega = 0.0
    # true anomaly then eccentric anomaly then mean anomaly
    if e > 1e-9:
        nu = math.acos(max(-1.0, min(1.0, np.dot(ev, r) / (e * rn))))
        if np.dot(r, v) < 0:
            nu = TWOPI - nu
        E = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(nu / 2.0),
                             math.sqrt(1.0 + e) * math.cos(nu / 2.0))
    else:
        nu = 0.0
        E = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(nu / 2.0),
                             math.sqrt(1.0 + e) * math.cos(nu / 2.0))
    M = (E - e * math.sin(E)) % TWOPI
    return a, e, i, Omega, omega, M


def solve_kepler(M, e, tol=1e-12, maxiter=20):
    """Newton solver for the eccentric anomaly."""
    E = M if e < 0.8 else math.pi
    for _ in range(maxiter):
        f = E - e * math.sin(E) - M
        fp = 1.0 - e * math.cos(E)
        dE = f / fp
        E -= dE
        if abs(dE) < tol:
            break
    return E % TWOPI


def elements_to_position(a, e, i, Omega, omega, M, mu=MU_SUN):
    """Classical elements -> heliocentric position vector."""
    E = solve_kepler(M % TWOPI, e)
    x_orb = a * (math.cos(E) - e)
    y_orb = a * math.sqrt(1.0 - e * e) * math.sin(E)
    cO, sO = math.cos(Omega), math.sin(Omega)
    cw, sw = math.cos(omega), math.sin(omega)
    ci, si = math.cos(i), math.sin(i)
    # rotation: perifocal -> ecliptic/equatorial (R_z(Omega) R_x(i) R_z(omega))
    x = (cO * cw - sO * sw * ci) * x_orb + (-cO * sw - sO * cw * ci) * y_orb
    y = (sO * cw + cO * sw * ci) * x_orb + (-sO * sw + cO * cw * ci) * y_orb
    z = (sw * si) * x_orb + (cw * si) * y_orb
    return np.array([x, y, z])


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------

def load_body(body, years, kind):
    """Concatenate data/raw/<body>/<kind>_<year>.csv for the given years."""
    frames = []
    for y in years:
        path = f"data/raw/{body}/{kind}_{y}.csv"
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True)
    return df


def epsilon_stats(r_pred, r_true):
    """epsilon = |dr| / |r|: median, p95, max."""
    dr = np.linalg.norm(r_pred - r_true, axis=1)
    rt = np.linalg.norm(r_true, axis=1)
    eps = dr / rt
    return {
        "n": int(len(eps)),
        "median": float(np.median(eps)),
        "p95": float(np.percentile(eps, 95)),
        "max": float(np.max(eps)),
    }


# ----------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------

def fit_b0(train_df):
    """B0: elements from the FIRST train state vector, frozen forever."""
    row = train_df.iloc[0]
    a, e, i, Om, om, M = state_to_elements(
        [row.x, row.y, row.z], [row.vx, row.vy, row.vz]
    )
    return {
        "model": "B0",
        "t_ref": float(row.jd),
        "a": a, "e": e, "i": i,
        "Omega0": Om, "dOmega": 0.0,
        "omega0": om, "domega": 0.0,
        "M0": M, "n": math.sqrt(MU_SUN / a ** 3),
    }


def fit_b1(train_df, fit_every_days=30.0):
    """B1: secular linear drifts of Omega, omega and M fitted on TRAIN only.

    Osculating elements are sampled every `fit_every_days` across the whole
    train window; angles are unwrapped; Omega, omega and M get a linear
    least-squares trend; a, e, i are taken as the median (assumed constant).
    """
    jd = train_df["jd"].to_numpy()
    # sample epochs: one every fit_every_days, nearest available row
    t0 = float(np.median(jd))
    ts = np.arange(jd[0], jd[-1] + 1.0, fit_every_days)
    idx = np.searchsorted(jd, ts)
    idx = idx[(idx < len(jd))]
    rows = train_df.iloc[idx]
    n_samp = len(rows)

    A_s, E_s, I_s = [], [], []
    Om_s, om_s, M_s = [], [], []
    jds_s = rows["jd"].to_numpy()
    for k in range(n_samp):
        row = rows.iloc[k]
        a, e, inc, Om, om, M = state_to_elements(
            [row.x, row.y, row.z], [row.vx, row.vy, row.vz]
        )
        A_s.append(a)
        E_s.append(e)
        I_s.append(inc)
        Om_s.append(Om)
        om_s.append(om)
        M_s.append(M)

    A_s, E_s, I_s = np.array(A_s), np.array(E_s), np.array(I_s)
    Om_s, om_s, M_s = np.array(Om_s), np.array(om_s), np.array(M_s)

    dt = jds_s - t0

    def linfit(angles, valid):
        """Unwrap + linear fit of an angle series; returns (x0, dx/dt) at t0."""
        if np.sum(valid) < 3:
            return float(np.median(angles[valid]) if np.any(valid) else 0.0), 0.0
        ang = np.unwrap(angles[valid])
        A = np.vstack([np.ones(np.sum(valid)), dt[valid]]).T
        coef, *_ = np.linalg.lstsq(A, ang, rcond=None)
        return float(coef[0]), float(coef[1])

    # guards against element singularities
    om_valid = E_s > 1e-3
    Om_valid = I_s > 1e-3
    om0, dom = linfit(om_s, om_valid)
    Om0, dOm = linfit(Om_s, Om_valid)
    M0, n = linfit(M_s, np.ones(n_samp, dtype=bool))

    return {
        "model": "B1",
        "t_ref": t0,
        "fit_every_days": fit_every_days,
        "n_samples": n_samp,
        "a": float(np.median(A_s)),
        "e": float(np.median(E_s)),
        "i": float(np.median(I_s)),
        "Omega0": Om0, "dOmega": dOm,
        "omega0": om0, "domega": dom,
        "M0": M0 % TWOPI, "n": n,
        "domega_note": "omega drift fitted only where e>1e-3" if not om_valid.all() else "",
        "dOmega_note": "Omega drift fitted only where i>1e-3" if not Om_valid.all() else "",
    }


def predict(fit, times_jd):
    """Propagate a fitted baseline (B0 or B1) to the given JDs."""
    dt = np.asarray(times_jd, dtype=float) - fit["t_ref"]
    Om = fit["Omega0"] + fit["dOmega"] * dt
    om = fit["omega0"] + fit["domega"] * dt
    M = fit["M0"] + fit["n"] * dt
    out = np.empty((len(dt), 3))
    for k in range(len(dt)):
        out[k] = elements_to_position(fit["a"], fit["e"], fit["i"],
                                      Om[k] % TWOPI, om[k] % TWOPI, M[k])
    return out


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------

def run_body(body, outdir, fit_every_days):
    print(f"=== {body} ===")
    train_df = load_body(body, TRAIN_YEARS, "train")
    val_df = load_body(body, VAL_YEARS, "train")
    test_df = load_body(body, TEST_YEARS, "test")

    fits = {
        "B0": fit_b0(train_df),
        "B1": fit_b1(train_df, fit_every_days),
    }

    result = {"body": body, "fits": fits, "windows": {}}
    for win_name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        r_true = df[["x", "y", "z"]].to_numpy()
        jd = df["jd"].to_numpy()
        result["windows"][win_name] = {}
        for name, fit in fits.items():
            r_pred = predict(fit, jd)
            stats = epsilon_stats(r_pred, r_true)
            stats["flops_per_point"] = FLOPS_B0 if name == "B0" else FLOPS_B1
            result["windows"][win_name][name] = stats
            print(f"  {name}  {win_name:5s}  median={stats['median']:.3e}  "
                  f"p95={stats['p95']:.3e}  max={stats['max']:.3e}")

    # test-window horizon breakdown (days since test start)
    jd_test = test_df["jd"].to_numpy()
    t_start = jd_test[0]
    d_since = jd_test - t_start
    horizon_rows = []
    for name, fit in fits.items():
        r_pred = predict(fit, jd_test)
        eps = np.linalg.norm(r_pred - test_df[["x", "y", "z"]].to_numpy(), axis=1) \
            / np.linalg.norm(test_df[["x", "y", "z"]].to_numpy(), axis=1)
        for h in TEST_HORIZONS_DAYS:
            m = d_since <= h
            if m.sum() == 0:
                continue
            horizon_rows.append({
                "model": name, "horizon_days": h, "n": int(m.sum()),
                "median": float(np.median(eps[m])),
                "p95": float(np.percentile(eps[m], 95)),
            })
    result["horizons"] = horizon_rows

    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"{body}.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--bodies", default=",".join(BODY_DIRS) or "earth",
                    help="comma-separated body names (dirs under data/raw)")
    ap.add_argument("--body", default=None, help="single body (synonym)")
    ap.add_argument("--fit-every", type=float, default=30.0,
                    help="days between element samples for B1 (default 30)")
    args = ap.parse_args()
    if args.body:
        bodies = [args.body]
    else:
        bodies = [b.strip() for b in args.bodies.split(",") if b.strip()]

    outdir = "results/baselines"
    summary = []
    for body in bodies:
        res = run_body(body, outdir, args.fit_every)
        for name in ("B0", "B1"):
            for win in ("train", "val", "test"):
                s = res["windows"][win][name]
                summary.append({
                    "body": body, "model": name, "window": win,
                    "n": s["n"], "median": s["median"], "p95": s["p95"],
                    "max": s["max"], "flops_per_point": s["flops_per_point"],
                })
    df = pd.DataFrame(summary)
    os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, "summary.csv"), index=False)
    print(f"\nSummary written to {outdir}/summary.csv")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
