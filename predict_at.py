#!/usr/bin/env python3
"""
PlanetariUM-ML: predict_at.py — the operational demo of H2
==============================================================================
Answers the deployment question of the paper in one command:

    Where is the barycenter of body X at date F, and what did it cost?

Uses the fitted M1 v4 model stored in results/m1_v4/<body>.json (B1 fit +
harmonic coefficients, no refitting) and evaluates the position at any Julian
date in O(1) — RANDOM ACCESS to time. The integrator alternative (REBOUND/
IAS15 from the common t0 = 1975-01-01) must MARCH from t0 to the query date,
so its cost grows with the horizon while this predictor's does not: that
asymmetry, measured in FLOPs, is H2.

Usage:
  python predict_at.py --body saturn --date "2032-07-13 14:00"
  python predict_at.py --body earth  --date 2032-07-13T14:00 --frame ecliptic

Output: ICRF (or ecliptic) position in AU, the model's declared epsilon class
per body (from the test verdicts), and the theoretical FLOPs per point.
"""

import argparse
import datetime as dt
import json
import math
import os

import numpy as np

from baselines import solve_kepler

TWOPI = 2.0 * math.pi
DAYS_PER_YEAR = 365.25


def jd_from_isocal(s):
    """UTC calendar date -> Julian Date (no relativistic niceties needed)."""
    d = dt.datetime.fromisoformat(s)
    unix = dt.datetime(1970, 1, 1)
    return 2440587.5 + (d - unix).total_seconds() / 86400.0


def b1_position(fit, jd):
    """B1 (Kepler + secular) position at a single JD (AU, ICRF)."""
    t = jd - fit["t_ref"]
    Om = (fit["Omega0"] + fit["dOmega"] * t) % TWOPI
    om = (fit["omega0"] + fit["domega"] * t) % TWOPI
    M = (fit["M0"] + fit["n"] * t) % TWOPI
    a, e, inc = fit["a"], fit["e"], fit["i"]
    E = solve_kepler(M, e)
    x_orb = a * (math.cos(E) - e)
    y_orb = a * math.sqrt(1.0 - e * e) * math.sin(E)
    cO, sO = math.cos(Om), math.sin(Om)
    cw, sw = math.cos(om), math.sin(om)
    ci, si = math.cos(inc), math.sin(inc)
    x = (cO * cw - sO * sw * ci) * x_orb + (-cO * sw - sO * cw * ci) * y_orb
    y = (sO * cw + cO * sw * ci) * x_orb + (-sO * sw + cO * cw * ci) * y_orb
    z = (sw * si) * x_orb + (cw * si) * y_orb
    return np.array([x, y, z])


def harmonic_delta(model, jd):
    """Harmonic residual correction at a single JD (AU, ICRF)."""
    fit = model["b1_fit"]
    t_days = jd - fit["t_ref"]
    t_yr = t_days / DAYS_PER_YEAR
    quad = model.get("quadratic_trend", False)
    freqs = model["frequencies_cpd"]
    coefs = model["harmonic_coefs"]
    base = [1.0, t_yr] + ([t_yr * t_yr] if quad else [])
    out = []
    for ax in range(3):
        val = coefs[ax][0] + coefs[ax][1] * t_yr
        if quad:
            val += coefs[ax][2] * t_yr * t_yr
        j = 3 if quad else 2
        for fi, f in enumerate(freqs):
            w = TWOPI * f * t_days
            val += coefs[ax][j + 2 * fi] * math.sin(w)
            val += coefs[ax][j + 2 * fi + 1] * math.cos(w)
        out.append(val)
    return np.array(out)


def icrf_to_ecliptic(r):
    """Rotation from ICRF to the ecliptic frame (obliquity J2000)."""
    eps = math.radians(23.43928)
    c, s = math.cos(eps), math.sin(eps)
    x, y, z = r
    return np.array([x, c * y + s * z, -s * y + c * z])


def main():
    ap = argparse.ArgumentParser(description="M1 position query (H2 demo)")
    ap.add_argument("--body", required=True)
    ap.add_argument("--date", required=True,
                    help="ISO date, e.g. '2032-07-13 14:00' or 2032-07-13T14:00")
    ap.add_argument("--frame", choices=["icrf", "ecliptic"], default="icrf")
    ap.add_argument("--model", default="results/m1_v4",
                    help="dir with the fitted <body>.json (default results/m1_v4)")
    args = ap.parse_args()

    path = os.path.join(args.model, f"{args.body}.json")
    if not os.path.exists(path):
        raise SystemExit(f"no fitted model at {path}: run m1_harmonic.py first")
    with open(path) as f:
        model = json.load(f)

    jd = jd_from_isocal(args.date)
    r = b1_position(model["b1_fit"], jd) + harmonic_delta(model, jd)
    if args.frame == "ecliptic":
        r = icrf_to_ecliptic(r)

    years_from_t0 = (jd - 2442413.5) / 365.25  # t0 = 1975-01-01 00:00
    print(f"Body      : {args.body}")
    print(f"Date (UTC): {args.date}   (JD {jd:.6f}, "
          f"{years_from_t0:.2f} yr from t0 = 1975-01-01)")
    print(f"Config    : {model.get('chosen_config', '?')}  "
          f"k={model.get('chosen_k', '?')}  "
          f"({model.get('version', 'v4')})")
    print(f"Position  : x={r[0]:+.9f}  y={r[1]:+.9f}  z={r[2]:+.9f}  AU "
          f"({args.frame})")
    print(f"|r|       : {np.linalg.norm(r):.9f} AU")
    print(f"Cost      : {model['flops_per_point']:.0f} FLOPs per point, "
          f"independent of the {years_from_t0:.1f}-yr horizon "
          f"(random access; an integrator must march from t0)")
    print(f"Reference : fitted against JPL Horizons; test-window median "
          f"epsilon for this body: {model['windows']['test']['median']:.2e}")


if __name__ == "__main__":
    main()
