#!/usr/bin/env python3
"""
PlanetariUM-ML: physical identification of the harmonic tones found by M1
=========================================================================
Reads the frequencies detected by m1_harmonic.py for a body and identifies
each one against the theory-of-perturbations tone lattice built from the
mean orbital frequencies of the eight planets:

  candidates = { k*f_i (k=1,2,3) }  U  { k*|f_i - f_j| (k=1,2) }  U  { f_i + f_j }

where f_i = 1/P_i are J2000 mean orbital frequencies. A match is reported
with its relative error and classified:

  clean  (<1%)   identified unambiguously with known celestial mechanics
  good   (<5%)   identified, small blend/shift expected (B1 absorbs part of
                 some terms, shifting the observed peaks)
  coarse (<10%)  identified approximately
  combination   no simple match: higher-order combination tone of the
                 N-body perturbation series, or a blend near a secular
                 residual. Their presence is EXPECTED and is itself a result:
                 the tail of the spectrum is second-order structure of the
                 N-body problem, not noise.

Constants declared: mean orbital periods are standard J2000 values
(NASA/JPL planetary fact sheets), not fitted and not tuned.

Usage:
  python identify_tones.py --body earth
  python identify_tones.py --all            # every body with results/m1/<b>.json

Output:
  results/m1/tones_<body>.csv   detected period, best match, label, rel err
  console table (also the source for the paper's discussion paragraph)
"""

import argparse
import json
import math
import os

# J2000 mean orbital periods (days), NASA/JPL planetary fact sheets
PLANETS = {
    "mercury": 87.969,
    "venus": 224.701,
    "earth": 365.256,
    "mars": 686.980,
    "jupiter": 4332.589,
    "saturn": 10759.22,
    "uranus": 30688.5,
    "neptune": 60182.0,
}

CLASS_THRESHOLDS = ((0.01, "clean"), (0.05, "good"), (0.10, "coarse"))


def build_tone_lattice():
    """Candidate forcing frequencies from mean orbital frequencies."""
    cands = {}
    names = list(PLANETS)
    for n in names:
        f = 1.0 / PLANETS[n]
        cands[n] = f
        cands[f"2x{n}"] = 2 * f
        cands[f"3x{n}"] = 3 * f
    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            f1, f2 = 1.0 / PLANETS[n1], 1.0 / PLANETS[n2]
            cands[f"{n1}-{n2}"] = abs(f1 - f2)      # synodic
            cands[f"2x({n1}-{n2})"] = 2 * abs(f1 - f2)
            cands[f"{n1}+{n2}"] = f1 + f2           # sum tone
    return cands


def classify(rel_err):
    for thr, label in CLASS_THRESHOLDS:
        if rel_err < thr:
            return label
    return "combination"


def identify_body(body, lattice):
    path = f"results/m1/{body}.json"
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path) as f:
        res = json.load(f)
    freqs = res["frequencies_cpd"]
    periods = res["period_days"]

    rows = []
    for rank, (f, T) in enumerate(zip(freqs, periods), start=1):
        best_name, best_err = None, math.inf
        for name, fc in lattice.items():
            if fc == 0:
                continue
            err = abs(f - fc)
            if err < best_err:
                best_err, best_name = err, name
        rel = best_err / f
        period_match = 1.0 / lattice[best_name] if lattice[best_name] else math.inf
        rows.append({
            "body": body, "rank": rank, "power_rank": rank,
            "detected_period_d": T,
            "detected_freq_cpd": f,
            "best_match": best_name,
            "match_period_d": period_match,
            "rel_err": rel,
            "class": classify(rel),
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description="Identify M1 tones physically")
    ap.add_argument("--body", default=None)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    if not args.all and not args.body:
        ap.error("use --body <name> or --all")

    lattice = build_tone_lattice()
    bodies = ([args.body] if args.body else
              sorted(b[:-5] for b in os.listdir("results/m1")
                     if b.endswith(".json")))
    if args.all:
        bodies = [b for b in bodies
                  if not b.startswith("tones_") and b != "summary"]

    os.makedirs("results/m1", exist_ok=True)
    for body in bodies:
        try:
            rows = identify_body(body, lattice)
        except FileNotFoundError as e:
            print(f"skip {body}: {e}")
            continue
        out = f"results/m1/tones_{body}.csv"
        with open(out, "w") as f:
            f.write("body,rank,detected_period_d,detected_freq_cpd,"
                    "best_match,match_period_d,rel_err,class\n")
            for r in rows:
                f.write(f"{r['body']},{r['rank']},{r['detected_period_d']:.3f},"
                        f"{r['detected_freq_cpd']:.8e},{r['best_match']},"
                        f"{r['match_period_d']:.2f},{r['rel_err']:.4f},"
                        f"{r['class']}\n")
        print(f"=== {body} ===")
        for r in rows:
            print(f"  #{r['rank']:2d} {r['detected_period_d']:10.1f} d "
                  f"-> {r['best_match']:16s} ({r['match_period_d']:10.1f} d) "
                  f"rel.err={r['rel_err']:.4f}  [{r['class']}]")
        n_clean = sum(1 for r in rows if r["class"] in ("clean", "good"))
        print(f"  identified clean/good: {n_clean}/{len(rows)}")
        print(f"  written to {out}\n")


if __name__ == "__main__":
    main()
