#!/usr/bin/env python3
"""
PlanetariUM-ML: split_check.py — audit each split in ORBITAL ELEMENT SPACE
==============================================================================
The representativity hypothesis of the validation set (Moises, 28-nov-2026) is
about the ORBIT, not the timestamp: a validation set is representative if it
samples the same distribution of orbital elements as the training data. This
script measures it: for each body and each split design, it reports the
sample size, time coverage, and the distribution of a, e, i (median and p95 of
key orbital quantities derived from the state vectors via baselines.py).

Checks performed per body and split (train / val / test):
  - n rows, jd range (temporal coverage)
  - hour histogram (cadence sanity, catches the 23:00 slice)
  - median and p95 of a, e, i, and the radius |r| (geometry actually seen)

Also flags bodies whose window contains fewer than ~1 full orbit (TNOs,
Neptune): their element distribution is truncated BY CONSTRUCTION, which is
the physical explanation for their M1 behaviour (see logbook 28-nov-2026).

Usage:
  python split_check.py --body mars
  python split_check.py --split hour23
  python split_check.py --split years

Output: console report + results/split_check_<split>.csv
"""

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

from baselines import (
    load_body,
    state_to_elements,
    K_GAUSS,
    TRAIN_YEARS,
    VAL_YEARS,
    TEST_YEARS,
)


def jd_hour(jd):
    frac = np.asarray(jd) % 1.0
    return (np.round(((frac + 0.5) % 1.0) * 24.0).astype(int)) % 24


def load_split(body, mode):
    test_df = load_body(body, TEST_YEARS, "test")
    if mode == "years":
        return (load_body(body, TRAIN_YEARS, "train"),
                load_body(body, VAL_YEARS, "train"),
                test_df)
    full = load_body(body, TRAIN_YEARS, "train")
    h = jd_hour(full["jd"].to_numpy())
    val_mask = h == 23
    return (full[~val_mask].reset_index(drop=True),
            full[val_mask].reset_index(drop=True),
            test_df)


def elements_summary(df, max_rows=20000):
    """Median/p95 of orbital elements on a subsample of the split."""
    n = len(df)
    if n == 0:
        return None
    step = max(1, n // max_rows)
    rows = df.iloc[::step]
    a_s, e_s, i_s, r_s = [], [], [], []
    for _, row in rows.iterrows():
        a, e, inc, Om, om, M = state_to_elements(
            [row.x, row.y, row.z], [row.vx, row.vy, row.vz])
        a_s.append(a)
        e_s.append(e)
        i_s.append(math.degrees(inc))
        r_s.append(math.sqrt(row.x**2 + row.y**2 + row.z**2))
    a_s, e_s, i_s, r_s = map(np.array, (a_s, e_s, i_s, r_s))
    return {
        "n": n,
        "jd0": float(df["jd"].min()), "jd1": float(df["jd"].max()),
        "a_med": float(np.median(a_s)), "a_p95": float(np.percentile(a_s, 95)),
        "e_med": float(np.median(e_s)),
        "i_med": float(np.median(i_s)),
        "r_med": float(np.median(r_s)), "r_p95": float(np.percentile(r_s, 95)),
    }


def main():
    ap = argparse.ArgumentParser(description="Audit splits in element space")
    ap.add_argument("--body", default=None)
    ap.add_argument("--split", default="hour23", choices=["hour23", "years"])
    args = ap.parse_args()

    bodies = ([args.body] if args.body else
              sorted(b for b in os.listdir("data/raw")
                     if os.path.isdir(os.path.join("data/raw", b))))

    rows = []
    for body in bodies:
        try:
            train_df, val_df, test_df = load_split(body, args.split)
        except FileNotFoundError as e:
            print(f"skip {body}: {e}")
            continue
        print(f"=== {body} === (split={args.split})")
        for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
            s = elements_summary(df)
            if s is None:
                print(f"  {name:5s} EMPTY")
                continue
            hours = np.bincount(jd_hour(df["jd"].to_numpy()), minlength=24)
            n_hours = int((hours > 0).sum())
            rec = {"body": body, "split": args.split, "set": name, **s,
                   "hours_covered": n_hours}
            rows.append(rec)
            print(f"  {name:5s} n={s['n']:7d}  jd {s['jd0']:.1f}→{s['jd1']:.1f}  "
                  f"a={s['a_med']:.6f}  e={s['e_med']:.3e}  i={s['i_med']:6.2f}°  "
                  f"|r|={s['r_med']:.4f}  hours={n_hours}")
        # orbit coverage: how many orbits does the 1975-2019 window contain?
        train_span = (train_df["jd"].max() - train_df["jd"].min()) \
            if len(train_df) else 0
        a_med = rows[-3]["a_med"] if len(rows) >= 3 else float("nan")
        # T = 2*pi*sqrt(a^3/mu) with mu = K_GAUSS^2 (AU^3/day^2)
        period_days = (2 * math.pi * math.sqrt(a_med ** 3) / K_GAUSS
                       if a_med else float("nan"))
        orbits = train_span / period_days if period_days else float("nan")
        print(f"  window orbits ~ {orbits:.1f} (span {train_span:.0f} d, "
              f"T_orb {period_days:.0f} d)")

    outdir = "results"
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"split_check_{args.split}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
