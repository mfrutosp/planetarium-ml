"""T1 CONTROL: Newtonian + 1PN (general relativity) integration.
(external review, 29-nov-2026). The mechanism test. No reboundx needed.

reboundx 5.1.0 does not compile on MSVC (variable-length arrays in
gr_full.c, unsupported by the Microsoft C compiler), so the dominant
post-Newtonian correction is implemented here directly as a REBOUND
additional force: the standard 1PN two-body term around the Sun
(harmonic gauge, Sun dominant mass):

    a_PN = GM/(c^2 r^3) * [ (4GM/r - v^2) * r_vec + 4 (r.v) * v_vec ]

with r, v relative to the Sun. This reproduces the Schwarzschild 1PN
perihelion advance 6*pi*GM/(c^2 a (1-e^2)) per orbit, i.e. the 43"/century
of Mercury (2PN and planet-cross terms are omitted; 1PN carries the effect).
Implementation check printed below from the analytic formula.

Decision rule (declared in advance):
  - If Mercury's test median drops from 1.1e-4 toward 1e-5 or below, the GR
    attribution is CONFIRMED, and the paper gains the honest caveat: an
    integrator with GR would not lose; the data-fitted models buy what it
    buys, at bounded cost.
  - If Mercury barely moves, the mechanism is something else and the GR
    story must be reworked.

Run from the repo root:  python t1_gr.py
Output: results/t1_gr/verdicts.csv (+ printed table)
"""

import math
import os
import time

import numpy as np
import pandas as pd
import rebound

from t1_rebound import GM, T0, build_simulation, truth_arrays

C_AU_PER_DAY = 173.144632674   # speed of light in our units (AU, day, M_sun)
TEST_START_JD = 2460676.5      # 2025-01-01 00:00 UT

bodies = sorted(b for b in os.listdir("data/raw")
                if os.path.isdir(os.path.join("data/raw", b)))
assert set(bodies) == set(GM)


MU_SUN_SIM = 2.9591220828559115e-4   # sim.G: AU^3/(M_sun day^2)


def make_gr_force(sim):
    """REBOUND 5 calls additional_forces with ONE argument (a POINTER to the
    C simulation struct). Instead of unwrapping the ctypes pointer, we close
    over the Python Simulation object and ignore the callback argument."""
    def gr_additional_forces(reb_sim):
        mu = MU_SUN_SIM
        mu_c2 = mu / (C_AU_PER_DAY ** 2)
        ps = sim.particles
        sun = ps[0]
        for i in range(1, sim.N):
            p = ps[i]
            dx, dy, dz = p.x - sun.x, p.y - sun.y, p.z - sun.z
            dvx, dvy, dvz = p.vx - sun.vx, p.vy - sun.vy, p.vz - sun.vz
            r2 = dx * dx + dy * dy + dz * dz
            r = math.sqrt(r2)
            rv = dx * dvx + dy * dvy + dz * dvz
            v2 = dvx * dvx + dvy * dvy + dvz * dvz
            f = mu_c2 / (r2 * r)      # mu_c2 / r^3
            k = 4.0 * mu / r - v2
            p.ax += f * (k * dx + 4.0 * rv * dvx)
            p.ay += f * (k * dy + 4.0 * rv * dvy)
            p.az += f * (k * dz + 4.0 * rv * dvz)
    return gr_additional_forces


def implementation_check():
    """Analytic precession from the same formula, for the paper record."""
    mu = 2.9591220828559115e-4    # sim.G: AU^3/(M_sun day^2)
    a, e = 0.387098, 0.205630     # Mercury
    dvarpi = 6.0 * math.pi * mu / (C_AU_PER_DAY ** 2 * a * (1 - e * e))
    per_orbit_as = dvarpi * 206264.806
    orbits_per_century = 100.0 / (2 * math.pi * math.sqrt(a ** 3 / mu) / 365.25)
    print("implementation check (1PN analytic): Mercury precession "
          f"{per_orbit_as * orbits_per_century:.1f} arcsec/century "
          "(expected 43.0)")


def main():
    implementation_check()
    truth = truth_arrays(bodies)
    sim, order = build_simulation(bodies)
    sim.additional_forces = make_gr_force(sim)
    sim.force_is_velocity_dependent = 1
    print("1PN additional force active (Sun dominant, velocity-dependent)")

    t_end = max(truth[b]["jd"].max() for b in bodies)
    idx = {b: 1 + i for i, b in enumerate(order)}

    eps = {b: [] for b in bodies}
    curve = []
    t0w = time.time()
    t = T0
    while t < t_end:
        t = min(t + 1.0, t_end)          # DAILY checkpoints (declared protocol)
        sim.integrate(t - T0)
        sun = sim.particles[0]
        r_sun = np.array([sun.x, sun.y, sun.z])
        for b in bodies:
            jd_arr = truth[b]["jd"]
            i = int(np.searchsorted(jd_arr, t))
            if i >= len(jd_arr) or abs(jd_arr[i] - t) > 1e-3:
                continue
            p = sim.particles[idx[b]]
            r_sim = np.array([p.x, p.y, p.z]) - r_sun
            r_true = truth[b]["xyz"][i]
            rn = np.linalg.norm(r_true)
            e = np.linalg.norm(r_sim - r_true) / rn
            curve.append((b, (t - T0) / 365.25, e))
            if t > TEST_START_JD:
                eps[b].append(e)

    os.makedirs("results/t1_gr", exist_ok=True)
    rows = []
    newton = pd.read_csv("results/t1/verdicts.csv")
    print(f"\n=== T1 + 1PN GR (test medians, daily protocol) ===")
    print(f"{'body':>10s} {'n_test':>6s} {'GR median':>12s} {'Newtonian':>12s}")
    for b in bodies:
        e = np.array(eps[b])
        med = float(np.median(e))
        nw = float(newton.loc[newton["body"] == b, "test_median"].iloc[0])
        rows.append({"body": b, "n_test": len(e),
                     "test_median": med, "newton_median": nw,
                     "gr_improvement": nw / med})
        print(f"{b:>10s} {len(e):>6d} {med:>12.4e} {nw:>12.4e}")
    pd.DataFrame(rows).to_csv("results/t1_gr/verdicts.csv", index=False)
    with open("results/t1_gr/error_curve.csv", "w") as f:
        f.write("body,horizon_yr,epsilon\n")
        for b, hy, e in curve:
            f.write(f"{b},{hy:.3f},{e:.6e}\n")
    print(f"wall: {time.time() - t0w:.1f} s -> results/t1_gr/verdicts.csv, "
          "error_curve.csv")
    print("\nCheck: Mercury GR-median should fall well below the 1.1e-4 "
          "Newtonian value if the GR attribution is right.")


if __name__ == "__main__":
    main()
