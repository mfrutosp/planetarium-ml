"""T1 CONTROL: Newtonian re-integration from RECENT epochs (external review,
29-nov-2026). THE experiment that decides the Letter.

Objection answered: M1 is fitted on 45 yr of Horizons data while T1 integrates
52 yr from the 1975 state. A navigator initializes from a RECENT state, so the
relativistic deficit that makes T1 lose on Mercury may be an artifact of the
long propagation. This control re-integrates the same 17-body system from:

  epoch 2020-01-01 (M1's last fitting epoch; the 2020-2024 validation window
                    was used by M1 only for hyperparameter selection),
  epoch 2025-01-01 (fresh state at the test boundary: the daily-update
                    operational case),

and reports the same test medians on the UNCHANGED test window (2025-2026,
daily checkpoints, daily truth rows, same heliocentric frame convention).

Decision rule (declared in advance):
  - If T1@2020 still loses to M1 on Mercury, the inversion is physics.
  - If T1@2020 beats M1, the long-propagation design carried the headline and
    the Letter must be reframed (cost, not precision, is the learned model's
    argument) or withdrawn. Either way, the paper reports the numbers.

Run from the repo root:  python t1_reinit.py
Output: results/t1_reinit/verdicts_2020.csv, verdicts_2025.csv (printed table)
"""

import json
import os
import time

import numpy as np
import pandas as pd
import rebound

from t1_rebound import GM, GM_SUN, T0, truth_arrays, FLOPS_PER_STEP

TEST_START_JD = 2460676.5   # 2025-01-01 00:00 UT
EPOCHS = {
    "2020": ("train_2020.csv", 2458849.5),   # 2020-01-01 00:00 UT
    "2025": ("test_2025.csv", 2460676.5),    # 2025-01-01 00:00 UT
}

BODIES = sorted(b for b in os.listdir("data/raw")
                if os.path.isdir(os.path.join("data/raw", b)))
assert set(BODIES) == set(GM), f"bodies {BODIES} != GM table"


def state_from_file(body, fname, jd_expected):
    df = pd.read_csv(f"data/raw/{body}/{fname}", nrows=1)
    assert abs(df["jd"].iloc[0] - jd_expected) < 1e-6, \
        f"{body}/{fname}: first row {df['jd'].iloc[0]} != {jd_expected}"
    return df[["x", "y", "z", "vx", "vy", "vz"]].iloc[0].to_numpy()


def build_sim_at(fname, jd_epoch):
    """Same construction as t1_rebound.build_simulation, at a chosen epoch."""
    states = {b: state_from_file(b, fname, jd_epoch) for b in BODIES}
    m = {b: GM[b] / GM_SUN for b in BODIES}
    m_tot = 1.0 + sum(m.values())
    r_bary = np.zeros(3)
    v_bary = np.zeros(3)
    for b in BODIES:
        r_bary += m[b] * states[b][:3]
        v_bary += m[b] * states[b][3:6]
    r_bary /= m_tot
    v_bary /= m_tot

    sim = rebound.Simulation()
    sim.G = 2.9591220828559115e-4   # AU^3 / (M_sun day^2)
    sim.integrator = "ias15"
    sim.dt = 0.01
    sim.add(m=1.0, x=-r_bary[0], y=-r_bary[1], z=-r_bary[2],
            vx=-v_bary[0], vy=-v_bary[1], vz=-v_bary[2])
    order = []
    for b in BODIES:
        s = states[b]
        sim.add(m=m[b], x=s[0] - r_bary[0], y=s[1] - r_bary[1],
                z=s[2] - r_bary[2], vx=s[3] - v_bary[0], vy=s[4] - v_bary[1],
                vz=s[5] - v_bary[2])
        order.append(b)
    return sim, order


def run_epoch(label, fname, jd_epoch, truth, t_end):
    sim, order = build_sim_at(fname, jd_epoch)
    sun_i, idx = 0, {b: 1 + i for i, b in enumerate(order)}
    eps = {b: [] for b in BODIES}
    dts = []  # adaptive step after each checkpoint (cost recording, v2)
    # v3 (Claude r6): cost checkpoints start AT THE EPOCH, not at the test
    # boundary. IAS15's step size is history-dependent (initialized at 0.01,
    # grows over the propagation), so recording only the mature phase
    # (2025+) understated the 2020 run's cost by the growth-phase factor.
    # Daily checkpoints from the epoch; eps still gated to the test window.
    t = jd_epoch + 1.0                      # daily cost checkpoints from epoch
    n = 0
    while t <= t_end:
        sim.integrate(t - jd_epoch)           # RELATIVE time, same convention
        dts.append(sim.dt)
        sun = sim.particles[sun_i]
        r_sun = np.array([sun.x, sun.y, sun.z])
        for b in BODIES:
            jd_arr = truth[b]["jd"]
            i = int(np.searchsorted(jd_arr, t))
            if i >= len(jd_arr) or abs(jd_arr[i] - t) > 1e-3:
                continue
            p = sim.particles[idx[b]]
            r_sim = np.array([p.x, p.y, p.z]) - r_sun
            r_true = truth[b]["xyz"][i]
            rn = np.linalg.norm(r_true)
            if t > TEST_START_JD:
                eps[b].append(np.linalg.norm(r_sim - r_true) / rn)
        t += 1.0
        n += 1
    return eps, np.array(dts)


def main():
    truth = truth_arrays(BODIES)
    t_end = max(truth[b]["jd"].max() for b in BODIES)
    os.makedirs("results/t1_reinit", exist_ok=True)

    m1 = pd.read_csv("results/m1_v4/verdicts.csv") if os.path.exists(
        "results/m1_v4/verdicts.csv") else None

    for label, (fname, jd_epoch) in EPOCHS.items():
        t0w = time.time()
        eps, dts = run_epoch(label, fname, jd_epoch, truth, t_end)

        # --- measured cost (v2, 30-nov-2026): same declared-cost convention
        # as t1_rebound.py (mean adaptive step over the integrated span) ---
        span_d = t_end - jd_epoch
        dt_eff = float(np.mean(dts))
        steps = span_d / dt_eff
        n_epochs = int(round((t_end - TEST_START_JD)))
        summary = {
            "epoch": f"{label}-01-01",
            "span_days": float(span_d),
            "mean_adaptive_dt_days": dt_eff,
            "steps_estimated_total": float(steps),
            "steps_per_epoch_daily": float(steps / max(n_epochs, 1)),
            "flops_per_step_declared": FLOPS_PER_STEP,
            "flops_full_span": float(steps * FLOPS_PER_STEP),
            "flops_per_body_epoch_daily": float(
                steps * FLOPS_PER_STEP / max(n_epochs, 1) / len(BODIES)),
            "note": ("declared theoretical count; steps from mean adaptive "
                     "step (ias15), same convention as results/t1/summary.json"),
        }
        with open(f"results/t1_reinit/summary_{label}.json", "w") as f:
            json.dump(summary, f, indent=2)

        rows = []
        print(f"\n=== T1 re-initialized at {label}-01-01 (test medians) ===")
        print(f"{'body':>10s} {'n_test':>6s} {'test_median':>12s} "
              f"{'M1 median':>12s}")
        for b in BODIES:
            e = np.array(eps[b])
            med = float(np.median(e))
            m1_med = (float(m1.loc[m1["body"] == b, "test_median"].iloc[0])
                      if m1 is not None and (m1["body"] == b).any()
                      else float("nan"))
            rows.append({"body": b, "n_test": len(e),
                         "test_median": med, "m1_median": m1_med,
                         "t1_beats_m1": bool(med < m1_med)})
            print(f"{b:>10s} {len(e):>6d} {med:>12.4e} {m1_med:>12.4e}")
        pd.DataFrame(rows).to_csv(
            f"results/t1_reinit/verdicts_{label}.csv", index=False)
        print(f"cost: mean dt={dt_eff:.4f} d, ~{steps:.0f} steps, "
              f"{summary['flops_per_body_epoch_daily']:.3e} FLOPs/body/epoch "
              f"(daily protocol)")
        print(f"wall: {time.time() - t0w:.1f} s -> "
              f"results/t1_reinit/verdicts_{label}.csv")


if __name__ == "__main__":
    main()
