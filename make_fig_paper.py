"""Figure for the companion paper (CMDA): the Mercury result and its controls.

Panel A: test-window epsilon(t) for Mercury, daily cadence:
    T1      (Newtonian 17-body, from 1975)  -- sits on the GR deficit line
    T1+GR   (1PN-corrected, from 1975)      -- x32 below T1
    M1      (learned harmonic, refit v4 config)
    B1      (Kepler + fitted secular drift) -- 122 ops, absorbs GR from data
    GR deficit line (43"/century over 52 yr)
    horizontal medians of T1@2020 and T1@2025 (re-initialization controls)
Panel B: cost-fidelity ladder for Mercury in the no-update regime,
single random query semantics (B0, B1, M1, T1@1975).

Consistency gates: the M1 refit must reproduce the stored test median, the
T1 curve must match the stored verdict, and the GR curve the stored GR
verdict; the figure aborts otherwise.

Run from the repo root (after t1_rebound.py --dt-out 1 and t1_gr.py):
    python make_fig_paper.py
Outputs: results/figures/fig_mercury_controls.pdf/.png/.csv
"""

import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baselines import load_body, fit_b1, predict, FLOPS_B0, FLOPS_B1
from m1_harmonic import load_split, combined_top_peaks, fit_harmonic, eval_harmonic
from t1_rebound import T0, daily_rows

BODY = "mercury"
CFG = ("lin-edge", False, 2.0, False)   # chosen v4 config for Mercury
K = 48
ARCSEC_PER_CENTURY = 43.0
SPAN_YEARS = 51.9
TOL = 0.05
TEST_START_JD = 2460676.5

EPS_GR = np.radians(ARCSEC_PER_CENTURY / 3600.0) * (SPAN_YEARS / 100.0)

# ---------------------------------------------------------------- M1 (v4 refit)
train_df, val_df, test_df = load_split(BODY, mode="years")
fit_b1 = fit_b1(train_df)
t_ref = fit_b1["t_ref"]
jd_tr = train_df["jd"].to_numpy()
res = train_df[["x", "y", "z"]].to_numpy() - predict(fit_b1, jd_tr)
dt_days = float(np.median(np.diff(jd_tr)))
_, _, min_cycles, exclude_boundary = CFG
freqs = [f for f, _ in combined_top_peaks(res[:, 0], res[:, 1], res[:, 2],
                                         dt_days, kmax=K,
                                         min_cycles=min_cycles,
                                         exclude_boundary=exclude_boundary)]
assert len(freqs) == K
t_days_tr = jd_tr - t_ref
coefs = [fit_harmonic(t_days_tr, res[:, ax], freqs, quadratic=False)
         for ax in range(3)]


def m1_predict(jd):
    t_days = np.asarray(jd, dtype=float) - t_ref
    H = np.column_stack([eval_harmonic(t_days, c, freqs, quadratic=False)
                         for c in coefs])
    return predict(fit_b1, jd) + H


def eps_series(r_pred, r_true):
    return (np.linalg.norm(r_pred - r_true, axis=1)
            / np.linalg.norm(r_true, axis=1))


m1_median_hourly = float(np.median(
    eps_series(m1_predict(test_df["jd"].to_numpy()),
               test_df[["x", "y", "z"]].to_numpy())))

test_daily = daily_rows(BODY, "test").sort_values("jd").reset_index(drop=True)
eps_m1 = eps_series(m1_predict(test_daily["jd"].to_numpy()),
                    test_daily[["x", "y", "z"]].to_numpy())
eps_b1 = eps_series(predict(fit_b1, test_daily["jd"].to_numpy()),
                    test_daily[["x", "y", "z"]].to_numpy())

# ---------------------------------------------------------------- T1 curves
curve = pd.read_csv("results/t1/error_curve.csv")
mc = curve[(curve["body"] == BODY)
           & (curve["horizon_yr"] * 365.25 + T0 >= TEST_START_JD)]
jd_t1 = T0 + mc["horizon_yr"].to_numpy() * 365.25
eps_t1 = mc["epsilon"].to_numpy()

gr_curve = pd.read_csv("results/t1_gr/error_curve.csv")
mg = gr_curve[(gr_curve["body"] == BODY)
              & (gr_curve["horizon_yr"] * 365.25 + T0 >= TEST_START_JD)]
jd_gr = T0 + mg["horizon_yr"].to_numpy() * 365.25
eps_gr = mg["epsilon"].to_numpy()

re20 = pd.read_csv("results/t1_reinit/verdicts_2020.csv")
re25 = pd.read_csv("results/t1_reinit/verdicts_2025.csv")
med_2020 = float(re20.loc[re20["body"] == BODY, "test_median"].iloc[0])
med_2025 = float(re25.loc[re25["body"] == BODY, "test_median"].iloc[0])

# ---------------------------------------------------------------- checks
with open(f"results/m1_v7/{BODY}.json") as f:
    stored = json.load(f)
stored_m1 = stored["windows"]["test"]["median"]
t1v = pd.read_csv("results/t1/verdicts.csv")
stored_t1 = float(t1v.loc[t1v["body"] == BODY, "test_median"].iloc[0])
grv = pd.read_csv("results/t1_gr/verdicts.csv")
stored_gr = float(grv.loc[grv["body"] == BODY, "test_median"].iloc[0])

ok_m1 = abs(m1_median_hourly / stored_m1 - 1.0) < TOL
ok_t1 = abs(float(np.median(eps_t1)) / stored_t1 - 1.0) < TOL
ok_gr = abs(float(np.median(eps_gr)) / stored_gr - 1.0) < TOL
print(f"consistency M1 refit : {m1_median_hourly:.4e} vs stored "
      f"{stored_m1:.4e}  -> {'PASS' if ok_m1 else 'FAIL'}")
print(f"consistency T1 curve : {np.median(eps_t1):.4e} vs stored "
      f"{stored_t1:.4e}  -> {'PASS' if ok_t1 else 'FAIL'}")
print(f"consistency GR curve : {np.median(eps_gr):.4e} vs stored "
      f"{stored_gr:.4e}  -> {'PASS' if ok_gr else 'FAIL'}")
print(f"GR deficit line       : {EPS_GR:.4e}")
if not (ok_m1 and ok_t1 and ok_gr):
    raise SystemExit("consistency FAILED: figure would not match the paper")

# ---------------------------------------------------------------- panel B data
b0_eps = stored["baseline_comparison"]["B0"]["test_median"]
b1_eps = stored["baseline_comparison"]["B1"]["test_median"]
with open("results/t1/summary.json") as f:
    F_T1 = json.load(f)["flops_full_span"] / 16.0   # single-query, per body
ladder_x = [FLOPS_B0, FLOPS_B1, stored["flops_per_point"], F_T1]
ladder_y = [b0_eps, b1_eps, stored_m1, stored_t1]

# ---------------------------------------------------------------- figure
plt.rcParams.update({"font.size": 8.5, "axes.linewidth": 0.7})
fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.3))

yr = lambda jd: 2000.0 + (jd - 2451545.0) / 365.25

axA.plot(yr(jd_t1), eps_t1, color="#D55E00", lw=1.2, label="T1 (Newtonian, 1975)")
axA.plot(yr(jd_gr), eps_gr, color="#009E73", lw=1.2, label="T1+GR (1PN, 1975)")
axA.plot(yr(test_daily["jd"].to_numpy()), eps_m1, color="#0072B2", lw=1.2,
         label="M1 (learned)")
axA.plot(yr(test_daily["jd"].to_numpy()), eps_b1, color="0.45", lw=1.0,
         ls="--", label="B1 (Kepler+secular, 122 ops)")
axA.axhline(EPS_GR, color="k", ls=":", lw=1.0)
axA.text(0.985, EPS_GR * 1.12, "GR deficit, 43''/cy over 52 yr",
         transform=axA.get_yaxis_transform(), ha="right", fontsize=6.5)
axA.axhline(med_2020, color="#D55E00", lw=0.8, ls=":")
axA.axhline(med_2025, color="#D55E00", lw=0.8, ls="-.")
axA.text(0.985, med_2020 * 1.2, "T1@2020 median",
         transform=axA.get_yaxis_transform(), ha="right", fontsize=6.5,
         color="#D55E00")
axA.text(0.985, med_2025 * 1.3, "T1@2025 median",
         transform=axA.get_yaxis_transform(), ha="right", fontsize=6.5,
         color="#D55E00")
axA.set_yscale("log")
axA.set_xlabel("Year (test window)")
axA.set_ylabel(r"$\epsilon = |\Delta \mathbf{r}| / |\mathbf{r}|$")
axA.set_title("Mercury, test window 2025-2026", fontsize=9)
axA.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22),
           ncol=2, fontsize=6.5)
axA.set_ylim(8e-7, 4e-4)
axA.tick_params(direction="in", top=True, right=True)

axB.loglog(ladder_x, ladder_y, "o-", color="0.3", lw=0.9, ms=4.5)
# at the T1 cost slot: physics (T1+GR, same 52-yr propagation, negligible
# extra per-step cost) recovers precision; information (T1@2020) is drawn at
# its OWN declared cost (7-yr propagation, summary_2020.json)
with open("results/t1_reinit/summary_2020.json") as f:
    F_T1_RE20 = json.load(f)["flops_full_span"] / 16.0
axB.plot([F_T1, F_T1_RE20], [stored_gr, med_2020], "o", color="#009E73",
         ms=5.0, zorder=5)
axB.annotate("T1+GR", xy=(F_T1, stored_gr),
             xytext=(0.86, 0.10), textcoords="axes fraction", ha="right",
             fontsize=6.5, color="#009E73")
axB.annotate("T1@2020", xy=(F_T1_RE20, med_2020),
             xytext=(0.82, 0.30), textcoords="axes fraction", ha="left",
             fontsize=6.5, color="#009E73")
for x, y, c, n in zip(ladder_x, ladder_y,
                     ["0.5", "0.5", "#0072B2", "#D55E00"],
                     ["B0", "B1", "M1", "T1"]):
    axB.plot(x, y, "o", color=c, ms=5.5)
# label every rung by fixed offset from its own point so no annotation
# can be read as belonging to a neighbouring rung
axB.annotate("B0", xy=(ladder_x[0], ladder_y[0]),
             xytext=(7, -4), textcoords="offset points",
             fontsize=6.5, color="0.3")
axB.annotate("M1", xy=(ladder_x[2], ladder_y[2]),
             xytext=(7, 5), textcoords="offset points",
             fontsize=6.5, color="#0072B2")
axB.annotate("B1\n122 ops", xy=(ladder_x[1], ladder_y[1]),
             xytext=(7, 5), textcoords="offset points", ha="left",
             fontsize=7.5)
axB.annotate("T1\n" + rf"$1.1\times10^8$ ops", xy=(ladder_x[3], ladder_y[3]),
             xytext=(0.68, 0.62), textcoords="axes fraction", ha="center",
             fontsize=7.5)
axB.set_xlim(60, 8e8)
axB.set_xlabel(r"declared operations per query")
axB.set_ylabel(r"test median $\epsilon$")
axB.set_title("Cost-fidelity ladder, Mercury", fontsize=9)
axB.tick_params(direction="in", top=True, right=True)

fig.tight_layout(pad=0.6)
os.makedirs("results/figures", exist_ok=True)
fig.savefig("results/figures/fig_mercury_controls.pdf")
fig.savefig("results/figures/fig_mercury_controls.png", dpi=300)

pd.DataFrame({
    "jd": np.concatenate([jd_t1, jd_gr, test_daily["jd"].to_numpy(),
                          test_daily["jd"].to_numpy()]),
    "series": (["T1"] * len(jd_t1) + ["T1_GR"] * len(jd_gr)
               + ["M1"] * len(test_daily) + ["B1"] * len(test_daily)),
    "epsilon": np.concatenate([eps_t1, eps_gr, eps_m1, eps_b1]),
}).to_csv("results/figures/fig_mercury_controls.csv", index=False)
print("written: results/figures/fig_mercury_controls.pdf/.png/.csv")
