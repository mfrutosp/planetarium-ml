"""Empirical implementation check of the 1PN additional force (round-4 review,
30-nov-2026). t1_gr.py's implementation_check is ANALYTIC only (Mercury). This
script integrates a two-body system (Sun + planet, osculating a, e) with the
EXACT same gr_additional_forces closure used by the T1+GR control, measures
the perihelion precession per century, and compares it with the analytic
1PN rate 6*pi*GM / (a*(1-e^2)*c^2) per orbit.

Purpose: show whether the Earth anomaly of the T1+GR control could come from
a faulty force term. If the measured rates reproduce the analytic ones for
Mercury, Venus, Earth AND Mars, the force term is certified per planet and
the anomaly must live in the 17-body system / frame / data side, not in the
implementation. If they do not reproduce, the control's Earth result carries
an implementation caveat.

Run from the repo root:  python gr_check.py
Output: printed table + results/t1_gr/implementation_check.json
"""

import json
import math
import os

import numpy as np
import rebound

from t1_gr import make_gr_force, C_AU_PER_DAY

MU = 2.9591220828559115e-4   # sim.G, AU^3/(M_sun day^2)
ARCSEC = 206264.806
DAYS_PER_CENTURY = 36525.0

PLANETS = {
    # body: (a [AU], e) osculating, heliocentric
    "Mercury": (0.387098, 0.205630),
    "Venus":   (0.723332, 0.006772),
    "Earth":   (1.000000, 0.016709),
    "Mars":    (1.523679, 0.093400),
}


def analytic_precession_as_per_century(a, e):
    dvarpi = 6.0 * math.pi * MU / (C_AU_PER_DAY ** 2 * a * (1 - e * e))
    period_d = 2 * math.pi * math.sqrt(a ** 3 / MU)
    orbits_per_century = DAYS_PER_CENTURY / period_d
    return dvarpi * ARCSEC * orbits_per_century


def measure_precession(a, e, n_orbits=60, samples_per_orbit=16):
    """Integrate Sun + planet (started at perihelion, planar) with the same
    1PN force; return the fitted precession slope in arcsec/century."""
    sim = rebound.Simulation()
    sim.G = MU
    sim.integrator = "ias15"
    sim.add(m=1.0)
    r0 = a * (1 - e)
    v0 = math.sqrt(MU * (1 + e) / (a * (1 - e)))
    sim.add(m=0.0, x=r0, y=0.0, z=0.0, vx=0.0, vy=v0, vz=0.0)
    sim.additional_forces = make_gr_force(sim)
    sim.force_is_velocity_dependent = 1

    period = 2 * math.pi * math.sqrt(a ** 3 / MU)
    dt = period / samples_per_orbit
    n_samp = int(n_orbits * samples_per_orbit)
    ts, varpi = [], []
    # longitude of perihelion = direction of the eccentricity vector (planar)
    for k in range(n_samp + 1):
        t = k * dt
        sim.integrate(t)
        p = sim.particles[1]
        s = sim.particles[0]
        # osculating elements from state, RELATIVE TO THE WOBBLING SUN
        r = np.array([p.x - s.x, p.y - s.y, p.z - s.z])
        v = np.array([p.vx - s.vx, p.vy - s.vy, p.vz - s.vz])
        h = np.cross(r, v)
        ev = np.cross(v, h) / MU - r / np.linalg.norm(r)
        w = math.atan2(ev[1], ev[0])
        if varpi and w - varpi[-1] > math.pi:
            w -= 2 * math.pi
        elif varpi and w - varpi[-1] < -math.pi:
            w += 2 * math.pi
        ts.append(t)
        varpi.append(w)
    slope = np.polyfit(np.array(ts), np.array(varpi), 1)[0]
    return slope * ARCSEC * DAYS_PER_CENTURY


def main():
    os.makedirs("results/t1_gr", exist_ok=True)
    out = {}
    print(f"{'planet':>8} {'measured':>9} {'analytic':>9} {'ratio':>6}  "
          "arcsec/century")
    for name, (a, e) in PLANETS.items():
        meas = measure_precession(a, e)
        ana = analytic_precession_as_per_century(a, e)
        out[name] = {"measured_as_per_century": meas,
                     "analytic_as_per_century": ana,
                     "ratio": meas / ana}
        print(f"{name:>8} {meas:>9.2f} {ana:>9.2f} {meas/ana:>6.4f}")
    with open("results/t1_gr/implementation_check.json", "w") as f:
        json.dump(out, f, indent=2)
    print("written: results/t1_gr/implementation_check.json")


if __name__ == "__main__":
    main()
