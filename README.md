# PlanetariUM-ML

Machine learning on half a century of solar system dynamics: how far can a model predict the motion of the planets before its error exceeds 1% of the distance to the Sun?

PlanetariUM-ML is a research project studying the predictability limits of orbital motion through machine learning. It uses the hourly state vectors of 16 solar system bodies across almost 52 years of high-precision ephemeris data as a benchmark for sequence modeling and long-horizon time-series prediction.

**Companion paper:** *PlanetariUM-ML: How far can statistical learning go in solar system ephemerides?* (Frutos Plaza, 2026). The paper evaluates a cost-fidelity ladder of models (Keplerian drift baselines, a learned harmonic model, a 17-body REBOUND/IAS15 Newtonian integration) against the JPL Horizons reference, with three controls separating the physics from the design. The development history behind the paper is documented in [HISTORIAL.md](HISTORIAL.md).

## Dataset

The full dataset is archived and citable:

> **PlanetariUM-ML: Hourly state vectors of 16 solar system bodies from JPL Horizons, 1975-2026**
> [https://doi.org/10.5281/zenodo.24574075](https://doi.org/10.5281/zenodo.24574075)

- **Source:** JPL Horizons (Jet Propulsion Laboratory, NASA), retrieved in a single session on 27 November 2026, 01:30 CET, and frozen as downloaded. Query configuration: heliocentric vectors (center 500@10), reference plane FRAME on ICRF axes, output units AU and AU/day, epochs in TDB, default DE440/441 solution.
- **Bodies:** the eight planets (Earth as the Earth-Moon barycenter), the four IAU-recognised dwarf planets (Pluto, Eris, Haumea, Makemake), and four main-belt asteroids (Ceres, Vesta, Pallas, Meliboea).
- **Format:** Cartesian state vectors (x, y, z in AU; vx, vy, vz in AU/day), ICRF heliocentric frame, hourly cadence, 7,281,040 rows in total (455,065 per body).
- **Protocol split (fixed before any model training, used throughout the paper):** training 1975-2019, validation 2020-2024 (hyperparameter selection only), test 2025-2026 (evaluated once per model version). A second, untouched window (train 1975-2009, validation 2010-2014, test 2015-2019) was used once for the frozen-protocol transfer test.

The dataset is fully reproducible with the fetcher in this repository (see below), which retrieves the same data from the public JPL Horizons API. Note that JPL may update its ephemeris solutions over time, so a re-generated dataset is physically equivalent but not guaranteed to be bit-identical to the archived version. For the exact data used in the paper, use the DOI.

## Repository structure

```
planetarium-ml/
├── planetarium_fetch.py   # Fetcher + merge tool (download, status, merge)
├── baselines.py            # B0/B1: Keplerian orbits with fitted secular drift
├── m1_harmonic.py         # M1: harmonic regression machinery on B1 residuals
├── m1_v7.py               # Final selection protocol (v7, incl. the k=0 candidate)
├── t1_rebound.py          # T1: 17-body REBOUND/IAS15 Newtonian integration
├── t1_gr.py               # Control 1: 1PN-corrected integration (T1+GR)
├── gr_check.py            # 1PN certification: isolated two-body tests per planet
├── t1_reinit.py           # Control 2: re-integration from recent states
├── refit_2024.py          # Control 3: symmetric-update refit through 2024
├── m1_pseudo.py           # Frozen-protocol run on the untouched second window
├── m1_timing.py           # Measured per-query wall-clock times (context)
├── make_fig_paper.py      # Paper Figure 1 (Mercury result and its controls)
├── split_check.py         # Validation-design comparison (contiguous vs interleaved)
├── identify_tones.py      # Physical identification of detected frequencies
├── predict_at.py          # Operational: query any model at an arbitrary date
├── HISTORIAL.md           # Public experiment logbook (paper Section 6)
├── data/                  # Not tracked: regenerate with the fetcher or use the DOI
└── results/               # Per-version and control outputs (see HISTORIAL.md)
```

`data/` is excluded from version control (see `.gitignore`): regenerate it locally with the fetcher, or download the frozen version from Zenodo.

## Usage

Requires Python 3.10+ with `requests`, `pandas`, `numpy` and `rebound` (+ `reboundx` for the 1PN control).

```bash
# Download all raw chunks from JPL Horizons (resumable, cached in data/raw/)
python planetarium_fetch.py download

# Check download progress per body
python planetarium_fetch.py status

# Merge raw chunks into the final dataset
python planetarium_fetch.py merge

# Reproduce the paper's pipeline (in order)
python baselines.py          # B0/B1 fits and test medians
python t1_rebound.py         # T1 integration and error curves
python m1_v7.py              # final M1 protocol (Tables 1 and 3)
python t1_gr.py              # Control 1 (T1+GR)
python t1_reinit.py          # Control 2 (T1@2020, T1@2025)
python refit_2024.py         # Control 3 (B1@2024, M1@2024)
python m1_pseudo.py          # second-window transfer test (Table 4)
python make_fig_paper.py     # Figure 1 (regenerates results/figures/)
```

Each script writes its outputs under `results/` and is idempotent against
already-fitted bodies. The per-version results already in `results/` are the
archived outputs of the development history in [HISTORIAL.md](HISTORIAL.md).

## Citation

If you use this dataset or code, please cite the Zenodo record:

```bibtex
@dataset{frutos_plaza_2026_planetariumml,
  author  = {Frutos Plaza, Mois{\'e}s},
  title   = {{PlanetariUM-ML}: Hourly state vectors of 16 solar system bodies from {JPL} {Horizons}, 1975-2026},
  year    = {2026},
  doi     = {10.5281/zenodo.24574075},
  url     = {https://doi.org/10.5281/zenodo.24574075}
}
```

## License

The dataset is derived from public JPL Horizons data (NASA/JPL-Caltech) and is distributed under CC-BY 4.0. The code in this repository is released under the MIT license.

## Acknowledgements

Ephemeris data provided by the Jet Propulsion Laboratory's Horizons system, a service of the Solar System Dynamics Group of NASA/JPL-Caltech.
