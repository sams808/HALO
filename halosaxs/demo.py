"""A small synthetic series with known parameters, written as a ready-to-run project (``halo demo FOLDER``).

Five curves on one q grid (1/Å), in absolute units (1/cm):

    ref_a, ref_b   two batches of a featureless reference powder: grain power law + flat level
    plain          the same kind of curve with a higher flat level: nothing to find
    textured       grain law + flat level + a Teubner-Strey structure (spacing 50 nm, correlation length 20 nm)
    particles      grain law + flat level + Schulz spheres (mean radius 12 nm, relative width 0.2, volume fraction 1 %)

Every curve is smeared with the Gaussian resolution written in its dQ column (the same quadrature as the fit), then
given 2 % multiplicative Gaussian noise from a fixed seed. The uncertainty column is 3 % of I (a total uncertainty)
and the statistical one 1.5 %. The values the fit should recover are in ``TRUTH`` and in ``demo_truth.csv``.
Nothing here is measured data.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from halosaxs.core.models import SphereSchulz, TeubnerStrey
from halosaxs.core.resolution import smear_points

SEED = 5
N_POINTS = 60
Q_MIN_INV_A, Q_MAX_INV_A = 0.0026, 0.7
REL_DQ = 0.04                       # dQ / q, Gaussian standard deviation
REL_NOISE = 0.02
REL_SIGMA_TOTAL = 0.03
REL_SIGMA_STAT = 0.015
CONTRAST_1E10_CM2 = 8.0             # sphere - matrix contrast used to build and to fit the "particles" curve

TRUTH: Dict[str, Dict[str, float]] = {
    "textured": {"ts_d_nm": 50.0, "ts_xi_nm": 20.0},
    "particles": {"sph_R_nm": 12.0, "sph_sig_rel": 0.2, "sph_phi": 0.01},
}
REFERENCES = {"plain": "ref_a", "textured": "ref_b", "particles": "ref_a"}
_ORDER = ("ref_a", "ref_b", "plain", "textured", "particles")


def q_grid_inv_A() -> np.ndarray:
    return np.logspace(np.log10(Q_MIN_INV_A), np.log10(Q_MAX_INV_A), N_POINTS)


def _models():
    ts, sph = TeubnerStrey(), SphereSchulz()
    return {
        "ref_a": lambda q: 1.0e-8 * q ** -4.15 + 0.05,
        "ref_b": lambda q: 1.3e-8 * q ** -4.25 + 0.05,
        "plain": lambda q: 1.4e-8 * q ** -4.15 + 0.30,
        "textured": lambda q: 1.0e-8 * q ** -4.25 + 0.40 + ts.eval(q, S=400.0, d=500.0, xi=200.0),
        "particles": lambda q: 1.2e-8 * q ** -4.15 + 0.30 + sph.eval(q, phi=0.01, R=120.0, sig=0.2,
                                                                     drho=CONTRAST_1E10_CM2),
    }


def curves(seed: int = SEED) -> Dict[str, pd.DataFrame]:
    """The five curves as tables with the columns the loader recognises."""
    rng = np.random.default_rng(seed)
    q = q_grid_inv_A()
    dq = REL_DQ * q
    out: Dict[str, pd.DataFrame] = {}
    models = _models()
    for name in _ORDER:                                     # fixed order: the noise of a curve depends on it
        clean = smear_points(models[name], q, dq, n_nodes=20)
        i_cm = clean * (1.0 + rng.normal(0.0, REL_NOISE, q.size))
        out[name] = pd.DataFrame({
            "q_A": q, "I_cm": i_cm, "sigma_total_cm": REL_SIGMA_TOTAL * i_cm, "sigma_stat_cm": REL_SIGMA_STAT * i_cm,
            "dQ_A": dq, "smeared_flag": (q < 0.0035).astype(int),
        })
    return out


def write_demo(folder: str, seed: int = SEED, force: bool = False) -> str:
    """Write the curves, the samples and series tables, the truth table and ``demo_project.json`` under ``folder``.
    Returns the path of the project file. Refuses to overwrite an existing project unless ``force``."""
    folder = os.path.abspath(folder)
    project = os.path.join(folder, "demo_project.json")
    if os.path.exists(project) and not force:
        raise FileExistsError(f"{project} exists (use --force to overwrite)")
    cdir = os.path.join(folder, "curves")
    os.makedirs(cdir, exist_ok=True)
    written: List[str] = []
    for name, df in curves(seed).items():
        p = os.path.join(cdir, f"{name}.dat")
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f"# HALO synthetic demo curve '{name}' (seed {seed}); not measured data\n")
            df.to_csv(fh, sep="\t", index=False, float_format="%.9g")
        written.append(p)

    pd.DataFrame({
        "sample": list(_ORDER),
        "contrast_1e10cm2": [np.nan, np.nan, np.nan, np.nan, CONTRAST_1E10_CM2],
        "x_value": [0, 0, 1, 2, 3],
    }).to_csv(os.path.join(folder, "demo_samples.csv"), index=False)
    pd.DataFrame({
        "sample": list(_ORDER), "panel_row": [0] * 5, "panel_col": [0] * 5, "stack_index": [0, 1, 2, 3, 4],
        "label": ["reference A", "reference B", "plain", "textured", "particles"],
        "x_value": [0, 0, 1, 2, 3], "group": ["demo"] * 5,
    }).to_csv(os.path.join(folder, "demo_series.csv"), index=False)
    pd.DataFrame([{"sample": s, "quantity": k, "true_value": v} for s, d in TRUTH.items() for k, v in d.items()]
                 ).to_csv(os.path.join(folder, "demo_truth.csv"), index=False)

    cfg = {
        "_comment": [
            "HALO synthetic demo. Run: halo fit demo_project.json",
            "Expected: ref_a, ref_b and plain keep their base; textured -> Teubner-Strey (d 50 nm, xi 20 nm);",
            "particles -> spheres (R 12 nm, relative width 0.2, volume fraction 0.01). See demo_truth.csv.",
        ],
        "name": "HALO synthetic demo",
        "curves": {"dir": "curves", "pattern": "*.dat", "name_regex": "^(.*)$"},
        "samples_table": "demo_samples.csv",
        "output_dir": "output",
        "fit": {
            "options": {"families": ["teubner_strey", "sphere"], "second_population": False, "highq": ["flat"],
                        "prescreen": 3},
            "references": {"explicit": dict(REFERENCES)},
            "contrast": {"column": "contrast_1e10cm2"},
            "robustness_variants": ["stat", "qmax", "noedge", "nosmear"],
        },
        "series_table": "demo_series.csv",
        "figures": {"formats": ["pdf", "png"], "dpi": 300,
                    "fit_panels": [{"name": "Fig_fits", "group": "*", "ncol": 3},
                                   {"name": "Fig_fits_Iq4", "group": "*", "ncol": 3, "iq4": True}]},
        "tables": {"base_name": "demo_fits"},
    }
    with open(project, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(cfg, fh, indent=2)
    print(f"wrote {len(written)} curves ({N_POINTS} points each) to {cdir}")
    print(f"wrote {project}")
    return project
