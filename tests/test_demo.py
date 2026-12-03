"""The synthetic demo (``halo demo``): the files are reproducible from the seed, and a fit of the demo project returns
the verdicts and the parameters the series was built with."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from halosaxs import cli, demo


@pytest.fixture(scope="module")
def demo_dir(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("demo"))
    assert cli.main(["demo", folder]) == 0
    return folder


def test_demo_files_and_determinism(demo_dir, tmp_path):
    names = sorted(os.listdir(os.path.join(demo_dir, "curves")))
    assert names == ["particles.dat", "plain.dat", "ref_a.dat", "ref_b.dat", "textured.dat"]
    other = str(tmp_path / "again")
    demo.write_demo(other)
    for n in names:
        with open(os.path.join(demo_dir, "curves", n), "rb") as a, open(os.path.join(other, "curves", n), "rb") as b:
            assert a.read() == b.read(), n
    df = pd.read_csv(os.path.join(demo_dir, "curves", "textured.dat"), sep="\t", comment="#")
    assert list(df.columns) == ["q_A", "I_cm", "sigma_total_cm", "sigma_stat_cm", "dQ_A", "smeared_flag"]
    assert df.shape == (demo.N_POINTS, 6)
    assert np.all(np.diff(df["q_A"]) > 0) and np.all(df["I_cm"] > 0)
    assert np.allclose(df["dQ_A"], demo.REL_DQ * df["q_A"], rtol=1e-8)


def test_demo_refuses_to_overwrite(demo_dir):
    assert cli.main(["demo", demo_dir]) == 1
    assert cli.main(["demo", demo_dir, "--force"]) == 0


def test_demo_curves_are_the_smeared_models_within_the_noise():
    """Independent of the writer: each curve is within 5 sigma of noise of its model evaluated on a dense
    numerical convolution with the Gaussian resolution (trapezoid on 4001 points over +-6 dQ)."""
    from halosaxs.compat import trapezoid

    q = demo.q_grid_inv_A()
    models = demo._models()
    for name, df in demo.curves().items():
        expected = np.empty_like(q)
        for i, (qi, dqi) in enumerate(zip(q, demo.REL_DQ * q)):
            x = np.linspace(qi - 6 * dqi, qi + 6 * dqi, 4001)
            w = np.exp(-0.5 * ((x - qi) / dqi) ** 2)
            expected[i] = trapezoid(models[name](x) * w, x) / trapezoid(w, x)
        rel = df["I_cm"].to_numpy() / expected - 1.0
        assert np.max(np.abs(rel)) < 5 * demo.REL_NOISE + 0.005, (name, float(np.max(np.abs(rel))))
        assert abs(np.mean(rel)) < 0.01, (name, float(np.mean(rel)))


def test_demo_fit_recovers_the_truth(demo_dir):
    project = os.path.join(demo_dir, "demo_project.json")
    assert cli.main(["run", project, "--steps", "fit"]) == 0
    out = os.path.join(demo_dir, "output")
    s = pd.read_csv(os.path.join(out, "fits_summary.csv")).set_index("curve")
    assert {n: s.loc[n, "retained"] for n in ("ref_a", "ref_b", "plain")} == {"ref_a": "B0", "ref_b": "B0", "plain": "B0"}
    assert s.loc["textured", "retained"] == "TS" and bool(s.loc["textured", "gate_passed"])
    assert s.loc["particles", "retained"] == "SPH" and bool(s.loc["particles", "gate_passed"])
    assert not bool(s.loc["plain", "gate_passed"])

    t = demo.TRUTH
    for col, err, true in (("ts_d_nm", "ts_d_err_nm", t["textured"]["ts_d_nm"]),
                           ("ts_xi_nm", "ts_xi_err_nm", t["textured"]["ts_xi_nm"])):
        value, sigma = float(s.loc["textured", col]), float(s.loc["textured", err])
        assert abs(value - true) < max(3 * sigma, 0.02 * true), (col, value, sigma, true)
    r, r_err = float(s.loc["particles", "sph_R_nm"]), float(s.loc["particles", "sph_R_err_nm"])
    assert abs(r - t["particles"]["sph_R_nm"]) < max(3 * r_err, 0.02 * t["particles"]["sph_R_nm"])
    assert abs(float(s.loc["particles", "sph_sig"]) - t["particles"]["sph_sig_rel"]) < 0.03
    assert abs(float(s.loc["particles", "sph_phi"]) / t["particles"]["sph_phi"] - 1.0) < 0.05

    with open(os.path.join(out, "manifest.json"), encoding="utf-8") as fh:
        code = json.load(fh)["code"]
    assert code["halosaxs"] and set(code["libraries"]) >= {"numpy", "scipy", "lmfit"} and "git_dirty" in code
