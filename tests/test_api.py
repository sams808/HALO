"""The public library interface (``import halosaxs``): thin wrappers that give the engine's own numbers."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

import fit_synthetic as fs  # noqa: E402  (tests/ is on sys.path under pytest)
import halosaxs as hs
from halosaxs import api
from halosaxs.core.fit_workflow import comparison_table, parameters_table, run_workflow, summary_table


def test_the_package_exposes_exactly_the_documented_names():
    assert tuple(api.__all__) == hs._API
    for name in api.__all__:
        assert getattr(hs, name) is getattr(api, name), name
    assert set(api.__all__) <= set(dir(hs))
    with pytest.raises(AttributeError):
        hs.not_a_function
    doc = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "LIBRARY.md"),
               encoding="utf-8").read()
    missing = [n for n in api.__all__ if f"`{n}" not in doc and f"hs.{n}" not in doc]
    assert not missing, f"docs/LIBRARY.md does not mention {missing}"


@pytest.fixture(scope="module")
def series():
    curves = fs.curves()
    fit = hs.fit_series(curves, references=fs.REFERENCES, contrasts_1e10_cm2={"A_sph": fs.CONTRAST},
                        options=fs.fast_options())
    return curves, fit


def test_fit_series_is_the_engine_workflow(series):
    curves, fit = series
    direct = run_workflow(fit.inputs, fs.fast_options())
    assert fit.names == list(direct.curves)
    pd.testing.assert_frame_equal(fit.summary(), summary_table(direct))
    pd.testing.assert_frame_equal(fit.candidates(), comparison_table(direct))
    pd.testing.assert_frame_equal(fit.parameters(), parameters_table(direct))
    assert fit.curve("B_struct").retained == direct.curves["B_struct"].retained == "TS"


def test_verdicts_are_the_engine_statements_and_give_no_size_without_a_structure(series):
    _, fit = series
    assert fit.structure_detected("B_struct") and fit.structure_detected("A_sph")
    assert not fit.structure_detected("A_plain") and not fit.structure_detected("refA")
    v = fit.verdict("B_struct")
    assert "TS retained" in v and "Teubner-Strey" in v and "dBIC" in v
    for name in ("A_plain", "refA", "refB"):
        text = fit.verdict(name)
        assert "nm" not in text and "retained (" not in text
    assert "no structure detected" in fit.verdict("A_plain")
    assert "reference" in fit.verdict("refA")
    with pytest.raises(KeyError):
        fit.curve("nope")


def test_fitted_curve_and_save_reload(series, tmp_path):
    _, fit = series
    df = fit.fitted_curve("B_struct")
    f = fit.curve("B_struct").retained_fit
    assert np.array_equal(df["model"].to_numpy(), f.model) and "residual_norm" in df
    path = fit.save(tmp_path / "fits.json")
    again = hs.load_fit(path)
    assert json.dumps(again.to_dict(), sort_keys=True, default=str) == json.dumps(fit.result.to_dict(), sort_keys=True, default=str)


def test_robustness_goes_through_the_engine(series):
    _, fit = series
    table = fit.check_robustness(variants=("noedge",))
    assert fit.robustness_table is table and set(table["variant"]) == {"noedge"}
    assert set(table["curve"]) == {"B_struct", "A_sph"}


def test_fit_series_rejects_bad_names_before_fitting():
    curves = fs.curves()
    with pytest.raises(KeyError):
        hs.fit_series(curves, references={"B_struct": "missing"})
    with pytest.raises(KeyError):
        hs.fit_series(curves, references={"missing": "refA"})
    with pytest.raises(ValueError):
        hs.fit_series(curves, references={"refA": "refA"})
    with pytest.raises(ValueError):
        hs.fit_series(curves + [curves[0]])
    with pytest.raises(KeyError):
        hs.fit_series(curves, contrasts_1e10_cm2={"missing": 8.0})


def test_fit_curve_with_one_reference_says_the_threshold_is_not_data_based():
    by_name = {c.name: c for c in fs.curves()}
    fit = hs.fit_curve(by_name["B_struct"], reference=by_name["refB"], options=fs.fast_options())
    cr = fit.curve("B_struct")
    assert cr.reference == "refB" and "no reference/reference null" in cr.gate.note
    assert fit.names == ["refB", "B_struct"]


def test_read_curve_logs_what_it_read_and_make_curve_checks(tmp_path):
    q = np.array([0.01, 0.02, 0.04, 0.08]); i = np.array([100.0, 40.0, 9.0, 2.0])
    p = tmp_path / "bare.dat"
    p.write_text("\n".join(f"{a} {b}" for a, b in zip(q * 10, i)) + "\nnan 3\n", encoding="utf-8")
    log = []
    c = hs.read_curve(p, q_unit="1/nm", name="s1", log=log.append)
    assert c.name == "s1" and np.allclose(c.q, q)
    assert "4 points" in log[0] and "1 row(s) dropped" in log[0] and "read by position" in log[0] and "1/nm" in log[0]
    assert str(p.resolve()) in log[0]

    m = hs.make_curve(q, i, sigma_cm1=0.03 * i, dq_inv_A=0.04 * q, name="m")
    assert np.array_equal(m.q, q) and np.allclose(m.metadata["dq"], 0.04 * q)
    for bad in ((q[::-1], i), (q, i[:3]), (np.r_[0.0, q[1:]], i), (q, np.r_[np.nan, i[1:]])):
        with pytest.raises(ValueError):
            hs.make_curve(*bad)
    with pytest.raises(ValueError):
        hs.make_curve(q, i, sigma_cm1=i[:2])


def test_models_and_contrast_are_the_engine_functions():
    from halosaxs.core.contrast import phase_contrast_1e10cm2, sld_1e10cm2, stoichiometric_ceiling
    from halosaxs.core.models import COMPONENTS, TeubnerStrey
    from halosaxs.core.resolution import smear_points

    table = hs.list_models()
    assert list(table["model"]) == list(COMPONENTS) and table["reference"].str.len().min() > 0
    q = np.logspace(-2.5, -0.5, 30)
    assert np.array_equal(hs.model_intensity("teubner_strey", q, S=400.0, d=500.0, xi=200.0),
                          TeubnerStrey().eval(q, S=400.0, d=500.0, xi=200.0))
    smeared = hs.model_intensity("teubner_strey", q, dq_inv_A=0.04 * q, S=400.0, d=500.0, xi=200.0)
    assert np.array_equal(smeared, smear_points(lambda x: TeubnerStrey().eval(x, S=400.0, d=500.0, xi=200.0), q, 0.04 * q, n_nodes=20))
    with pytest.raises(KeyError):
        hs.model_intensity("cubes", q)
    with pytest.raises(KeyError):
        hs.model_intensity("teubner_strey", q, radius=3.0)

    assert hs.sld_1e10_cm2("SiO2", 2.2) == sld_1e10cm2("SiO2", 2.2)
    # independent: r_e N_A rho Z/M with Z = 30 electrons and M = 60.084 g/mol for SiO2
    assert hs.sld_1e10_cm2("SiO2", 2.2) == pytest.approx(2.8179403262e-13 * 6.02214076e23 * 2.2 * 30 / 60.084 / 1e10, rel=2e-4)
    args = ("Al2O3", 3.987, "50(SiO2)25(Na2O)25(B2O3)", 2.4)
    assert hs.contrast_1e10_cm2(*args) == phase_contrast_1e10cm2(*args)
    assert hs.max_volume_fraction(*args) == stoichiometric_ceiling(*args)


def test_projects_demo_and_compare(tmp_path):
    project = hs.write_demo(tmp_path / "demo")
    assert os.path.isfile(project)
    log = []
    manifest = hs.run_project(project, steps=["describe"], log=log.append)
    assert "describe" in manifest.data["steps"] and manifest.data["steps"]["describe"]["code"]["halosaxs"] == hs.__version__
    with pytest.raises(FileNotFoundError):
        hs.compare_outputs(tmp_path / "demo" / "output", tmp_path / "nowhere")


def test_reduce_holders_refuses_to_write_into_the_raw_folder(tmp_path, monkeypatch):
    from halosaxs.core import holder_merge

    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(holder_merge, "reduce_holders", lambda *a, **k: object())
    monkeypatch.setattr(holder_merge, "write_outputs", lambda *a, **k: pytest.fail("must not write"))
    with pytest.raises(ValueError, match="read-only"):
        hs.reduce_holders([raw], out_dir=raw / "out", log=lambda m: None)
    with pytest.raises(ValueError, match="read-only"):
        hs.reduce_holders([raw], out_dir=raw, log=lambda m: None)
