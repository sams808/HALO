"""halosaxs.compare on hand-built result files: identical, equivalent (within the stored standard error), and the
three ways of being different (retained model, a parameter beyond the tolerance, a candidate in one run only)."""
from __future__ import annotations

import copy
import json
import os

import pandas as pd

from halosaxs import cli
from halosaxs.compare import compare_outputs


def _result():
    def fit(d, bic):
        return {"success": True, "bic": bic, "params": {"ts_d": {"value": d, "stderr": 2.0}, "flat_C": {"value": 0.3, "stderr": None}}}
    return {"created": "t", "options": {"dbic_min": 10.0}, "null_max": 1.4, "null_pairs": 2,
            "curves": {"s1": {"base": "B0", "retained": "TS", "fits": {"B0": fit(0.0, 300.0), "TS": fit(500.0, 100.0), "DAB": fit(1.0, 150.0)}},
                       "ref": {"base": "B0", "retained": "B0", "fits": {"B0": fit(0.0, 50.0)}}}}


def _write(folder, result, d_value=500.0):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "fits.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    pd.DataFrame({"curve": ["s1", "ref"], "retained": [result["curves"]["s1"]["retained"], "B0"],
                  "ts_d_nm": [d_value / 10, float("nan")]}).to_csv(os.path.join(folder, "fits_summary.csv"), index=False)
    return str(folder)


def test_identical(tmp_path, capsys):
    a, b = _write(tmp_path / "a", _result()), _write(tmp_path / "b", _result())
    c = compare_outputs(a, b)
    assert c.verdict == "identical" and c.n_curves == 2 and c.n_fits == 4 and c.max_dbic == 0.0
    assert cli.main(["compare", a, b]) == 0
    assert "verdict: IDENTICAL" in capsys.readouterr().out


def test_equivalent_within_the_stored_standard_error(tmp_path):
    r = _result()
    r["curves"]["s1"]["fits"]["TS"]["params"]["ts_d"]["value"] = 501.0          # 0.5 stored standard errors
    r["curves"]["s1"]["fits"]["TS"]["bic"] = 100.2
    a, b = _write(tmp_path / "a", _result()), _write(tmp_path / "b", r, d_value=501.0)
    c = compare_outputs(a, b)
    assert c.verdict == "equivalent" and not c.beyond_tolerance
    assert abs(c.max_sigma_change - 0.5) < 1e-12 and abs(c.max_dbic - 0.2) < 1e-9
    assert cli.main(["compare", a, b]) == 3
    assert cli.main(["compare", a, b, "--sigma-tol", "0.25"]) == 4


def test_a_rejected_candidate_moving_does_not_change_the_verdict_class(tmp_path):
    r = _result()
    r["curves"]["s1"]["fits"]["DAB"]["params"]["ts_d"]["value"] = 99.0          # not retained, not the base
    c = compare_outputs(_write(tmp_path / "a", _result()), _write(tmp_path / "b", r))
    assert c.verdict == "equivalent" and not c.beyond_tolerance


def test_different(tmp_path):
    a = _write(tmp_path / "a", _result())
    r = _result(); r["curves"]["s1"]["retained"] = "DAB"
    assert compare_outputs(a, _write(tmp_path / "b", r)).verdict == "different"
    r = _result(); r["curves"]["s1"]["fits"]["TS"]["params"]["ts_d"]["value"] = 510.0   # 5 standard errors
    c = compare_outputs(a, _write(tmp_path / "c", r))
    assert c.verdict == "different" and len(c.beyond_tolerance) == 1
    r = _result(); del r["curves"]["s1"]["fits"]["DAB"]
    c = compare_outputs(a, _write(tmp_path / "d", r))
    assert c.verdict == "different" and c.one_sided == ["s1 DAB"]
    r = _result(); r["curves"]["s1"]["fits"]["TS"]["params"]["flat_C"]["value"] = 0.31   # no stderr: relative rule
    assert compare_outputs(a, _write(tmp_path / "e", r)).verdict == "different"
    r = copy.deepcopy(_result()); r["options"]["dbic_min"] = 6.0
    assert compare_outputs(a, _write(tmp_path / "f", r)).verdict == "different"
