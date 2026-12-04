"""Opt-in regression against a stored run of a real project (hours of fitting; not part of the default suite).

Set ``HALO_REGRESSION_PROJECT`` to a project JSON whose ``output_dir`` holds the stored outputs. The project is run
again with its outputs redirected to a temporary folder (the stored folder is never written) and every candidate
fit, the retained models and the tables are compared with ``halosaxs.compare``. ``HALO_REGRESSION_VERDICT`` is the
weakest accepted verdict: ``identical`` (default; same libraries as the stored run) or ``equivalent``.
"""
from __future__ import annotations

import json
import os

import pytest

from halosaxs import cli
from halosaxs.compare import compare_outputs

PROJECT = os.environ.get("HALO_REGRESSION_PROJECT")
ACCEPT = os.environ.get("HALO_REGRESSION_VERDICT", "identical")
pytestmark = pytest.mark.skipif(not PROJECT, reason="HALO_REGRESSION_PROJECT not set")


def test_rerun_reproduces_the_stored_outputs(tmp_path):
    base = os.path.dirname(os.path.abspath(PROJECT))
    with open(PROJECT, encoding="utf-8") as fh:
        cfg = json.load(fh)
    stored = os.path.normpath(os.path.join(base, cfg["output_dir"]))
    assert os.path.exists(os.path.join(stored, "fits.json")), f"no stored fits.json under {stored}"
    for block, key in (("curves", "dir"),):
        if cfg.get(block) and cfg[block].get(key):
            cfg[block][key] = os.path.normpath(os.path.join(base, cfg[block][key]))
    for key in ("samples_table", "series_table"):
        if cfg.get(key):
            cfg[key] = os.path.normpath(os.path.join(base, cfg[key]))
    cfg["frames_roots"] = [os.path.normpath(os.path.join(base, r)) for r in cfg.get("frames_roots", [])]
    out = str(tmp_path / "output")
    cfg["output_dir"] = out
    assert os.path.normcase(os.path.abspath(out)) != os.path.normcase(os.path.abspath(stored))
    project = str(tmp_path / "project.json")
    with open(project, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(stored, "manifest.json"), encoding="utf-8") as fh:
        stored_steps = json.load(fh).get("steps", {})
    steps = [s for s in ("describe", "fit", "robustness", "tables") if s in stored_steps]
    assert cli.main(["run", project, "--steps", *steps]) == 0
    c = compare_outputs(stored, out)
    print("\n".join(c.lines()))
    accepted = ("identical",) if ACCEPT == "identical" else ("identical", "equivalent")
    assert c.verdict in accepted, "\n".join(c.lines())
