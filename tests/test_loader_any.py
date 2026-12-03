"""Curve files without column names, a declared q unit, an explicit file list in the ``curves`` block, and the
samples table among the recorded inputs of a fit."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from halosaxs.core import pipeline as pl
from halosaxs.core.loader import load_any_curve, load_positional_curve, load_tabular_curve

Q = np.array([0.01, 0.02, 0.04, 0.08])
I = np.array([100.0, 40.0, 9.0, 2.0])


def _write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return str(path)


def test_positional_two_three_and_four_columns(tmp_path):
    two = _write(tmp_path / "two.txt", "\n".join(f"{q} {i}" for q, i in zip(Q, I)))
    c = load_positional_curve(two)
    assert np.array_equal(c.q, Q) and np.array_equal(c.intensity, I)
    assert c.sigma is None and c.metadata["dq"] is None and c.metadata["positional"] and c.metadata["n_dropped"] == 0

    four = _write(tmp_path / "four.csv", "# a comment\n" + "\n".join(f"{q},{i},{0.03 * i},{0.04 * q}" for q, i in zip(Q, I)))
    c = load_positional_curve(four)
    assert np.allclose(c.sigma, 0.03 * I) and np.allclose(c.metadata["dq"], 0.04 * Q)
    assert c.metadata["sigma_col"] == "column 3" and c.metadata["dq_col"] == "column 4"


def test_positional_counts_every_dropped_row_and_sorts(tmp_path):
    text = "q-ish header that is not a known name\n0.04\t9\n0.01\t100\nnan\t5\n-0.1\t3\n0.02\t40\n0.02\t41\n"
    c = load_positional_curve(_write(tmp_path / "messy.dat", text))
    assert list(c.q) == [0.01, 0.02, 0.02, 0.04]                # sorted, the duplicate q kept
    assert list(c.intensity) == [100.0, 40.0, 41.0, 9.0]        # stable: the file order of the duplicates
    assert c.metadata["n_dropped"] == 3                          # the text line, the nan row, the negative q
    with pytest.raises(ValueError):
        load_positional_curve(_write(tmp_path / "empty.dat", "# nothing\n"))
    with pytest.raises(ValueError):
        load_positional_curve(_write(tmp_path / "one.dat", "1\n2\n3\n"))


def test_load_any_prefers_named_columns_and_falls_back(tmp_path):
    named = _write(tmp_path / "named.dat", "q_A\tI_cm\tsigma_cm\n" + "\n".join(f"{q}\t{i}\t{0.03 * i}" for q, i in zip(Q, I)))
    a, b = load_any_curve(named), load_tabular_curve(named)
    assert np.array_equal(a.q, b.q) and np.array_equal(a.intensity, b.intensity) and not a.metadata.get("positional")
    bare = _write(tmp_path / "bare.dat", "\n".join(f"{q}\t{i}" for q, i in zip(Q, I)))
    assert load_any_curve(bare).metadata["positional"]
    with pytest.raises(KeyError):                                 # an explicit column that does not exist is an error
        load_any_curve(named, q_col="nope")


def test_declared_q_unit(tmp_path):
    q_nm = Q * 10.0
    bare = _write(tmp_path / "nm.dat", "\n".join(f"{q}\t{i}\t{0.03 * i}\t{0.04 * q}" for q, i in zip(q_nm, I)))
    assert np.allclose(load_any_curve(bare).q, q_nm)                              # undeclared: taken as 1/A
    c = load_any_curve(bare, q_unit="1/nm")
    assert np.allclose(c.q, Q) and np.allclose(c.metadata["dq"], 0.04 * Q)
    assert c.metadata["q_unit_converted"] == "1/nm -> 1/A (declared)"

    named_nm = _write(tmp_path / "named_nm.dat", "q_nm\tI\n" + "\n".join(f"{q}\t{i}" for q, i in zip(q_nm, I)))
    assert np.allclose(load_any_curve(named_nm).q, Q)                             # the name says 1/nm
    assert np.allclose(load_any_curve(named_nm, q_unit="1/nm").q, Q)              # not converted twice
    c = load_any_curve(named_nm, q_unit="1/A")                                    # the declaration wins over the name
    assert np.allclose(c.q, q_nm) and c.metadata["q_unit_converted"] is None

    dq_A = _write(tmp_path / "dq_A.dat", "q\tI\tdQ_A\n" + "\n".join(f"{q}\t{i}\t{0.001}" for q, i in zip(q_nm, I)))
    assert np.allclose(load_any_curve(dq_A, q_unit="1/nm").metadata["dq"], 0.001)  # a dQ column that states 1/A stays
    with pytest.raises(ValueError):
        load_any_curve(bare, q_unit="nm")


def _project(tmp_path, curves, **extra):
    cfg = {"name": "t", "curves": curves, "output_dir": "out"}
    cfg.update(extra)
    path = tmp_path / "project.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return pl.ProjectConfig.load(str(path))


def test_curves_block_files_list_and_validation(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    for name in ("a", "b", "c"):
        _write(d / f"{name}.txt", "\n".join(f"{q} {i}" for q, i in zip(Q, I)))
    log = []
    curves, paths = pl.curve_set(_project(tmp_path, {"files": ["data/a.txt", "data/c.txt"]}), log.append)
    assert list(curves) == ["a", "c"] and len(paths) == 2
    assert any("read by position" in m for m in log)

    curves, _ = pl.curve_set(_project(tmp_path, {"dir": "data", "pattern": "*.txt", "q_unit": "1/nm"}), log.append)
    assert list(curves) == ["a", "b", "c"] and np.allclose(curves["a"].q, Q / 10)

    with pytest.raises(KeyError):
        pl.curve_set(_project(tmp_path, {"dir": "data", "patern": "*.txt"}))
    with pytest.raises(FileNotFoundError):
        pl.curve_set(_project(tmp_path, {"files": ["data/missing.txt"]}))
    with pytest.raises(FileNotFoundError):
        pl.curve_set(_project(tmp_path, {}))
    e = tmp_path / "elsewhere"
    e.mkdir()
    _write(e / "a.txt", "\n".join(f"{q} {i}" for q, i in zip(Q, I)))
    with pytest.raises(ValueError, match="two curves are named"):
        pl.curve_set(_project(tmp_path, {"dir": "data", "pattern": "*.txt", "files": ["elsewhere/a.txt"]}))


def test_fit_records_the_samples_table_among_its_inputs(tmp_path):
    from halosaxs import demo

    project = demo.write_demo(str(tmp_path / "demo"))
    cfg = pl.ProjectConfig.load(project)
    assert pl._table_inputs(cfg) == [os.path.join(str(tmp_path / "demo"), "demo_samples.csv")]
    assert pl.file_info(project)["size"] == os.path.getsize(project)
