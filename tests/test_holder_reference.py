"""Opt-in regression of the raw-holder reduction against stored curves of a real holder series (minutes; reads
hundreds of megabytes of frames; not part of the default suite).

Environment:

* ``HALO_HOLDER_RAW_DIRS``: the holder folders, separated by ``os.pathsep`` (read only);
* ``HALO_HOLDER_REFERENCE_DIR``: a folder with ``merged/<sample>_merged.dat`` (and optionally
  ``per_config/<sample>__<configuration>.dat``) written by the reference reduction (read only);
* ``HALO_HOLDER_SAMPLES_TABLE``: the samples table (``sample``, ``mu_mm`` or ``composition`` + ``density_g_cm3``);
* ``HALO_HOLDER_OPTIONS`` (optional): a JSON file of holder options, when the reference was not made with the defaults;
* ``HALO_HOLDER_REL_TOL`` (optional, default 0): relative tolerance on a numeric column. With 0 every data line must
  be the same text as the stored one.

Whatever the tolerance, a different number of points, a different q range, or an intensity farther from the stored
one than its stored statistical sigma is a failure.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

RAW = os.environ.get("HALO_HOLDER_RAW_DIRS")
REFERENCE = os.environ.get("HALO_HOLDER_REFERENCE_DIR")
TABLE = os.environ.get("HALO_HOLDER_SAMPLES_TABLE")
OPTIONS = os.environ.get("HALO_HOLDER_OPTIONS")
REL_TOL = float(os.environ.get("HALO_HOLDER_REL_TOL", "0"))
pytestmark = pytest.mark.skipif(not (RAW and REFERENCE and TABLE),
                                reason="HALO_HOLDER_RAW_DIRS / HALO_HOLDER_REFERENCE_DIR / HALO_HOLDER_SAMPLES_TABLE not set")


def _table(path):
    with open(path, encoding="utf-8") as fh:
        lines = [ln.rstrip("\n") for ln in fh if ln.strip() and not ln.startswith("#")]
    return lines[0].split("\t"), lines[1:]


def _listing(folders):
    return sorted((d, fn, os.path.getsize(os.path.join(d, fn)), os.stat(os.path.join(d, fn)).st_mtime_ns)
                  for d in folders for fn in os.listdir(d))


def _compare(sub, written, problems, worst):
    ref_dir = os.path.join(REFERENCE, sub)
    if not os.path.isdir(ref_dir):
        return 0
    ref_files = sorted(f for f in os.listdir(ref_dir) if f.endswith(".dat"))
    mine = {os.path.basename(p): p for p in written}
    if sorted(mine) != ref_files:
        problems.append(f"{sub}: files differ: missing {sorted(set(ref_files) - set(mine))}, extra {sorted(set(mine) - set(ref_files))}")
    n_points = 0
    for fn in ref_files:
        if fn not in mine:
            continue
        cols, ref = _table(os.path.join(ref_dir, fn))
        cols2, got = _table(mine[fn])
        if cols != cols2:
            problems.append(f"{sub}/{fn}: columns {cols2} instead of {cols}")
            continue
        if len(ref) != len(got):
            problems.append(f"{sub}/{fn}: {len(got)} points instead of {len(ref)}")
            continue
        n_points += len(ref)
        if ref == got:
            continue
        R = [ln.split("\t") for ln in ref]
        G = [ln.split("\t") for ln in got]
        for j, c in enumerate(cols):
            a, b = [r[j] for r in R], [g[j] for g in G]
            if a == b:
                continue
            try:
                x, y = np.array(a, float), np.array(b, float)
            except ValueError:
                problems.append(f"{sub}/{fn}: text column {c} differs")
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                d = np.where((x == y) | (np.isnan(x) & np.isnan(y)), 0.0, np.abs(y - x) / np.abs(x))
            dmax = float(np.max(d))
            worst[f"{sub}:{c}"] = max(worst.get(f"{sub}:{c}", 0.0), dmax)
            if not dmax <= REL_TOL:
                problems.append(f"{sub}/{fn}: column {c} differs by up to {dmax:.3g} (relative)")
            if c == "q_A" and (a[0] != b[0] or a[-1] != b[-1]) and not dmax <= REL_TOL:
                problems.append(f"{sub}/{fn}: q range differs")
        if "I_cm" in cols and "sigma_stat_cm" in cols:
            i, s = cols.index("I_cm"), cols.index("sigma_stat_cm")
            dev = np.abs(np.array([g[i] for g in G], float) - np.array([r[i] for r in R], float)) / np.array([r[s] for r in R], float)
            if np.nanmax(dev) > 1:
                problems.append(f"{sub}/{fn}: I differs from the stored value by {np.nanmax(dev):.3g} stored statistical sigma")
    return n_points


def test_reduction_reproduces_the_stored_curves(tmp_path):
    from halosaxs.core.holder import HolderOptions
    from halosaxs.core.holder_merge import reduce_holders, write_outputs

    dirs = [d for d in RAW.split(os.pathsep) if d]
    before = _listing(dirs)
    options = HolderOptions()
    if OPTIONS:
        with open(OPTIONS, encoding="utf-8") as fh:
            options = HolderOptions.from_dict(json.load(fh))
    series = reduce_holders(dirs, samples_table=TABLE, options=options, log=lambda _m: None)
    out = str(tmp_path / "reduced")
    assert not os.path.abspath(out).startswith(os.path.abspath(REFERENCE))
    paths = write_outputs(series, out, frames=False)
    problems, worst = [], {}
    n_merged = _compare("merged", paths["merged"], problems, worst)
    n_per_config = _compare("per_config", paths["per_config"], problems, worst)
    print(f"\n{len(paths['merged'])} merged curves, {n_merged} points compared; {n_per_config} per-configuration points compared")
    print("largest relative difference per column: " + (", ".join(f"{k} {v:.3g}" for k, v in sorted(worst.items())) or "none (identical text)"))
    assert n_merged > 0, f"no merged reference curve under {REFERENCE}"
    assert _listing(dirs) == before, "the raw folders changed during the run"
    assert not problems, "\n".join(problems)
