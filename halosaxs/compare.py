"""Compare two output folders of the same project (``halo compare STORED RERUN``): does a rerun reproduce a stored run?

Compared: the gate threshold, the options, the base and the retained model of every curve, every candidate fit
(parameters, standard errors, chi2, BIC, convergence flag) in ``fits.json``, and the summary and robustness tables.
The verdict is one of

    identical     every compared number is equal to the last digit
    equivalent    same retained models; every parameter of a retained or base model within ``sigma_tol`` stored
                  standard errors (or ``rel_tol`` relative when it has none)
    different     a retained model or base differs, a candidate exists in one run only, or a parameter moved further

Nothing is written. Multistart least squares can land in another minimum after a last-digit change of the input or of
a library, so "equivalent" across library versions is expected and "different" needs an explanation.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd


@dataclass
class Comparison:
    verdict: str = "identical"
    n_curves: int = 0
    n_fits: int = 0
    model_changes: List[str] = field(default_factory=list)       # base or retained model differs
    one_sided: List[str] = field(default_factory=list)           # curve or candidate present in one run only
    beyond_tolerance: List[str] = field(default_factory=list)    # retained/base parameters moved too far
    other: List[str] = field(default_factory=list)               # options, gate threshold, flags, table shapes
    max_rel_change: float = 0.0                                  # retained + base models
    max_rel_change_at: str = ""
    max_sigma_change: float = 0.0
    max_sigma_change_at: str = ""
    max_dbic: float = 0.0                                        # every candidate
    max_dbic_at: str = ""
    table_notes: List[str] = field(default_factory=list)

    def lines(self) -> List[str]:
        out = [f"verdict: {self.verdict.upper()}",
               f"curves compared: {self.n_curves}; candidate fits compared: {self.n_fits}",
               f"curves whose base or retained model differs: {len(self.model_changes)}"]
        out += [f"    {s}" for s in self.model_changes]
        out.append(f"curves or candidates present in one run only: {len(self.one_sided)}")
        out += [f"    {s}" for s in self.one_sided[:20]]
        out.append(f"largest |dBIC| over all candidates: {self.max_dbic:.3e} {self.max_dbic_at}".rstrip())
        out.append(f"retained and base models: largest relative parameter change {self.max_rel_change:.3e} "
                   f"{self.max_rel_change_at}".rstrip())
        out.append(f"retained and base models: largest change in stored standard errors {self.max_sigma_change:.3e} "
                   f"{self.max_sigma_change_at}".rstrip())
        out.append(f"retained and base parameters beyond the tolerance: {len(self.beyond_tolerance)}")
        out += [f"    {s}" for s in self.beyond_tolerance[:20]]
        out += self.other + self.table_notes
        return out


def _load(folder: str) -> Dict[str, object]:
    path = os.path.join(folder, "fits.json")
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    print(f"read {os.path.abspath(path)}: {len(d['curves'])} curves, created {d.get('created')}")
    return d


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _tables(stored: str, rerun: str, c: Comparison) -> None:
    for fn, keys in (("fits_summary.csv", ["curve"]), ("fits_robustness.csv", ["curve", "model", "variant", "param"])):
        pa, pb = os.path.join(stored, fn), os.path.join(rerun, fn)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            missing = [os.path.basename(os.path.dirname(p)) + "/" + fn for p in (pa, pb) if not os.path.exists(p)]
            c.table_notes.append(f"{fn}: not compared (missing: {', '.join(missing)})")
            continue
        da, db = pd.read_csv(pa), pd.read_csv(pb)
        if list(da.columns) != list(db.columns) or da.shape != db.shape:
            c.other.append(f"{fn}: shape or columns differ ({da.shape} vs {db.shape})")
            continue
        m = da.merge(db, on=keys, how="outer", suffixes=("_a", "_b"), indicator=True)
        n_one = int((m["_merge"] != "both").sum())
        if n_one:
            c.other.append(f"{fn}: {n_one} rows present in one run only")
        m = m[m["_merge"] == "both"]
        n_diff = 0
        for col in da.columns:
            if col in keys:
                continue
            xa, xb = m[col + "_a"], m[col + "_b"]
            both_nan = xa.isna() & xb.isna()
            differs = ~both_nan & (xa.astype(object) != xb.astype(object))
            n_diff += int(differs.sum())
        c.table_notes.append(f"{fn}: {da.shape[0]} rows x {da.shape[1]} columns, {n_diff} differing cells")
        if n_diff and c.verdict == "identical":
            c.verdict = "equivalent"


def compare_outputs(stored: str, rerun: str, sigma_tol: float = 1.0, rel_tol: float = 1e-3) -> Comparison:
    a, b = _load(stored), _load(rerun)
    c = Comparison()
    exact = True
    if a.get("options") != b.get("options"):
        keys = sorted(k for k in set(a.get("options", {})) | set(b.get("options", {}))
                      if a.get("options", {}).get(k) != b.get("options", {}).get(k))
        c.other.append(f"options differ: {keys}")
    if not _same(a.get("null_max"), b.get("null_max")) or a.get("null_pairs") != b.get("null_pairs"):
        c.other.append(f"gate threshold differs: {a.get('null_max')!r} ({a.get('null_pairs')} pairs) vs "
                       f"{b.get('null_max')!r} ({b.get('null_pairs')} pairs)")
    ca, cb = a["curves"], b["curves"]
    for name in sorted(set(ca) ^ set(cb)):
        c.one_sided.append(f"curve {name}")
    for name in sorted(set(ca) & set(cb)):
        x, y = ca[name], cb[name]
        c.n_curves += 1
        if x.get("retained") != y.get("retained") or x.get("base") != y.get("base"):
            c.model_changes.append(f"{name}: {x.get('base')}/{x.get('retained')} -> {y.get('base')}/{y.get('retained')}")
        fa, fb = x.get("fits") or {}, y.get("fits") or {}
        for key in sorted(set(fa) | set(fb)):
            u, v = fa.get(key), fb.get(key)
            if u is None or v is None:
                if (u is None) != (v is None):
                    c.one_sided.append(f"{name} {key}")
                continue
            c.n_fits += 1
            if bool(u.get("success")) != bool(v.get("success")):
                c.other.append(f"convergence flag differs: {name} {key}")
            dbic = abs(float(u["bic"]) - float(v["bic"]))
            if dbic > c.max_dbic:
                c.max_dbic, c.max_dbic_at = dbic, f"({name} {key})"
            exact &= dbic == 0.0
            decisive = key in (x.get("retained"), x.get("base"))
            for pn, pu in u["params"].items():
                pv = v["params"].get(pn)
                if pv is None:
                    c.one_sided.append(f"{name} {key} parameter {pn}")
                    continue
                vu, vv = float(pu["value"]), float(pv["value"])
                su, sv = pu.get("stderr"), pv.get("stderr")
                exact &= _same(vu, vv) and (su == sv or (su is not None and sv is not None and _same(float(su), float(sv))))
                if not decisive:
                    continue
                rel = abs(vv - vu) / max(abs(vu), 1e-300)
                if rel > c.max_rel_change:
                    c.max_rel_change, c.max_rel_change_at = rel, f"({name} {key} {pn}: {vu!r} -> {vv!r})"
                has_sigma = su is not None and math.isfinite(float(su)) and float(su) > 0
                if has_sigma:
                    ns = abs(vv - vu) / float(su)
                    if ns > c.max_sigma_change:
                        c.max_sigma_change, c.max_sigma_change_at = ns, f"({name} {key} {pn})"
                    if ns > sigma_tol:
                        c.beyond_tolerance.append(f"{name} {key} {pn}: {vu!r} -> {vv!r} ({ns:.2f} stored standard errors)")
                elif rel > rel_tol:
                    c.beyond_tolerance.append(f"{name} {key} {pn}: {vu!r} -> {vv!r} (relative {rel:.2e}, no standard error)")
    if c.model_changes or c.one_sided or c.beyond_tolerance:
        c.verdict = "different"
    elif not exact or c.other:
        c.verdict = "equivalent" if not any(s.startswith(("options differ", "gate threshold")) for s in c.other) else "different"
    _tables(stored, rerun, c)
    return c


def main(stored: str, rerun: str, sigma_tol: float = 1.0, rel_tol: float = 1e-3) -> int:
    """Print the comparison. Exit code 0 identical, 3 equivalent, 4 different."""
    c = compare_outputs(stored, rerun, sigma_tol=sigma_tol, rel_tol=rel_tol)
    for line in c.lines():
        print(line)
    return {"identical": 0, "equivalent": 3, "different": 4}[c.verdict]
