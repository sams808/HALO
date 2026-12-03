"""Raw-holder reduction, part 2: from the per-frame absolute curves of one or several holders to one merged curve per
sample, with its uncertainties and its resolution.

Steps (formulas as coded; docs/METHOD.md, section 10):

1. frame acceptance (transmission, number of usable rings) and spot roles (a second spot closer than
   ``spot_repeat_distance_mm`` to the first is a repeat of it);
2. logarithmic rebinning of each accepted frame over its usable rings (inverse-variance mean inside a bin);
3. per configuration: inverse-variance mean of the frames of one spot, plain mean of the spots, relative spread
   between two spots;
4. resolution: Gaussian sigma of q from the direct-beam width, the pixel and the wavelength spread;
5. merge of the configurations without any scale factor, with a hand-over ramp, the spot spread and half the
   difference between overlapping configurations in the total uncertainty;
6. the files: merged curves (read as they are by ``load_tabular_curve``), per-configuration curves, per-frame curves
   and the quality tables.

:func:`reduce_holders` runs the whole chain from the folders.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .holder import HolderOptions, check_inventory, scan_holders
from .holder_reduce import HolderReduction, reduce_holder

Log = Callable[[str], None]
Progress = Optional[Callable[[int, int, str], None]]
MERGED_COLUMNS = ("q_A", "I_cm", "sigma_total_cm", "sigma_stat_cm", "dQ_A", "smeared_gt5pct", "configurations")
PER_CONFIG_COLUMNS = ("q_A", "I_cm", "sigma_stat_cm", "spread_rel", "dQ_A", "merge_weight")
FRAME_COLUMNS = ("r_px", "q_A", "I", "sigma", "ratio_to_blank", "n_px", "usable_single_run", "usable")
MERGED_SUFFIX = "_merged"


# ------------------------------------------------------------------------------------ grid
def q_grid(options: Optional[HolderOptions] = None) -> Tuple[np.ndarray, np.ndarray]:
    """``(edges, centres)`` of the logarithmic q grid: ``bins_per_decade`` bins per decade from ``q_grid_min_inv_A``
    to ``q_grid_max_inv_A``; a centre is the geometric mean of its edges."""
    o = options or HolderOptions()
    lo, hi = float(o.q_grid_min_inv_A), float(o.q_grid_max_inv_A)
    edges = np.logspace(np.log10(lo), np.log10(hi), int(np.log10(hi / lo) * int(o.bins_per_decade)) + 1)
    return edges, np.sqrt(edges[:-1] * edges[1:])


def rebin(q, i, sigma, use, edges, n_bins: int):
    """Inverse-variance mean per bin over the points with ``use`` and a finite positive sigma:
    ``y = sum(w i) / sum(w)``, ``e = 1 / sqrt(sum(w))``, ``w = 1 / sigma^2``. Returns ``(y, e, n points)``."""
    ok = use & np.isfinite(i) & np.isfinite(sigma) & (sigma > 0)
    idx = np.digitize(q, edges) - 1
    y = np.full(n_bins, np.nan)
    e = np.full(n_bins, np.nan)
    n = np.zeros(n_bins, int)
    for k in np.unique(idx[ok]):
        if k < 0 or k >= n_bins:
            continue
        m = ok & (idx == k)
        w = 1 / sigma[m] ** 2
        y[k] = np.sum(w * i[m]) / w.sum()
        e[k] = 1 / np.sqrt(w.sum())
        n[k] = m.sum()
    return y, e, n


def weighted_mean(ys, es):
    """Inverse-variance mean of several binned curves (bins without any valid value stay NaN)."""
    ys, es = np.asarray(ys), np.asarray(es)
    w = np.where(np.isfinite(ys) & np.isfinite(es) & (es > 0), 1 / es ** 2, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.sum(w * np.nan_to_num(ys), axis=0) / w.sum(axis=0)
        e = 1 / np.sqrt(w.sum(axis=0))
    y[w.sum(axis=0) == 0] = np.nan
    e[w.sum(axis=0) == 0] = np.nan
    return y, e


def handover_factor(configuration: str, qc: np.ndarray, options: Optional[HolderOptions] = None) -> np.ndarray:
    """Weight factor of a configuration from the hand-over rules: for a rule ``{"low", "high", "q_inv_A": [a, b]}``,
    ``f = clip(ln(q / a) / ln(b / a), 0, 1)``; the low-q configuration gets ``1 - f`` and the high-q one ``f``."""
    o = options or HolderOptions()
    out = np.ones(len(qc))
    for rule in o.handover:
        a, b = np.log(float(rule["q_inv_A"][0])), np.log(float(rule["q_inv_A"][1]))
        f = np.clip((np.log(qc) - a) / (b - a), 0, 1)
        if configuration == rule["low"]:
            out = out * (1 - f)
        elif configuration == rule["high"]:
            out = out * f
    return out


def sigma_q(q, distance_m: float, fwhm_px: float, wavelength_A: float, pixel_m: float,
            options: Optional[HolderOptions] = None) -> np.ndarray:
    """Gaussian sigma of q (1/A): beam (``fwhm_px / fwhm_to_sigma``) and pixel (variance 1/12 px^2) in quadrature,
    projected on q, and the wavelength spread (``q sigma_lambda / lambda``) in quadrature::

        2theta = 2 asin(q lambda / 4 pi);  sigma_r = sqrt((fwhm / 2.3548)^2 + 1/12) px
        d(2theta) = sigma_r pixel / D cos^2(2theta);  sigma_geo = (4 pi / lambda) cos(theta) d(2theta) / 2
    """
    o = options or HolderOptions()
    tth = 2 * np.arcsin(np.clip(q * wavelength_A / (4 * np.pi), 0, 1))
    sig_r_px = np.sqrt((fwhm_px / o.fwhm_to_sigma) ** 2 + 1 / 12)
    dtth = sig_r_px * pixel_m / distance_m * np.cos(tth) ** 2
    sq_geo = (4 * np.pi / wavelength_A) * np.cos(tth / 2) * dtth / 2
    return np.sqrt(sq_geo ** 2 + (q * o.sigma_lambda_rel) ** 2)


# ------------------------------------------------------------------------------------ frame acceptance
def frame_qc(summary: pd.DataFrame, options: Optional[HolderOptions] = None, log: Log = print) -> pd.DataFrame:
    """Accept or reject every reduced frame and give each sample frame its spot role.

    Rejected: a sample frame with ``transmission < t_min`` (the beam did not cross the sample), or with fewer than
    ``min_usable_rings`` usable rings (single-run criterion). Spot roles: within one sample and configuration the
    first spot (alphabetical) is the reference; another spot whose stage position is closer than
    ``spot_repeat_distance_mm`` to it is a repeat (``<spot>_repeat``): averaged with it, no spread information."""
    o = options or HolderOptions()
    s = summary.copy().reset_index(drop=True)
    s["accept"] = True
    s["reason"] = ""
    s["spot_role"] = s["spot"]
    s["dx_from_first_spot_mm"] = np.nan
    cells = s["role"] == "sample"
    bad_t = cells & (s["transmission"] < o.t_min)
    s.loc[bad_t, "accept"] = False
    s.loc[bad_t, "reason"] = f"T < {o.t_min}: the beam did not cross the sample"
    few = cells & s["accept"] & (s["n_usable"] < o.min_usable_rings)
    s.loc[few, "accept"] = False
    s.loc[few, "reason"] = f"fewer than {o.min_usable_rings} usable rings"
    for (_h, _cell, _cfg), g in s[cells].groupby(["holder", "sample", "configuration"]):
        spots = sorted(g["spot"].dropna().unique())
        if len(spots) < 2:
            continue
        a = g[g["spot"] == spots[0]]
        for other in spots[1:]:
            b = g[g["spot"] == other]
            dx = float(np.hypot(b["x_mm"].iloc[0] - a["x_mm"].iloc[0], b["z_mm"].iloc[0] - a["z_mm"].iloc[0]))
            s.loc[b.index, "dx_from_first_spot_mm"] = dx
            if dx < o.spot_repeat_distance_mm:
                s.loc[b.index, "spot_role"] = f"{spots[0]}_repeat"
                s.loc[b.index, "reason"] = f"repeat of spot {spots[0]} (dx = {dx:.2f} mm): averaged with it, no spread information"
    n_rej = int((~s["accept"]).sum())
    n_rep = int(s["spot_role"].astype(str).str.endswith("_repeat").sum())
    log(f"  frame acceptance: {int(cells.sum())} sample frames; rejected {n_rej}; repeats {n_rep}")
    for _, r in s[~s["accept"]].iterrows():
        log(f"    rejected {r['holder']} {r['label']}: T = {r['transmission']:.4f} -> {r['reason']}")
    return s


def resolution_table(holders: Dict[str, HolderReduction], log: Log = print) -> pd.DataFrame:
    """Per holder and configuration: mean FWHM of the direct-beam projections along x and z (px), their geometric
    mean, the calibrated distance and the direct-beam flux."""
    rows = []
    for h, red in holders.items():
        db = red.frames[red.frames["role"] == "direct_beam"]
        for cfg, g in db.groupby("configuration"):
            if cfg not in red.distance_m:
                continue
            fx, fz = g["fwhm_x_px"].mean(), g["fwhm_z_px"].mean()
            rows.append(dict(holder=h, configuration=cfg, distance_m=red.distance_m[cfg], fwhm_x_px=fx, fwhm_z_px=fz,
                             fwhm_px=float(np.sqrt(fx * fz)), n_direct_beam_frames=len(g),
                             direct_beam_rate_cps=float(g["full_rate_cps"].mean()),
                             wavelength_A=float(g["wavelength_A"].iloc[0]), pixel_m=float(g["pixel_m"].iloc[0])))
    res = pd.DataFrame(rows, columns=["holder", "configuration", "distance_m", "fwhm_x_px", "fwhm_z_px", "fwhm_px",
                                      "n_direct_beam_frames", "direct_beam_rate_cps", "wavelength_A", "pixel_m"])
    if len(res):
        log("  resolution (direct-beam FWHM, px):\n" + res.round(4).to_string(index=False))
    return res


# ------------------------------------------------------------------------------------ spots and merge
def combine(qc_frames: pd.DataFrame, curves: Dict[Tuple[str, str], Dict[str, np.ndarray]], resolution: pd.DataFrame,
            options: Optional[HolderOptions] = None, log: Log = print):
    """Per-configuration curves, merged curves and the series median spread.

    Returns ``(per_config, merged, median_spread)``: ``per_config[(sample, configuration)]`` and ``merged[sample]``
    are dicts of arrays on the bin centres of :func:`q_grid`."""
    o = options or HolderOptions()
    edges, qc = q_grid(o)
    nb = len(qc)
    order = o.merge_order
    acc = qc_frames[(qc_frames["role"] == "sample") & qc_frames["accept"]]
    multi = acc.groupby("sample")["holder"].nunique()
    if (multi > 1).any():
        raise ValueError(f"samples measured in several holders {sorted(multi[multi > 1].index)}: give them distinct names "
                         "(role overrides) or reduce the holders separately")
    per_cfg: Dict[Tuple[str, str], Dict[str, object]] = {}
    pool: Dict[str, List[np.ndarray]] = {c: [] for c in order}
    for (cell, cfg), g in acc.groupby(["sample", "configuration"]):
        h = g["holder"].iloc[0]
        rr = resolution[(resolution["holder"] == h) & (resolution["configuration"] == cfg)]
        lo, hi = o.configuration(cfg).usable_q_inv_A
        spots: Dict[str, Dict[str, object]] = {}
        role_key = g["spot_role"].astype(str).str.replace(r"_repeat$", "", regex=True)
        n_outside = 0
        for role, gg in g.groupby(role_key):
            ys, es, ns = [], [], []
            for _, f in gg.iterrows():
                c = curves[(h, f["file"])]
                y, e, n = rebin(c["q_inv_A"], c["i"], c["sigma"], c["usable_union"], edges, nb)
                out = (qc < lo) | (qc > hi)
                n_outside += int((np.isfinite(y) & out).sum())
                y[out] = np.nan
                ys.append(y)
                es.append(e)
                ns.append(n)
            y, e = weighted_mean(ys, es)
            spots[role] = dict(y=y, e=e, n=np.sum(ns, axis=0), frames=list(gg["file"]), T=list(gg["transmission"]),
                               x=list(gg["x_mm"]))
        ys = [v["y"] for v in spots.values()]
        es = [v["e"] for v in spots.values()]
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if len(spots) >= 2:
                y = np.nanmean(ys, axis=0)
                e = np.sqrt(np.nansum(np.square(es), axis=0)) / np.sum(np.isfinite(ys), axis=0)
            else:
                y, e = ys[0], es[0]
            if len(spots) == 2:
                spread = np.abs(ys[0] - ys[1]) / y
                pool[cfg].append(spread)
            else:
                spread = np.full(nb, np.nan)
        if len(rr):
            r0 = rr.iloc[0]
            dq = sigma_q(qc, float(r0["distance_m"]), float(r0["fwhm_px"]), float(r0["wavelength_A"]), float(r0["pixel_m"]), o)
            fwhm = float(r0["fwhm_px"])
        else:
            dq, fwhm = np.full(nb, np.nan), float("nan")
            log(f"  !! {cell} {cfg}: no direct-beam frame in holder {h}: no resolution (dQ = NaN)")
        per_cfg[(cell, cfg)] = dict(holder=h, y=y, e=e, spread=spread, spread_measured=spread.copy(), n_spots=len(spots),
                                    spots=spots, dq=dq, distance_m=float(g["distance_m"].iloc[0]), fwhm_px=fwhm,
                                    n_bins_outside_usable_q=n_outside)
    # series median spread per configuration and q (two-spot samples)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = {c: (np.nanmedian(np.array(v), axis=0) if v else np.full(nb, np.nan)) for c, v in pool.items()}
        for c in order:
            if c in o.spread_from:
                continue                          # this configuration borrows its spread (below)
            m = med[c]
            med[c] = np.where(np.isfinite(m), m, np.nanmedian(m))
            log(f"  series median spot spread {c}: {np.nanmedian(med[c]):.3f} (median over q, {len(pool[c])} two-spot sample(s))")
    merged: Dict[str, Dict[str, object]] = {}
    for cell in sorted(acc["sample"].unique()):
        num = np.zeros(nb)
        wsum = np.zeros(nb)
        dqn = np.zeros(nb)
        src: List[List[str]] = [[] for _ in range(nb)]
        var_num = np.zeros(nb)
        vstat_num = np.zeros(nb)
        ys_in: Dict[str, np.ndarray] = {}
        no_spread = []
        for cfg in order:
            if (cell, cfg) not in per_cfg:
                continue
            p = per_cfg[(cell, cfg)]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if cfg in o.spread_from:
                    # the spread is a property of the loaded sample: taken from another configuration of the same
                    # sample in a q band (or the series median there), as one q-independent value
                    rule = o.spread_from[cfg]
                    donor = str(rule["configuration"])
                    band = (qc > float(rule["q_inv_A"][0])) & (qc < float(rule["q_inv_A"][1]))
                    ss = per_cfg[(cell, donor)]["spread_measured"] if (cell, donor) in per_cfg else np.full(nb, np.nan)
                    val = np.nanmedian(ss[band]) if np.isfinite(ss[band]).any() else np.nanmedian(med[donor][band])
                    sp = np.full(nb, val)
                    p["spread"] = np.full(nb, np.nan)
                else:
                    sp = np.where(np.isfinite(p["spread"]), p["spread"], med[cfg])
            if not np.isfinite(sp).any():
                sp = np.zeros(nb)                 # no two-spot sample anywhere: no spread term (flagged)
                no_spread.append(cfg)
            p["spread_used"] = sp
            p["spread_is_series_median"] = not np.isfinite(p["spread"]).any()
            var = p["e"] ** 2 + (sp * p["y"] / 2) ** 2
            lo, hi = o.configuration(cfg).merge_q_inv_A
            f = handover_factor(cfg, qc, o)
            m = np.isfinite(p["y"]) & np.isfinite(var) & (var > 0) & (qc >= lo) & (qc <= hi) & (f > 0)
            w = np.where(m, f / np.where(m, var, 1), 0)
            num += w * np.nan_to_num(p["y"])
            wsum += w
            dqn += w * p["dq"]
            var_num += w ** 2 * np.where(m, var, 0)
            vstat_num += w ** 2 * np.nan_to_num(p["e"]) ** 2
            ys_in[cfg] = np.where(m, p["y"], np.nan)
            p["n_bins"] = int(np.isfinite(p["y"]).sum())
            p["n_bins_merged"] = int(m.sum())
            for k in np.where(m)[0]:
                src[k].append(cfg)
        ok = wsum > 0
        W = np.where(ok, wsum, 1)
        Y = np.where(ok, num / W, np.nan)
        E = np.where(ok, np.sqrt(var_num) / W, np.nan)
        Es = np.where(ok, np.sqrt(vstat_num) / W, np.nan)
        DQ = np.where(ok, dqn / W, np.nan)
        # systematic term where two configurations overlap: half their difference, running median over the bins
        names = list(ys_in)
        dsys = np.zeros(nb)
        for i1 in range(len(names)):
            for i2 in range(i1 + 1, len(names)):
                d = np.abs(ys_in[names[i1]] - ys_in[names[i2]]) / 2
                d = pd.Series(d).rolling(int(o.overlap_smooth_bins), center=True, min_periods=1).median().to_numpy()
                both = np.isfinite(ys_in[names[i1]]) & np.isfinite(ys_in[names[i2]])
                dsys = np.where(both & np.isfinite(d), np.maximum(dsys, d), dsys)
        E = np.sqrt(E ** 2 + dsys ** 2)
        merged[cell] = dict(y=Y, e=E, e_stat=Es, dq=DQ, src=["+".join(s) for s in src], sys=dsys, no_spread=no_spread,
                            holder=str(acc[acc["sample"] == cell]["holder"].iloc[0]))
    return per_cfg, merged, med


# ------------------------------------------------------------------------------------ tables
def _tag(v: float) -> str:
    return f"{v:g}".replace(".", "p")


def samples_table(qc_frames: pd.DataFrame, per_cfg, merged, options: Optional[HolderOptions] = None) -> pd.DataFrame:
    """One row per merged sample: transmissions and roles per configuration and spot, mean T / t_eff / packing
    fraction of the accepted frames of ``summary_configuration``, spot spreads, ratios between configurations in the
    ``overlap_checks`` bands, the merged q range and the flags."""
    o = options or HolderOptions()
    _edges, qc = q_grid(o)
    rows = []
    cells = qc_frames[qc_frames["role"] == "sample"]
    for cell in sorted(merged):
        g = cells[cells["sample"] == cell]
        row: Dict[str, object] = dict(sample=cell, holder=g["holder"].iloc[0], mu_mm=float(g["mu_mm"].iloc[0]))
        nom = g["nominal_thickness_mm"].dropna()
        row["nominal_thickness_mm"] = float(nom.iloc[0]) if len(nom) else np.nan
        for cfg in o.merge_order:
            for spot in sorted(g["spot"].dropna().unique()):
                f = g[(g["configuration"] == cfg) & (g["spot"] == spot)]
                if len(f):
                    row[f"T_{cfg}_{spot}"] = float(f["transmission"].iloc[0])
                    row[f"accept_{cfg}_{spot}"] = bool(f["accept"].iloc[0])
                    row[f"role_{cfg}_{spot}"] = f["spot_role"].iloc[0]
        ref = o.summary_configuration if (o.summary_configuration and (cell, o.summary_configuration) in per_cfg) \
            else next(c for c in o.merge_order if (cell, c) in per_cfg)
        sa = g[(g["configuration"] == ref) & g["accept"]]
        row["summary_configuration"] = ref
        row["T_mean"] = float(sa["transmission"].mean())
        row["t_eff_mm_mean"] = float(sa["t_eff_mm"].mean())
        row["packing_fraction_mean"] = float(sa["packing_fraction"].mean())
        for cfg in o.merge_order:
            p = per_cfg.get((cell, cfg))
            row[f"n_spots_{cfg}"] = p["n_spots"] if p else 0
            lo, hi = o.configuration(cfg).merge_q_inv_A
            sp = p["spread_measured"] if p else np.full(len(qc), np.nan)
            m = (qc >= lo) & (qc <= hi)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                row[f"spread_{cfg}_median"] = float(np.nanmedian(sp[m])) if np.isfinite(sp[m]).any() else np.nan
        flags = []
        for chk in o.overlap_checks:
            a, b = str(chk["a"]), str(chk["b"])
            lo, hi = float(chk["q_inv_A"][0]), float(chk["q_inv_A"][1])
            key = f"ratio_{a}_{b}_{_tag(lo)}_{_tag(hi)}"
            val = np.nan
            if (cell, a) in per_cfg and (cell, b) in per_cfg:
                ya, yb = per_cfg[(cell, a)]["y"], per_cfg[(cell, b)]["y"]
                with np.errstate(invalid="ignore"):
                    m = (qc >= lo) & (qc <= hi) & np.isfinite(ya) & np.isfinite(yb) & (ya > 0) & (yb > 0)
                val = float(np.median(ya[m] / yb[m])) if m.sum() >= 3 else np.nan
            row[key] = val
            tol = chk.get("tolerance")
            if tol is not None and np.isfinite(val) and abs(val - 1) > float(tol):
                flags.append(f"{a}/{b} overlap at {lo:g}-{hi:g} differs by more than {100 * float(tol):g} %")
        Y = merged[cell]["y"]
        okq = np.isfinite(Y)
        row["q_min_merged_inv_A"] = float(qc[okq].min()) if okq.any() else np.nan
        row["q_max_merged_inv_A"] = float(qc[okq].max()) if okq.any() else np.nan
        row["n_points_merged"] = int(okq.sum())
        if row["T_mean"] < o.flag_t_below:
            flags.insert(0, f"T below {o.flag_t_below:g}")
        if np.isfinite(row["packing_fraction_mean"]) and row["packing_fraction_mean"] > o.flag_packing_above:
            flags.append(f"packing fraction > {o.flag_packing_above:g}")
        if (per_cfg[(cell, ref)]["n_spots"] if (cell, ref) in per_cfg else 0) < 2:
            flags.append("one spot only (spot spread = series median)")
        if merged[cell]["no_spread"]:
            flags.append(f"no spot spread available for {'+'.join(merged[cell]['no_spread'])}: sigma_total has no spread term there")
        if any(not np.isfinite(per_cfg[(cell, c)]["fwhm_px"]) for c in o.merge_order if (cell, c) in per_cfg):
            flags.append("no direct-beam frame for a configuration: dQ = NaN there")
        row["flags"] = "; ".join(flags)
        rows.append(row)
    return pd.DataFrame(rows)


def standards_table(holders: Dict[str, HolderReduction], options: Optional[HolderOptions] = None) -> pd.DataFrame:
    """Per holder: dark rate, dark exposure, beam-block excess; per configuration: calibrated distance and its source,
    beam rate of the first blank and its drift from the first to the last blank (%)."""
    o = options or HolderOptions()
    rows = []
    for h, red in holders.items():
        rows.append(dict(holder=h, configuration="dark", item="dark rate (counts/s/px)", value=red.dark_rate_cps_px, note=""))
        if len(red.dark):
            rows.append(dict(holder=h, configuration="dark", item="dark exposure (s)", value=float(red.dark["exposure_s"].iloc[0]), note=""))
            rows.append(dict(holder=h, configuration="dark", item="beam-block excess (counts/s)",
                             value=float(red.dark["beam_block_excess_cps"].iloc[0]), note=""))
        for cfg in o.merge_order:
            if cfg not in red.distance_m:
                continue
            rows.append(dict(holder=h, configuration=cfg, item="distance (m)", value=red.distance_m[cfg], note=red.distance_source[cfg]))
            e = red.blanks[red.blanks["configuration"] == cfg].sort_values("t_h")
            if len(e):
                rows.append(dict(holder=h, configuration=cfg, item="blank beam rate drift first->last (%)",
                                 value=float(100 * (e["beam_rate_cps"].iloc[-1] / e["beam_rate_cps"].iloc[0] - 1)), note=f"{len(e)} blank(s)"))
                rows.append(dict(holder=h, configuration=cfg, item="blank beam rate first (counts/s)",
                                 value=float(e["beam_rate_cps"].iloc[0]), note=""))
    return pd.DataFrame(rows, columns=["holder", "configuration", "item", "value", "note"])


# ------------------------------------------------------------------------------------ the whole chain
@dataclass
class HolderSeries:
    """Result of :func:`reduce_holders`."""
    options: HolderOptions
    inventory: pd.DataFrame
    holders: Dict[str, HolderReduction]
    frames_qc: pd.DataFrame
    resolution: pd.DataFrame
    per_config: Dict[Tuple[str, str], Dict[str, object]]
    merged: Dict[str, Dict[str, object]]
    median_spread: Dict[str, np.ndarray]
    samples_qc: pd.DataFrame
    standards_qc: pd.DataFrame
    exclusions: pd.DataFrame
    q_inv_A: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def merged_table(self, sample: str) -> pd.DataFrame:
        """The merged curve of a sample as written to its file (finite points only)."""
        m = self.merged[sample]
        ok = np.isfinite(m["y"])
        qc = self.q_inv_A
        return pd.DataFrame({"q_A": qc[ok], "I_cm": m["y"][ok], "sigma_total_cm": m["e"][ok], "sigma_stat_cm": m["e_stat"][ok],
                             "dQ_A": m["dq"][ok], "smeared_gt5pct": (qc[ok] < self.options.smeared_below_q_inv_A).astype(int),
                             "configurations": [s for s, k in zip(m["src"], ok) if k]})


def reduce_inventory(inventory: pd.DataFrame, options: Optional[HolderOptions] = None,
                     mu_for: Optional[Callable[[str, float], Optional[float]]] = None,
                     nominal_thickness_mm: Optional[Callable[[str], Optional[float]]] = None,
                     log: Log = print, progress: Progress = None, log_frames: bool = True) -> HolderSeries:
    """Reduce every holder of an inventory and merge. The inventory may have been edited by the caller (roles,
    samples, spots, configurations): it is validated again first."""
    o = options or HolderOptions()
    inventory = check_inventory(inventory, o, log=lambda _m: None)
    holders: Dict[str, HolderReduction] = {}
    for h in list(dict.fromkeys(inventory["holder"])):
        log(f"  -- holder {h}")
        holders[h] = reduce_holder(inventory, h, mu_for, nominal_thickness_mm, o, log, progress, log_frames)
    summary = pd.concat([r.summary for r in holders.values()], ignore_index=True)
    curves = {(h, f): c for h, r in holders.items() for f, c in r.curves.items()}
    qc = frame_qc(summary, o, log)
    res = resolution_table(holders, log)
    per_cfg, merged, med = combine(qc, curves, res, o, log)
    excl = [e for r in holders.values() for e in r.exclusions]
    for _, r in qc[~qc["accept"]].iterrows():
        excl.append(dict(holder=r["holder"], file=r["file"], label=r["label"], role=r["role"], stage="acceptance", reason=r["reason"]))
    for cell, m in merged.items():
        if not np.isfinite(m["y"]).any():
            excl.append(dict(holder=m["holder"], file="", label=cell, role="sample", stage="merge",
                             reason="no point inside the merge ranges: no merged curve written"))
            log(f"  !! {cell}: no point inside the merge ranges, no merged curve")
    excl_df = pd.DataFrame(excl, columns=["holder", "file", "label", "role", "stage", "reason"])
    stab = samples_table(qc, per_cfg, merged, o)
    log(f"  {len(merged)} merged curve(s), {len(per_cfg)} per-configuration curve(s); {len(excl_df)} exclusion(s) or note(s)")
    return HolderSeries(options=o, inventory=inventory, holders=holders, frames_qc=qc, resolution=res, per_config=per_cfg,
                        merged=merged, median_spread=med, samples_qc=stab, standards_qc=standards_table(holders, o),
                        exclusions=excl_df, q_inv_A=q_grid(o)[1])


def samples_lookup(samples_table, options: Optional[HolderOptions] = None, key_regex: Optional[str] = None,
                   energy_ev: Optional[float] = None, log: Log = print):
    """``(mu_for, nominal_thickness_mm)`` callables from a samples table (csv path or DataFrame): ``mu_mm`` when the
    table has it, else the attenuation of ``composition`` + ``density_g_cm3`` at the frame energy
    (halosaxs.core.chemistry); the optional ``nominal_thickness_column`` gives the cell thickness."""
    from .sector_batch import MuSource

    o = options or HolderOptions()
    if samples_table is None:
        return None, None
    if isinstance(samples_table, (str, os.PathLike)):
        df = pd.read_csv(samples_table, encoding="utf-8-sig")
        log(f"  loaded {os.path.abspath(str(samples_table))}  shape {df.shape}")
    else:
        df = samples_table
    src = MuSource.from_samples_table(df, key_regex=key_regex, energy_ev=energy_ev)
    nominal = {}
    if o.nominal_thickness_column in df.columns:
        nominal = {str(k): float(v) for k, v in zip(df["sample"], df[o.nominal_thickness_column]) if pd.notna(v)}
    return (lambda name, e_ev: src.mu_for(name, e_ev)), (lambda name: nominal.get(src.key(name)))


def reduce_holders(dirs: Sequence[str], samples_table=None, options: Optional[HolderOptions] = None,
                   names: Optional[Sequence[str]] = None, overrides: Optional[Dict[str, Dict[str, object]]] = None,
                   key_regex: Optional[str] = None, energy_ev: Optional[float] = None, log: Log = print,
                   progress: Progress = None, log_frames: bool = True) -> HolderSeries:
    """From holder folders to merged absolute curves: inventory, per-holder reduction, merge."""
    o = options or HolderOptions()
    inv = scan_holders(dirs, o, names=names, overrides=overrides, log=log)
    mu_for, nominal = samples_lookup(samples_table, o, key_regex, energy_ev, log)
    return reduce_inventory(inv, o, mu_for, nominal, log, progress, log_frames)


# ------------------------------------------------------------------------------------ files
def _header(series: HolderSeries, sample: str, extra: Sequence[str]) -> List[str]:
    o = series.options
    row = series.samples_qc[series.samples_qc["sample"] == sample].iloc[0]
    lines = [f"# sample: {sample}   (holder {row['holder']})",
             f"# T ({row['summary_configuration']}, mean of the accepted frames) = {row['T_mean']:.4f}; mu = {row['mu_mm']:.3f} 1/mm; "
             f"t_eff = -ln T / mu = {row['t_eff_mm_mean']:.4f} mm"
             + (f"; nominal thickness {row['nominal_thickness_mm']:.4f} mm; packing fraction = {row['packing_fraction_mean']:.3f}"
                if np.isfinite(row["nominal_thickness_mm"]) else ""),
             "# units: q in 1/A; I = dSigma/dOmega in 1/cm (absolute, direct-beam calibration, per effective thickness); "
             "sigma and dQ in the same units",
             "# dQ: Gaussian sigma of the q resolution (direct-beam FWHM + pixel + wavelength spread); the real beam has wider "
             "tails than a Gaussian",
             f"# processing: halosaxs holder reduction (dark subtracted, blank interpolated in time, transmission from the whole "
             f"detector, signal normalised by the frame's own direct beam (disc r < {o.beam_disc_radius_px:g} px), diagonal sectors, "
             "cos^3 x polarisation factor, Poisson sigma); no model fitted"]
    if row["flags"]:
        lines.append(f"# flags: {row['flags']}")
    return lines + [f"# {x}" for x in extra]


def _merge_description(o: HolderOptions) -> str:
    parts = [f"{c} {o.configuration(c).merge_q_inv_A[0]:g}-{o.configuration(c).merge_q_inv_A[1]:g}" for c in o.merge_order]
    hand = [f"{h['low']} -> {h['high']} hand-over (log-linear) {h['q_inv_A'][0]:g}-{h['q_inv_A'][1]:g}" for h in o.handover]
    return "merge (1/A): " + ", ".join(parts) + ("; " + "; ".join(hand) if hand else "") + "; inverse-variance weights; no scaling factor"


def write_merged(series: HolderSeries, folder: str) -> List[str]:
    """One ``<sample>_merged.dat`` per sample: commented header, then the tab-separated columns
    :data:`MERGED_COLUMNS` (finite points only)."""
    o = series.options
    os.makedirs(folder, exist_ok=True)
    qc = series.q_inv_A
    out = []
    for cell in series.samples_qc["sample"]:
        M = series.merged[cell]
        ok = np.isfinite(M["y"])
        if not ok.any():
            continue                              # listed in the exclusions table
        hdr = _header(series, cell, [
            _merge_description(o),
            "sigma_total = statistics + spot spread (two spots, or the series median for one-spot samples) + half the difference "
            "between overlapping configurations; sigma_stat = counting statistics only",
            f"smeared_gt5pct = 1 below q = {o.smeared_below_q_inv_A:g} 1/A: the beam size inflates a steep power law there; fit those "
            "points only with resolution smearing, or start above",
            "columns: " + "  ".join(MERGED_COLUMNS)])
        path = os.path.join(folder, f"{cell}{MERGED_SUFFIX}.dat")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(hdr) + "\n")
            fh.write("\t".join(MERGED_COLUMNS) + "\n")
            for k in np.where(ok)[0]:
                sm = int(qc[k] < o.smeared_below_q_inv_A)
                fh.write(f"{qc[k]:.6e}\t{M['y'][k]:.6e}\t{M['e'][k]:.6e}\t{M['e_stat'][k]:.6e}\t{M['dq'][k]:.6e}\t{sm}\t{M['src'][k]}\n")
        out.append(path)
    return out


def write_per_config(series: HolderSeries, folder: str) -> List[str]:
    """One ``<sample>__<configuration>.dat`` per sample and configuration (:data:`PER_CONFIG_COLUMNS`; the whole
    usable range of the configuration, statistical sigma)."""
    o = series.options
    os.makedirs(folder, exist_ok=True)
    qc = series.q_inv_A
    out = []
    for cell in series.samples_qc["sample"]:
        for cfg in o.merge_order:
            if (cell, cfg) not in series.per_config:
                continue
            p = series.per_config[(cell, cfg)]
            okc = np.isfinite(p["y"])
            lo, hi = o.configuration(cfg).merge_q_inv_A
            spots = "; ".join(f"{role}: {', '.join(v['frames'])} (T {', '.join(f'{t:.4f}' for t in v['T'])}, "
                              f"x {', '.join(f'{x:.3f}' for x in v['x'])} mm)" for role, v in p["spots"].items())
            hdr = _header(series, cell, [
                f"configuration: {cfg}, D = {p['distance_m']:.4f} m, direct-beam FWHM {p['fwhm_px']:.2f} px; frames: {spots}",
                f"merge_weight = hand-over factor with which this configuration enters the merged curve (0 = not used; range {lo:g}-{hi:g} 1/A)",
                "spread_rel = |spot 1 - spot 2| / mean (nan for one spot); columns: " + "  ".join(PER_CONFIG_COLUMNS)])
            fw = handover_factor(cfg, qc, o)
            path = os.path.join(folder, f"{cell}__{cfg}.dat")
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("\n".join(hdr) + "\n")
                fh.write("\t".join(PER_CONFIG_COLUMNS) + "\n")
                for k in np.where(okc)[0]:
                    fh.write(f"{qc[k]:.6e}\t{p['y'][k]:.6e}\t{p['e'][k]:.6e}\t{p['spread'][k]:.4g}\t{p['dq'][k]:.6e}\t"
                             f"{(fw[k] if lo <= qc[k] <= hi else 0):.3f}\n")
            out.append(path)
    return out


def write_frames(series: HolderSeries, folder: str) -> List[str]:
    """One ``<holder>/<frame>.dat`` per reduced frame on its 1-px rings (:data:`FRAME_COLUMNS`); the header states
    the unit of I (1/cm for samples, 1/sr = thickness x dSigma/dOmega for standards and calibrants)."""
    out = []
    for h, red in series.holders.items():
        os.makedirs(os.path.join(folder, h), exist_ok=True)
        for _, f in red.summary.iterrows():
            c = red.curves[f["file"]]
            path = os.path.join(folder, h, os.path.splitext(f["file"])[0] + ".dat")
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(f"# frame: {h}/{f['file']}   label: {f['label']}   role: {f['role']}   configuration: {f['configuration']}\n")
                fh.write(f"# I and sigma in {f['unit']}; q in 1/A; D = {f['distance_m']:.6f} m; T = {f['transmission']:.5f}; "
                         f"t_eff = {f['t_eff_mm']:.5f} mm; dark = {f['dark_rate_cps_px']:.4e} counts/s/px\n")
                fh.write(f"# rings: {len(c['q_inv_A'])}; with a value {f['n_rings']}; usable (single run) {f['n_usable']}; "
                         f"usable (union of runs, used downstream) {f['n_usable_union']}\n")
                fh.write("\t".join(FRAME_COLUMNS) + "\n")
                for k in range(len(c["q_inv_A"])):
                    fh.write(f"{int(c['r_px'][k])}\t{c['q_inv_A'][k]:.6e}\t{c['i'][k]:.6e}\t{c['sigma'][k]:.6e}\t{c['ratio'][k]:.6e}\t"
                             f"{int(c['n_px'][k])}\t{int(c['usable'][k])}\t{int(c['usable_union'][k])}\n")
            out.append(path)
    return out


def write_outputs(series: HolderSeries, out_dir: str, merged_dir: Optional[str] = None, frames: bool = True) -> Dict[str, List[str]]:
    """Write everything under ``out_dir``: ``merged/`` (or ``merged_dir``), ``per_config/``, ``frames/`` and the
    tables ``frames_qc.csv, samples_qc.csv, standards_qc.csv, resolution.csv, calibrant.csv, dark.csv, blanks.csv,
    frame_metrics.csv, exclusions.csv``. Returns the paths by kind."""
    os.makedirs(out_dir, exist_ok=True)
    paths: Dict[str, List[str]] = {"merged": write_merged(series, merged_dir or os.path.join(out_dir, "merged")),
                                   "per_config": write_per_config(series, os.path.join(out_dir, "per_config")),
                                   "frames": write_frames(series, os.path.join(out_dir, "frames")) if frames else []}
    hs = list(series.holders.values())
    tables = {"frames_qc.csv": series.frames_qc, "samples_qc.csv": series.samples_qc, "standards_qc.csv": series.standards_qc,
              "resolution.csv": series.resolution, "exclusions.csv": series.exclusions,
              "calibrant.csv": pd.concat([r.calibrant for r in hs], ignore_index=True),
              "dark.csv": pd.concat([r.dark for r in hs], ignore_index=True),
              "blanks.csv": pd.concat([r.blanks for r in hs], ignore_index=True),
              "frame_metrics.csv": pd.concat([r.frames.drop(columns=["path"], errors="ignore") for r in hs], ignore_index=True)}
    paths["tables"] = []
    for name, df in tables.items():
        p = os.path.join(out_dir, name)
        df.to_csv(p, index=False, encoding="utf-8-sig")
        paths["tables"].append(p)
    return paths
