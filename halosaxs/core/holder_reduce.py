"""Raw-holder reduction, part 1: from the detector frames of one holder to absolute per-frame curves.

Order of the corrections (formulas as coded; docs/METHOD.md, section 10, has the same list with the options):

1. pixel mask (negative flags, saturated values, isolated hot pixels) and beam centroid of every frame;
2. flux of the frame: count rate in the direct-beam disc about its own centroid (``beam_rate_cps``) and over the
   whole detector (``full_rate_cps``);
3. 1-px ring profiles over the diagonal sectors (and over all azimuths, for the distance calibrant), each pixel
   divided by ``g = cos^3(2theta) (1 + cos^2(2theta)) / 2`` computed with the header distance;
4. dark rate: median over blocks of the dark frame, in counts/s/pixel;
5. sample-detector distance of each configuration from the calibrant rings;
6. ring intensity ``I = sum(counts / g) / n / t - dark / g`` and Poisson ``sigma = sqrt(sum(counts) + n dark t) / n / t``;
7. blank of the same configuration, interpolated linearly in time between the two blanks that bracket the frame;
8. transmission ``T = full rate / interpolated full rate of the blank``, ``t_eff = -ln T / mu``;
9. ``dSigma/dOmega = (I / beam rate - I_blank / beam rate of the blank) / (dOmega t_eff)``, ``dOmega = (pixel / D)^2``;
10. usable rings of the frame.

Nothing here is specific to a sample series. Raw frames are only read.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .holder import HolderOptions

Log = Callable[[str], None]
Progress = Optional[Callable[[int, int, str], None]]
HC_EV_A = 12398.419843320026                   # h c in eV Angstrom (same value as halosaxs.core.chemistry)
ANALYSED_ROLES = ("direct_beam", "blank", "calibrant", "standard", "sample")
REDUCED_ROLES = ("sample", "standard", "calibrant")
_INDEX_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}


def _indices(shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    if shape not in _INDEX_CACHE:
        _INDEX_CACHE.clear()
        _INDEX_CACHE[shape] = tuple(np.indices(shape))
    return _INDEX_CACHE[shape]


# ------------------------------------------------------------------------------------ one frame
def fwhm_1d(y: np.ndarray) -> float:
    """Full width at half maximum of a 1D projection (px), linear interpolation on both flanks; the background is
    the median of the five first and five last points. NaN when a flank reaches the edge."""
    y = np.asarray(y, float)
    if not np.isfinite(y).all() or y.max() <= 0:
        return float("nan")
    y = y - np.median(np.r_[y[:5], y[-5:]])
    i = int(np.argmax(y))
    half = y[i] / 2
    if half <= 0:
        return float("nan")
    lo = i
    while lo > 0 and y[lo] > half:
        lo -= 1
    hi = i
    while hi < len(y) - 1 and y[hi] > half:
        hi += 1
    if lo == 0 or hi == len(y) - 1:
        return float("nan")
    xl = lo + (half - y[lo]) / (y[lo + 1] - y[lo])
    xr = hi - 1 + (y[hi - 1] - half) / (y[hi - 1] - y[hi])
    return float(xr - xl)


def analyse_frame(path: str, exposure_s: float, distance_m: float, pixel_m: float, centre_xy_px: Tuple[float, float],
                  options: Optional[HolderOptions] = None, log: Optional[Log] = None) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Mask, beam centroid, fluxes, beam widths and ring sums of one frame.

    Returns ``(metrics, profiles)``. ``profiles`` holds, for ``all`` (every valid pixel) and ``diag`` (diagonal
    sectors), per 1-px ring about the centroid: ``<name>_n`` (pixels), ``<name>_sumcorr`` (sum of counts / g) and
    ``<name>_sumraw`` (sum of counts). ``g`` uses ``distance_m`` (the header distance)."""
    from scipy.ndimage import median_filter

    import fabio

    o = options or HolderOptions()
    with fabio.open(path) as im:
        a = im.data.astype(np.float64)
    if log is not None:
        log(f"  loaded {path}  shape {a.shape}")
    ny, nx = a.shape
    YY, XX = _indices(a.shape)
    cx_h, cy_h = float(centre_xy_px[0]), float(centre_xy_px[1])
    if not (np.isfinite(cx_h) and np.isfinite(cy_h)):
        raise ValueError("no beam centre in the header")
    t_s = float(exposure_s)
    neg = a < 0
    huge = a >= o.invalid_at_or_above
    valid = ~neg & ~huge
    med = median_filter(np.where(neg, 0.0, a), size=int(o.hot_filter_px), mode="nearest")
    r_h = np.hypot(XX - cx_h, YY - cy_h)
    hot = valid & (a > o.hot_factor * med + o.hot_sqrt_factor * np.sqrt(med) + o.hot_offset) & (r_h > o.hot_min_radius_px)
    valid &= ~hot
    row: Dict[str, object] = dict(shape=f"{ny}x{nx}", n_masked_negative=int(neg.sum()), n_masked_high=int(huge.sum()),
                                  n_masked_hot=int(hot.sum()))
    # beam centroid (seed: header centre); only if the seed lies on the detector and the beam is there
    cx, cy, beam_on = cx_h, cy_h, False
    if 0 <= cx_h < nx and 0 <= cy_h < ny:
        m = valid & (r_h < o.centroid_seed_radius_px)
        if m.sum() > o.centroid_min_pixels and a[m].max() / t_s > o.centroid_min_rate_cps:
            thr = np.percentile(a[m], o.centroid_percentile)
            mm = m & (a >= thr)
            w = a[mm]
            cx, cy = float((w * XX[mm]).sum() / w.sum()), float((w * YY[mm]).sum() / w.sum())
            beam_on = True
    row.update(beam_on_detector=beam_on, centroid_x_px=cx, centroid_y_px=cy)
    r = np.hypot(XX - cx, YY - cy)
    disc = valid & (r < o.beam_disc_radius_px)
    row["beam_rate_cps"] = a[disc].sum() / t_s
    row["beam_disc_npix_valid"] = int(disc.sum())
    row["beam_disc_npix_masked"] = int(((r < o.beam_disc_radius_px) & ~valid).sum())
    row["full_rate_cps"] = a[valid].sum() / t_s
    row["full_npix_valid"] = int(valid.sum())
    if beam_on:
        ix, iy, hb = int(round(cx)), int(round(cy)), int(o.beam_box_half_px)
        y0, y1, x0, x1 = max(iy - hb, 0), min(iy + hb + 1, ny), max(ix - hb, 0), min(ix + hb + 1, nx)
        box = np.where(valid[y0:y1, x0:x1], a[y0:y1, x0:x1], 0.0)
        row["fwhm_x_px"] = fwhm_1d(box.sum(axis=0))
        row["fwhm_z_px"] = fwhm_1d(box.sum(axis=1))
    else:
        row["fwhm_x_px"] = row["fwhm_z_px"] = float("nan")
    # sectors: away from both detector axes, and outside a rectangle about the beam
    phi = np.degrees(np.arctan2(YY - cy, XX - cx)) % 180.0
    d_h = np.abs((phi + 90) % 180 - 90)
    d_v = 90.0 - d_h
    diag = valid & (d_h > o.axis_exclusion_deg) & (d_v > o.axis_exclusion_deg) \
        & ~((np.abs(YY - cy) <= o.bar_rect_px[1]) & (np.abs(XX - cx) <= o.bar_rect_px[0]))
    tth = np.arctan(r * pixel_m / distance_m)
    g = np.cos(tth) ** 3 * (1 + np.cos(tth) ** 2) / 2
    ri = np.round(r).astype(np.int32)
    nb = int(ri.max()) + 1
    prof: Dict[str, np.ndarray] = {}
    for name, mk in (("all", valid), ("diag", diag)):
        prof[f"{name}_n"] = np.bincount(ri[mk], minlength=nb).astype(np.int32)
        prof[f"{name}_sumcorr"] = np.bincount(ri[mk], weights=(a / g)[mk], minlength=nb)
        prof[f"{name}_sumraw"] = np.bincount(ri[mk], weights=a[mk], minlength=nb)
    return row, prof


def ring_profile(prof: Dict[str, np.ndarray], exposure_s: float, distance_m: float, wavelength_A: float, pixel_m: float,
                 dark_rate_cps_px: float, which: str = "diag", n_rings: int = 1000):
    """``(r_px, q_inv_A, rate_cps_px, sigma_cps_px, n_px)`` of a frame on ``n_rings`` 1-px rings.

    ``q = 4 pi / lambda sin(atan(r pixel / D) / 2)`` with ``distance_m`` (the calibrated distance);
    ``rate = sum(counts / g) / n / t - dark / g`` (the dark is flat per pixel and gets the same geometric factor);
    ``sigma = sqrt(sum(counts) + n dark t) / n / t`` (one detected photon = one unit of pixel value)."""
    def fix(v):
        v = np.asarray(v, dtype=float)[:n_rings]
        return np.pad(v, (0, n_rings - len(v)))
    n = fix(prof[f"{which}_n"])
    sc = fix(prof[f"{which}_sumcorr"])
    sr = fix(prof[f"{which}_sumraw"])
    r = np.arange(len(n), dtype=float)
    tth = np.arctan(r * pixel_m / distance_m)
    q = 4 * np.pi / wavelength_A * np.sin(tth / 2)
    g = np.cos(tth) ** 3 * (1 + np.cos(tth) ** 2) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = (np.where(n > 0, sc / n, np.nan) / exposure_s) - dark_rate_cps_px / g
        sigma = np.where(n > 0, np.sqrt(np.maximum(sr, 0) + n * dark_rate_cps_px * exposure_s) / n, np.nan) / exposure_s
    return r, q, rate, sigma, n


# ------------------------------------------------------------------------------------ dark
def dark_rate_table(dark_rows: pd.DataFrame, options: Optional[HolderOptions] = None, log: Log = print) -> pd.DataFrame:
    """One row per dark frame: the frame is cut in blocks of ``dark_block_px``; the block rates (counts/s/pixel over
    the non-negative pixels) give the median (the dark rate), their median absolute deviation, and the excess of the
    brightest block (a leak of the blocked beam, in counts/s)."""
    import fabio

    o = options or HolderOptions()
    k = int(o.dark_block_px)
    rows = []
    for _, f in dark_rows.iterrows():
        with fabio.open(f["path"]) as im:
            a = im.data.astype(float)
        log(f"  loaded {f['path']}  shape {a.shape} (dark)")
        t = float(f["exposure_s"])
        v = a >= 0
        ny, nx = (a.shape[0] // k) * k, (a.shape[1] // k) * k
        b = np.where(v, a, 0)[:ny, :nx].reshape(ny // k, k, nx // k, k).sum(axis=(1, 3))
        n = v[:ny, :nx].reshape(ny // k, k, nx // k, k).sum(axis=(1, 3))
        br = (b / np.maximum(n, 1) / t).ravel()
        med = float(np.median(br))
        mad = float(np.median(np.abs(br - med)))
        rows.append(dict(holder=f["holder"], file=f["file"], exposure_s=t, total_counts=float(a[v].sum()),
                         mean_rate_cps_px=float(a[v].sum() / v.sum() / t), median_block_rate_cps_px=med,
                         block_mad_cps_px=mad, max_block_rate_cps_px=float(br.max()),
                         beam_block_excess_cps=float((br.max() - med) * k * k),
                         n_blocks=int(br.size), n_blocks_above_3mad=int((br > med + 3 * 1.4826 * mad).sum()),
                         n_pixels_masked=int((~v).sum())))
    return pd.DataFrame(rows, columns=["holder", "file", "exposure_s", "total_counts", "mean_rate_cps_px",
                                       "median_block_rate_cps_px", "block_mad_cps_px", "max_block_rate_cps_px",
                                       "beam_block_excess_cps", "n_blocks", "n_blocks_above_3mad", "n_pixels_masked"])


# ------------------------------------------------------------------------------------ distance
def _ring_model(x, A, x0, w, b0, b1):
    return A * np.exp(-0.5 * ((x - x0) / w) ** 2) + b0 + b1 * (x - x0)


def calibrant_rings(rows: pd.DataFrame, profiles: Dict[str, Dict[str, np.ndarray]], options: Optional[HolderOptions] = None) -> pd.DataFrame:
    """Fitted rings of the distance calibrant frames of one configuration.

    For each order k = 1..``calibrant_max_order``: expected radius from the header distance,
    ``r = D tan(2 asin(k q0 lambda / 4 pi)) / pixel``; a Gaussian on a sloping line is fitted to the all-azimuth
    profile inside ``+- max(calibrant_half_window_px, calibrant_half_window_rel r)``, weighted by the Poisson sigma;
    a ring is kept when its amplitude is positive, its centre inside the window and amplitude / median sigma above
    ``calibrant_min_snr``. The loop stops at the first order whose window leaves the detector.
    ``distance_fit_m = r_fit pixel / tan(2 theta)``."""
    from scipy.optimize import curve_fit

    o = options or HolderOptions()
    out = []
    for _, f in rows.iterrows():
        pix, lam, d_hdr = float(f["pixel_m"]), float(f["wavelength_A"]), float(f["distance_m"])
        r, _q, rate, sig, n = ring_profile(profiles[f["file"]], f["exposure_s"], d_hdr, lam, pix, 0.0, which="all",
                                           n_rings=o.n_rings)
        for order in range(1, int(o.calibrant_max_order) + 1):
            arg = order * o.calibrant_q_inv_A * lam / (4 * np.pi)
            tth = 2 * np.arcsin(arg)
            rp = d_hdr * np.tan(tth) / pix
            hw = max(o.calibrant_half_window_px, o.calibrant_half_window_rel * rp)
            sel = (r > rp - hw) & (r < rp + hw) & (n > o.calibrant_min_ring_pixels) & np.isfinite(rate)
            if sel.sum() < o.calibrant_min_points or rp + hw > r[n > o.calibrant_min_ring_pixels].max():
                break
            rs, ys, ss = r[sel], rate[sel], sig[sel]
            i0 = int(np.argmax(ys))
            try:
                p, cov = curve_fit(_ring_model, rs, ys, p0=[ys[i0] - np.median(ys), rs[i0], o.calibrant_seed_width_px, np.median(ys), 0],
                                   sigma=ss, maxfev=int(o.calibrant_maxfev))
            except Exception:
                continue
            if p[0] > 0 and abs(p[1] - rp) < hw and p[0] / np.median(ss) > o.calibrant_min_snr:
                out.append(dict(holder=f["holder"], file=f["file"], configuration=f["configuration"], order=order,
                                r_fit_px=p[1], r_err_px=float(np.sqrt(cov[1, 1])), distance_fit_m=p[1] * pix / np.tan(tth),
                                distance_header_m=d_hdr))
    return pd.DataFrame(out, columns=["holder", "file", "configuration", "order", "r_fit_px", "r_err_px", "distance_fit_m",
                                      "distance_header_m"])


def calibrated_distance(rings: pd.DataFrame, options: Optional[HolderOptions] = None) -> Optional[float]:
    """Mean of the ring distances weighted by ``1 / max(r_err / r_fit, calibrant_min_rel_err)^2``; None without rings."""
    o = options or HolderOptions()
    if not len(rings):
        return None
    return float(np.average(rings["distance_fit_m"], weights=1 / np.maximum(rings["r_err_px"] / rings["r_fit_px"], o.calibrant_min_rel_err) ** 2))


# ------------------------------------------------------------------------------------ usable range
def usable_single_run(ratio, i, sigma, r_px, options: Optional[HolderOptions] = None) -> np.ndarray:
    """Usable rings as ONE run: a ring passes when, on a running pool of ``pool_rings`` rings, the mean sample /
    (T x blank) is at least ``min_ratio`` (``min_ratio_footprint`` at r <= ``footprint_r_px``) and the mean intensity
    at least ``n_sigma`` pooled sigmas; the longest run of passing rings (gaps up to ``max_gap_rings``) of at least
    ``min_run_rings`` rings is kept. Without such a run the passing rings themselves are returned."""
    o = options or HolderOptions()
    need = np.where(r_px <= o.footprint_r_px, o.min_ratio_footprint, o.min_ratio)
    k = int(o.pool_rings) // 2
    ip, sp, rp = np.full_like(i, np.nan), np.full_like(i, np.nan), np.full_like(i, np.nan)
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for j in range(len(i)):
            sl = slice(max(j - k, 0), min(j + k + 1, len(i)))
            fin = np.isfinite(i[sl]) & np.isfinite(sigma[sl])
            if fin.sum() >= 3:
                ip[j] = np.nanmean(i[sl][fin])
                sp[j] = np.sqrt(np.nansum(sigma[sl][fin] ** 2)) / fin.sum()
                rp[j] = np.nanmean(ratio[sl][fin])
        ok = np.isfinite(rp) & np.isfinite(ip) & (rp >= need) & (ip >= o.n_sigma * sp) & np.isfinite(i)
    best, cur_start, cur_len, gap = (None, 0), None, 0, 0
    for j, v in enumerate(ok):
        if v:
            if cur_start is None:
                cur_start = j
            cur_len = j - cur_start + 1
            gap = 0
        else:
            gap += 1
            if gap > o.max_gap_rings and cur_start is not None:
                if cur_len >= o.min_run_rings and (best[0] is None or cur_len > best[1]):
                    best = (cur_start, cur_len)
                cur_start, cur_len = None, 0
    if cur_start is not None and cur_len >= o.min_run_rings and (best[0] is None or cur_len > best[1]):
        best = (cur_start, cur_len)
    if best[0] is None:
        return ok
    i0 = best[0]
    i1 = i0 + best[1] - 1
    while i1 > i0 and not ok[i1]:
        i1 -= 1
    flag = np.zeros_like(ok)
    flag[i0:i1 + 1] = ok[i0:i1 + 1]
    return flag


def usable_union(ratio, i, sigma, tail_px: float, options: Optional[HolderOptions] = None) -> np.ndarray:
    """Usable rings as a UNION of runs (the set used for the curves). Same pooled test as
    :func:`usable_single_run`, with the ratio required finite inside the pool. Every run of at least
    ``min_run_rings`` (gaps up to ``max_gap_rings``) is a candidate: the first is kept; a later one is kept when it
    starts within ``run_join_gap_rings`` of the previous kept run, or when it is at least ``isolated_run_min_rings``
    long with a median ratio of at least ``isolated_run_min_ratio``. Rings below ``tail_px`` or beyond ``r_max_px``
    are removed."""
    o = options or HolderOptions()
    rr = np.arange(len(i), dtype=float)
    need = np.where(rr <= o.footprint_r_px, o.min_ratio_footprint, o.min_ratio)
    k = int(o.pool_rings) // 2
    ip = np.full(len(i), np.nan)
    sp = ip.copy()
    rp = ip.copy()
    for j in range(len(i)):
        sl = slice(max(j - k, 0), min(j + k + 1, len(i)))
        fin = np.isfinite(i[sl]) & np.isfinite(sigma[sl]) & np.isfinite(ratio[sl])
        if fin.sum() >= 3:
            ip[j] = i[sl][fin].mean()
            sp[j] = np.sqrt((sigma[sl][fin] ** 2).sum()) / fin.sum()
            rp[j] = ratio[sl][fin].mean()
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(rp) & np.isfinite(ip) & (rp >= need) & (ip >= o.n_sigma * sp) & np.isfinite(i)
    runs = []
    start, last_ok, gap = None, None, 0
    for j, v in enumerate(ok):
        if v:
            if start is None:
                start = j
            last_ok = j
            gap = 0
        elif start is not None:
            gap += 1
            if gap > o.max_gap_rings:
                if last_ok - start + 1 >= o.min_run_rings:
                    runs.append((start, last_ok))
                start, last_ok, gap = None, None, 0
    if start is not None and last_ok - start + 1 >= o.min_run_rings:
        runs.append((start, last_ok))
    flag = np.zeros(len(i), bool)
    prev_end = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for a, b in runs:
            keep = prev_end is None or (a - prev_end <= o.run_join_gap_rings) \
                or (b - a + 1 >= o.isolated_run_min_rings and np.nanmedian(ratio[a:b + 1]) >= o.isolated_run_min_ratio)
            if keep:
                flag[a:b + 1] = ok[a:b + 1]
                prev_end = b
    flag &= (rr >= tail_px) & (rr <= o.r_max_px)
    return flag


# ------------------------------------------------------------------------------------ one holder
@dataclass
class HolderReduction:
    """Everything derived from one holder. ``curves[file]`` holds, on the 1-px rings of the frame, ``r_px``,
    ``q_inv_A``, ``i`` and ``sigma`` (dSigma/dOmega in 1/cm for samples, t x dSigma/dOmega in 1/sr for standards and
    calibrants: see ``summary.unit``), ``ratio`` (sample / (T x blank)), ``n_px``, ``usable`` (single run) and
    ``usable_union`` (the set used downstream)."""
    holder: str
    frames: pd.DataFrame                           # inventory rows of the analysed frames + their metrics
    dark: pd.DataFrame
    dark_rate_cps_px: float
    calibrant: pd.DataFrame
    distance_m: Dict[str, float]
    distance_source: Dict[str, str]
    blanks: pd.DataFrame
    summary: pd.DataFrame
    curves: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    exclusions: List[Dict[str, object]] = field(default_factory=list)


SUMMARY_COLUMNS = ["holder", "file", "label", "role", "sample", "spot", "configuration", "exposure_s", "t_h", "x_mm", "z_mm",
                   "beam_rate_cps", "blank_beam_rate_cps", "transmission", "full_rate_cps", "transmission_beam", "mu_mm",
                   "t_eff_mm", "nominal_thickness_mm", "packing_fraction", "distance_m", "wavelength_A", "pixel_m",
                   "dark_rate_cps_px", "unit", "n_rings", "n_usable", "n_usable_union", "q_min_use_inv_A", "q_max_use_inv_A"]


def reduce_holder(inventory: pd.DataFrame, holder: str, mu_for: Optional[Callable[[str, float], Optional[float]]] = None,
                  nominal_thickness_mm: Optional[Callable[[str], Optional[float]]] = None,
                  options: Optional[HolderOptions] = None, log: Log = print, progress: Progress = None,
                  log_frames: bool = True) -> HolderReduction:
    """Reduce the frames of one holder of an inventory (:func:`halosaxs.core.holder.scan_holders`).

    ``mu_for(sample, energy_eV)`` returns the linear attenuation coefficient in 1/mm (None = unknown: the sample's
    frames are left out and listed); ``nominal_thickness_mm(sample)`` an optional cell thickness, used only for the
    packing fraction ``t_eff / nominal``."""
    o = options or HolderOptions()
    inv = inventory[inventory["holder"] == holder].reset_index(drop=True)
    exclusions: List[Dict[str, object]] = []

    def exclude(f, reason: str) -> None:
        exclusions.append(dict(holder=holder, file=f["file"], label=f["label"], role=f["role"], stage="reduce", reason=reason))
        log(f"  left out {holder}/{f['file']} ({f['label']}): {reason}")

    for _, f in inv[inv["role"].isin(["unclassified", "excluded"])].iterrows():
        exclusions.append(dict(holder=holder, file=f["file"], label=f["label"], role=f["role"], stage="inventory",
                               reason=str(f["note"]) or f["role"]))
    # 1-3. per-frame metrics and ring sums
    todo = inv[inv["role"].isin(ANALYSED_ROLES)]
    metrics, profiles = [], {}
    for k, (_, f) in enumerate(todo.iterrows()):
        if progress is not None:
            progress(k, len(todo), f"{holder}/{f['file']}")
        try:
            row, prof = analyse_frame(f["path"], f["exposure_s"], f["distance_m"], f["pixel_m"],
                                      (f["centre_x_px"], f["centre_y_px"]), o, log if log_frames else None)
        except (OSError, ValueError) as exc:
            exclude(f, f"frame not analysed: {type(exc).__name__}: {exc}")
            continue
        metrics.append({**f.to_dict(), **row})
        profiles[f["file"]] = prof
    df = pd.DataFrame(metrics)
    if df.empty:
        raise ValueError(f"holder {holder}: no frame could be analysed")
    # 4. dark
    darks = inv[inv["role"] == "dark"]
    dk = dark_rate_table(darks, o, log)
    if o.dark_rate_cps_px is not None:
        dark_rate = float(o.dark_rate_cps_px)
        log(f"  dark: {dark_rate:.3e} counts/s/px (option dark_rate_cps_px)")
    elif len(dk):
        dark_rate = float(dk["median_block_rate_cps_px"].mean())
        log(f"  dark: {dark_rate:.3e} counts/s/px (median of {o.dark_block_px}-px blocks, {len(dk)} frame(s)); "
            f"beam-block excess {dk['beam_block_excess_cps'].iloc[0]:.2f} counts/s")
    else:
        dark_rate = 0.0
        exclusions.append(dict(holder=holder, file="", label="", role="dark", stage="reduce",
                               reason="no dark frame and no dark_rate_cps_px: dark rate taken as 0"))
        log("  !! no dark frame and no dark_rate_cps_px option: dark rate taken as 0")
    # 5. distances
    cfgs = [c for c in o.configuration_names if (df["configuration"] == c).any()]
    rings = [calibrant_rings(df[(df["role"] == "calibrant") & (df["configuration"] == c)], profiles, o) for c in cfgs]
    ag = pd.concat(rings, ignore_index=True) if rings else calibrant_rings(df.iloc[:0], profiles, o)
    dist, dist_src = {}, {}
    for c in cfgs:
        d = calibrated_distance(ag[ag["configuration"] == c], o)
        if d is None:
            dist[c], dist_src[c] = float(o.configuration(c).distance_m), "nominal (no calibrant ring fitted)"
            log(f"  !! {holder} {c}: no calibrant ring fitted, nominal distance {dist[c]:g} m used")
        else:
            dist[c], dist_src[c] = d, f"calibrant ({int((ag['configuration'] == c).sum())} ring(s))"
    log("  distances (m): " + ", ".join(f"{c} {dist[c]:.4f}" for c in cfgs))
    # 6-10. per configuration
    curves: Dict[str, Dict[str, np.ndarray]] = {}
    rows, blank_rows = [], []
    for cfg in cfgs:
        g = df[df["configuration"] == cfg]
        em = g[g["role"] == "blank"].sort_values("t_h")
        targets = g[g["role"].isin(REDUCED_ROLES)]
        if em.empty:
            for _, f in targets.iterrows():
                exclude(f, f"no blank frame for configuration {cfg}")
            continue
        blank = {}
        for _, e in em.iterrows():
            r, q, rate, sig, n = ring_profile(profiles[e["file"]], e["exposure_s"], dist[cfg], e["wavelength_A"], e["pixel_m"],
                                              dark_rate, n_rings=o.n_rings)
            blank[e["file"]] = (rate / e["beam_rate_cps"], sig / e["beam_rate_cps"], rate, sig)
            blank_rows.append(dict(holder=holder, configuration=cfg, file=e["file"], t_h=e["t_h"],
                                   beam_rate_cps=e["beam_rate_cps"], full_rate_cps=e["full_rate_cps"]))
        t_e, phi_e, full_e = em["t_h"].values, em["beam_rate_cps"].values, em["full_rate_cps"].values
        files_e = list(em["file"])
        tail = o.configuration(cfg).tail_px
        for _, f in targets.iterrows():
            pix = float(f["pixel_m"])
            d_omega = (pix / dist[cfg]) ** 2
            if f["role"] == "sample":
                energy_ev = HC_EV_A / float(f["wavelength_A"])
                mu_mm = mu_for(str(f["sample"]), energy_ev) if mu_for is not None else None
                if mu_mm is None or not np.isfinite(mu_mm) or mu_mm <= 0:
                    exclude(f, f"no attenuation coefficient for sample {f['sample']!r} (samples table: mu_mm, or composition + density_g_cm3)")
                    continue
            r, q, rate, sig, n = ring_profile(profiles[f["file"]], f["exposure_s"], dist[cfg], f["wavelength_A"], pix, dark_rate,
                                              n_rings=o.n_rings)
            # blank interpolated in time between the bracketing blanks (held constant outside them)
            phi_blank = float(np.interp(f["t_h"], t_e, phi_e))
            j = np.searchsorted(t_e, f["t_h"])
            j0, j1 = max(j - 1, 0), min(j, len(t_e) - 1)
            w1 = 0.0 if j1 == j0 else (f["t_h"] - t_e[j0]) / (t_e[j1] - t_e[j0])
            w1 = min(max(w1, 0), 1)
            b0, b1 = blank[files_e[j0]], blank[files_e[j1]]
            j_blank = (1 - w1) * b0[0] + w1 * b1[0]
            sj_blank = np.sqrt(((1 - w1) * b0[1]) ** 2 + (w1 * b1[1]) ** 2)
            rate_blank = (1 - w1) * b0[2] + w1 * b1[2]
            t_beam = f["beam_rate_cps"] / phi_blank
            trans = f["full_rate_cps"] / float(np.interp(f["t_h"], t_e, full_e))
            j_s, sj_s = rate / f["beam_rate_cps"], sig / f["beam_rate_cps"]
            tds = (j_s - j_blank) / d_omega                         # t x dSigma/dOmega, 1/sr
            stds = np.sqrt(sj_s ** 2 + sj_blank ** 2) / d_omega
            nominal = phi_pack = np.nan
            if f["role"] == "sample":
                with np.errstate(invalid="ignore", divide="ignore"):
                    t_eff_mm = -np.log(trans) / float(mu_mm)
                    t_eff_cm = t_eff_mm / 10
                    i_out, s_out = tds / t_eff_cm, stds / t_eff_cm
                unit = "1/cm"
                if nominal_thickness_mm is not None:
                    v = nominal_thickness_mm(str(f["sample"]))
                    if v is not None and np.isfinite(v) and v > 0:
                        nominal, phi_pack = float(v), t_eff_mm / float(v)
            else:
                mu_mm = t_eff_mm = np.nan
                i_out, s_out = tds, stds
                unit = "1/sr"
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = rate / (t_beam * rate_blank)
            single = usable_single_run(ratio, i_out, s_out, r, o)
            single = single & (r >= tail) & (r <= o.r_max_px) & (n > o.min_ring_pixels)
            union = usable_union(ratio, i_out, s_out, tail, o)
            curves[f["file"]] = dict(r_px=r, q_inv_A=q, i=i_out, sigma=s_out, ratio=ratio, n_px=n, usable=single,
                                     usable_union=union)
            qu = q[single]
            rows.append(dict(holder=holder, file=f["file"], label=f["label"], role=f["role"], sample=f["sample"], spot=f["spot"],
                             configuration=cfg, exposure_s=f["exposure_s"], t_h=f["t_h"], x_mm=f["x_mm"], z_mm=f["z_mm"],
                             beam_rate_cps=f["beam_rate_cps"], blank_beam_rate_cps=phi_blank, transmission=trans,
                             full_rate_cps=f["full_rate_cps"], transmission_beam=t_beam, mu_mm=mu_mm, t_eff_mm=t_eff_mm,
                             nominal_thickness_mm=nominal, packing_fraction=phi_pack, distance_m=dist[cfg],
                             wavelength_A=f["wavelength_A"], pixel_m=pix, dark_rate_cps_px=dark_rate, unit=unit,
                             n_rings=int(np.isfinite(i_out).sum()), n_usable=int(single.sum()), n_usable_union=int(union.sum()),
                             q_min_use_inv_A=qu.min() if single.any() else np.nan,
                             q_max_use_inv_A=qu.max() if single.any() else np.nan))
    if progress is not None:
        progress(len(todo), len(todo), f"{holder} reduced")
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    blanks = pd.DataFrame(blank_rows, columns=["holder", "configuration", "file", "t_h", "beam_rate_cps", "full_rate_cps"])
    log(f"  {holder}: {len(summary)} frame(s) reduced, {len(exclusions)} left out or noted")
    return HolderReduction(holder=holder, frames=df, dark=dk, dark_rate_cps_px=dark_rate, calibrant=ag, distance_m=dist,
                           distance_source=dist_src, blanks=blanks, summary=summary, curves=curves, exclusions=exclusions)
