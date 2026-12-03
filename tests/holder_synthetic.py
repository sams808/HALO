"""A small synthetic holder for the raw-holder reduction tests: noise-free frames with a known flux, dark rate,
transmission, thickness, scattering law and calibrant distance, written as EDF with fabio.

Detector 340 x 360 pixels of 0.3 mm, three configurations (LONG 1.8 m, MID 0.9 m, SHORT 0.37 m nominal; the true
distances differ slightly, as a calibrant would reveal). Per configuration: one direct beam, two blanks (first and
last frame; the incident flux drifts linearly in between), one calibrant with rings at k x 0.10763 1/A, one secondary
standard (MID only) and the samples. One dark frame.

A pixel of a frame holds ``t (Phi dOmega g S(q) + dark)`` plus the beam, with ``Phi`` the flux through the object,
``dOmega = (pixel / D)^2``, ``g = cos^3(2theta) (1 + cos^2(2theta)) / 2`` and ``S = S_blank + thickness x
dSigma/dOmega``; the scattering is set to zero inside ``R_BEAM`` px so the beam disc holds the beam alone.
Samples: ``dSigma/dOmega = scale (A q^-4 + B)``; S1 has two spots 1 mm apart (b is 20 % thicker and scatters 10 %
more per thickness), S2 has one spot and a repeat of it at the same position.
"""
from __future__ import annotations

import os
from typing import Dict

import numpy as np

SHAPE = (340, 360)                       # rows (y), columns (x)
TRUE_C = (181.3, 168.7)                  # beam centre (x, y), px
HEADER_C = (181.0, 169.0)
PIXEL_M = 3.0e-4
WAVELENGTH_M = 1.541891e-10
LAM_A = WAVELENGTH_M * 1e10
NOMINAL_M = {"LONG": 1.8, "MID": 0.9, "SHORT": 0.37}
TRUE_M = {"LONG": 1.812, "MID": 0.897, "SHORT": 0.3712}
FLUX_CPS = 1.0e9                         # incident flux at t = 0
DRIFT_PER_H = -0.02                      # relative drift of the flux per hour
DARK_CPS_PX = 0.02
BEAM_SIGMA_PX = 1.5
R_BEAM = 16.0
Q_RING = 0.10763
A_POROD, B_FLAT = 1.0e-7, 0.5            # dSigma/dOmega = A q^-4 + B, 1/cm
S_BLANK_SR = 1.0e-3                      # thickness x dSigma/dOmega of the blank, 1/sr
S_STANDARD_SR = 0.05
MU_MM = 10.0
SAMPLES = {"S1": {"a": dict(t_mm=0.10, scale=1.0, x=5.0), "b": dict(t_mm=0.12, scale=1.1, x=6.0)},
           "S2": {"a": dict(t_mm=0.08, scale=1.0, x=12.0), "b": dict(t_mm=0.08, scale=1.0, x=12.1)}}

OPTIONS = {
    "configurations": [
        {"name": "LONG", "distance_m": 1.8, "tail_px": 17, "usable_q_inv_A": [0.012, 0.06], "merge_q_inv_A": [0.012, 0.045]},
        {"name": "MID", "distance_m": 0.9, "tail_px": 17, "usable_q_inv_A": [0.025, 0.2], "merge_q_inv_A": [0.03, 0.15]},
        {"name": "SHORT", "distance_m": 0.37, "tail_px": 17, "usable_q_inv_A": [0.06, 0.6], "merge_q_inv_A": [0.1, 0.5]}],
    "pixel_size_m": PIXEL_M, "hot_min_radius_px": 20.0, "bar_rect_px": [12.0, 5.0], "n_rings": 260, "r_max_px": 150.0,
    "dark_block_px": 20, "footprint_r_px": 18.0, "q_grid_min_inv_A": 0.01, "q_grid_max_inv_A": 1.0,
    "handover": [{"low": "LONG", "high": "MID", "q_inv_A": [0.03, 0.045]}],
    "spread_from": {"SHORT": {"configuration": "MID", "q_inv_A": [0.1, 0.15]}},
    "smeared_below_q_inv_A": 0.014, "summary_configuration": "MID",
    "overlap_checks": [{"a": "LONG", "b": "MID", "q_inv_A": [0.03, 0.045], "tolerance": 0.1},
                       {"a": "SHORT", "b": "MID", "q_inv_A": [0.1, 0.15], "tolerance": 0.1}],
}


def law(q):
    return A_POROD * np.asarray(q, float) ** -4 + B_FLAT


def flux(t_h: float) -> float:
    return FLUX_CPS * (1 + DRIFT_PER_H * t_h)


def transmission(t_mm: float) -> float:
    return float(np.exp(-MU_MM * t_mm))


def _maps(cfg: str):
    yy, xx = np.indices(SHAPE)
    r = np.hypot(xx - TRUE_C[0], yy - TRUE_C[1])
    tth = np.arctan(r * PIXEL_M / TRUE_M[cfg])
    q = 4 * np.pi / LAM_A * np.sin(tth / 2)
    g = np.cos(tth) ** 3 * (1 + np.cos(tth) ** 2) / 2
    return r, q, g


def frame(cfg: str, phi_cps: float, exposure_s: float, s_sr=None, beam: bool = True, rings: bool = False) -> np.ndarray:
    """Counts of a frame: beam of ``phi_cps``, scattering ``s_sr(q)`` (1/sr, zero inside R_BEAM), dark."""
    r, q, g = _maps(cfg)
    a = np.full(SHAPE, DARK_CPS_PX * exposure_s)
    if beam:
        a = a + exposure_s * phi_cps * np.exp(-r ** 2 / (2 * BEAM_SIGMA_PX ** 2)) / (2 * np.pi * BEAM_SIGMA_PX ** 2)
    d_omega = (PIXEL_M / TRUE_M[cfg]) ** 2
    if s_sr is not None:
        with np.errstate(divide="ignore"):
            s = np.where(r >= R_BEAM, s_sr(np.maximum(q, 1e-9)), 0.0)
        a = a + exposure_s * phi_cps * d_omega * g * s
    if rings:
        for k in range(1, 9):
            rk = TRUE_M[cfg] * np.tan(2 * np.arcsin(k * Q_RING * LAM_A / (4 * np.pi))) / PIXEL_M
            a = a + exposure_s * phi_cps * d_omega * 2.0 / k * np.exp(-(r - rk) ** 2 / (2 * 2.0 ** 2))
    return a


def write_frame(path: str, data: np.ndarray, comment: str, cfg: str, exposure_s: float, minute: int, x_mm: float = 0.0) -> str:
    import fabio.edfimage

    header = {"Comment": comment, "SampleDistance": f"{NOMINAL_M[cfg]:g}", "ExposureTime": f"{exposure_s:g}",
              "Date": f"2000-01-01T{minute // 60:02d}:{minute % 60:02d}:00", "WaveLength": f"{WAVELENGTH_M:.6e}",
              "PSize_1": f"{PIXEL_M:g}", "PSize_2": f"{PIXEL_M:g}", "Center_1": f"{HEADER_C[0]:.3f}", "Center_2": f"{HEADER_C[1]:.3f}",
              "x": f"{x_mm:g}", "z": "1.5"}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fabio.edfimage.EdfImage(data=np.asarray(data, np.float32), header=header).write(path)
    return path


def make_holder(folder: str, stray: bool = True) -> Dict[str, str]:
    """Write the holder into ``folder``. Returns ``{label: file name}``. Frames are 6 minutes apart. With
    ``stray``, one frame carries a comment that matches no role; some sample frames have no ``Name - `` prefix."""
    plan = []                                              # (label, cfg, exposure, kind, sample, spot)
    for cfg in ("MID", "LONG", "SHORT"):
        plan.append((f"Direct_Beam_{cfg}_10s", cfg, 10.0, "db", None, None))
        plan.append((f"EMPTY_start_{cfg}_100s", cfg, 100.0, "blank", None, None))
        plan.append((f"AgBeh_{cfg}_100s", cfg, 100.0, "calibrant", None, None))
        if cfg == "MID":
            plan.append((f"GC_{cfg}_100s", cfg, 100.0, "standard", None, None))
        for sample, spots in SAMPLES.items():
            for spot in spots:
                if cfg == "SHORT" and spot != "a":
                    continue
                plan.append((f"{sample}_{spot}_{cfg}_100s", cfg, 100.0, "sample", sample, spot))
        plan.append((f"EMPTY_end_{cfg}_100s", cfg, 100.0, "blank", None, None))
    plan.append(("Dark_BLOCK_MID_1000s", "MID", 1000.0, "dark", None, None))
    if stray:
        plan.append(("alignment scan 3", "MID", 5.0, "stray", None, None))
    names = {}
    for i, (label, cfg, t_s, kind, sample, spot) in enumerate(plan):
        minute = 6 * i
        phi0 = flux(minute / 60.0)
        x = 0.0
        prefix = label.split("_")[0]
        if kind == "db":
            a, prefix = frame(cfg, phi0, t_s), "Direct_Beam"
        elif kind == "blank":
            a = frame(cfg, phi0, t_s, s_sr=lambda q: np.full_like(q, S_BLANK_SR))
        elif kind == "calibrant":
            a = frame(cfg, 0.5 * phi0, t_s, s_sr=lambda q: np.full_like(q, S_BLANK_SR), rings=True)
        elif kind == "standard":
            a = frame(cfg, 0.7 * phi0, t_s, s_sr=lambda q: np.full_like(q, S_BLANK_SR + S_STANDARD_SR))
        elif kind == "sample":
            sp = SAMPLES[sample][spot]
            x = sp["x"]
            a = frame(cfg, phi0 * transmission(sp["t_mm"]), t_s,
                      s_sr=lambda q, sp=sp: S_BLANK_SR + sp["t_mm"] / 10.0 * sp["scale"] * law(q))
        elif kind == "dark":
            a, prefix = frame(cfg, 0.0, t_s, beam=False), "BLOCK"
        else:
            a = frame(cfg, phi0, t_s)
        # the "Name - " prefix is missing on the spot-b frames and on the stray frame
        comment = label if (kind == "stray" or spot == "b") else f"{prefix} - {label}"
        fn = f"holder_0_{i:05d}.edf"
        write_frame(os.path.join(folder, fn), a, comment, cfg, t_s, minute, x_mm=x)
        names[label] = fn
    return names


def write_samples_table(path: str, composition: bool = False) -> str:
    import pandas as pd

    df = pd.DataFrame({"sample": list(SAMPLES), "mu_mm": [MU_MM] * len(SAMPLES), "nominal_thickness_mm": [0.2] * len(SAMPLES)})
    df.to_csv(path, index=False)
    return path
