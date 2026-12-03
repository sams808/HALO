"""Raw-holder projects: options and frame inventory of a sample-changer run on a beamstopless instrument.

A *holder* is one folder of 2D frames (EDF) recorded in one run: for each instrument configuration (sample-detector
distance, slit set) a direct beam, blanks (the empty cell, repeated in time), a distance calibrant, optionally a
secondary intensity standard, the samples (one or several spots each), and one dark frame (beam blocked). This
module holds

* :class:`HolderOptions` - every constant of the reduction as a documented option (see docs/METHOD.md, section 10);
* :func:`scan_holders` - the inventory: one row per frame with the header values and the role, sample, spot and
  configuration deduced from them. Nothing is guessed silently: a frame that cannot be classified gets the role
  ``unclassified`` and a note; the caller corrects it with explicit overrides (or by editing the table).

The reduction itself is in ``holder_reduce`` (frames -> absolute per-frame curves) and ``holder_merge`` (spots,
configurations, uncertainties, resolution, files). Raw folders are only ever read.
"""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

Log = Callable[[str], None]

ROLES = ("direct_beam", "blank", "dark", "calibrant", "standard", "sample", "unclassified", "excluded")
OVERRIDE_FIELDS = ("role", "sample", "spot", "configuration")


# ------------------------------------------------------------------------------------ options
@dataclass
class ConfigurationSpec:
    """One instrument configuration. ``distance_m`` is the nominal (header) sample-detector distance that identifies
    it; ``tail_px`` the smallest usable ring radius (tail of the direct beam for the slit set of the configuration);
    ``usable_q_inv_A`` the q range kept after rebinning; ``merge_q_inv_A`` the q range with which the configuration
    enters the merged curve. ``collimation_mm`` (optional, keys among ``s1_h_mm, s1_v_mm, s2_h_mm, s2_v_mm``) is
    matched against the slit openings of the header when two configurations share a distance."""
    name: str
    distance_m: float
    tail_px: int = 13
    usable_q_inv_A: Tuple[float, float] = (0.0, float("inf"))
    merge_q_inv_A: Tuple[float, float] = (0.0, float("inf"))
    collimation_mm: Optional[Dict[str, float]] = None

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "ConfigurationSpec":
        known = {f.name for f in fields(cls)}
        bad = [k for k in d if k not in known]
        if bad:
            raise KeyError(f"unknown configuration keys {bad}; known: {sorted(known)}")
        d = dict(d)
        for k in ("usable_q_inv_A", "merge_q_inv_A"):
            if k in d:
                d[k] = (float(d[k][0]), float(d[k][1]))
        return cls(**d)


def default_configurations() -> List[ConfigurationSpec]:
    """The three configurations the defaults were set on (laboratory instrument, Cu K-alpha, 75 um pixels), from the
    longest to the shortest distance: the order in which they are merged."""
    return [ConfigurationSpec("ESAXS", 1.8, 13, (0.0022, 0.04), (0.0022, 0.035)),
            ConfigurationSpec("SAXSstd", 0.9, 19, (0.0065, 0.26), (0.02, 0.2)),
            ConfigurationSpec("MAXS", 0.37, 13, (0.011, 0.75), (0.05, 0.75))]


@dataclass
class HolderOptions:
    """Options of the raw-holder reduction. Every default is the value the recipe was validated with."""
    # -- instrument configurations ----------------------------------------------------------------------------------
    configurations: List[ConfigurationSpec] = field(default_factory=default_configurations)
    distance_tolerance_m: float = 0.05           # header distance within this of a configuration's nominal distance
    collimation_tolerance_mm: float = 0.02       # slit openings (when a configuration states them)
    # -- header fields ----------------------------------------------------------------------------------------------
    comment_key: str = "Comment"
    comment_separator: str = " - "               # "<name> - <label>": the label is the part after the separator
    distance_key: str = "SampleDistance"         # m
    exposure_key: str = "ExposureTime"           # s
    date_key: str = "Date"
    wavelength_key: str = "WaveLength"           # m
    pixel_keys: Tuple[str, str] = ("PSize_1", "PSize_2")     # m
    centre_keys: Tuple[str, str] = ("Center_1", "Center_2")  # px (x, y)
    position_keys: Tuple[str, str] = ("x", "z")  # sample stage, mm (used to tell a second spot from a repeat)
    pixel_size_m: Optional[float] = 75e-6        # expected pixel size: the header value is used and checked against it
    wavelength_A: Optional[float] = None         # expected wavelength (checked); also used when the header has none
    header_rel_tolerance: float = 1e-4           # relative tolerance of those two checks
    # -- roles (regular expressions on the label) -------------------------------------------------------------------
    direct_beam_regex: str = r"^Direct_Beam"
    blank_regex: str = r"^EMPTY"
    standard_regex: str = r"^GC"                 # secondary intensity standard (reduced, never used to rescale)
    calibrant_regex: str = r"^AgBeh"             # distance calibrant
    dark_regex: str = r"^Dark"
    sample_regex: str = r"^(?P<sample>.+)_(?P<spot>[A-Za-z])_(?P<configuration>{configurations})_"
    configuration_label_regex: str = r"_({configurations})_"
    frame_pattern: str = r"(?i)\.edf$"
    # -- pixel mask and beam -----------------------------------------------------------------------------------------
    invalid_at_or_above: float = 1e12            # pixel values >= this are masked (values < 0 always are)
    hot_filter_px: int = 5                       # hot pixel: value > hot_factor*m + hot_sqrt_factor*sqrt(m) + hot_offset,
    hot_factor: float = 4.0                      #   m = median of the hot_filter_px box,
    hot_sqrt_factor: float = 5.0
    hot_offset: float = 10.0
    hot_min_radius_px: float = 20.0              #   only farther than this from the header beam centre
    centroid_seed_radius_px: float = 25.0        # beam centroid: pixels within this of the header centre,
    centroid_percentile: float = 99.0            #   at or above this percentile of their values, intensity-weighted
    centroid_min_pixels: int = 50                #   needs more valid pixels than this in the seed disc
    centroid_min_rate_cps: float = 50.0          #   and a brightest pixel above this rate (else: header centre)
    beam_disc_radius_px: float = 16.0            # direct-beam disc (r < this): flux normaliser of every frame
    beam_box_half_px: int = 60                   # box for the beam projections whose FWHM give the resolution
    # -- radial profiles ---------------------------------------------------------------------------------------------
    axis_exclusion_deg: float = 20.0             # diagonal sectors: farther than this from both detector axes
    bar_rect_px: Tuple[float, float] = (40.0, 14.0)   # and outside this rectangle |dx|, |dy| about the beam
    n_rings: int = 1000                          # 1-px rings kept per profile (truncated or zero-padded)
    # -- dark --------------------------------------------------------------------------------------------------------
    dark_block_px: int = 128                     # dark rate = median over blocks of this size of the dark frame
    dark_rate_cps_px: Optional[float] = None     # a known dark rate, used instead of the dark frames
    # -- distance calibrant ------------------------------------------------------------------------------------------
    calibrant_q_inv_A: float = 0.10763           # first order of silver behenate. TODO: need reference
    calibrant_max_order: int = 8
    calibrant_half_window_px: float = 10.0       # fit window: max(this, calibrant_half_window_rel * ring radius)
    calibrant_half_window_rel: float = 0.06
    calibrant_min_ring_pixels: int = 30
    calibrant_min_points: int = 10
    calibrant_min_snr: float = 5.0               # peak amplitude / median sigma of the window
    calibrant_seed_width_px: float = 2.5
    calibrant_min_rel_err: float = 1e-5          # floor of the relative radius error in the weights of the mean
    calibrant_maxfev: int = 20000
    # -- usable range of a frame -------------------------------------------------------------------------------------
    min_ratio: float = 1.25                      # sample / (T x blank) at least this,
    min_ratio_footprint: float = 5.0             #   at least this within footprint_r_px of the beam,
    footprint_r_px: float = 30.0
    n_sigma: float = 3.0                         #   and I >= n_sigma x sigma, all on a running pool of
    pool_rings: int = 5                          #   this many rings
    min_run_rings: int = 8                       # a run of usable rings is kept from this length,
    max_gap_rings: int = 3                       #   bridging gaps up to this
    run_join_gap_rings: int = 10                 # a later run is kept if it starts within this of the previous kept run,
    isolated_run_min_rings: int = 15             #   or if it is at least this long
    isolated_run_min_ratio: float = 1.5          #   with a median sample / (T x blank) at least this
    r_max_px: float = 850.0                      # rings beyond this radius are never used
    min_ring_pixels: int = 20                    # single-run criterion only: rings with more pixels than this
    # -- frame acceptance --------------------------------------------------------------------------------------------
    t_min: float = 0.03                          # a sample frame below this transmission is rejected
    min_usable_rings: int = 20                   # a sample frame with fewer usable rings (single run) is rejected
    spot_repeat_distance_mm: float = 0.5         # a spot closer than this to the first spot is a repeat of it
    # -- rebinning and merge -----------------------------------------------------------------------------------------
    q_grid_min_inv_A: float = 0.002
    q_grid_max_inv_A: float = 1.0
    bins_per_decade: int = 30
    handover: List[Dict[str, object]] = field(default_factory=lambda: [
        {"low": "ESAXS", "high": "SAXSstd", "q_inv_A": [0.02, 0.035]}])
    spread_from: Dict[str, Dict[str, object]] = field(default_factory=lambda: {
        "MAXS": {"configuration": "SAXSstd", "q_inv_A": [0.05, 0.15]}})
    overlap_smooth_bins: int = 5                 # running median of the half-difference between two configurations
    smeared_below_q_inv_A: float = 0.006         # merged points below this q carry the smeared flag
    # -- resolution --------------------------------------------------------------------------------------------------
    k_alpha1_A: float = 1.5405929                # Cu K-alpha1 / K-alpha2, Hoelzer et al., Phys. Rev. A 56, 4554 (1997)
    k_alpha2_A: float = 1.5444274
    wavelength_spread_rel: Optional[float] = None    # sigma_lambda / lambda; None = from the doublet (2 : 1)
    fwhm_to_sigma: float = 2.3548
    # -- quality tables ----------------------------------------------------------------------------------------------
    summary_configuration: Optional[str] = "SAXSstd"   # configuration whose T and t_eff are quoted per sample
    overlap_checks: List[Dict[str, object]] = field(default_factory=lambda: [
        {"a": "ESAXS", "b": "SAXSstd", "q_inv_A": [0.008, 0.015], "tolerance": None},
        {"a": "ESAXS", "b": "SAXSstd", "q_inv_A": [0.02, 0.03], "tolerance": 0.15},
        {"a": "MAXS", "b": "SAXSstd", "q_inv_A": [0.05, 0.15], "tolerance": 0.10}])
    flag_t_below: float = 0.1
    flag_packing_above: float = 0.74
    nominal_thickness_column: str = "nominal_thickness_mm"

    # -- io -----------------------------------------------------------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return _jsonable(asdict(self))

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, object]]) -> "HolderOptions":
        d = {k: v for k, v in dict(d or {}).items() if not str(k).startswith("_")}
        known = {f.name for f in fields(cls)}
        bad = [k for k in d if k not in known]
        if bad:
            raise KeyError(f"unknown holder options {bad}; known: {sorted(known)}")
        if "configurations" in d:
            d["configurations"] = [c if isinstance(c, ConfigurationSpec) else ConfigurationSpec.from_dict(c)
                                   for c in d["configurations"]]
        for k in ("pixel_keys", "centre_keys", "position_keys", "bar_rect_px"):
            if k in d:
                d[k] = tuple(d[k])
        opts = cls(**d)
        opts.validate()
        return opts

    # -- helpers ------------------------------------------------------------------------------------------------------
    def validate(self) -> None:
        names = [c.name for c in self.configurations]
        if len(set(names)) != len(names) or not names:
            raise ValueError(f"configuration names must be unique and not empty: {names}")
        for h in self.handover:
            if h.get("low") not in names or h.get("high") not in names:
                raise ValueError(f"handover {h} names a configuration that is not defined ({names})")
        for c, s in self.spread_from.items():
            if c not in names or s.get("configuration") not in names:
                raise ValueError(f"spread_from[{c!r}] = {s} names a configuration that is not defined ({names})")

    def configuration(self, name: str) -> ConfigurationSpec:
        for c in self.configurations:
            if c.name == name:
                return c
        raise KeyError(f"no configuration named {name!r}")

    @property
    def configuration_names(self) -> List[str]:
        return [c.name for c in self.configurations]

    @property
    def merge_order(self) -> List[str]:
        """Configurations from the longest to the shortest distance (lowest q first): the order of the merge sums."""
        return [c.name for c in sorted(self.configurations, key=lambda c: -c.distance_m)]

    def _expand(self, pattern: str) -> str:
        alt = "|".join(re.escape(n) for n in sorted(self.configuration_names, key=len, reverse=True))
        return pattern.replace("{configurations}", alt)

    @property
    def sigma_lambda_rel(self) -> float:
        """Relative standard deviation of the wavelength: two lines of weights 2 : 1, i.e. sqrt(2/9) x their
        separation over their weighted mean, unless ``wavelength_spread_rel`` is given."""
        if self.wavelength_spread_rel is not None:
            return float(self.wavelength_spread_rel)
        return float(np.sqrt(2 / 9) * (self.k_alpha2_A - self.k_alpha1_A) / ((2 * self.k_alpha1_A + self.k_alpha2_A) / 3))


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None if np.isnan(o) else ("inf" if o > 0 else "-inf")
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


# ------------------------------------------------------------------------------------ inventory
INVENTORY_COLUMNS = ["holder", "file", "label", "role", "sample", "spot", "configuration", "configuration_label",
                     "date", "t_h", "exposure_s", "distance_m", "wavelength_A", "pixel_m", "centre_x_px", "centre_y_px",
                     "x_mm", "z_mm", "s1_h_mm", "s1_v_mm", "s2_h_mm", "s2_v_mm", "comment", "overridden", "note", "path"]


def _hfloat(h: Dict[str, str], key: str) -> float:
    try:
        return float(h[key])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def _slits(h: Dict[str, str]) -> Dict[str, float]:
    """Slit openings (mm) from the blade positions of the header: horizontal = left + right, vertical = top + bottom."""
    out = {}
    for s in ("s1", "s2"):
        out[f"{s}_h_mm"] = _hfloat(h, f"{s}hl") + _hfloat(h, f"{s}hr")
        out[f"{s}_v_mm"] = _hfloat(h, f"{s}top") + _hfloat(h, f"{s}bot")
    return out


def label_of(comment: str, separator: str = " - ") -> str:
    """The label of a frame: the header comment after ``separator`` when it is there, else the whole comment."""
    return comment.split(separator, 1)[1] if separator and separator in comment else comment


def classify_label(label: str, options: HolderOptions) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
    """``(role, sample, spot, configuration named in the label)`` of a label. The role tests run in a fixed order:
    direct beam, blank, standard, calibrant, dark, then the sample pattern; anything else is ``unclassified``."""
    m = re.search(options._expand(options.configuration_label_regex), label)
    cfg_label = m.group(1) if m else None
    for role, pat in (("direct_beam", options.direct_beam_regex), ("blank", options.blank_regex),
                      ("standard", options.standard_regex), ("calibrant", options.calibrant_regex),
                      ("dark", options.dark_regex)):
        if pat and re.search(pat, label):
            return role, None, None, cfg_label
    m = re.search(options._expand(options.sample_regex), label)
    if m:
        gd = m.groupdict()
        return "sample", gd.get("sample"), gd.get("spot"), gd.get("configuration") or cfg_label
    return "unclassified", None, None, cfg_label


def configuration_from_header(distance_m: float, slits: Dict[str, float], options: HolderOptions) -> Tuple[Optional[str], str]:
    """The configuration whose nominal distance (and collimation, when it states one) matches the header."""
    if not np.isfinite(distance_m):
        return None, "no distance in the header"
    hits = []
    for c in options.configurations:
        if abs(distance_m - c.distance_m) > options.distance_tolerance_m:
            continue
        if c.collimation_mm:
            if any(not np.isfinite(slits.get(k, np.nan)) or abs(slits[k] - float(v)) > options.collimation_tolerance_mm
                   for k, v in c.collimation_mm.items()):
                continue
        hits.append(c.name)
    if len(hits) == 1:
        return hits[0], ""
    if not hits:
        return None, f"header distance {distance_m:g} m matches no configuration"
    return None, f"header distance {distance_m:g} m matches several configurations {hits}: state their collimation_mm"


def read_header(path: str) -> Dict[str, str]:
    import fabio

    with fabio.open(path) as im:
        return dict(im.header)


def scan_holders(dirs: Sequence[str], options: Optional[HolderOptions] = None, names: Optional[Sequence[str]] = None,
                 overrides: Optional[Dict[str, Dict[str, object]]] = None, log: Log = print) -> pd.DataFrame:
    """Inventory of one or several holder folders (headers only; the folders are not written).

    ``names``: one holder name per folder (default: the folder names; they must differ). ``overrides``:
    ``{"<holder>/<file>" or "<file>": {"role": ..., "sample": ..., "spot": ..., "configuration": ...}}``; the role
    ``"excluded"`` leaves a frame out. An override that matches no frame is an error. Returns one row per frame
    (:data:`INVENTORY_COLUMNS`); ``t_h`` is the time in hours since the first frame of the holder."""
    options = options or HolderOptions()
    options.validate()
    dirs = [os.path.abspath(d) for d in dirs]
    names = list(names) if names else [os.path.basename(os.path.normpath(d)) for d in dirs]
    if len(names) != len(dirs) or len(set(names)) != len(names):
        raise ValueError(f"holder names must be unique, one per folder: {names} for {dirs}")
    overrides = {str(k).replace("\\", "/"): dict(v) for k, v in (overrides or {}).items()}
    used = set()
    rows: List[Dict[str, object]] = []
    for holder, folder in zip(names, dirs):
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"holder folder {folder} does not exist")
        files = sorted(f for f in os.listdir(folder) if re.search(options.frame_pattern, f))
        log(f"  holder {holder}: {folder}  {len(files)} frame(s)")
        for fn in files:
            path = os.path.join(folder, fn)
            h = read_header(path)
            comment = str(h.get(options.comment_key, "") or "")
            label = label_of(comment, options.comment_separator)
            role, sample, spot, cfg_label = classify_label(label, options)
            slits = _slits(h)
            distance_m = _hfloat(h, options.distance_key)
            cfg_hdr, why = configuration_from_header(distance_m, slits, options)
            notes = []
            if role == "unclassified":
                notes.append("label matches no role pattern")
            cfg = cfg_hdr
            if cfg_hdr is None and role != "dark":
                notes.append(why)
                if role != "unclassified":
                    role = "unclassified"
            elif cfg_label is not None and cfg_hdr is not None and cfg_label != cfg_hdr and role != "dark":
                notes.append(f"label says {cfg_label}, header distance says {cfg_hdr}: header used")
            wavelength_A = _hfloat(h, options.wavelength_key) * 1e10
            if not np.isfinite(wavelength_A) and options.wavelength_A is not None:
                wavelength_A = float(options.wavelength_A)
                notes.append("no wavelength in the header: option used")
            elif options.wavelength_A is not None and abs(wavelength_A / options.wavelength_A - 1) > options.header_rel_tolerance:
                notes.append(f"header wavelength {wavelength_A:.6g} A differs from the expected {options.wavelength_A:.6g} A: header used")
            p1, p2 = _hfloat(h, options.pixel_keys[0]), _hfloat(h, options.pixel_keys[1])
            pixel_m = p1
            if not np.isfinite(p1) and options.pixel_size_m is not None:
                pixel_m = float(options.pixel_size_m)
                notes.append("no pixel size in the header: option used")
            else:
                if np.isfinite(p2) and abs(p2 / p1 - 1) > options.header_rel_tolerance:
                    notes.append(f"pixels are not square ({p1:g} x {p2:g} m): first value used")
                if options.pixel_size_m is not None and abs(p1 / options.pixel_size_m - 1) > options.header_rel_tolerance:
                    notes.append(f"header pixel {p1:g} m differs from the expected {options.pixel_size_m:g} m: header used")
            row = dict(holder=holder, file=fn, label=label, role=role, sample=sample, spot=spot, configuration=cfg,
                       configuration_label=cfg_label, date=h.get(options.date_key), t_h=np.nan,
                       exposure_s=_hfloat(h, options.exposure_key), distance_m=distance_m, wavelength_A=wavelength_A,
                       pixel_m=pixel_m, centre_x_px=_hfloat(h, options.centre_keys[0]),
                       centre_y_px=_hfloat(h, options.centre_keys[1]), x_mm=_hfloat(h, options.position_keys[0]),
                       z_mm=_hfloat(h, options.position_keys[1]), **slits, comment=comment, overridden="",
                       note="; ".join(notes), path=path)
            for key in (f"{holder}/{fn}", fn):
                if key in overrides:
                    used.add(key)
                    ov = overrides[key]
                    bad = [k for k in ov if k not in OVERRIDE_FIELDS]
                    if bad:
                        raise KeyError(f"override of {key}: unknown fields {bad}; known: {list(OVERRIDE_FIELDS)}")
                    for k, v in ov.items():
                        row[k] = None if v is None else str(v)
                    row["overridden"] = ",".join(sorted(ov))
                    row["note"] = "; ".join([n for n in notes if "matches no role" not in n] + ["explicit override"])
            rows.append(row)
    missing = sorted(set(overrides) - used)
    if missing:
        raise KeyError(f"role overrides match no frame: {missing}")
    inv = pd.DataFrame(rows, columns=INVENTORY_COLUMNS)
    return check_inventory(inv, options, log)


def check_inventory(inv: pd.DataFrame, options: HolderOptions, log: Log = print) -> pd.DataFrame:
    """Validate an inventory (after a scan, or after the caller edited it): roles must be known, a sample needs a
    name, a spot and a configuration, every role but the dark needs a defined configuration. Rows that fail become
    ``unclassified`` with the reason in ``note``; ``t_h`` is recomputed per holder from the dates."""
    inv = inv.copy()
    names = set(options.configuration_names)
    for i, r in inv.iterrows():
        role = r["role"]
        why = None
        if role not in ROLES:
            why = f"unknown role {role!r}"
        elif role in ("unclassified", "excluded", "dark"):
            continue
        elif _blank(r["configuration"]) or r["configuration"] not in names:
            why = f"configuration {r['configuration']!r} is not defined"
        elif role == "sample" and (_blank(r["sample"]) or _blank(r["spot"])):
            why = "a sample frame needs a sample name and a spot"
        elif not (np.isfinite(r["exposure_s"]) and r["exposure_s"] > 0):
            why = "no exposure time in the header"
        if why:
            inv.at[i, "role"] = "unclassified"
            inv.at[i, "note"] = "; ".join(x for x in (str(r["note"] or ""), why) if x)
    for holder, g in inv.groupby("holder", sort=False):
        t = pd.to_datetime(g["date"], errors="coerce")
        inv.loc[g.index, "t_h"] = (t - t.min()).dt.total_seconds() / 3600
    counts = inv["role"].value_counts().to_dict()
    log("  roles: " + ", ".join(f"{k} {counts[k]}" for k in ROLES if k in counts))
    for _, r in inv[inv["role"].isin(["unclassified", "excluded"])].iterrows():
        log(f"  {r['role']}: {r['holder']}/{r['file']}  label {r['label']!r}  ({r['note']})")
    for _, r in inv[(inv["note"].astype(str) != "") & ~inv["role"].isin(["unclassified", "excluded"])].iterrows():
        log(f"  note: {r['holder']}/{r['file']}: {r['note']}")
    return inv


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == ""


def unclassified(inv: pd.DataFrame) -> pd.DataFrame:
    """The frames the inventory could not classify (to be corrected with overrides, or left out)."""
    return inv[inv["role"] == "unclassified"][["holder", "file", "label", "comment", "distance_m", "note"]].reset_index(drop=True)
