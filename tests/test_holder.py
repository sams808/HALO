"""Raw-holder reduction on a synthetic holder with known flux, dark rate, transmission, thickness, scattering law and
calibrant distance (tests/holder_synthetic.py): role detection, overrides, each reduction step against its known
value, the merged files, the pipeline and the command line. Nothing may be written into the raw folder."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from halosaxs import cli
from halosaxs.core import edf_sectors as es
from halosaxs.core import holder as ho
from halosaxs.core import holder_merge as hm
from halosaxs.core import holder_reduce as hr
from halosaxs.core import pipeline as pl
from halosaxs.core.loader import load_tabular_curve

import holder_synthetic as syn  # noqa: E402  (tests/ is on sys.path under pytest)

pytestmark = pytest.mark.skipif(not es.HAVE_FABIO, reason="fabio not installed")
QUIET = lambda _m: None  # noqa: E731


def _listing(folder):
    return sorted((fn, os.path.getsize(os.path.join(folder, fn)), os.stat(os.path.join(folder, fn)).st_mtime_ns)
                  for fn in os.listdir(folder))


@pytest.fixture(scope="module")
def holder(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    folder = str(root / "holder")
    names = syn.make_holder(folder)
    table = syn.write_samples_table(str(root / "samples.csv"))
    before = _listing(folder)
    options = ho.HolderOptions.from_dict(syn.OPTIONS)
    series = hm.reduce_holders([folder], samples_table=table, options=options, log=QUIET)
    return dict(folder=folder, names=names, table=table, before=before, options=options, series=series, root=str(root))


# ------------------------------------------------------------------------------------ options
def test_default_options_and_round_trip():
    o = ho.HolderOptions()
    assert o.configuration_names == ["ESAXS", "SAXSstd", "MAXS"] and o.merge_order == ["ESAXS", "SAXSstd", "MAXS"]
    assert o.pixel_size_m == 75e-6 and o.beam_disc_radius_px == 16 and o.dark_block_px == 128 and o.r_max_px == 850
    assert o.calibrant_q_inv_A == 0.10763 and o.t_min == 0.03 and o.bins_per_decade == 30
    assert [c.tail_px for c in o.configurations] == [13, 19, 13]
    assert o.sigma_lambda_rel == pytest.approx(0.001172342275597013, rel=1e-12)
    o2 = ho.HolderOptions.from_dict(json.loads(json.dumps(o.to_dict())))
    assert o2.to_dict() == o.to_dict()
    with pytest.raises(KeyError, match="unknown holder options"):
        ho.HolderOptions.from_dict({"beam_disk_radius_px": 12})
    with pytest.raises(ValueError, match="not defined"):
        ho.HolderOptions.from_dict({"handover": [{"low": "A", "high": "SAXSstd", "q_inv_A": [0.02, 0.03]}]})
    edges, centres = hm.q_grid(o)
    assert len(edges) == 81 and edges[0] == pytest.approx(0.002) and edges[-1] == pytest.approx(1.0)
    assert np.allclose(centres, np.sqrt(edges[:-1] * edges[1:]))


def test_label_convention_with_and_without_prefix():
    o = ho.HolderOptions()
    assert ho.label_of("Powder7-B - Powder7-B_a_SAXSstd_300s") == "Powder7-B_a_SAXSstd_300s"
    assert ho.label_of("Powder7-B_b_SAXSstd_300s") == "Powder7-B_b_SAXSstd_300s"
    assert ho.classify_label("Powder7-B_a_SAXSstd_300s", o) == ("sample", "Powder7-B", "a", "SAXSstd")
    assert ho.classify_label("my_sample_2_b_ESAXS_600s", o) == ("sample", "my_sample_2", "b", "ESAXS")
    assert ho.classify_label("EMPTY_mid_ESAXS_600s", o)[::3] == ("blank", "ESAXS")
    assert ho.classify_label("Dark_BLOCK_SAXSstd_3600s", o)[0] == "dark"
    assert ho.classify_label("Direct_Beam_MAXS_60s", o)[::3] == ("direct_beam", "MAXS")
    assert ho.classify_label("AgBeh_MAXS_300s", o)[0] == "calibrant" and ho.classify_label("GC_end_MAXS_300s", o)[0] == "standard"
    assert ho.classify_label("alignment scan 3", o) == ("unclassified", None, None, None)
    assert ho.classify_label("Powder7_a_300s", o)[0] == "unclassified"            # no configuration in the label
    assert ho.configuration_from_header(0.9, {}, o)[0] == "SAXSstd" and ho.configuration_from_header(1.2, {}, o)[0] is None
    two = ho.HolderOptions.from_dict({"configurations": [
        {"name": "HR", "distance_m": 0.9, "collimation_mm": {"s2_h_mm": 0.25}}, {"name": "HF", "distance_m": 0.9, "collimation_mm": {"s2_h_mm": 0.5}}],
        "handover": [], "spread_from": {}, "overlap_checks": [], "summary_configuration": None})
    assert ho.configuration_from_header(0.9, {"s2_h_mm": 0.5}, two)[0] == "HF"
    assert ho.configuration_from_header(0.9, {}, two)[0] is None


# ------------------------------------------------------------------------------------ inventory
def test_inventory_roles_missing_prefix_and_unclassified(holder):
    inv = holder["series"].inventory.set_index("label")
    assert len(inv) == len(holder["names"]) == 25
    counts = inv["role"].value_counts().to_dict()
    assert counts == {"sample": 10, "blank": 6, "direct_beam": 3, "calibrant": 3, "standard": 1, "dark": 1, "unclassified": 1}
    b = inv.loc["S1_b_LONG_100s"]                                # written without its "Name - " prefix
    assert b["comment"] == "S1_b_LONG_100s" and (b["role"], b["sample"], b["spot"], b["configuration"]) == ("sample", "S1", "b", "LONG")
    a = inv.loc["S1_a_LONG_100s"]
    assert a["comment"] == "S1 - S1_a_LONG_100s" and a["configuration"] == "LONG" and a["distance_m"] == 1.8
    stray = inv.loc["alignment scan 3"]
    assert stray["role"] == "unclassified" and "no role pattern" in stray["note"]
    unc = ho.unclassified(holder["series"].inventory)
    assert list(unc["label"]) == ["alignment scan 3"]
    assert inv.loc["Direct_Beam_MID_10s", "t_h"] == 0.0 and inv.loc["EMPTY_start_MID_100s", "t_h"] == pytest.approx(0.1)
    assert (inv["pixel_m"] == syn.PIXEL_M).all() and inv["wavelength_A"].iloc[0] == pytest.approx(1.541891)
    ex = holder["series"].exclusions
    assert list(ex["reason"]) == ["label matches no role pattern"] and ex["stage"].iloc[0] == "inventory"


def test_header_checks_and_configuration_from_distance_not_label(holder):
    lines = []
    wrong_pixel = ho.HolderOptions.from_dict({**syn.OPTIONS, "pixel_size_m": 75e-6, "wavelength_A": 1.0})
    inv = ho.scan_holders([holder["folder"]], wrong_pixel, log=lines.append)
    assert (inv["pixel_m"] == syn.PIXEL_M).all()                 # the header value is used ...
    assert inv["note"].str.contains("differs from the expected 7.5e-05 m: header used").all()   # ... and the mismatch is said
    assert inv["note"].str.contains("header wavelength").all()
    # a label that names another configuration than the header distance: the header wins and the note says so
    swapped = ho.HolderOptions.from_dict({**syn.OPTIONS, "configurations": [
        {"name": "LONG", "distance_m": 0.9}, {"name": "MID", "distance_m": 1.8}, {"name": "SHORT", "distance_m": 0.37}]})
    inv = ho.scan_holders([holder["folder"]], swapped, log=QUIET).set_index("label")
    r = inv.loc["S1_a_LONG_100s"]
    assert r["configuration"] == "MID" and r["configuration_label"] == "LONG" and "header used" in r["note"]
    # a distance that matches no configuration is not guessed
    none = ho.HolderOptions.from_dict({**syn.OPTIONS, "distance_tolerance_m": 1e-4, "configurations": [
        {"name": "LONG", "distance_m": 1.7}, {"name": "MID", "distance_m": 0.9}, {"name": "SHORT", "distance_m": 0.37}]})
    inv = ho.scan_holders([holder["folder"]], none, log=QUIET).set_index("label")
    assert inv.loc["S1_a_LONG_100s", "role"] == "unclassified" and "matches no configuration" in inv.loc["S1_a_LONG_100s", "note"]


def test_overrides(holder):
    names = holder["names"]
    ov = {f"holder/{names['alignment scan 3']}": {"role": "direct_beam"},
          names["S2_b_MID_100s"]: {"role": "excluded"},
          names["S1_b_LONG_100s"]: {"sample": "S1bis", "spot": "a"}}
    inv = ho.scan_holders([holder["folder"]], holder["options"], overrides=ov, log=QUIET).set_index("label")
    assert inv.loc["alignment scan 3", "role"] == "direct_beam" and inv.loc["alignment scan 3", "overridden"] == "role"
    assert inv.loc["S2_b_MID_100s", "role"] == "excluded"
    assert (inv.loc["S1_b_LONG_100s", "sample"], inv.loc["S1_b_LONG_100s", "spot"]) == ("S1bis", "a")
    assert inv.loc["S1_b_LONG_100s", "overridden"] == "sample,spot"
    assert (inv["role"] == "unclassified").sum() == 0
    with pytest.raises(KeyError, match="match no frame"):
        ho.scan_holders([holder["folder"]], holder["options"], overrides={"nowhere.edf": {"role": "blank"}}, log=QUIET)
    with pytest.raises(KeyError, match="unknown fields"):
        ho.scan_holders([holder["folder"]], holder["options"], overrides={names["S2_b_MID_100s"]: {"rol": "blank"}}, log=QUIET)
    # an edited table is validated again: a sample without a spot is listed, not reduced
    edited = holder["series"].inventory.copy()
    i = edited.index[edited["label"] == "S2_a_SHORT_100s"][0]
    edited.at[i, "spot"] = None
    checked = ho.check_inventory(edited, holder["options"], log=QUIET)
    assert checked.at[i, "role"] == "unclassified" and "needs a sample name and a spot" in checked.at[i, "note"]


# ------------------------------------------------------------------------------------ reduction steps
def test_dark_rate_flux_distance_and_beam_width(holder):
    red = holder["series"].holders["holder"]
    assert red.dark_rate_cps_px == pytest.approx(syn.DARK_CPS_PX, rel=1e-6)
    assert red.dark["n_blocks"].iloc[0] == (340 // 20) * (360 // 20) and red.dark["beam_block_excess_cps"].iloc[0] == pytest.approx(0, abs=1e-3)
    for cfg, true in syn.TRUE_M.items():
        assert red.distance_m[cfg] == pytest.approx(true, rel=3e-4)          # nominal distances are 0.3 to 1 % off
        assert abs(red.distance_m[cfg] / syn.NOMINAL_M[cfg] - 1) > 2e-3
        assert red.distance_source[cfg].startswith("calibrant")
    f = red.frames.set_index("label")
    db = f.loc["Direct_Beam_MID_10s"]
    assert db["beam_rate_cps"] == pytest.approx(syn.flux(0.0), rel=1e-5)     # the whole beam is inside the disc
    assert db["full_rate_cps"] == pytest.approx(syn.flux(0.0) + syn.DARK_CPS_PX * 340 * 360, rel=1e-5)
    assert abs(db["centroid_x_px"] - syn.TRUE_C[0]) < 0.1 and abs(db["centroid_y_px"] - syn.TRUE_C[1]) < 0.1
    # FWHM of a Gaussian of sigma 1.5 px integrated over 1-px pixels: 2.3548 sqrt(1.5^2 + 1/12) = 3.60 px
    assert db["fwhm_x_px"] == pytest.approx(2.3548 * np.sqrt(syn.BEAM_SIGMA_PX ** 2 + 1 / 12), rel=0.02)
    assert db["fwhm_z_px"] == pytest.approx(db["fwhm_x_px"], rel=1e-3)
    assert db["n_masked_negative"] == 0 and db["n_masked_hot"] == 0
    assert set(red.blanks["configuration"]) == {"LONG", "MID", "SHORT"} and len(red.blanks) == 6


def test_transmission_thickness_and_absolute_intensity_per_frame(holder):
    red = holder["series"].holders["holder"]
    s = red.summary.set_index("label")
    for label, row in s[s["role"] == "sample"].iterrows():
        sample, spot = label.split("_")[:2]
        known = syn.SAMPLES[sample][spot]
        # T from the whole detector against the blank interpolated in time (the flux drifts by 2 % per hour)
        assert row["transmission"] == pytest.approx(syn.transmission(known["t_mm"]), rel=5e-4)
        assert row["t_eff_mm"] == pytest.approx(known["t_mm"], rel=5e-4)
        assert row["packing_fraction"] == pytest.approx(known["t_mm"] / 0.2, rel=5e-4)
        assert row["unit"] == "1/cm" and row["mu_mm"] == syn.MU_MM
        c = red.curves[row["file"]]
        u = c["usable_union"]
        assert u.sum() > 100 and c["r_px"][u].min() >= 17 and c["r_px"][u].max() <= 150
        ratio = c["i"][u] / (known["scale"] * syn.law(c["q_inv_A"][u]))
        assert np.abs(ratio - 1).max() < 6e-3                     # 1-px rings of a q^-4 law: 0.4 % at the smallest radii
        assert (c["sigma"][u] > 0).all()
    gc = s.loc["GC_MID_100s"]
    c = red.curves[gc["file"]]
    u = c["usable_union"]
    assert gc["unit"] == "1/sr" and np.isnan(gc["t_eff_mm"])
    assert np.allclose(c["i"][u], syn.S_STANDARD_SR, rtol=2e-3)   # standards stay as thickness x dSigma/dOmega
    assert gc["transmission"] == pytest.approx(0.7, rel=1e-3)


def test_wrong_dark_or_flux_would_show(holder):
    """The checks above are sensitive: without the dark subtraction the high-q level of the long configuration is off."""
    o = ho.HolderOptions.from_dict({**syn.OPTIONS, "dark_rate_cps_px": 0.0})
    inv = holder["series"].inventory
    inv = inv[inv["configuration"].isin(["LONG"]) | (inv["role"] == "dark")]
    mu_for, nominal = hm.samples_lookup(holder["table"], o, log=QUIET)
    red = hr.reduce_holder(inv, "holder", mu_for, nominal, o, log=QUIET, log_frames=False)
    row = red.summary.set_index("label").loc["S1_a_LONG_100s"]
    c = red.curves[row["file"]]
    hi = c["usable_union"] & (c["q_inv_A"] > 0.08)
    assert (c["i"][hi] / syn.law(c["q_inv_A"][hi])).min() > 1.2


def test_usable_range_rules():
    o = ho.HolderOptions()
    n = 400
    i = np.full(n, 10.0)
    sigma = np.full(n, 0.5)
    ratio = np.full(n, 3.0)
    ratio[:19] = 0.5                                              # under the blank near the beam
    ratio[200:260] = 1.0                                          # a dip under the blank criterion
    r = np.arange(n, dtype=float)
    single = hr.usable_single_run(ratio, i, sigma, r, o)
    union = hr.usable_union(ratio, i, sigma, 19, o)
    assert single.sum() < union.sum()                             # the single run keeps one side of the dip only
    assert union[40] and union[300] and not union[230] and not union[10]
    assert not hr.usable_union(ratio, i, sigma, 50, o)[45]        # tail limit
    ratio2 = ratio.copy()
    ratio2[260:] = 1.0
    ratio2[330:340] = 1.3                                         # a short isolated run that only just passes: dropped
    assert not hr.usable_union(ratio2, i, sigma, 19, o)[335]
    ratio2[330:360] = 2.0                                         # long and clearly above the blank: kept
    assert hr.usable_union(ratio2, i, sigma, 19, o)[340]


# ------------------------------------------------------------------------------------ spots, merge, files
def test_spots_repeats_spread_and_merge(holder):
    series = holder["series"]
    qc = series.frames_qc.set_index("label")
    assert qc.loc["S1_b_MID_100s", "spot_role"] == "b" and qc.loc["S1_b_MID_100s", "dx_from_first_spot_mm"] == pytest.approx(1.0)
    assert qc.loc["S2_b_MID_100s", "spot_role"] == "a_repeat" and "repeat of spot a" in qc.loc["S2_b_MID_100s", "reason"]
    assert qc["accept"].all()
    p = series.per_config[("S1", "MID")]
    q = series.q_inv_A
    ok = np.isfinite(p["y"])
    assert p["n_spots"] == 2 and series.per_config[("S2", "MID")]["n_spots"] == 1
    # two spots scattering 1.0 and 1.1 x the law: mean 1.05, relative spread 0.1 / 1.05
    assert np.allclose(p["y"][ok] / syn.law(q[ok]), 1.05, rtol=0.02)
    assert np.allclose(p["spread_measured"][ok], 0.1 / 1.05, rtol=2e-3)
    assert np.isnan(series.per_config[("S2", "MID")]["spread_measured"]).all()
    # S2: one spot, so its total sigma carries the series median spread (half of it, relative)
    t = series.merged_table("S2")
    assert len(t) == 49 and t["q_A"].iloc[0] == pytest.approx(0.012115, rel=1e-4) and t["q_A"].iloc[-1] == pytest.approx(0.48232, rel=1e-4)
    ratio = t["I_cm"] / syn.law(t["q_A"])
    # a log bin holding two or three 1-px rings of a q^-4 law does not sit at its geometric centre: up to 2.3 % here
    assert np.abs(ratio - 1).max() < 0.03
    assert np.abs(ratio[t["q_A"] > 0.05] - 1).max() < 2e-3
    assert (t["sigma_total_cm"] > t["sigma_stat_cm"]).all() and (t["sigma_stat_cm"] > 0).all()
    one = t[t["configurations"] == "MID"]
    expected = np.sqrt((0.5 * 0.1 / 1.05) ** 2 + (one["sigma_stat_cm"] / one["I_cm"]) ** 2)   # spread / 2 and statistics
    assert np.allclose(one["sigma_total_cm"] / one["I_cm"], expected, rtol=2e-3)
    assert list(dict.fromkeys(t["configurations"])) == ["LONG", "LONG+MID", "MID", "MID+SHORT", "SHORT"]
    assert (t["smeared_gt5pct"] == (t["q_A"] < 0.014)).all() and t["smeared_gt5pct"].sum() == 2
    # resolution of the long configuration at low q, from the known beam: sigma_r = sqrt(sigma_beam^2 + 1/12 [+ 1/12]) px
    sig_r = np.sqrt(syn.BEAM_SIGMA_PX ** 2 + 2 / 12)
    expected = 0.5 * (4 * np.pi / syn.LAM_A) * sig_r * syn.PIXEL_M / syn.TRUE_M["LONG"]
    assert t["dQ_A"].iloc[0] == pytest.approx(expected, rel=0.02)
    sq = series.samples_qc.set_index("sample")
    assert sq.loc["S2", "flags"] == "one spot only (spot spread = series median)" and sq.loc["S1", "flags"] == ""
    assert sq.loc["S1", "T_mean"] == pytest.approx(0.5 * (syn.transmission(0.10) + syn.transmission(0.12)), rel=5e-4)
    assert sq.loc["S2", "ratio_LONG_MID_0p03_0p045"] == pytest.approx(1.0, abs=0.01)
    st = series.standards_qc
    drift = st[st["item"].str.startswith("blank beam rate drift")].set_index("configuration")["value"]
    assert drift["MID"] == pytest.approx(100 * (syn.flux(0.8) / syn.flux(0.1) - 1), abs=1e-3)   # blanks at 6 and 48 min


def test_frame_rejection_and_missing_inputs_are_listed(holder):
    lines = []
    o = ho.HolderOptions.from_dict({**syn.OPTIONS, "t_min": 0.35})        # S1 spot b (T = 0.30) is now rejected
    inv = holder["series"].inventory.copy()
    inv = inv[~inv["label"].isin(["EMPTY_start_SHORT_100s", "EMPTY_end_SHORT_100s", "Dark_BLOCK_MID_1000s"])]
    table = pd.DataFrame({"sample": ["S1"], "mu_mm": [syn.MU_MM]})        # S2 has no attenuation coefficient
    mu_for, nominal = hm.samples_lookup(table, o, log=QUIET)
    series = hm.reduce_inventory(inv, o, mu_for, nominal, log=lines.append, log_frames=False)
    ex = series.exclusions
    reasons = ex.groupby("reason").size().to_dict()
    assert reasons["T < 0.35: the beam did not cross the sample"] == 2
    assert reasons["no blank frame for configuration SHORT"] == 3         # the calibrant and two sample frames
    assert sum(n for r, n in reasons.items() if r.startswith("no attenuation coefficient for sample 'S2'")) == 4
    assert reasons["no dark frame and no dark_rate_cps_px: dark rate taken as 0"] == 1
    assert reasons["label matches no role pattern"] == 1
    assert list(series.merged) == ["S1"] and series.per_config[("S1", "MID")]["n_spots"] == 1
    assert "no spot spread available" in series.samples_qc["flags"].iloc[0]     # no two-spot sample is left
    t = series.merged_table("S1")
    single = ~t["configurations"].str.contains("+", regex=False)         # where two configurations overlap, half their
    assert np.allclose(t["sigma_total_cm"][single], t["sigma_stat_cm"][single], rtol=1e-12)   # difference is added
    assert (t["sigma_total_cm"][~single] >= t["sigma_stat_cm"][~single]).all()
    assert any("left out" in m and "no blank frame" in m for m in lines)


def test_written_files_load_as_curves_and_raw_folder_is_untouched(holder, tmp_path):
    series = holder["series"]
    paths = hm.write_outputs(series, str(tmp_path / "reduced"))
    assert [os.path.basename(p) for p in paths["merged"]] == ["S1_merged.dat", "S2_merged.dat"]
    assert len(paths["per_config"]) == 6 and len(paths["frames"]) == 14 and len(paths["tables"]) == 9
    with open(paths["merged"][1], encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    head = [ln for ln in lines if ln.startswith("#")]
    assert lines[len(head)] == "q_A\tI_cm\tsigma_total_cm\tsigma_stat_cm\tdQ_A\tsmeared_gt5pct\tconfigurations"
    assert head[0] == "# sample: S2   (holder holder)" and "t_eff = -ln T / mu = 0.0800 mm" in head[1]
    assert lines[len(head) + 1].split("\t")[-1] == "LONG" and len(lines[len(head) + 1].split("\t")[0]) == len("1.211528e-02")
    c = load_tabular_curve(paths["merged"][1])
    t = series.merged_table("S2")
    assert c.npts == len(t) and c.metadata["n_dropped"] == 0
    assert (c.metadata["q_col"], c.metadata["i_col"], c.metadata["sigma_col"], c.metadata["dq_col"]) == ("q_A", "I_cm", "sigma_total_cm", "dQ_A")
    assert np.allclose(c.intensity, t["I_cm"], rtol=1e-6) and np.allclose(c.metadata["dq"], t["dQ_A"], rtol=1e-6)
    assert list(c.metadata["columns"]["configurations"]) == list(t["configurations"])
    pc = load_tabular_curve(os.path.join(str(tmp_path / "reduced"), "per_config", "S1__LONG.dat"))
    assert set(pc.metadata["columns"]) == set(hm.PER_CONFIG_COLUMNS)
    w = pc.metadata["columns"]["merge_weight"]
    assert w[0] == 1.0 and w[-1] == 0.0 and (np.diff(w) <= 0).all()
    fr = pd.read_csv(os.path.join(str(tmp_path / "reduced"), "frames", "holder", "holder_0_00003.dat"), sep="\t", comment="#")
    assert list(fr.columns) == list(hm.FRAME_COLUMNS) and len(fr) == 260
    assert _listing(holder["folder"]) == holder["before"]                 # same files, sizes and modification times


# ------------------------------------------------------------------------------------ pipeline and command line
def test_pipeline_from_frames_to_fits(holder, tmp_path, capsys):
    project = str(tmp_path / "project.json")
    assert cli.main(["init", project, "--holders", holder["folder"], "--output-dir", "out"]) == 0
    with open(project, encoding="utf-8") as fh:
        d = json.load(fh)
    assert d["holders"]["dirs"] == [holder["folder"]] and d["frames_roots"] == [] and d["curves"] is None
    assert d["holders"]["options"]["beam_disc_radius_px"] == 16.0 and len(d["holders"]["options"]["configurations"]) == 3
    d["holders"]["options"] = syn.OPTIONS
    d["samples_table"] = holder["table"]
    d["series_table"] = None
    d["fit"] = {"options": {"families": ["debye"], "second_population": False, "highq": ["flat"], "max_nfev": 300, "prescreen": 2,
                            "gate": "none", "norm_qmax": 0.02, "gate_window": [0.02, 0.1], "highq_seed_qmin": 0.2}}
    with open(project, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    assert cli.main(["inventory", "--config", project]) == 2             # one unclassified frame: exit code 2
    out = str(tmp_path / "out")
    inv = pd.read_csv(os.path.join(out, "inventory.csv"), encoding="utf-8-sig")
    unc = pd.read_csv(os.path.join(out, "unclassified.csv"), encoding="utf-8-sig")
    assert len(inv) == 25 and list(unc["label"]) == ["alignment scan 3"]
    d["holders"]["role_overrides"] = {f"holder/{holder['names']['alignment scan 3']}": {"role": "excluded"}}
    with open(project, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    assert cli.main(["reduce", "--config", project]) == 0
    text = capsys.readouterr().out
    assert "2 merged curve(s)" in text and "left out or noted (inventory): 1 x explicit override" in text
    for rel in ("reduced/merged/S1_merged.dat", "reduced/per_config/S2__SHORT.dat", "reduced/frames_qc.csv", "reduced/samples_qc.csv",
                "reduced/standards_qc.csv", "reduced/resolution.csv", "reduced/calibrant.csv", "reduced/dark.csv", "reduced/blanks.csv",
                "reduced/exclusions.csv", "reduced/frames/holder/holder_0_00003.dat"):
        assert os.path.exists(os.path.join(out, rel)), rel
    assert cli.main(["run", project, "--steps", "describe", "fit", "robustness", "tables"]) == 0
    with open(os.path.join(out, "manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    assert set(man["steps"]) == {"inventory", "reduce", "describe", "fit", "robustness", "tables"}
    red = man["steps"]["reduce"]
    assert len(red["inputs"]) == 26 and red["inputs"][0]["size"] > 0 and red["inputs"][0]["mtime"]     # 25 frames + the table
    assert red["options"]["dark_block_px"] == 20 and red["code"]["halosaxs"] and red["notes"]["n_curves"] == 2
    assert red["notes"]["distances_m"]["holder"]["LONG"] == pytest.approx(syn.TRUE_M["LONG"], rel=3e-4)
    assert man["steps"]["fit"]["inputs"][0]["path"].endswith("S1_merged.dat")
    fits = pd.read_csv(os.path.join(out, "fits_summary.csv"), encoding="utf-8-sig")
    assert len(fits) == 2
    with open(os.path.join(out, "fits.json"), encoding="utf-8") as fh:
        assert set(json.load(fh)["curves"]) == {"S1", "S2"}
    assert _listing(holder["folder"]) == holder["before"]


def test_project_validation_and_unchanged_dictionary_without_holders(tmp_path):
    plain = pl.ProjectConfig.template(["frames"], "o")
    assert "holders" not in plain.to_dict()                       # projects without the block keep their dictionary
    with pytest.raises(KeyError, match="unknown 'holders' keys"):
        pl.ProjectConfig.from_dict({"holders": {"dirs": ["a"], "folders": ["b"]}})
    with pytest.raises(KeyError, match="needs 'dirs'"):
        pl.ProjectConfig.from_dict({"holders": {"options": {}}})
    with pytest.raises(KeyError, match="ONE source"):
        pl.ProjectConfig.from_dict({"holders": {"dirs": ["a"]}, "curves": {"dir": "c"}})
    cfg = pl.ProjectConfig.from_dict({"holders": {"dirs": ["a"]}, "output_dir": "o"}, base_dir=str(tmp_path))
    assert cfg.to_dict()["holders"] == {"dirs": ["a"]}
    with pytest.raises(FileNotFoundError, match="run the 'reduce' step first"):
        pl.curve_set(cfg)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        pl.run(cfg, ["inventory"], log=QUIET)


# ------------------------------------------------------------------------------------ instrument 1D export
def test_instrument_export_columns_are_read_by_name(tmp_path):
    q = np.geomspace(2e-4, 0.3, 40)
    rows = "\n".join(f"{a:<26.17g}{b:<26.17g}{c:<26.17g}" for a, b, c in zip(q, 1e-6 * q ** -3, 1e-8 * q ** -3))
    text = ("#" * 80 + "\n# Center_1                        607.0030\n# SampleDistance                  0.9\n" + "#" * 80
            + "\n" + f"{'q(A-1)':<26}{'I(q)':<26}{'Sig(q)':<26}\n" + rows + "\n")
    p = tmp_path / "frame_0_00000.dat"
    p.write_text(text, encoding="utf-8")
    c = load_tabular_curve(str(p))
    assert (c.metadata["q_col"], c.metadata["i_col"], c.metadata["sigma_col"]) == ("q(A-1)", "I(q)", "Sig(q)")
    assert c.npts == 40 and c.metadata["n_dropped"] == 0 and c.metadata["q_unit_converted"] is None
    assert np.allclose(c.q, q) and np.allclose(c.sigma, 1e-8 * q ** -3)
    from halosaxs.core.loader import load_any_curve
    assert not load_any_curve(str(p)).metadata.get("positional")
