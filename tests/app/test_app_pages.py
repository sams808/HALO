"""The five pages on the engine's fitted demo series: the shared state, what each page shows, that every number is
the engine's, the Run… and Export actions through the job manager, cancel, the shared selection, copy, compare."""
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QLabel

from halosaxs.app.pages.common import DataTable, NO_STRUCTURE, fixed, num, pm
from halosaxs.app.state import ENGINE_JOB, ProjectState

NAMES = ["particles", "plain", "ref_a", "ref_b", "textured"]


def page_text(page) -> str:
    """Every word a page shows: its labels and its tables."""
    parts = [w.text() for w in page.content.findChildren(QLabel) if not w.isHidden()]
    parts += [t.table_text() for t in page.content.findChildren(DataTable) if not t.isHidden()]
    for name in ("list",):
        lst = getattr(page, name, None)
        if lst is not None:
            parts += [f"{n} {lst.chip_text(n)}" for n in lst.names()]
    return "\n".join(parts)


def as_number(text: str) -> float:
    return float(text.split(" ± ")[0].replace("−", "-"))


# ----------------------------------------------------------------------------- the state
def test_state_loads_inputs_and_outputs(demo_built):
    from halosaxs.demo import CONTRAST_1E10_CM2, N_POINTS, REFERENCES
    st = ProjectState.load(demo_built)
    assert st.ok and st.error == "" and st.curves_error == "" and st.name == "HALO synthetic demo"
    assert list(st.curves) == NAMES == st.names
    for name, c in st.curves.items():
        assert c.n_points == N_POINTS and c.has_sigma and c.has_dq and c.n_dropped == 0
        assert c.reference == REFERENCES.get(name)
        assert abs(c.q_min - 0.0026) < 1e-9 and abs(c.q_max - 0.7) < 1e-9
        assert Path(c.path).is_file()
    assert st.curves["particles"].contrast == CONTRAST_1E10_CM2 and st.curves["plain"].contrast is None
    assert st.references_used() == ["ref_a", "ref_b"]
    # outputs: the engine's own objects
    from halosaxs.core.fit_workflow import WorkflowResult
    assert isinstance(st.result, WorkflowResult) and list(st.result.curves) == NAMES
    assert st.has_results and st.has_robustness and st.descriptors is not None and len(st.descriptors) == 5
    assert [s for s, *_rest in st.steps_run()] == ["describe", "fit", "robustness", "tables"]
    assert len(st.summary) == 5 and set(st.comparison["curve"]) == set(NAMES) and len(st.parameters) > 20
    assert st.stale.kind == "match" and st.stale.sentence == "results match the current inputs"
    assert st.notices() == []                                   # the clean demo raises no notice
    changed = [k for k, _v, _d, differs in st.option_rows() if differs]
    assert changed == ["highq", "families", "second_population", "prescreen"]       # what demo_project.json overrides


def test_staleness_sentence_follows_the_input_files(demo_copy):
    st = ProjectState.load(demo_copy)
    assert st.staleness().sentence == "results match the current inputs"
    curves = sorted((demo_copy.parent / "curves").glob("*.dat"))
    later = time.time() + 120
    os.utime(curves[0], (later, later))
    s = st.staleness()
    assert s.kind == "stale" and s.sentence == "results are older than 1 input file" and curves[0].name in s.details[0]
    os.utime(curves[3], (later, later))
    assert st.staleness().sentence == "results are older than 2 input files"
    # a reload reads it the same way; an option changed in the project file is named
    cfg = json.loads(demo_copy.read_text(encoding="utf-8"))
    cfg["fit"]["options"]["dbic_min"] = 6.0
    demo_copy.write_text(json.dumps(cfg), encoding="utf-8")
    st2 = ProjectState.load(demo_copy)
    assert st2.stale.kind == "stale" and st2.stale.sentence.startswith("results are older than 2 input files")
    assert "fit options changed since the fit (dbic_min)" in st2.stale.sentence
    # a curve added after the fit is not in the results
    shutil.copy(curves[1], curves[1].with_name("extra.dat"))
    assert "1 curve not in the results" in ProjectState.load(demo_copy).stale.sentence


def test_a_project_without_outputs_and_a_file_that_is_no_project(tmp_path):
    from halosaxs.demo import write_demo
    st = ProjectState.load(write_demo(str(tmp_path / "fresh")))
    assert st.ok and len(st.curves) == 5 and not st.has_results and st.manifest is None
    assert st.stale.kind == "none" and st.stale.sentence == "no results yet" and st.steps_run() == []
    assert not (tmp_path / "fresh" / "output").exists()          # reading a project writes nothing
    bad = tmp_path / "bad.json"
    bad.write_text('{"nope": 1}', encoding="utf-8")
    st = ProjectState.load(bad)
    assert not st.ok and "unknown configuration keys" in st.error and st.names == []
    bad.write_text("not json", encoding="utf-8")
    assert "not a JSON file" in ProjectState.load(bad).error


def _bad_project(tmp_path) -> Path:
    """The demo with, on purpose: a curve without σ, one reference only, a reference that is no curve, a gate window
    and a normalisation limit outside the measured range, and a row the loader drops."""
    from halosaxs.demo import write_demo
    project = Path(write_demo(str(tmp_path / "bad")))
    plain = project.parent / "curves" / "plain.dat"
    df = pd.read_csv(plain, sep="\t", comment="#")
    df = df.drop(columns=["sigma_total_cm", "sigma_stat_cm"])
    df.loc[3, "I_cm"] = np.nan
    df.to_csv(plain, sep="\t", index=False)
    cfg = json.loads(project.read_text(encoding="utf-8"))
    cfg["fit"]["references"] = {"explicit": {"plain": "ref_a", "textured": "ref_a", "particles": "ghost"}}
    cfg["fit"]["options"].update(gate_window=[0.001, 0.1], norm_qmax=0.002)
    project.write_text(json.dumps(cfg), encoding="utf-8")
    return project


def test_notices_fire_on_bad_inputs_only(tmp_path, demo_built, window, open_project):
    st = ProjectState.load(_bad_project(tmp_path))
    texts = [n.text for n in st.notices()]
    assert not st.curves["plain"].has_sigma and st.curves["plain"].n_dropped == 1
    assert st.curves["particles"].reference is None             # the engine dropped the reference that is no curve

    def one(part: str) -> str:
        hits = [t for t in texts if part in t]
        assert len(hits) == 1, (part, texts)
        return hits[0]
    assert "plain" in one("no σ column") and "3 % of I" in one("no σ column")
    assert "norm_qmax (0.002 Å⁻¹)" in one("above norm_qmax") and "falls back to 1" in one("above norm_qmax")
    assert "gate_window (0.001 – 0.1 Å⁻¹) is not inside the measured range" in one("gate_window")
    assert one("1 reference curve").endswith("(no reference/reference null: peak threshold 1)")
    assert "reference 'ghost' is not among the curves" in one("ghost")
    assert "plain 1" in one("rows dropped on load")
    assert [n.tone for n in st.notices() if "σ" in n.text][0] == "warn"
    # the page shows them as calm lines (chips), and none on the clean demo
    open_project(window, st.path)
    page = window.project
    assert page.notice_texts() == texts and "no σ column" in page_text(page)
    assert page.curves_table.text_of("plain", "σ") == "no" and page.curves_table.text_of("plain", "Dropped") == "1"
    assert page.curves_table.text_of("particles", "Reference") == "none"
    open_project(window, demo_built)
    assert page.notice_texts() == [] and "Nothing to flag" in page_text(page)


# ----------------------------------------------------------------------------- the pages
def test_empty_states_say_the_next_step(qapp, window, tmp_path, open_project):
    assert [b.text() for b in window.project.empty.buttons] == ["Open…", "Open folder…", "New demo project…"]
    for page in window.pages.values():
        assert not page.empty.isHidden() and page.content.isHidden()
    from halosaxs.demo import write_demo
    open_project(window, write_demo(str(tmp_path / "fresh")))
    assert window.project.empty.isHidden() and window.project.curves_table.rowCount() == 5
    assert window.project.stale_chip.text() == "no results yet"
    assert window.curves.empty.isHidden() and window.curves.list.names() == NAMES       # the inputs are there
    assert window.curves.list.chip_text("plain") == "not fitted" and window.curves.gate_drawn == {}
    for page in (window.models, window.robustness):
        assert not page.empty.isHidden() and "No fit results yet" in page.empty.text()
        assert [b.text() for b in page.empty.buttons] == ["Go to Project"]
    window.go_to("models")
    window.models.empty.buttons[0].click()
    assert window.current_key() == "project"
    assert window.export.empty.isHidden() and not window.export.tab_btn.isEnabled()
    assert "run the fit step first" in window.export.tab_btn.toolTip()
    # a file that is no project is said on the page, not in a dialog
    bad = tmp_path / "bad.json"
    bad.write_text('{"nope": 1}', encoding="utf-8")
    open_project(window, bad)
    assert not window.project.empty.isHidden() and "could not be read as a HALO project" in window.project.empty.text()


def test_every_page_fills_from_the_state(qapp, window, demo_built, open_project):
    st = open_project(window, demo_built)
    cr = st.result.curves
    # Project
    p = window.project
    assert p.empty.isHidden() and p.curves_table.rowCount() == 5 and p.curves_table.keys() == NAMES
    assert p.fields["name"].text() == "HALO synthetic demo" and p.fields["file"].text() == str(demo_built)
    assert p.fields["curves"].text().startswith("5 curves · ") and p.fields["output"].text() == str(st.out_dir)
    assert [ln.split(" · ")[0] for ln in p.fields["steps"].text().splitlines()] == ["describe", "fit", "robustness", "tables"]
    assert p.stale_chip.text() == "results up to date" and p.stale_label.text() == "results match the current inputs"
    assert p.curves_table.text_of("textured", "Reference") == "ref_b"
    assert p.curves_table.text_of("ref_a", "Reference") == "none"
    assert p.curves_table.text_of("ref_a", "Reference of") == "2 curves" and p.curves_table.text_of("plain", "Reference of") == ""
    assert p.curves_table.text_of("plain", "Columns read") == "q_A, I_cm, sigma_total_cm, dQ_A"
    assert p.curves_table.text_of("particles", "Contrast (10¹⁰ cm⁻²)") == "8"
    assert p.curves_table.text_of("plain", "q range (Å⁻¹)") == "0.0026 – 0.7"
    assert p.options_table.rowCount() == len(st.option_rows())
    assert p.options.reset_buttons() == ["highq", "families", "second_population", "prescreen"]       # the changed ones
    assert p.options_table.text_of("families", "Value") == "[teubner_strey, sphere]"
    assert p.run_btn.isEnabled() and p.out_btn.isEnabled()
    # Curves
    c = window.curves
    assert c.list.names() == NAMES
    assert [c.list.chip_text(n) for n in NAMES] == ["gate passed", "gate not passed", "reference", "reference", "gate passed"]
    # Models
    m = window.models
    assert m.list.names() == NAMES
    assert [m.list.chip_text(n) for n in NAMES] == ["SPH", NO_STRUCTURE, NO_STRUCTURE, NO_STRUCTURE, "TS"]
    st.selection.set("textured")
    assert m.cand_table.keys() == ["TS", "SPH", "B0"]             # every candidate the engine tried, by BIC
    assert sorted(m.cand_table.keys()) == sorted(cr["textured"].fits)
    assert m.cand_table.text_of("TS", "Verdict") == "retained" and m.cand_table.current_key() == "TS"
    assert [m.cand_table.text_of(k, "Verdict") for k in ("SPH", "B0")] == ["not retained", "base"]
    assert m.cand_table.text_of("SPH", "Reason recorded by the engine").startswith("ok")
    assert m.cand_table.text_of("B0", "At a bound") == "grain_p"
    assert m.verdict_chip.text() == "retained: TS" and "Teubner-Strey" in m.statement.text()
    st.selection.set("particles")
    assert m.cand_table.text_of("TS", "Verdict") == "rejected"
    assert m.cand_table.text_of("TS", "Reason recorded by the engine") == "at bound: grain_p" == "; ".join(cr["particles"].reasons["TS"])
    # Robustness
    r = window.robustness
    assert [r.list.chip_text(n) for n in NAMES] == ["robust", "nothing to test", "nothing to test", "nothing to test", "robust"]
    assert r.matrix_variants == ["stat", "qmax", "noedge", "nosmear"]
    assert r.matrix_params == ["grain_B", "grain_p", "flat_C", "sph_phi", "sph_R", "sph_sig"]
    assert r.matrix.rowCount() == 6 + 2                                   # parameters + points and chi2 rows
    from halosaxs.core.fit_workflow import robust_flags
    fails = str(robust_flags(st.result.robustness, "particles").get("robustness_failures") or "")
    if fails:                                                             # the failures the engine names, as it names them
        assert all(f in r.statement.text() for f in fails.split(";"))
    else:
        assert "Every parameter stayed within tolerance" in r.statement.text()
    assert "Primary structure: robust." in r.statement.text()
    for v in ("stat", "qmax", "noedge", "nosmear"):
        assert f"{v}:" in r.legend_label.text()
    assert "q ≤ 0.2 Å⁻¹" in r.legend_label.text() and "max(20 %, 2σ)" in r.rule_label.text()
    # Export
    e = window.export
    files = [e.files_table.cell_text(i, 0) for i in range(e.files_table.rowCount())]
    assert "fits.json" in files and "tables/demo_fits.xlsx" in files and "fits/textured_fit.csv" in files
    assert e.tab_btn.isEnabled() and e.fits_btn.isEnabled() and e.cmp_btn.isEnabled()
    assert not e.sasview_btn.isEnabled() and "reduced elsewhere" in e.sasview_btn.toolTip()
    assert [f for f, b in e.fig_formats.items() if b.isChecked()] == ["pdf", "png"] and e.dpi.value() == 300


def test_a_featureless_curve_reads_no_structure_detected_and_shows_no_size(qapp, window, demo_built, open_project):
    st = open_project(window, demo_built)
    for name in ("plain", "ref_a"):
        st.selection.set(name)
        qapp.processEvents()
        m = window.models
        assert m.list.chip_text(name) == NO_STRUCTURE and m.verdict_chip.text() == NO_STRUCTURE
        assert m.statement.text().startswith("No structure detected: the retained model is the base B0")
        assert m.cand_table.keys() == ["B0"] and m.cand_table.text_of("B0", "Verdict") == f"retained · {NO_STRUCTURE}"
        assert m.par_table.keys() == ["grain_B", "grain_p", "flat_C"] and NO_STRUCTURE in m.par_chip.text()
        assert "no structural quantity" in m.der_note.text()
        assert "nothing to test" in window.robustness.chip.text() and window.robustness.matrix.isHidden()
        for key in ("curves", "models", "robustness"):
            window.go_to(key)
            qapp.processEvents()
            text = page_text(window.pages[key])
            assert not re.search(r"\bnm\b", text), (key, [ln for ln in text.splitlines() if "nm" in ln])
            assert not re.search(r"\b(ts|sph|dab|uni2?)_", text), key          # no structural parameter either
        if name == "plain":
            assert "The gate did not pass, so no structural candidate was fitted." in window.models.statement.text()
        else:
            assert "Reference curve: no structural term offered." in window.models.statement.text()
    st.selection.set("textured")                                 # the sizes are there for a retained structure
    assert re.search(r"\bnm\b", page_text(window.models))


def test_model_numbers_are_the_engines(qapp, window, demo_built, open_project):
    st = open_project(window, demo_built)
    m = window.models
    params_csv = pd.read_csv(st.out_dir / "tables" / "demo_fits_parameters.csv", encoding="utf-8-sig")
    models_csv = pd.read_csv(st.out_dir / "tables" / "demo_fits_models.csv", encoding="utf-8-sig")
    summary_csv = pd.read_csv(st.out_dir / "fits_summary.csv", encoding="utf-8-sig")
    checked = 0
    for name, cr in st.result.curves.items():
        st.selection.set(name)
        assert m.cand_table.rowCount() == len(cr.fits)
        for key, f in cr.fits.items():
            m.cand_table.select_key(key)                         # as a click on the candidate
            assert m.candidate == key and m.drawn["key"] == key
            assert m.cand_table.text_of(key, "χ²_red") == num(f.redchi, 3)
            assert m.cand_table.text_of(key, "BIC") == fixed(f.bic)
            assert m.cand_table.text_of(key, "ΔBIC vs base") == fixed(cr.fits[cr.base].bic - f.bic)
            row = models_csv[(models_csv.curve == name) & (models_csv.model == key)].iloc[0]
            assert abs(as_number(m.cand_table.text_of(key, "BIC")) - row.BIC) <= 0.05
            assert m.par_table.keys() == list(f.params)
            for pk, pv in f.params.items():
                shown = m.par_table.text_of(pk, "Value ± s.e.")
                assert shown == (pm(pv.value, pv.stderr) if pv.vary else num(pv.value)), (name, key, pk)
                csv = params_csv[(params_csv.curve == name) & (params_csv.model == key) & (params_csv.param == pk)].iloc[0]
                assert shown == (pm(csv.value, csv.stderr) if csv.free else num(csv.value))
                assert as_number(shown) == pytest.approx(csv.value, rel=6e-4, abs=1e-300)       # 4 significant digits
                assert (m.par_table.text_of(pk, "At a bound") == "at bound") == bool(pv.vary and pv.at_bound)
                checked += 1
            # the plot draws the engine's arrays
            x, y = m.drawn["total"].getOriginalDataset()
            assert np.array_equal(x, f.q) and np.array_equal(y, f.model)
            x, y = m.drawn["residual"].getOriginalDataset()
            assert np.array_equal(x, f.q) and np.array_equal(y, f.residual)
            assert set(m.drawn["components"]) == set(f.components)
        m.show_candidate(cr.retained)
    assert checked > 40
    # derived quantities of the retained models, against the result and against fits_summary.csv
    st.selection.set("textured")
    d = st.result.curves["textured"].derived
    srow = summary_csv[summary_csv.curve == "textured"].iloc[0]
    assert m.der_table.text_of("Teubner-Strey: spacing d", "Value ± s.e.") == pm(d["ts_d_nm"], d["ts_d_err_nm"]) \
        == pm(srow.ts_d_nm, srow.ts_d_err_nm)
    assert m.der_table.text_of("Teubner-Strey: spacing d", "Unit") == "nm"
    assert m.der_table.text_of("Teubner-Strey: correlation length ξ", "Value ± s.e.") == pm(d["ts_xi_nm"], d["ts_xi_err_nm"])
    assert m.der_table.text_of("Teubner-Strey: invariant Q", "Value ± s.e.") == num(d["ts_Q_cm_invA3"])
    assert m.der_table.text_of("Teubner-Strey: two-phase product φ(1−φ)Δρ²", "Value ± s.e.") == num(srow.ts_phi1phi_drho2_1e20cm4)
    assert m.der_table.text_of("Teubner-Strey: Δρ_min (smallest contrast able to give Q)", "Unit") == "10¹⁰ cm⁻²"
    assert abs(as_number(m.der_table.text_of("Teubner-Strey: spacing d", "Value ± s.e.")) - 50.0) < 0.5      # the demo's truth
    st.selection.set("particles")
    d = st.result.curves["particles"].derived
    assert m.der_table.text_of("spheres: mean radius R", "Value ± s.e.") == pm(d["sph_R_nm"], d["sph_R_err_nm"])
    assert m.der_table.text_of("spheres: volume fraction φ (for the given contrast)", "Value ± s.e.") == num(d["sph_phi"])
    assert m.der_table.text_of("contrast Δρ (given, a hypothesis)", "Value ± s.e.") == "8"
    # a candidate that was not retained shows no derived quantity
    m.cand_table.select_key("TS")
    assert m.der_table.isHidden() and "retained model only (SPH)" in m.der_note.text()
    assert m.par_chip.text() == "not retained: not a result"


def test_indistinguishable_models_are_both_named(qapp, window, demo_copy, open_project):
    """When the engine's summary gives a next-best model closer than dbic_min, the page says the data do not
    distinguish them (here by raising the threshold the result file carries; the numbers stay the engine's)."""
    fits = demo_copy.parent / "output" / "fits.json"
    d = json.loads(fits.read_text(encoding="utf-8"))
    d["options"]["dbic_min"] = 5000.0
    fits.write_text(json.dumps(d), encoding="utf-8")
    st = open_project(window, demo_copy)
    st.selection.set("textured")
    row = st.summary[st.summary.curve == "textured"].iloc[0]
    assert row.next_best == "SPH" and row.dBIC_next_minus_retained < 5000
    text = window.models.statement.text()
    assert "The data do not distinguish TS (Teubner-Strey) from SPH (polydisperse spheres)" in text
    assert f"ΔBIC {fixed(row.dBIC_next_minus_retained)} is below 5000" in text and "size scale" in text
    st.selection.set("particles")                                # no next best there: no such sentence
    assert "do not distinguish" not in window.models.statement.text()


def test_gate_plot_draws_the_gate_result(qapp, window, demo_built, open_project):
    st = open_project(window, demo_built)
    c = window.curves
    for name in ("textured", "plain"):
        st.selection.set(name)
        g = st.result.curves[name].gate
        d = c.gate_drawn
        assert d["q"] is g.ratio_q and d["ratio"] is g.ratio and d["err"] is g.ratio_err
        ok = np.isfinite(g.ratio) & (g.ratio > 0)
        x, y = d["line"].getOriginalDataset()
        assert np.array_equal(x, g.ratio_q[ok]) and np.array_equal(y, g.ratio[ok])
        assert d["null"].value() == pytest.approx(np.log10(g.null_max)) and d["one"].value() == 0.0
        lo, hi = d["region"].getRegion()
        assert (10 ** lo, 10 ** hi) == pytest.approx(tuple(st.result.options.gate_window))
        xr, _yr = d["run"].getOriginalDataset()
        assert len(xr) == g.run.n and xr[0] == pytest.approx(g.run.q_lo) and xr[-1] == pytest.approx(g.run.q_hi)
        assert c.facts["Gate"] == ("passed" if g.passed else "not passed") and c.facts["Reference"] == st.curves[name].reference
        assert c.facts["Peak of the ratio"] == f"{num(g.peak)} at q = {num(g.q_peak)} Å⁻¹"
        assert c.facts["Null maximum"] == f"{num(g.null_max)} (from {st.result.null_pairs} reference pairs)"
        assert f"spans ×{num(g.run.span, 3)}" in c.facts["Excess run"]
        assert c.gate_chip.text() == ("gate passed" if g.passed else "gate not passed")
        assert "gate window 0.006 – 0.1 Å⁻¹" in c.gate_legend.texts() and "ratio R(q)" in c.gate_legend.texts()
    # the curve itself and its reference are the input arrays; the descriptors are the engine's sheet
    st.selection.set("textured")
    x, y = c.drawn["textured"]["points"].getOriginalDataset()
    cv = st.curves["textured"].curve
    assert np.array_equal(x, cv.q) and np.array_equal(y, cv.intensity) and c.drawn["textured"]["bars"] is not None
    x, y = c.drawn["reference"]["line"].getOriginalDataset()
    assert c.drawn["reference"]["name"] == "ref_b" and np.array_equal(y, st.curves["ref_b"].curve.intensity)
    assert c.legend.texts() == ["textured (± σ)", "reference: ref_b"]
    assert c.plot.getPlotItem().getAxis("bottom").labelText == "q (Å⁻¹)" and c.plot.getPlotItem().getAxis("left").labelText == "I (cm⁻¹)"
    c.scale.set_iq4(True)
    x, y = c.drawn["textured"]["points"].getOriginalDataset()
    assert np.allclose(y, cv.intensity * cv.q ** 4) and c.plot.getPlotItem().getAxis("left").labelText == "I·q⁴ (cm⁻¹ Å⁻⁴)"
    c.scale.set_iq4(False)
    sheet = st.modelfree[st.modelfree["Sample"] == "textured"].iloc[0]
    assert c.desc_table.text_of("Maximum in I", "Value") == sheet["Maximum in I"] == "yes"
    assert c.desc_table.text_of("High-q plateau", "Value") == num(sheet["High-q plateau"])
    # a reference curve has no ratio: the plot says why in the engine's words
    st.selection.set("ref_a")
    assert c.gate_drawn == {} and c.gate_chip.text() == "reference"
    assert c.facts["Note"] == st.result.curves["ref_a"].gate.note == "reference curve: no structural term offered"
    # several curves overlaid
    c.overlay_box.setChecked(True)
    for i in (0, 4):
        c.list.item(i).setSelected(True)
    qapp.processEvents()
    assert set(c.drawn) >= {"particles", "textured"} and "reference" not in c.drawn
    assert c.curve_card.title.text() == "Curves overlaid"
    c.overlay_box.setChecked(False)


def test_robustness_matrix_is_the_engines_table(qapp, window, demo_built, open_project):
    from halosaxs.app.pages.common import percent
    st = open_project(window, demo_built)
    r = window.robustness
    df = st.result.robustness
    for name in ("textured", "particles"):
        st.selection.set(name)
        sub = df[df.curve == name]
        assert r.matrix.headers()[2:] == r.matrix_variants == list(dict.fromkeys(sub.variant))
        for _i, row in sub.iterrows():
            shown = r.matrix.text_of(row.param, row.variant)
            assert shown.startswith(f"{num(row.value)}  ({percent(row.rel_change)})")
            item = r.matrix.item(r.matrix.row_of(row.param), r.matrix.headers().index(row.variant))
            assert ("within tolerance" in item.toolTip()) == bool(row.within_tol)
        first = sub.iloc[0]
        assert r.matrix.text_of(first.param, "Main fit ± s.e.") == pm(first.main, first.main_stderr)
    assert r.run_btn.text() == "Run robustness again" and r.run_btn.isEnabled()


def test_selection_is_shared_by_the_pages(qapp, window, demo_built, open_project):
    st = open_project(window, demo_built)
    assert st.selection.name == "particles"                      # the first curve until the user chooses
    window.models.list.pick("textured")                          # as a click in the Models list
    assert st.selection.name == "textured"
    assert window.curves.list.current() == window.robustness.list.current() == "textured"
    assert window.project.curves_table.current_key() == "textured"
    assert window.curves.curve_card.title.text() == "textured and its reference"
    assert window.robustness.matrix_card.title.text().startswith("Parameters of textured")
    window.project.curves_table.selectRow(window.project.curves_table.row_of("plain"))       # a click in the table
    assert st.selection.name == "plain" and window.models.list.current() == "plain"
    assert window.curves.list.current() == "plain" and window.robustness.chip.text() == "nothing to test"
    window.curves.list.pick("ref_b")
    assert window.models.cand_card.title.text() == "Candidates of ref_b"
    # a reload keeps the selection
    window.reload()
    assert window.jobs.wait_idle(60000) and window.state is not st
    assert window.state.selection.name == "ref_b" and window.models.list.current() == "ref_b"


def test_tables_copy_as_tab_separated_text(qapp, window, demo_built, open_project):
    st = open_project(window, demo_built)
    st.selection.set("textured")
    t = window.models.cand_table
    assert [a for a, _fn in t.context_actions(0, 0)] == ["Copy cell", "Copy row", "Copy table"]
    assert [a for a, _fn in t.context_actions(-1, -1)] == ["Copy table"]
    clip = QGuiApplication.clipboard()
    t.copy_table()
    lines = clip.text().split("\n")
    assert lines[0].split("\t") == t.headers() and len(lines) == 1 + t.rowCount() == 4
    assert lines[1].split("\t")[:2] == ["TS", "Teubner-Strey"] and all(len(ln.split("\t")) == t.columnCount() for ln in lines)
    t.copy_row(1)
    assert clip.text().split("\t")[0] == "SPH"
    t.copy_cell(0, 1)
    assert clip.text() == "Teubner-Strey"
    for table in window.findChildren(DataTable):                 # every table of every page copies the same way
        table.copy_table()
        assert clip.text().split("\n")[0] == "\t".join(table.headers())
    # sorting by a number column orders by value, not by text
    p = window.models.cand_table
    p.sortItems(p.headers().index("BIC"))
    assert p.keys() == ["TS", "SPH", "B0"]
    p.sortItems(p.headers().index("χ²_red"), Qt.DescendingOrder)
    assert p.keys() == ["B0", "SPH", "TS"]


def test_plots_restyle_with_the_theme(qapp, window, demo_built, open_project):
    from halosaxs.app import theme
    st = open_project(window, demo_built)
    st.selection.set("textured")
    try:
        for scheme in ("dark", "light"):
            theme.apply_theme(qapp, appearance=scheme, text_size="normal")
            qapp.processEvents()
            t = theme.TOKENS
            for plot in (window.curves.plot, window.curves.gate_plot, window.models.fit_plot, window.models.resid_plot):
                assert plot.backgroundBrush().color().name().upper() == t["plot_bg"].upper()
            pen = window.curves.gate_drawn["line"].opts["pen"]
            assert pen.color().name().upper() == t["plot_ink"].upper()          # redrawn in the scheme's ink
            assert theme.contrast(t["plot_ink"], t["plot_bg"]) >= 7 and theme.contrast(theme.pc("fit"), t["plot_bg"]) >= 3
            assert t["muted"] in window.curves.facts_label.text()
    finally:
        theme.apply_theme(qapp, appearance="light", text_size="normal")


# ----------------------------------------------------------------------------- running the engine
def test_run_goes_through_the_job_manager_and_reloads(qapp, window, demo_copy, open_project, wait_for, error_dialogs):
    from halosaxs.app.pages.project import RunDialog, missing_step
    st = open_project(window, demo_copy)
    out = st.out_dir
    (out / "descriptors.csv").unlink()
    before = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["steps"]
    fits_before = (out / "fits.json").read_bytes()
    d = RunDialog(st)
    assert [s for s, b in d.checks.items() if b.isChecked()] == ["fit", "robustness", "figures", "tables"]
    assert d.steps() == ["fit", "robustness", "figures", "tables"] and str(out) in d.findChildren(QLabel)[1].text()
    d.deleteLater()
    assert missing_step(["tables"], has_fit=False) and not missing_step(["tables"], has_fit=True)
    assert not missing_step(["fit", "tables"], has_fit=False)
    time.sleep(1.1)                                              # the manifest dates have a resolution of one second
    job = window.project.run_steps(["tables", "describe"])
    assert job is not None and job.key == ENGINE_JOB and window.jobs.running() == [ENGINE_JOB]
    seen: list[str] = []
    job.progressed.connect(lambda _i, _n, msg: seen.append(msg))
    assert window.taskbar.job is job and window.taskbar.isVisible()
    assert not window.project.run_btn.isEnabled() and "a run is in progress" in window.project.run_btn.toolTip()
    assert window.project.run_steps(["tables"]) is None          # nothing else writes there meanwhile
    assert "wait for it" in window.statusBar().currentMessage()
    assert window.export.write_tables(["csv"]) is None and not window.export.tab_btn.isEnabled()
    assert wait_for(lambda: window.jobs.idle() and not window.loading, 120)
    assert job.state == "done" and error_dialogs == []
    assert any(m.startswith("describe") for m in seen) and any(m.startswith("tables") for m in seen)   # the engine's messages
    new = window.state
    assert new is not st and new.descriptors is not None and len(new.descriptors) == 5       # read again after the run
    after = new.manifest["steps"]
    assert after["describe"]["finished"] > before["describe"]["finished"]
    assert after["tables"]["finished"] > before["tables"]["finished"] and after["fit"] == before["fit"]
    assert (out / "fits.json").read_bytes() == fits_before       # the steps not asked for were not run
    assert window.project.run_log[0] == "[describe]" and "[tables]" in window.project.run_log
    assert "[describe]" in window.project.log_view.toPlainText()
    assert window.project.run_btn.isEnabled() and window.curves.desc_table.rowCount() > 0
    assert new.stale.kind == "match"


def test_cancel_leaves_only_finished_steps(qapp, window, demo_copy, open_project, wait_for, error_dialogs):
    st = open_project(window, demo_copy)
    out = st.out_dir
    fits_before = (out / "fits.json").read_bytes()
    man_before = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["steps"]
    files_before = sorted(p.name for p in out.rglob("*") if p.is_file())
    time.sleep(1.1)
    job = window.project.run_steps(["describe", "fit", "tables"])
    assert job is not None
    assert wait_for(lambda: window.taskbar.text().startswith("fit: "), 60)       # the fit is under way
    window.taskbar.cancel()                                      # the Cancel button (Esc)
    assert wait_for(lambda: window.jobs.idle() and not window.loading, 180)
    assert job.state == "cancelled" and error_dialogs == []
    after = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["steps"]
    assert after["describe"]["finished"] > man_before["describe"]["finished"]    # finished before the cancel: kept
    assert after["fit"] == man_before["fit"] and after["tables"] == man_before["tables"]     # cancelled, never started
    assert (out / "fits.json").read_bytes() == fits_before       # the cancelled fit wrote nothing
    assert sorted(p.name for p in out.rglob("*") if p.is_file()) == files_before
    json.loads((out / "manifest.json").read_text(encoding="utf-8"))               # every file on disk is whole
    new = window.state                                           # the interface read the folder again and trusts
    assert new is not st and new.has_results and new.result_error == ""          # only what is complete there
    assert list(new.result.curves) == NAMES and new.stale.kind == "match"
    assert new.result.curves["textured"].retained == "TS" and window.models.list.chip_text("textured") == "TS"
    assert "cancelled" in window.statusBar().currentMessage() or window.taskbar.text() == "cancelled"
    assert window.project.run_btn.isEnabled()


def test_a_half_written_result_file_is_not_trusted(qapp, window, demo_copy, open_project):
    fits = demo_copy.parent / "output" / "fits.json"
    fits.write_bytes(fits.read_bytes()[:4000])                   # as a killed process would leave it
    st = open_project(window, demo_copy)
    assert st.result is None and not st.has_results and st.result_error
    assert not window.models.empty.isHidden() and "fits.json could not be read" in window.models.empty.text()
    assert any("fits.json" in t for t in window.project.notice_texts())
    assert window.curves.list.chip_text("textured") == "not fitted" and not window.export.tab_btn.isEnabled()


def test_run_robustness_from_its_page(qapp, window, demo_copy, open_project, wait_for, error_dialogs):
    """Without robustness in the results the page says 'not run' and its button runs the pipeline's step (here with
    one variant, to keep the suite short)."""
    cfg = json.loads(demo_copy.read_text(encoding="utf-8"))
    cfg["fit"]["robustness_variants"] = ["noedge"]
    demo_copy.write_text(json.dumps(cfg), encoding="utf-8")
    fits = demo_copy.parent / "output" / "fits.json"
    d = json.loads(fits.read_text(encoding="utf-8"))
    kept = d["robustness"]
    d["robustness"] = None
    fits.write_text(json.dumps(d), encoding="utf-8")
    st = open_project(window, demo_copy)
    r = window.robustness
    assert not st.has_robustness and [r.list.chip_text(n) for n in ("particles", "plain", "textured")] == ["not run", "nothing to test", "not run"]
    st.selection.set("textured")
    assert r.matrix.isHidden() and "has not been run" in r.statement.text()
    assert r.run_btn.text() == "Run robustness" and r.run_btn.objectName() == "primary" and r.run_btn.isEnabled()
    r.run_btn.click()
    assert window.jobs.running() == [ENGINE_JOB] and not r.run_btn.isEnabled()
    assert wait_for(lambda: window.jobs.idle() and not window.loading, 400)
    assert error_dialogs == [] and window.state.has_robustness
    assert [r.list.chip_text(n) for n in ("particles", "textured")] == ["robust", "robust"]
    again = window.state.result.robustness
    assert sorted(set(again.variant)) == ["noedge"] and len(again) == sum(1 for row in kept if row["variant"] == "noedge")
    assert r.matrix_variants == ["noedge"] and r.legend_label.text().startswith("noedge:")
    old = {(row["curve"], row["param"]): row["value"] for row in kept if row["variant"] == "noedge"}
    for _i, row in again.iterrows():                             # the same refit as the session's own run
        assert row.value == pytest.approx(old[(row.curve, row.param)], rel=1e-6)
    assert r.run_btn.text() == "Run robustness again"


# ----------------------------------------------------------------------------- export, compare, demo
def test_export_writes_the_files_it_lists(qapp, window, demo_copy, open_project, wait_for, error_dialogs, opened_folders):
    st = open_project(window, demo_copy)
    e = window.export
    out = st.out_dir

    def listed() -> list[str]:
        col = e.files_table.headers().index("")
        return [e.files_table.cell_text(i, 0) for i in range(e.files_table.rowCount()) if e.files_table.cell_text(i, col) == "just written"]

    def done(job) -> None:
        assert job is not None and job.key == ENGINE_JOB
        assert wait_for(lambda: window.jobs.idle() and not window.loading, 300)
        assert job.state == "done" and error_dialogs == []

    # tables, in the formats chosen
    shutil.rmtree(out / "tables")
    e.tab_formats["xlsx"].setChecked(False)
    time.sleep(1.1)
    e.tab_btn.click()
    done(window.jobs._finished[-1] if window.jobs.idle() else window.jobs.job(ENGINE_JOB))
    wrote = e.written()
    assert sorted(Path(p).name for p in wrote) == ["demo_fits.csv", "demo_fits.md", "demo_fits_model_free.csv",
                                                    "demo_fits_models.csv", "demo_fits_parameters.csv",
                                                    "demo_fits_robustness.csv"]
    assert all(Path(p).is_file() and Path(p).stat().st_size > 0 for p in wrote) and not (out / "tables" / "demo_fits.xlsx").exists()
    assert sorted(listed()) == sorted("tables/" + Path(p).name for p in wrote)
    assert "wrote 6 files" in window.statusBar().currentMessage()
    # per-curve fit files
    shutil.rmtree(out / "fits")
    done(e.write_fit_csvs())
    assert sorted(Path(p).name for p in e.written()) == sorted(f"{n}_fit.csv" for n in NAMES)
    assert all(Path(p).is_file() for p in e.written()) and sorted(listed()) == sorted(f"fits/{n}_fit.csv" for n in NAMES)
    fit = pd.read_csv(out / "fits" / "textured_fit.csv", encoding="utf-8-sig")
    f = window.state.result.curves["textured"].retained_fit
    assert np.allclose(fit["model"], f.model) and "comp_ts" in fit.columns
    size = e.files_table.text_of(str(out / "fits" / "textured_fit.csv"), "Size")
    assert size.endswith("kB") and float(size.split()[0]) == pytest.approx((out / "fits" / "textured_fit.csv").stat().st_size / 1024, abs=0.06)
    # figures: the formats, resolution and style of the page go to the engine's figures step
    for fmt, on in (("pdf", False), ("svg", False), ("png", True)):
        e.fig_formats[fmt].setChecked(on)
    e.dpi.setValue(72)
    assert e.style.currentText() == "Publication" and e.fig_btn.isEnabled()
    done(e.write_figures())
    figs = e.written()
    assert figs and all(p.endswith(".png") and Path(p).is_file() for p in figs)
    assert {Path(p).name for p in figs} >= {"Fig_curves.png", "Fig_fits.png", "Fig_fits_Iq4.png", "Fig_trends.png"}
    assert not list((out / "figures").glob("*.pdf")) and sorted(listed()) == sorted("figures/" + Path(p).name for p in figs)
    rec = window.state.manifest["steps"]["figures"]["options"]
    assert rec["formats"] == ["png"] and rec["dpi"] == 72 and rec["style"] == "Publication"
    assert window.state.stale.kind == "match"                    # an export does not make the fit look out of date
    for b in e.fig_formats.values():
        b.setChecked(False)
    assert not e.fig_btn.isEnabled() and "select at least one format" in e.fig_btn.toolTip()
    # Open folder asks the system for the output folder (recorded here, never opened)
    e.folder_btn.click()
    window.project.out_btn.click()
    assert [Path(p) for p in opened_folders] == [out, out]
    # nothing was written next to the user's data
    assert sorted(p.name for p in demo_copy.parent.iterdir()) == ["curves", "demo_project.json", "demo_samples.csv",
                                                                   "demo_series.csv", "demo_truth.csv", "output"]
    assert len(list((demo_copy.parent / "curves").iterdir())) == 5


def test_compare_shows_identical_for_a_copy(qapp, window, demo_copy, open_project, wait_for, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    st = open_project(window, demo_copy)
    e = window.export
    other = tmp_path / "stored_run"
    shutil.copytree(st.out_dir, other)
    before = sorted((p.name, p.stat().st_size) for p in other.rglob("*") if p.is_file())
    assert e.compare_with() is None and e.cmp_label.text() == "No comparison yet."      # the dialog was cancelled
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(other)))
    e.cmp_btn.click()
    assert wait_for(lambda: window.jobs.idle() and e.comparison is not None, 60)
    assert e.cmp_chip.text() == "IDENTICAL" and e.cmp_chip.property("chip") == "ok" and not e.cmp_chip.isHidden()
    lines = e.cmp_text.toPlainText().splitlines()
    assert lines == e.comparison.lines() and lines[0] == "verdict: IDENTICAL" and lines[1].startswith("curves compared: 5")
    assert str(other) in e.cmp_label.text() and str(st.out_dir) in e.cmp_label.text()
    assert sorted((p.name, p.stat().st_size) for p in other.rglob("*") if p.is_file()) == before     # nothing written
    # a changed parameter in the stored run is reported as the engine's comparison reports it
    d = json.loads((other / "fits.json").read_text(encoding="utf-8"))
    d["curves"]["textured"]["fits"]["TS"]["params"]["ts_d"]["value"] *= 1.5
    (other / "fits.json").write_text(json.dumps(d), encoding="utf-8")
    e.comparison = None
    assert e.compare_with(str(other)) is not None
    assert wait_for(lambda: window.jobs.idle() and e.comparison is not None, 60)
    assert e.cmp_chip.text() == "DIFFERENT" and e.cmp_chip.property("chip") == "warn"
    assert "textured TS ts_d" in e.cmp_text.toPlainText()
    # a folder that is no output folder is said in a sentence
    assert e.compare_with(str(tmp_path)) is None and "holds no fits.json" in e.cmp_label.text() and e.cmp_chip.isHidden()


def test_new_demo_project_is_written_by_the_engine_and_opened(qapp, window, tmp_path, wait_for, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    assert window.project.new_demo() is False                    # the folder dialog was cancelled
    folder = tmp_path / "my demo"
    folder.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(folder)))
    window.project.empty.buttons[2].click()                      # 'New demo project…' of the empty state
    assert wait_for(lambda: window.state is not None and not window.loading and window.jobs.idle(), 60)
    assert window.project_path == (folder / "demo_project.json").resolve()
    assert sorted(p.name for p in folder.iterdir()) == ["curves", "demo_project.json", "demo_samples.csv",
                                                         "demo_series.csv", "demo_truth.csv"]
    assert window.state.names == NAMES and window.project.curves_table.rowCount() == 5
    assert window.project.stale_chip.text() == "no results yet" and window.project.run_btn.isEnabled()
    # asked again for the same folder: the existing project is opened, nothing is overwritten
    stamp = (folder / "demo_project.json").stat().st_mtime_ns
    assert window.project.new_demo(str(folder)) is True
    assert wait_for(lambda: not window.loading and window.jobs.idle(), 60)
    assert (folder / "demo_project.json").stat().st_mtime_ns == stamp
    assert window.project_path == (folder / "demo_project.json").resolve() and window.state.names == NAMES
