"""Open anything, and set up the analysis on screen: what each kind of input becomes and the sentence that says so,
new projects in the workspace (never in the data folder), the unit notice, adding curves, and the editors of the
Project page (references, contrast, options, save)."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import QMimeData, QPoint, QUrl, Qt
from PySide6.QtGui import QDropEvent

from halosaxs.app import intake
from halosaxs.app.state import ProjectState

BARE = ("q_A", "I_cm", "sigma_total_cm", "dQ_A")


def write_bare(folder: Path, names: dict, columns=BARE, q_factor: float = 1.0, ext: str = ".dat", header: str = "") -> dict:
    """Write demo curves as bare columns (no column names). names: {file stem: demo curve}. Returns {stem: DataFrame}."""
    from halosaxs.demo import curves
    folder.mkdir(parents=True, exist_ok=True)
    data = curves()
    out = {}
    for stem, key in names.items():
        df = data[key][list(columns)].copy()
        df[columns[0]] = df[columns[0]] * q_factor
        if "dQ_A" in columns:
            df["dQ_A"] = df["dQ_A"] * q_factor
        with open(folder / f"{stem}{ext}", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(header)
            df.to_csv(fh, sep=" ", index=False, header=False, float_format="%.9g")
        out[stem] = df
    return out


def snapshot(folder: Path) -> list:
    """Every file under a folder with its size and modification time: the data folder must never change."""
    return sorted((p.relative_to(folder).as_posix(), p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*"))


@pytest.fixture
def data(tmp_path) -> Path:
    """A user's data folder: three bare-column curves named as a family, and things that are not curves."""
    folder = tmp_path / "beamtime" / "glass_run"
    write_bare(folder, {"glass_0": "ref_a", "glass_1": "textured", "glass_2": "particles"})
    (folder / "notes.txt").write_text("Measured on Tuesday.\nSample 2 was cloudy.\n", encoding="utf-8")
    (folder / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")
    (folder / "samples.csv").write_text("sample,composition\nglass_0,SiO2\n", encoding="utf-8")
    return folder


@pytest.fixture
def workspace(tmp_path) -> Path:
    return tmp_path / "workspace"


@pytest.fixture
def opened(qapp, wait_for):
    """opened(window, paths): open whatever it is through the window and wait until everything settled."""
    def go(window, paths, timeout: float = 120.0):
        window.open_paths([Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)])
        assert wait_for(lambda: window.jobs.idle() and not window.loading, timeout)
        qapp.processEvents()
        return window.state
    return go


def settle(qapp, window, wait_for, timeout: float = 60.0) -> None:
    qapp.processEvents()
    assert wait_for(lambda: window.jobs.idle() and not window.loading, timeout)
    qapp.processEvents()


# ----------------------------------------------------------------------------- what each input is (no window)
def test_a_project_file_and_a_json_that_is_none(tmp_path, demo_built):
    plan = intake.inspect([demo_built])
    assert plan.kind == "project" and plan.project == demo_built and plan.sentence == f"opened the project {demo_built}"
    other = tmp_path / "config.json"
    other.write_text('{"colour": "blue"}', encoding="utf-8")
    plan = intake.inspect([other])
    assert plan.kind == "not_project" and plan.project is None
    assert plan.sentence.startswith("config.json is a JSON file but not a HALO project (unknown configuration keys")
    other.write_text("[1, 2, 3]", encoding="utf-8")
    assert "not a HALO project" in intake.inspect([other]).sentence
    other.write_text("{broken", encoding="utf-8")
    assert "could not be read as JSON" in intake.inspect([other]).sentence
    assert intake.inspect([tmp_path / "missing.dat"]).kind == "nothing"


def test_an_output_folder_opens_its_project_or_the_results_alone(tmp_path, demo_built):
    out = demo_built.parent / "output"
    for given in (out, out / "fits.json", out / "manifest.json"):
        plan = intake.inspect([given])
        assert plan.kind == "project" and plan.project == demo_built, given
        assert "opened the project that wrote it, demo_project.json" in plan.sentence
    alone = tmp_path / "sent_by_mail" / "output"
    shutil.copytree(out, alone)
    plan = intake.inspect([alone])                               # the manifest's project does not write here
    assert plan.kind == "results" and plan.results == alone and "results only, the project file was not found" in plan.sentence
    assert intake.inspect([alone / "fits.json"]).kind == "results"
    st = ProjectState.load_results(alone)
    assert st.read_only and not st.editable and st.has_results and st.curves == {} and len(st.result.curves) == 5
    assert st.out_dir == alone and st.name == "HALO synthetic demo" and "results only" in st.curves_error
    assert any("results only" in n.text for n in st.notices()) and st.stale.kind == "match"
    (alone / "manifest.json").unlink()                           # fits.json alone still opens
    st = ProjectState.load_results(alone)
    assert st.has_results and st.name == "output" and st.steps_run() == []


def test_a_folder_of_mixed_files_becomes_a_project_in_the_workspace(data, workspace):
    before = snapshot(data.parent)
    plan = intake.inspect([data])
    assert plan.kind == "curves" and [f.name for f in plan.files] == ["glass_0.dat", "glass_1.dat", "glass_2.dat"]
    assert sorted(plan.skipped) == ["notes.txt", "photo.png", "samples.csv"] and plan.name == "glass_run"
    assert snapshot(data.parent) == before                       # looking writes nothing
    project = intake.create(plan, workspace)
    assert project == workspace / "glass_run" / "project.json" and project.is_file()
    cfg = json.loads(project.read_text(encoding="utf-8"))
    assert cfg["curves"] == {"dir": str(data.resolve()), "pattern": "*.dat"} and cfg["output_dir"] == "output"
    assert "new project 'glass_run' from 3 curve files" in plan.sentence and "3 other files skipped (not curves)" in plan.sentence
    assert str(workspace / "glass_run") in plan.sentence and "nothing was written next to the data" in plan.sentence
    st = ProjectState.load(project)
    assert list(st.curves) == ["glass_0", "glass_1", "glass_2"] and st.out_dir == workspace / "glass_run" / "output"
    assert all(c.positional and c.columns_text == "by position: q, I, σ, dQ" and c.n_points == 60 for c in st.curves.values())
    # the same folder again: a new folder beside the first, never an overwrite
    stamp = project.stat().st_mtime_ns
    again = intake.create(intake.inspect([data]), workspace)
    third = intake.create(intake.inspect([data]), workspace)
    assert again == workspace / "glass_run-2" / "project.json" and third == workspace / "glass_run-3" / "project.json"
    assert project.stat().st_mtime_ns == stamp
    assert snapshot(data.parent) == before                       # and still nothing in the data folder
    # a file of the curves' extension that is no curve: the project lists the files instead of the folder
    (data / "readme.dat").write_text("this is not a table\n", encoding="utf-8")
    plan = intake.inspect([data])
    assert "readme.dat" in plan.skipped and len(plan.files) == 3
    cfg = json.loads(intake.create(plan, workspace).read_text(encoding="utf-8"))
    assert cfg["curves"] == {"files": [str((data / f"glass_{i}.dat").resolve()) for i in range(3)]}


def test_selected_files_bare_two_columns_and_named_columns(tmp_path, workspace, demo_built):
    folder = tmp_path / "two"
    write_bare(folder, {"scan_a": "ref_a", "scan_b": "plain"}, columns=("q_A", "I_cm"), ext=".xy")
    named = demo_built.parent / "curves" / "textured.dat"
    before = snapshot(folder)
    plan = intake.inspect([folder / "scan_a.xy", folder / "scan_b.xy", named, demo_built.parent / "demo_samples.csv"])
    assert plan.kind == "curves" and [f.name for f in plan.files] == ["scan_a.xy", "scan_b.xy", "textured.dat"]
    assert plan.skipped == ["demo_samples.csv"] and plan.name == "curves"        # files of two folders, no common start
    project = intake.create(plan, workspace)
    cfg = json.loads(project.read_text(encoding="utf-8"))
    assert cfg["curves"] == {"files": [str(f.resolve()) for f in plan.files]}
    st = ProjectState.load(project)
    assert st.curves["scan_a"].columns_text == "by position: q, I" and not st.curves["scan_a"].has_sigma
    assert st.curves["textured"].columns_text == "q_A, I_cm, sigma_total_cm, dQ_A" and st.curves["textured"].has_dq
    assert [n.text for n in st.notices() if "no σ column" in n.text] and snapshot(folder) == before
    # files of one folder with a common start are named after it; one file after itself
    assert intake.inspect([folder / "scan_a.xy", folder / "scan_b.xy"]).name == "scan"
    assert intake.inspect([folder / "scan_a.xy"]).name == "scan_a"
    # two files with the same name: the second is left out and counted (the engine needs unique names)
    (tmp_path / "dup").mkdir()
    shutil.copy(folder / "scan_a.xy", tmp_path / "dup" / "scan_a.xy")
    plan = intake.inspect([folder / "scan_a.xy", tmp_path / "dup" / "scan_a.xy", folder / "scan_b.xy"])
    assert len(plan.files) == 2 and plan.duplicates == ["scan_a.xy"]
    assert "1 file left out (same name as another curve)" in (intake.create(plan, workspace), plan.sentence)[1]
    # nothing readable
    (tmp_path / "prose.txt").write_text("hello\n", encoding="utf-8")
    assert intake.inspect([tmp_path / "prose.txt"]).sentence.startswith("prose.txt is not a curve HALO can read")


def _holder(folder: Path, n: int = 3) -> Path:
    """A raw holder folder: detector frames, each with the instrument's own 1D curve next to it."""
    from halosaxs.demo import curves
    folder.mkdir(parents=True)
    df = curves()["ref_a"]
    for i in range(n):
        (folder / f"frame_{i:03d}.edf").write_bytes(b"{\nHeaderID = EH:000001:000000:000000 ;\n}\n" + bytes(64))
        with open(folder / f"frame_{i:03d}.dat", "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# HeaderID = EH:000001:000000:000000\n# Detector = Eiger\nq(A-1)  I(q)  Sig(q)\n")
            df[["q_A", "I_cm", "sigma_total_cm"]].to_csv(fh, sep=" ", index=False, header=False, float_format="%.9g")
    return folder


def test_a_folder_of_frames_is_a_raw_frame_folder_whatever_lies_next_to_them(tmp_path, workspace):
    holder = _holder(tmp_path / "raw" / "holder_A")
    before = snapshot(holder)
    plan = intake.inspect([holder])
    assert plan.kind == "frames" and plan.n_frames == 3 and len(plan.files) == 3 and plan.frame_roots == [holder]
    assert plan.sentence == "holder_A: 3 detector frames with 3 instrument-reduced curves"
    project = intake.create(plan, workspace)
    cfg = json.loads(project.read_text(encoding="utf-8"))
    assert cfg["frames_roots"] == [str(holder.resolve())] and "curves" not in cfg
    assert "new raw-frame project 'holder_A' for 3 detector frames" in plan.sentence and "inventory step comes first" in plan.sentence
    # the other reading, asked for explicitly: the instrument's curves as they are
    plan = intake.inspect([holder])
    project = intake.create(plan, workspace, as_curves=True)
    cfg = json.loads(project.read_text(encoding="utf-8"))
    assert cfg["curves"] == {"dir": str(holder.resolve()), "pattern": "*.dat"} and "frames_roots" not in cfg
    assert "the 3 detector frames beside them were not reduced" in plan.sentence
    st = ProjectState.load(project)
    assert len(st.curves) == 3 and all(c.has_sigma and c.n_points == 60 for c in st.curves.values())
    # one instrument curve alone is a curve
    plan = intake.inspect([holder / "frame_001.dat"])
    assert plan.kind == "curves" and [f.name for f in plan.files] == ["frame_001.dat"]
    # several holder folders together: one project
    other = _holder(tmp_path / "raw" / "holder_B", n=2)
    plan = intake.inspect([holder, other])
    assert plan.kind == "frames" and plan.n_frames == 5 and plan.frame_roots == [holder, other] and plan.name == "raw"
    assert plan.sentence == "2 folders: 5 detector frames with 3 instrument-reduced curves"     # frame_000..: same names
    cfg = json.loads(intake.create(plan, workspace).read_text(encoding="utf-8"))
    assert cfg["frames_roots"] == [str(holder.resolve()), str(other.resolve())]
    # frames without curves, and frames below the folder given
    bare = tmp_path / "raw2" / "session" / "day1"
    bare.mkdir(parents=True)
    (bare / "a.edf").write_bytes(bytes(32))
    plan = intake.inspect([tmp_path / "raw2" / "session"])
    assert plan.kind == "frames" and plan.n_frames == 1 and plan.files == [] and plan.sentence == "session: 1 detector frame"
    assert snapshot(holder) == before


def test_workspace_folder_comes_from_the_settings(tmp_path, monkeypatch, qapp):
    from halosaxs.app.settings import settings
    from halosaxs.app.settings_dialog import SettingsDialog, workspace_dir
    assert workspace_dir() == tmp_path / "workspace"             # the test fixture's HALO_WORKSPACE_DIR
    monkeypatch.delenv("HALO_WORKSPACE_DIR")
    assert workspace_dir().name == "HALO"                        # Documents/HALO by default
    d = SettingsDialog()
    assert d.workspace.text() == "" and d.workspace.placeholderText() == str(workspace_dir())
    d.workspace.setText(str(tmp_path / "my projects"))
    d.accept()
    assert workspace_dir() == tmp_path / "my projects" and settings().value("workspace_dir") == str(tmp_path / "my projects")
    d.deleteLater()


# ----------------------------------------------------------------------------- through the window
def test_open_a_folder_of_curves_shows_what_was_understood(qapp, window, data, workspace, opened, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    before = snapshot(data.parent)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(data)))
    window.open_folder_action.trigger()                          # File > Open folder…
    assert _wait(window, qapp)
    st = window.state
    assert window.project_path == (workspace / "glass_run" / "project.json").resolve() and st.ok and st.editable
    assert window.crumb.text() == "glass_run ▸ project.json" and not window.crumb.dirty()
    p = window.project
    sentence = "new project 'glass_run' from 3 curve files"
    assert sentence in window.statusBar().currentMessage() and sentence in p.intake_label.text() and not p.intake_label.isHidden()
    assert p.curves_table.keys() == ["glass_0", "glass_1", "glass_2"]
    for name in p.curves_table.keys():
        assert p.curves_table.text_of(name, "Columns read") == "by position: q, I, σ, dQ"
        assert p.curves_table.text_of(name, "Points") == "60" and p.curves_table.text_of(name, "q range (Å⁻¹)") == "0.0026 – 0.7"
        assert p.curves_table.text_of(name, "σ") == "yes" and p.curves_table.text_of(name, "dQ") == "yes"
        assert p.curves_table.text_of(name, "Dropped") == "0" and p.curves_table.text_of(name, "Reference") == "none"
    assert p.fields["units"].text().startswith("q taken as Å⁻¹ (as written in the files) · I taken as cm⁻¹")
    assert str(data) in p.fields["curves"].text() and "*.dat" in p.fields["curves"].text()
    # the one next thing to do, and running without references is allowed
    assert not p.next_row.isHidden() and p.next_label.text().startswith("Choose a reference for each curve")
    assert "or run without" in p.next_label.text() and p.run_btn.isEnabled() and p.run_btn.text() == "Run…"
    assert any("no reference for glass_0, glass_1, glass_2: structures are offered and flagged" in t for t in p.notice_texts())
    assert not any("nm⁻¹" in t for t in p.notice_texts())
    assert window.curves.list.names() == ["glass_0", "glass_1", "glass_2"] and not window.models.empty.isHidden()
    assert snapshot(data.parent) == before
    assert sorted(x.name for x in (workspace / "glass_run").iterdir()) == ["project.json"]
    from halosaxs.app.settings import recent_projects
    assert recent_projects()[0] == str(window.project_path)


def _wait(window, qapp, timeout: float = 120.0) -> bool:
    import time
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        qapp.processEvents()
        if window.jobs.idle() and not window.loading:
            qapp.processEvents()
            if window.jobs.idle() and not window.loading:
                return True
        time.sleep(0.005)
    return False


def test_q_in_inverse_nanometres_is_noticed_and_fixed_in_one_click(qapp, window, tmp_path, workspace, opened):
    folder = tmp_path / "nm data"
    truth = write_bare(folder, {"s_0": "ref_a", "s_1": "textured"}, q_factor=10.0)     # the same curves written in 1/nm
    before = snapshot(folder)
    st = opened(window, folder)
    p = window.project
    assert st.looks_like_nm() and st.q_unit is None
    notice = [t for t in p.notice_texts() if "look like nm⁻¹" in t]
    assert len(notice) == 1 and "This is a guess" in notice[0] and "nothing was converted" in notice[0]
    assert "q_max above 3 or q_min above 0.02" in notice[0] and list(p.notice_buttons) == ["q is in nm⁻¹"]
    q_as_read = np.array(st.curves["s_1"].curve.q, float)
    assert np.allclose(q_as_read, truth["s_1"]["q_A"].to_numpy(), rtol=1e-8) and q_as_read.max() > 3      # nothing converted
    assert p.curves_table.text_of("s_1", "q range (Å⁻¹)") == "0.026 – 7"
    p.notice_buttons["q is in nm⁻¹"].click()
    assert _wait(window, qapp)
    st = window.state
    q_fixed = np.array(st.curves["s_1"].curve.q, float)
    assert np.allclose(q_as_read / q_fixed, 10.0, rtol=1e-12, atol=0)          # exactly a factor 10, every point
    assert np.allclose(np.array(st.curves["s_1"].curve.metadata["dq"]) * 10, truth["s_1"]["dQ_A"], rtol=1e-8)
    assert st.q_unit == "1/nm" and st.dirty and window.crumb.dirty() and not st.looks_like_nm()
    assert p.curves_table.text_of("s_1", "q range (Å⁻¹)") == "0.0026 – 0.7"
    assert p.fields["units"].text().startswith("q declared in nm⁻¹ and divided by 10")
    assert "curves" in json.loads(window.project_path.read_text(encoding="utf-8")) and \
        "q_unit" not in json.loads(window.project_path.read_text(encoding="utf-8"))["curves"]     # not saved yet
    window.save_action.trigger()                                 # Ctrl+S
    assert json.loads(window.project_path.read_text(encoding="utf-8"))["curves"]["q_unit"] == "1/nm"
    assert not window.state.dirty and not window.crumb.dirty()
    assert np.allclose(ProjectState.load(window.project_path).curves["s_1"].curve.q, q_fixed, rtol=0, atol=0)
    # and the way back, as offered
    assert list(p.notice_buttons) == ["q is in Å⁻¹"]
    p.notice_buttons["q is in Å⁻¹"].click()
    assert _wait(window, qapp)
    assert window.state.q_unit is None and np.allclose(window.state.curves["s_1"].curve.q, q_as_read, rtol=0, atol=0)
    assert list(p.notice_buttons) == ["q is in nm⁻¹"] and snapshot(folder) == before


def _drop(window, paths) -> None:
    md = QMimeData()
    md.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
    ev = QDropEvent(QPoint(300, 300), Qt.CopyAction, md, Qt.LeftButton, Qt.NoModifier)
    window.dropEvent(ev)


def test_dropped_files_open_and_more_dropped_files_can_join(qapp, window, data, tmp_path, workspace):
    more = tmp_path / "later"
    write_bare(more, {"glass_3": "plain", "glass_4": "ref_b", "glass_0": "ref_a"})
    before = snapshot(data.parent), snapshot(more)
    _drop(window, [data / "glass_0.dat", data / "glass_1.dat", data / "notes.txt"])       # the real drop event
    assert _wait(window, qapp)
    st = window.state
    assert window.project_path == (workspace / "glass" / "project.json").resolve()       # named from the common start
    assert list(st.curves) == ["glass_0", "glass_1"] and "1 other file skipped (not curves)" in window.last_sentence
    assert st.config.curves == {"files": [str((data / "glass_0.dat").resolve()), str((data / "glass_1.dat").resolve())]}
    # more curves dropped on the open project: asked in the bar, not in a dialog
    _drop(window, [more / "glass_3.dat", more / "glass_4.dat", more / "glass_0.dat"])
    assert _wait(window, qapp)
    assert window.confirm.text() == "Add these 3 curves to the open project 'glass'?" and not window.confirm.isHidden()
    assert [b.text() for b in window.confirm.buttons] == ["Add to this project", "New project", "Cancel"]
    assert list(window.state.curves) == ["glass_0", "glass_1"]   # nothing happened yet
    assert window.confirm.choose("Add to this project") and window.confirm.isHidden()
    assert _wait(window, qapp)
    st = window.state
    assert list(st.curves) == ["glass_0", "glass_1", "glass_3", "glass_4"]       # glass_0 is already there: left out
    assert "added 2 curves to 'glass' (not saved yet); 1 left out" in window.last_sentence
    assert st.dirty and window.crumb.dirty() and window.project.curves_table.rowCount() == 4
    assert st.config.curves["files"][2:] == [str((more / "glass_3.dat").resolve()), str((more / "glass_4.dat").resolve())]
    window.save_action.trigger()
    assert len(json.loads(window.project_path.read_text(encoding="utf-8"))["curves"]["files"]) == 4
    # the same question answered "New project", and "Cancel"
    _drop(window, [more / "glass_3.dat"])
    assert _wait(window, qapp)
    assert window.confirm.text() == "Add this curve to the open project 'glass'?"
    assert window.confirm.choose("Cancel") and window.project_path.parent.name == "glass"
    _drop(window, [more / "glass_3.dat", more / "glass_4.dat"])
    assert _wait(window, qapp)
    assert window.confirm.choose("New project")
    assert _wait(window, qapp)
    assert window.project_path == (workspace / "glass-2" / "project.json").resolve() and len(window.state.curves) == 2
    # removing a curve from the project never touches its file
    st = window.state
    window.project.curves_table.select_key("glass_4")
    assert window.project.remove_btn.isEnabled()
    window.project.remove_btn.click()
    assert _wait(window, qapp)
    assert list(window.state.curves) == ["glass_3"] and (more / "glass_4.dat").is_file() and window.state.dirty
    assert window.state.config.curves["files"] == [str((more / "glass_3.dat").resolve())]
    assert (snapshot(data.parent), snapshot(more)) == before


def test_removing_a_curve_found_by_folder_and_pattern(qapp, window, data, workspace, opened):
    st = opened(window, data)
    assert st.config.curves == {"dir": str(data.resolve()), "pattern": "*.dat"}
    assert window.project.remove_selected(["glass_1"]) == 1
    assert _wait(window, qapp)
    assert list(window.state.curves) == ["glass_0", "glass_2"]
    assert window.state.config.curves["exclude_regex"] == r"^(?:glass_1\.dat)$" and (data / "glass_1.dat").is_file()
    window.save_action.trigger()
    assert list(ProjectState.load(window.project_path).curves) == ["glass_0", "glass_2"]


def test_results_json_and_frames_through_the_window(qapp, window, tmp_path, demo_built, workspace, opened):
    out = demo_built.parent / "output"
    # an output folder: the project that wrote it
    st = opened(window, out)
    assert window.project_path == demo_built.resolve() and st.editable and len(st.curves) == 5
    assert "opened the project that wrote it" in window.project.intake_label.text()
    # results on their own: read-only, and the pages that need the inputs say why they are empty
    alone = tmp_path / "mailed" / "output"
    shutil.copytree(out, alone)
    before = snapshot(alone)
    st = opened(window, alone / "fits.json")
    assert st.read_only and window.project_path == (alone / "fits.json").resolve() and window.results_dir == alone.resolve()
    assert "results only, the project file was not found" in window.statusBar().currentMessage()
    p = window.project
    assert "(results only)" in p.fields["file"].text() and p.curves_table.rowCount() == 0
    assert not p.run_btn.isEnabled() and "results only" in p.run_btn.toolTip() and not p.rule_btn.isEnabled()
    assert any("results only" in t for t in p.notice_texts()) and not window.save_as_action.isEnabled()
    assert not window.curves.empty.isHidden() and "results only: the project file was not found" in window.curves.empty.text()
    assert window.models.empty.isHidden() and window.models.list.chip_text("textured") == "TS"
    assert window.robustness.list.chip_text("particles") == "robust"
    assert not window.export.tab_btn.isEnabled() and "results only" in window.export.tab_btn.toolTip() and window.export.cmp_btn.isEnabled()
    assert p.options_table.rowCount() > 20 and p.options.reset_buttons() == []            # shown, not editable
    window.reload()
    assert _wait(window, qapp) and window.state.read_only and snapshot(alone) == before
    # a JSON that is no project: one plain sentence, the open project stays
    other = tmp_path / "config.json"
    other.write_text('{"colour": "blue"}', encoding="utf-8")
    opened(window, other)
    assert "config.json is a JSON file but not a HALO project" in window.statusBar().currentMessage()
    assert window.project_path == (alone / "fits.json").resolve()
    # a holder folder: frames, with both readings offered
    holder = _holder(tmp_path / "raw" / "holder_A")
    hb = snapshot(holder)
    window.open_paths([holder])
    assert _wait(window, qapp)
    assert window.confirm.text().startswith("holder_A: 3 detector frames with 3 instrument-reduced curves.")
    assert [b.text() for b in window.confirm.buttons] == ["Reduce the frames (recommended)",
                                                         "Open the instrument's 1D curves as they are", "Cancel"]
    assert window.confirm.choose("Reduce the frames (recommended)")
    assert _wait(window, qapp)
    st = window.state
    assert st.is_frames and st.config.frames_roots == [str(holder.resolve())] and st.curves == {}
    assert window.project_path == (workspace / "holder_A" / "project.json").resolve()
    assert not p.frames_card.isHidden() and "Not inventoried yet" in p.frames_note.text()
    assert p.next_label.text().startswith("Raw-frame project: Run… the inventory step first")
    assert p.run_btn.isEnabled() and st.run_steps()[:2] == ("inventory", "reduce")
    from halosaxs.app.pages.project import RunDialog
    d = RunDialog(st)
    assert list(d.checks)[:2] == ["inventory", "reduce"] and d.steps() == ["inventory"]
    d.deleteLater()
    window.open_paths([holder])
    assert _wait(window, qapp)
    assert window.confirm.choose("Open the instrument's 1D curves as they are")
    assert _wait(window, qapp)
    assert len(window.state.curves) == 3 and not window.state.is_frames and p.frames_card.isHidden()
    assert "the 3 detector frames beside them were not reduced" in p.intake_label.text() and snapshot(holder) == hb


def test_frames_table_takes_plain_rows(qapp):
    from halosaxs.app.pages.frames_table import FramesTable, from_inventory
    rows = [{"file": "a_001.edf", "role": "sample", "sample": "glass", "spot": 1, "configuration": "SAXS", "distance_m": 2.5,
             "exposure_s": 600, "date": "2026-11-02"},
            {"file": "a_002.edf", "role": "", "sample": "", "configuration": "SAXS", "distance_m": 2.5, "exposure_s": 60},
            {"file": "a_003.edf", "role": "empty", "sample": "capillary", "configuration": "WAXS", "distance_m": 0.3}]
    t = FramesTable()
    t.set_rows(rows, editable_roles=True)
    assert t.table.headers() == ["File", "Role", "Sample", "Spot", "Configuration", "Distance (m)", "Exposure (s)", "Date"]
    assert t.table.rowCount() == 3 and t.count.text() == "3 frames, 1 unclassified"
    assert t.table.text_of("a_002.edf", "Role") == "unclassified" and t.table.text_of("a_001.edf", "Distance (m)") == "2.5"
    t.only_box.setChecked(True)
    assert t.table.keys() == ["a_002.edf"]
    said = []
    t.role_changed.connect(lambda f, r: said.append((f, r)))
    t.table.edit_cell("a_002.edf", "Role", "Dark")               # typed in the Role column
    qapp.processEvents()
    assert said == [("a_002.edf", "dark")] and t.edits == {"a_002.edf": "dark"} and t.table.rowCount() == 0
    t.only_box.setChecked(False)
    assert t.table.text_of("a_002.edf", "Role") == "dark" and t.count.text() == "3 frames"
    t.table.edit_cell("a_003.edf", "Role", "banana")
    qapp.processEvents()
    assert "is not a role" in t.message.text() and t.table.text_of("a_003.edf", "Role") == "empty" and len(said) == 1
    t.set_rows(pd.DataFrame(rows))                               # a DataFrame, read-only roles
    assert t.table.rowCount() == 3 and t.edits == {}
    inv = pd.DataFrame([{"rel": "s1/x.edf", "name": "x", "role": "sample", "configuration": "c1", "distance_m": 1.0,
                         "exposure_s": 10.0, "date": "2026-01-01"}])
    assert from_inventory(inv) == [{"file": "s1/x.edf", "role": "sample", "sample": "x", "spot": "", "configuration": "c1",
                                    "distance_m": 1.0, "exposure_s": 10.0, "date": "2026-01-01"}]
    t.deleteLater()


# ----------------------------------------------------------------------------- setting up the analysis on screen
def test_references_by_row_by_selection_by_mark_and_by_rule(qapp, window, tmp_path, workspace, opened):
    from halosaxs.core import pipeline
    folder = tmp_path / "families"
    write_bare(folder, {"glass_0": "ref_a", "glass_1": "textured", "glass_2": "particles", "melt_0": "ref_b",
                        "melt_1": "plain", "odd": "plain"})
    st = opened(window, folder)
    p = window.project
    names = list(st.curves)
    assert names == ["glass_0", "glass_1", "glass_2", "melt_0", "melt_1", "odd"]

    def shown() -> dict:
        return {n: (None if p.curves_table.text_of(n, "Reference") == "none" else p.curves_table.text_of(n, "Reference")) for n in names}

    # by row: the choice in the Reference column
    combo = p.ref_combos["glass_1"]
    assert [combo.itemText(i) for i in range(combo.count())] == ["none", "glass_0", "glass_2", "melt_0", "melt_1", "odd"]
    combo.setCurrentIndex(combo.findText("glass_0"))
    combo.activated.emit(combo.currentIndex())
    assert _wait(window, qapp)
    assert shown()["glass_1"] == "glass_0" and window.state.dirty and window.crumb.dirty()
    assert p.curves_table.text_of("glass_0", "Reference of") == "1 curve"
    assert window.state.config.fit["references"]["explicit"] == {"glass_1": "glass_0"}
    # several rows selected, then Set reference…
    p.curves_table.select_keys(["melt_1", "odd"])
    assert p.selected() == ["melt_1", "odd"] and p.ref_btn.isEnabled()
    [a for a in p.ref_menu.actions() if a.text() == "melt_0"][0].trigger()
    assert _wait(window, qapp)
    assert shown()["melt_1"] == shown()["odd"] == "melt_0" and p.selected() == ["melt_1", "odd"]       # selection kept
    [a for a in p.ref_menu.actions() if a.text() == "none"][0].trigger()
    assert _wait(window, qapp)
    assert shown()["melt_1"] is None and shown()["odd"] is None
    # Mark as reference: the reference of every curve that has none
    p.curves_table.select_key("melt_0")
    assert p.mark_btn.isEnabled()
    p.mark_btn.click()
    assert _wait(window, qapp)
    assert shown() == {"glass_0": None, "glass_1": "glass_0", "glass_2": "melt_0", "melt_0": None, "melt_1": "melt_0", "odd": "melt_0"}
    assert pipeline.references_for(window.state.config, names, lambda _m: None) == shown()     # what the engine reads
    # the rule panel: live preview by the engine, a suggestion from the names, nothing applied by itself
    p.rule_btn.click()
    r = p.rule_panel
    assert p.tabs.currentWidget() is r and r.preview.rowCount() == 0 and not r.apply_btn.isEnabled()
    r.pattern.setText("^(glass")
    assert "not a regular expression" in r.message.text() and not r.apply_btn.isEnabled()
    r.pattern.setText(r"^glass_\d$")
    r.replace.setText("glass_0")
    assert r.preview.keys() == names and r.preview.text_of("glass_2", "Reference it would get") == "glass_0"
    assert r.preview.text_of("glass_0", "Reference it would get") == "none" and "itself" in r.preview.text_of("glass_0", "Why none")
    assert r.preview.text_of("odd", "Why none") == "not matched by the pattern"
    assert r.message.text().startswith("Preview: 2 of 6 curves would get a reference") and shown()["glass_2"] == "melt_0"
    r.replace.setText("ghost")
    assert "is not among the curves" in r.preview.text_of("glass_1", "Why none") and not r.apply_btn.isEnabled()
    before = dict(shown())
    r.suggest_btn.click()
    assert (r.pattern.text(), r.replace.text()) == (r"^(?P<stem>.*?)\d+$", r"\g<stem>0")
    assert "Suggested: 2 families of names ending in a number" in r.message.text() and "ending in 0 would be the reference" in r.message.text()
    assert shown() == before and r.apply_btn.isEnabled()         # a suggestion: nothing changed
    expected = {"glass_0": None, "glass_1": "glass_0", "glass_2": "glass_0", "melt_0": None, "melt_1": "melt_0", "odd": None}
    assert {n: r.mapping.get(n) for n in names} == expected
    r.apply_btn.click()
    assert _wait(window, qapp)
    refs = window.state.config.fit["references"]
    assert refs["pattern"] == r"^(?P<stem>.*?)\d+$" and refs["replace"] == r"\g<stem>0" and refs["explicit"] == {"odd": "melt_0"}
    expected["odd"] = "melt_0"                                   # the explicit choice the rule does not cover stays
    assert shown() == expected
    # saved, and read back by the engine exactly as shown
    window.save_action.trigger()
    cfg = pipeline.ProjectConfig.load(str(window.project_path))
    assert pipeline.references_for(cfg, names, lambda _m: None) == expected and not window.crumb.dirty()
    assert {n: c.reference for n, c in ProjectState.load(window.project_path).curves.items()} == expected
    assert not any("1 reference curve" in t for t in p.notice_texts())          # two references: the null is measurable
    # names without an obvious rule
    r.clear_btn.click()
    assert _wait(window, qapp)
    assert "pattern" not in window.state.config.fit["references"] and shown()["glass_2"] is None
    window.save_action.trigger()
    opened(window, write_and_return(tmp_path / "plain names", {"alpha": "ref_a", "beta": "plain"}))
    assert window.confirm.choose("New project") and _wait(window, qapp)       # asked, since a project is open
    st2 = window.state
    assert list(st2.curves) == ["alpha", "beta"]
    assert st2.suggest_rule() is None
    assert window.project.rule_panel.suggest() is False and "No obvious rule" in window.project.rule_panel.message.text()


def write_and_return(folder: Path, names: dict) -> Path:
    write_bare(folder, names)
    return folder


def test_contrast_typed_and_computed_by_the_engine(qapp, window, data, workspace, opened):
    from halosaxs.core import contrast as ct, pipeline
    st = opened(window, data)
    p = window.project
    header = "Contrast (10¹⁰ cm⁻²)"
    assert all(p.curves_table.text_of(n, header) == "" for n in st.curves) and st.resolved("samples_table") is None
    # typed in the cell
    p.curves_table.edit_cell("glass_2", header, "8.5")
    assert _wait(window, qapp)
    assert window.state.curves["glass_2"].contrast == 8.5 and p.curves_table.text_of("glass_2", header) == "8.5"
    assert window.state.dirty and window.state.contrast_edits == {"glass_2": 8.5}
    p.curves_table.edit_cell("glass_1", header, "twelve")        # not a number: said, nothing changed
    assert _wait(window, qapp)
    assert "is not a number" in window.statusBar().currentMessage() and window.state.curves["glass_1"].contrast is None
    assert p.curves_table.text_of("glass_1", header) == ""
    # computed: the engine's functions, shown with the SLDs and the ceiling
    p.curves_table.select_keys(["glass_0", "glass_1"])
    p._selection_moved()
    p.contrast_btn.click()
    c = p.contrast_panel
    assert p.tabs.currentWidget() is c and not c.use_btn.isEnabled() and c.table.rowCount() == 0
    phase, rho_p, sample, rho_s = "BiPO4", 6.32, "60(SiO2)20(Na2O)10(B2O3)5(Bi2O3)5(P2O5)", 2.71
    c.phase.setText(phase)
    c.phase_density.setText(str(rho_p))
    c.sample.setText(sample)
    c.sample_density.setText(str(rho_s))
    from halosaxs.app.pages.common import num
    want = ct.phase_contrast_1e10cm2(phase, rho_p, sample, rho_s)
    assert c.values["contrast"] == want and c.values["sld_phase"] == ct.sld_1e10cm2(phase, rho_p)
    assert c.values["sld_sample"] == ct.sld_1e10cm2(sample, rho_s)
    assert c.values["ceiling"] == ct.stoichiometric_ceiling(phase, rho_p, sample, rho_s) and 0 < c.values["ceiling"] < 1
    assert c.table.text_of("Contrast Δρ = SLD(phase) − SLD(sample)", "Value") == num(want)
    assert c.table.text_of("SLD of the phase", "Unit") == "10¹⁰ cm⁻²" and c.table.rowCount() == 4
    assert "glass_0, glass_1" in c.message.text() and c.use_btn.isEnabled()
    c.phase.setText("Bi(PO4")                                    # a formula the engine cannot read: one calm line
    assert c.values == {} and c.message.text().startswith("Not computed: a formula or a density could not be read")
    assert not c.use_btn.isEnabled() and c.table.rowCount() == 0
    c.phase.setText(phase)
    c.use_btn.click()
    assert _wait(window, qapp)
    st = window.state
    assert st.curves["glass_0"].contrast == st.curves["glass_1"].contrast == want and st.curves["glass_2"].contrast == 8.5
    # saved the way the engine reads it: a samples table in the workspace and fit.contrast
    window.save_action.trigger()
    table = workspace / "glass_run" / "samples.csv"
    assert table.is_file() and sorted(x.name for x in table.parent.iterdir()) == ["project.json", "samples.csv"]
    cfg = pipeline.ProjectConfig.load(str(window.project_path))
    assert cfg.samples_table == "samples.csv" and cfg.fit["contrast"] == {"column": "contrast_1e10cm2"}
    read = pipeline.contrasts_for(cfg, list(st.curves), lambda _m: None)
    assert read["glass_0"]["contrast"] == pytest.approx(want, rel=1e-12) and read["glass_2"]["contrast"] == 8.5
    again = ProjectState.load(window.project_path)
    assert again.curves["glass_1"].contrast == pytest.approx(want, rel=1e-12) and not window.state.dirty
    # cleared again
    p.curves_table.edit_cell("glass_2", header, "")
    assert _wait(window, qapp)
    window.save_action.trigger()
    assert ProjectState.load(window.project_path).curves["glass_2"].contrast is None
    assert not list(data.glob("*samples*.csv")) or [x.name for x in data.glob("*samples*.csv")] == ["samples.csv"]   # the user's own file only


def test_options_are_edited_validated_reset_and_saved(qapp, window, data, workspace, opened):
    from halosaxs.core.fit_workflow import WorkflowOptions
    st = opened(window, data)
    p = window.project
    ed, t = p.options, p.options_table
    defaults = WorkflowOptions().to_dict()
    assert t.keys() == list(defaults) and t.headers() == ["Option", "Value", "Default", "", "Meaning"]
    assert t.text_of("gate_window", "Meaning") == "q window of the gate (1/Å)"         # the method document's wording
    assert t.text_of("dbic_min", "Meaning").endswith("Guide: Do not lower.")
    assert "Do not raise the cap" in t.text_of("oz_xi_bounds", "Meaning") and "Do not lower to sharpen ΔBIC" in t.text_of("floor", "Meaning")
    assert ed.reset_buttons() == [] and not ed.reset_all.isEnabled() and ed.note.text().startswith("Every option is at its default")
    assert all(b.isChecked() for b in ed.family_boxes.values()) and all(b.isChecked() for b in ed.variant_boxes.values())

    def typed(key, text):
        t.edit_cell(key, "Value", text)
        assert _wait(window, qapp)

    typed("prescreen", "3")
    typed("gate_window", "[0.008, 0.09]")
    typed("second_population", "false")
    typed("highq", "[flat]")
    typed("unreferenced", "skip")
    o = window.state.options
    assert (o.prescreen, o.gate_window, o.second_population, o.highq, o.unreferenced) == (3, (0.008, 0.09), False, ("flat",), "skip")
    assert window.state.config.fit["options"] == {"prescreen": 3, "gate_window": [0.008, 0.09], "second_population": False,
                                                   "highq": ["flat"], "unreferenced": "skip"}
    assert t.text_of("prescreen", "Default") == "10" and "the default is 10" in t.item(t.row_of("prescreen"), 1).toolTip()
    t.select_key("gate_span")
    assert ed.meaning.text() == "gate_span: Minimum span of the excess run (factor in q); also used for visibility"
    assert ed.reset_buttons() == ["highq", "gate_window", "unreferenced", "second_population", "prescreen"]
    assert window.crumb.dirty() and "5 options differ from the defaults" in ed.note.text()
    # refused values: said under the table, nothing changes
    for key, text, why in (("floor", "abc", "a number is expected"), ("gate_window", "[0.1, 0.006]", "lower limit must be below"),
                           ("gate_window", "0.01", "2 numbers are expected"), ("smear", "maybe", "true or false is expected"),
                           ("gate", "sometimes", "one of reference, none is expected"),
                           ("families", "[sphere, cube]", "unknown model famil")):
        was = t.text_of(key, "Value")
        typed(key, text)
        assert why in ed.error.text() and not ed.error.isHidden() and t.text_of(key, "Value") == was, key
    assert window.state.options.floor == 0.03 and window.state.options.gate_window == (0.008, 0.09)
    typed("floor", "0.05")
    assert ed.error.isHidden() and window.state.options.floor == 0.05
    # families and robustness variants as checkboxes
    for fam in ("sphere", "sphere_py", "debye", "unified"):
        ed.family_boxes[fam].click()
    assert _wait(window, qapp)
    assert window.state.options.families == ("teubner_strey",) and t.text_of("families", "Value") == "[teubner_strey]"
    ed.family_boxes["teubner_strey"].click()                     # none left: refused
    assert _wait(window, qapp)
    assert "at least one model family" in ed.error.text() and window.state.options.families == ("teubner_strey",)
    assert ed.family_boxes["teubner_strey"].isChecked()
    ed.variant_boxes["offset"].click()
    ed.variant_boxes["stat"].click()
    assert _wait(window, qapp)
    assert window.state.config.fit["robustness_variants"] == ["qmax", "noedge", "nosmear"]
    # saved, and read back identically (by the engine and by the page)
    rows = window.state.option_rows()
    window.save_action.trigger()
    saved = json.loads(window.project_path.read_text(encoding="utf-8"))["fit"]
    assert WorkflowOptions.from_dict(saved["options"]).to_dict() == window.state.options.to_dict()
    assert saved["robustness_variants"] == ["qmax", "noedge", "nosmear"]
    window.reload()
    assert _wait(window, qapp)
    assert window.state.option_rows() == rows and not window.state.dirty
    assert [k for k, _v, _d, differs in rows if differs] == ["floor", "highq", "gate_window", "unreferenced", "families",
                                                              "second_population", "prescreen"]
    assert not ed.variant_boxes["stat"].isChecked() and ed.variant_boxes["qmax"].isChecked()
    # reset one, then all
    ed.table.cellWidget(t.row_of("floor"), 3).click()
    assert _wait(window, qapp)
    assert window.state.options.floor == 0.03 and "floor" not in window.state.config.fit["options"] and "floor" not in ed.reset_buttons()
    ed.reset_all.click()
    assert _wait(window, qapp)
    assert window.state.options.to_dict() == defaults and window.state.config.fit["options"] == {} and ed.reset_buttons() == []
    assert window.state.dirty


def test_unsaved_mark_save_reload_and_save_as(qapp, window, data, workspace, opened, tmp_path, monkeypatch):
    from PySide6.QtGui import QKeySequence
    from PySide6.QtWidgets import QFileDialog
    st = opened(window, data)
    p = window.project
    assert window.save_action.shortcut() == QKeySequence(QKeySequence.Save) and not window.save_action.isEnabled()
    assert window.crumb.dirty_label.isHidden()
    on_disk = window.project_path.read_text(encoding="utf-8")
    p.set_reference(["glass_1", "glass_2"], "glass_0")
    assert _wait(window, qapp)
    assert window.crumb.dirty() and "unsaved changes" in window.crumb.dirty_label.text() and window.save_action.isEnabled()
    assert window.project_path.read_text(encoding="utf-8") == on_disk        # in memory only
    # Reload with unsaved changes: asked in the bar; "Keep editing" keeps them
    assert window.reload() is False and "unsaved changes would be lost" in window.confirm.text()
    assert window.confirm.choose("Keep editing") and window.state.dirty and window.state.curves["glass_1"].reference == "glass_0"
    window.reload_action.trigger()
    assert window.confirm.choose("Discard them and reload")
    assert _wait(window, qapp)
    assert not window.state.dirty and window.state.curves["glass_1"].reference is None and not window.crumb.dirty()
    # edit again and save with Ctrl+S: the comment of the file and its other keys stay
    p.set_reference(["glass_1"], "glass_0")
    assert _wait(window, qapp)
    window.save_action.trigger()
    saved = json.loads(window.project_path.read_text(encoding="utf-8"))
    assert saved["fit"]["references"] == {"explicit": {"glass_1": "glass_0"}} and saved["_comment"][0].startswith("HALO project created")
    assert not window.crumb.dirty() and not window.save_action.isEnabled() and "saved" in window.statusBar().currentMessage()
    # opening something else with unsaved changes asks first
    p.set_reference(["glass_2"], "glass_0")
    assert _wait(window, qapp)
    window.open_paths([data / "glass_0.dat"])
    assert "unsaved changes" in window.confirm.text()
    assert [b.text() for b in window.confirm.buttons] == ["Save and continue", "Discard them and continue", "Keep editing"]
    assert window.confirm.choose("Keep editing") and window.project_path.parent.name == "glass_run"
    # Save project as…: absolute data paths, opened at the new place, the old one untouched
    target = tmp_path / "elsewhere" / "my analysis.json"
    target.parent.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))
    old = window.project_path
    old_text = old.read_text(encoding="utf-8")
    window.save_as_action.trigger()
    assert _wait(window, qapp)
    assert window.project_path == target.resolve() and old.read_text(encoding="utf-8") == old_text
    moved = json.loads(target.read_text(encoding="utf-8"))
    assert moved["curves"]["dir"] == str(data.resolve()) and moved["output_dir"] == "output"
    assert {n: c.reference for n, c in window.state.curves.items()} == {"glass_0": None, "glass_1": "glass_0", "glass_2": "glass_0"}
    assert window.state.out_dir == target.parent / "output" and not window.state.dirty
    from halosaxs.app.settings import recent_projects
    assert recent_projects()[:2] == [str(target.resolve()), str(old)]


def test_edits_make_the_results_stale_and_run_reads_run_again(qapp, window, demo_copy, open_project):
    st = open_project(window, demo_copy)
    p = window.project
    assert st.stale.kind == "match" and p.run_btn.text() == "Run…" and p.next_row.isHidden()
    p.options.set_value("dbic_min", "12")
    assert _wait(window, qapp)
    assert window.state.stale.sentence == "results do not match the project: fit options changed since the fit (dbic_min)"
    assert p.run_btn.text() == "Run again…" and p.stale_chip.text() == "results out of date"
    p.options.reset("dbic_min")
    assert _wait(window, qapp)
    assert window.state.stale.kind == "match" and p.run_btn.text() == "Run…"
    p.set_reference(["plain"], "ref_b")
    assert _wait(window, qapp)
    assert "the project's references changed since the fit" in window.state.stale.sentence and p.run_btn.text() == "Run again…"
    p.set_reference(["plain"], "ref_a")
    assert _wait(window, qapp)
    assert window.state.stale.kind == "match"
    p.set_contrast(["particles"], 9.0)
    assert _wait(window, qapp)
    assert "the project's contrast changed since the fit" in window.state.stale.sentence
    # saved: the samples table is an input of the fit, so the results are older than it
    window.save_action.trigger()
    assert not window.state.dirty and window.state.stale.kind == "stale"
    assert window.state.stale.sentence == "results are older than 1 input file"
    assert window.state.stale.details == ["changed since the fit: demo_samples.csv (the samples table)"]
    assert pd.read_csv(demo_copy.parent / "demo_samples.csv").set_index("sample").loc["particles", "contrast_1e10cm2"] == 9.0


def test_an_edited_samples_table_makes_the_fit_stale(demo_copy):
    import time
    st = ProjectState.load(demo_copy)
    assert st.stale.kind == "match"
    table = demo_copy.parent / "demo_samples.csv"
    recorded = [i["path"] for i in st.manifest["steps"]["fit"]["inputs"]]
    if os.path.normcase(str(table)) not in [os.path.normcase(p) for p in recorded]:
        pytest.skip("this manifest was written before the fit step recorded the samples table")
    later = time.time() + 120
    os.utime(table, (later, later))
    s = ProjectState.load(demo_copy).stale
    assert s.kind == "stale" and s.sentence == "results are older than 1 input file" and "the samples table" in s.details[0]


def test_staleness_reads_the_project_as_the_fit_step_ran_it(demo_copy):
    """A later step (an export with other figure settings, a tables run after an edit) overwrites the manifest's
    top-level config; the fit's own entry is what the fit is compared with. The step's HALO version is shown when
    it is not the current one."""
    man_path = demo_copy.parent / "output" / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    fit = man["steps"]["fit"]
    if "config" not in fit:
        fit["config"], fit["config_dir"], fit["code"] = json.loads(json.dumps(man["config"])), man["config_dir"], dict(man["code"])
    man["config"]["figures"] = {"formats": ["png"], "dpi": 72, "style": "Publication"}      # as an export leaves it
    man["config"]["fit"]["references"] = {"explicit": {"plain": "ref_b"}}                      # as a later step saw it
    man_path.write_text(json.dumps(man), encoding="utf-8")
    st = ProjectState.load(demo_copy)
    assert st.stale.kind == "match", st.stale.sentence
    fit["config"]["fit"]["references"] = {"explicit": {"plain": "ref_b", "textured": "ref_b", "particles": "ref_a"}}
    fit["code"]["halosaxs"] = "0.0.1"
    man_path.write_text(json.dumps(man), encoding="utf-8")
    st = ProjectState.load(demo_copy)
    assert st.stale.kind == "stale" and "the project's references changed since the fit" in st.stale.sentence
    assert [(s, v) for s, _w, _sec, v in st.steps_run() if s == "fit"] == [("fit", "0.0.1")]


def test_the_step_version_is_shown_when_it_differs(qapp, window, demo_copy, open_project):
    from halosaxs import __version__
    man_path = demo_copy.parent / "output" / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["steps"]["fit"]["code"] = {"halosaxs": "0.0.1"}
    man["steps"]["tables"]["code"] = {"halosaxs": __version__}
    man_path.write_text(json.dumps(man), encoding="utf-8")
    open_project(window, demo_copy)
    lines = {ln.split(" · ")[0]: ln for ln in window.project.fields["steps"].text().splitlines()}
    assert lines["fit"].endswith("· HALO 0.0.1") and "HALO" not in lines["tables"]


def test_import_set_references_run_and_read_the_model(qapp, window, tmp_path, workspace, opened, wait_for, error_dialogs):
    """End to end, with nothing but files: three bare-column curves, references chosen on screen, a small family set,
    Run fit, and the Models page shows the model the engine retained."""
    from halosaxs.core.fit_workflow import WorkflowResult
    folder = tmp_path / "from the instrument"
    write_bare(folder, {"refA": "ref_a", "refB": "ref_b", "sample": "textured"}, ext=".txt")
    before = snapshot(folder)
    st = opened(window, folder)
    p = window.project
    assert list(st.curves) == ["refA", "refB", "sample"] and st.config.curves == {"dir": str(folder.resolve()), "pattern": "*.txt"}
    combo = p.ref_combos["sample"]
    combo.setCurrentIndex(combo.findText("refA"))
    combo.activated.emit(combo.currentIndex())
    assert _wait(window, qapp)
    combo = p.ref_combos["refB"]                                # the second reference is compared with the first:
    combo.setCurrentIndex(combo.findText("refA"))                # it gets a gate of its own and nothing more
    combo.activated.emit(combo.currentIndex())
    assert _wait(window, qapp)
    for fam in ("sphere", "sphere_py", "debye", "unified"):
        p.options.family_boxes[fam].click()
    assert _wait(window, qapp)
    for key, text in (("second_population", "false"), ("prescreen", "3"), ("highq", "[flat]")):
        assert p.options.set_value(key, text)
    assert _wait(window, qapp)
    assert p.next_label.text() == "References are set: Run… fits the curves." and window.state.dirty
    job = p.run_steps(["fit"])                                   # unsaved edits are saved first
    assert job is not None and not window.crumb.dirty()
    assert json.loads(window.project_path.read_text(encoding="utf-8"))["fit"]["references"]["explicit"] == {"sample": "refA", "refB": "refA"}
    assert wait_for(lambda: window.jobs.idle() and not window.loading, 600)
    assert job.state == "done" and error_dialogs == []
    out = workspace / "from the instrument" / "output"
    engine = WorkflowResult.load(str(out / "fits.json"))
    assert engine.curves["sample"].retained == "TS" and engine.curves["refA"].gate.method == "is reference"
    st = window.state
    assert st.has_results and st.stale.kind == "match" and p.run_btn.text() == "Run…" and p.next_row.isHidden()
    st.selection.set("sample")
    m = window.models
    assert m.list.chip_text("sample") == engine.curves["sample"].retained == "TS" and m.verdict_chip.text() == "retained: TS"
    assert m.cand_table.text_of("TS", "Verdict") == "retained" and m.list.chip_text("refA") == "no structure detected"
    d = engine.curves["sample"].derived
    from halosaxs.app.pages.common import pm
    assert m.der_table.text_of("Teubner-Strey: spacing d", "Value ± s.e.") == pm(d["ts_d_nm"], d["ts_d_err_nm"])
    assert abs(d["ts_d_nm"] - 50.0) < 1.0                        # the demo's truth, through bare columns
    assert window.curves.list.chip_text("sample") == "gate passed" and window.curves.list.chip_text("refA") == "reference"
    assert any("1 reference curve" in t for t in p.notice_texts())               # said, calmly: the threshold is not measured
    assert snapshot(folder) == before                            # nothing was ever written next to the data
    assert sorted(x.name for x in (workspace / "from the instrument").iterdir()) == ["output", "project.json"]


def test_running_without_any_reference_offers_and_flags(qapp, window, tmp_path, workspace, opened, wait_for, error_dialogs):
    folder = tmp_path / "no refs"
    write_bare(folder, {"only": "plain"})
    opened(window, folder / "only.dat")
    p = window.project
    for fam in ("sphere", "sphere_py", "debye", "unified"):
        p.options.family_boxes[fam].click()
    assert _wait(window, qapp)
    for key, text in (("second_population", "false"), ("prescreen", "2"), ("highq", "[flat]")):
        assert p.options.set_value(key, text)
    assert _wait(window, qapp)
    assert p.run_steps(["fit"]) is not None
    assert wait_for(lambda: window.jobs.idle() and not window.loading, 600) and error_dialogs == []
    cr = window.state.result.curves["only"]
    assert cr.gate.method == "no reference" and cr.gate.note == "no reference: structure offered, not corroborated"
    assert window.curves.list.chip_text("only") == "no reference" and "TS" in cr.fits       # offered, as documented
