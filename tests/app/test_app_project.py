"""Open project…: the chosen path is kept in project_path, shown in the crumb, added to the recent projects, and
every page is told; nothing is written outside the test's temporary folder."""
import os
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog

from halosaxs.app.settings import recent_projects, settings


def _project(tmp_path, folder="glass_series", name="project.json") -> Path:
    p = tmp_path / folder / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{}", encoding="utf-8")
    return p


def test_settings_live_in_the_temporary_folder(tmp_path):
    s = settings()
    assert s.format() == QSettings.IniFormat
    assert Path(s.fileName()).resolve() == (tmp_path / "settings" / "halo.ini").resolve()
    assert os.environ["HALO_SETTINGS_DIR"] == str(tmp_path / "settings")
    assert recent_projects() == []                            # a new, empty store for every test


def test_logs_live_in_the_temporary_folder(tmp_path):
    from halosaxs import logsetup
    assert logsetup.log_dir() == tmp_path / "logs" and logsetup.log_file() == tmp_path / "logs" / "halo.log"


def test_open_project_updates_the_crumb_and_the_recent_list(qapp, window, tmp_path, monkeypatch):
    path = _project(tmp_path)
    asked = []

    def fake(parent, caption, folder, filt):
        asked.append((caption, folder, filt))
        return [str(path)], "HALO project or results (*.json)"
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(fake))
    told = []
    for key, page in window.pages.items():
        monkeypatch.setattr(page, "set_project", lambda state, k=key: told.append(("set", k, state)))
        monkeypatch.setattr(page, "refresh", lambda k=key: told.append(("refresh", k)))
    window.open_action.trigger()                             # File > Open…
    assert len(asked) == 1 and asked[0][0] == "Open" and "*.json" in asked[0][2] and "*.dat" in asked[0][2]
    assert Path(asked[0][1]).is_dir()                         # the dialog starts in a folder that exists
    assert window.project_path is None                        # what the file is is worked out in a job
    assert window.jobs.wait_idle(20000) and window.project_path == path.resolve()
    told = told[:len(window.pages) * 2]                       # the first telling: the project is being read
    assert window.crumb.text() == "glass_series ▸ project.json"
    assert window.crumb.file_label.text() == "project.json" and window.crumb.folder_label.text() == "glass_series"
    assert window.crumb.file_label.toolTip() == str(path.resolve())
    assert window.crumb.folder_label.isVisible() and window.crumb.sep.isVisible()
    qapp.processEvents()
    c = window.crumb                                          # the three parts sit together at the left of the bar
    assert not c.folder_label.elided() and not c.file_label.elided()
    assert 0 < c.sep.x() - c.folder_label.geometry().right() <= 8
    assert 0 < c.file_label.x() - c.sep.geometry().right() <= 8
    assert c.mapTo(window, c.rect().topLeft()).y() < 48 + window.menuBar().height()      # inside the top bar
    assert window.windowTitle() == "project.json · HALO"
    assert recent_projects() == [str(path.resolve())]
    assert [t[:2] for t in told] == [(kind, key) for key in window.pages for kind in ("set", "refresh")]
    assert window.reload_action.isEnabled() and str(path.resolve()) in window.statusBar().currentMessage()
    # the next dialog starts where the last project was
    window.open_action.trigger()
    assert Path(asked[1][1]) == path.resolve().parent


def test_cancelled_dialog_changes_nothing(window):
    assert window.choose_project() is False                  # the stubbed dialog answers Cancel
    assert window.project_path is None and window.crumb.text() == "no project" and recent_projects() == []
    assert not window.crumb.folder_label.isVisible() and not window.reload_action.isEnabled()


def test_recent_projects_are_ordered_and_capped(window, tmp_path):
    from halosaxs.app.settings import RECENT_MAX
    paths = [_project(tmp_path, f"series_{i:02d}") for i in range(RECENT_MAX + 2)]
    for p in paths:
        assert window.open_project(p)
    rec = recent_projects()
    assert len(rec) == RECENT_MAX and rec[0] == str(paths[-1].resolve()) and rec[1] == str(paths[-2].resolve())
    assert window.open_project(paths[5])                      # opened again: moved to the front, not doubled
    rec = recent_projects()
    assert rec[0] == str(paths[5].resolve()) and rec.count(str(paths[5].resolve())) == 1 and len(rec) == RECENT_MAX
    assert window.crumb.text() == "series_05 ▸ project.json"


def test_a_missing_project_is_refused_and_forgotten(window, tmp_path):
    good = _project(tmp_path)
    assert window.open_project(good)
    gone = _project(tmp_path, "gone")
    assert window.open_project(gone)
    gone.unlink()
    assert window.open_project(gone) is False
    assert "is not a file" in window.statusBar().currentMessage()
    assert window.project_path == gone.resolve()              # the open project stays as it was
    assert recent_projects() == [str(good.resolve())]         # the missing one left the recent list
    window.statusBar().clearMessage()
    assert window.open_project(tmp_path / "never.json", quiet=True) is False
    assert window.statusBar().currentMessage() == ""


def test_reload_tells_the_pages_again(window, tmp_path, monkeypatch):
    assert window.reload() is False and "open a project first" in window.statusBar().currentMessage()
    path = _project(tmp_path)
    assert window.open_project(path)
    told = []
    monkeypatch.setattr(window.curves, "refresh", lambda: told.append("curves"))
    window.reload_action.trigger()
    assert told == ["curves"] and window.project_path == path.resolve() and recent_projects() == [str(path.resolve())]


def test_open_at_start_takes_the_last_project(qapp, window, tmp_path):
    from halosaxs.app.main import open_at_start
    from halosaxs.app.settings import remember_project, settings as store
    path = _project(tmp_path)
    remember_project(path.resolve())
    open_at_start(window)
    assert window.project_path is None                       # opened from the event loop, not during the start
    qapp.processEvents()
    assert window.project_path == path.resolve()
    # ... unless Settings says not to, and a command-line project comes first
    other = _project(tmp_path, "other")
    window.project_path = None
    s = store()
    s.setValue("open_last_project", False)
    s.sync()
    open_at_start(window)
    qapp.processEvents()
    assert window.project_path is None
    open_at_start(window, other)
    assert window.project_path == other.resolve()


def test_a_dropped_file_opens(qapp, window, tmp_path):
    from PySide6.QtCore import QMimeData, QPoint, QUrl, Qt
    from PySide6.QtGui import QDropEvent
    path = _project(tmp_path, "dropped")
    md = QMimeData()
    md.setUrls([QUrl.fromLocalFile(str(path))])
    ev = QDropEvent(QPoint(200, 200), Qt.CopyAction, md, Qt.LeftButton, Qt.NoModifier)
    window.dropEvent(ev)
    assert window.jobs.wait_idle(20000)                       # what was dropped is worked out in a job
    assert window.project_path == path.resolve() and window.crumb.text() == "dropped ▸ project.json"


def test_nothing_is_written_outside_the_temporary_folder(qapp, window, tmp_path):
    """After opening a project and changing settings, the files of this test are the project file, the settings and
    (when something was logged) the logs: all under tmp_path; the project's own folder got nothing new."""
    path = _project(tmp_path)
    before = sorted(p.name for p in path.parent.iterdir())
    assert window.open_project(path)
    window.set_text_size("large")
    window.set_text_size("normal")
    window.show_help()
    qapp.processEvents()
    assert sorted(p.name for p in path.parent.iterdir()) == before
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert "settings/halo.ini" in files
    assert all(f.startswith(("settings/", "logs/", "glass_series/")) for f in files), files
    ini = (tmp_path / "settings" / "halo.ini").read_text(encoding="utf-8")
    assert "recent_projects" in ini and "text_size" in ini and "last_dir" in ini
