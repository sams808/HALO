"""Fixtures of the interface tests: offscreen Qt with the system fonts, settings and logs in temporary folders (never
the user's registry or log), exceptions raised inside Qt slots turned into test failures, no modal dialog, and a
deterministic Qt teardown (the process must exit with code 0)."""
import atexit
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# module- and session-scoped fixtures (the QApplication) run before the per-test _isolated_settings below: without
# this they would read the user's own settings, and a Larger text size saved there would change their results
_SESSION_DIR = tempfile.mkdtemp(prefix="halo-test-")
atexit.register(shutil.rmtree, _SESSION_DIR, True)
os.environ["HALO_SETTINGS_DIR"] = str(Path(_SESSION_DIR) / "settings")
os.environ["HALO_LOG_DIR"] = str(Path(_SESSION_DIR) / "logs")


def system_font_dir() -> str | None:
    """The folder of the system fonts, flat enough for Qt's offscreen font database (None when there is none)."""
    cands = [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"] if sys.platform.startswith("win") else \
        [Path("/System/Library/Fonts"), Path("/Library/Fonts")] if sys.platform == "darwin" else \
        [Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/dejavu"), Path("/usr/share/fonts/TTF")]
    for c in cands:
        if c.is_dir() and any(c.glob("*.tt[fc]")):
            return str(c)
    return None


# offscreen Qt has no fonts unless told where they are: without them every text metric is meaningless
if system_font_dir():
    os.environ.setdefault("QT_QPA_FONTDIR", system_font_dir())

# Offscreen Qt draws text with FreeType, which keeps one C stdio stream open per font face it loads (a glyph such as
# a check mark makes it walk the fallback fonts, and every help page adds faces). The C runtime allows 512 streams by
# default on Windows; past that a later test cannot open a file. The real application draws with DirectWrite.
if sys.platform.startswith("win"):
    try:
        import ctypes
        ctypes.CDLL("ucrtbase")._setmaxstdio(8192)
    except (OSError, AttributeError):
        pass


def pytest_configure(config):
    config.addinivalue_line("markers", "allow_excepthook: the test expects exceptions to reach sys.excepthook")


class ExceptHookCollector(list):
    """Replaces sys.excepthook and threading.excepthook during a test: an exception raised inside a Qt slot (which only
    reaches the excepthook) is collected, and the test fails at teardown."""

    def __call__(self, exc_type, exc, tb) -> None:
        self.append((exc_type, exc, tb))
        traceback.print_exception(exc_type, exc, tb)

    def thread(self, args) -> None:
        self.append((args.exc_type, args.exc_value, args.exc_traceback))
        traceback.print_exception(args.exc_type, args.exc_value, args.exc_traceback)

    def text(self) -> str:
        return "\n".join("".join(traceback.format_exception(t, e, tb)) for t, e, tb in self)


@pytest.fixture(autouse=True)
def excepthook_collector(request, monkeypatch):
    col = ExceptHookCollector()
    monkeypatch.setattr(sys, "excepthook", col)
    monkeypatch.setattr(threading, "excepthook", col.thread)
    yield col
    if col and request.node.get_closest_marker("allow_excepthook") is None:
        pytest.fail(f"{len(col)} exception(s) reached sys.excepthook (a slot raised):\n{col.text()}", pytrace=False)


@pytest.fixture(autouse=True)
def error_dialogs(monkeypatch):
    """crash.show_error records instead of opening a modal dialog (a failed background job in a test)."""
    calls: list = []
    from halosaxs.app import crash
    monkeypatch.setattr(crash, "show_error", lambda title, text, details="": calls.append((title, text, details)))
    yield calls


@pytest.fixture(autouse=True)
def no_modal_inputs(monkeypatch):
    """Nothing modal opens in a test (offscreen, nothing would close it): input and file dialogs answer Cancel and
    message boxes answer their default, unless the test sets its own answer."""
    from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("", False)))
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(lambda *a, **k: ("", False)))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: ("", "")))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([], "")))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", "")))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: ""))
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    yield


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    """Never touch the user's real QSettings (registry / plist) or log folder from a test."""
    monkeypatch.setenv("HALO_SETTINGS_DIR", str(tmp_path / "settings"))
    monkeypatch.setenv("HALO_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("HALO_WORKSPACE_DIR", str(tmp_path / "workspace"))      # new projects: never Documents/HALO


@pytest.fixture(scope="session")
def qapp():
    """The one QApplication of the test session (halosaxs.app.main.create_app), destroyed by _qt_teardown."""
    from halosaxs.app.main import create_app
    return create_app(["halo-tests"])


@pytest.fixture
def window(qapp):
    """A shown main window in the light scheme at the normal text size; closed after the test."""
    from halosaxs.app import theme
    from halosaxs.app.main import MainWindow
    theme.apply_theme(qapp, appearance="light", text_size="normal")
    win = MainWindow()
    win.show()
    qapp.processEvents()
    yield win
    import shiboken6
    if shiboken6.isValid(win):
        win.close()
    qapp.processEvents()


@pytest.fixture
def wait_for(qapp):
    """wait_for(condition, timeout_s): process events until the condition holds; returns whether it does."""
    def wait(cond, timeout: float = 10.0) -> bool:
        t0 = time.monotonic()
        while not cond() and time.monotonic() - t0 < timeout:
            qapp.processEvents()
            time.sleep(0.002)
        return bool(cond())
    return wait


@pytest.fixture(scope="session", autouse=True)
def _qt_teardown():
    """Destroy the QApplication deterministically at session end. Left to interpreter teardown, PySide6 >= 6.12
    segfaults after the last test (module globals and the application die in an arbitrary order)."""
    yield
    from PySide6.QtWidgets import QApplication
    from halosaxs.app.main import shutdown_app
    app = QApplication.instance()
    if app is not None:
        shutdown_app(app)


@pytest.fixture(autouse=True)
def _destroy_leftover_windows(_isolated_settings):
    """Main windows a test leaves behind are destroyed after it (without closeEvent). A theme change re-polishes every
    live widget of the application, so leftover windows would make every later apply_theme slower. A window whose
    worker thread is still running is kept: a running QThread is never dropped. Torn down before _isolated_settings,
    so nothing reaches the user's real settings. Only QMainWindows: the parentless menus pyqtgraph keeps in Python
    attributes must not be deleted behind its back."""
    yield
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent, QThread
    from PySide6.QtWidgets import QApplication, QMainWindow
    app = QApplication.instance()
    if app is None:
        return
    from halosaxs.app.nav import top_level_widgets      # the GC is paused while the wrappers are made
    doomed = []
    for w in top_level_widgets():
        if not shiboken6.isValid(w) or w.parentWidget() is not None or not isinstance(w, QMainWindow):
            continue
        threads = [t for t in w.findChildren(QThread) if t.isRunning()]
        for t in threads:
            t.wait(30000)
        if any(t.isRunning() for t in threads):
            continue
        doomed.append(w)
    for w in doomed:
        w.hide()
        w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    # What a destroyed window leaves on the Python side is cyclic garbage that still owns live widgets. Collect it
    # here, on the GUI thread: left to the automatic collector, a full collection can start on a job's worker thread
    # in a later test and delete those widgets there. Skipped while a job has paused the collector (jobs._hold_gc).
    if doomed:
        import gc
        if gc.isenabled():
            gc.collect()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """After every test once a QApplication exists, its garbage is collected on the GUI thread, between tests (the
    collection in _destroy_leftover_windows runs while the test's fixture values still hold the windows)."""
    try:
        return (yield)
    finally:
        import gc
        if gc.isenabled() and "PySide6.QtWidgets" in sys.modules:
            from PySide6.QtWidgets import QApplication
            if QApplication.instance() is not None:
                gc.collect()


@pytest.fixture(autouse=True)
def _release_modifiers():
    """QTest.keyClick(w, key, Ctrl | Shift) leaves QApplication.keyboardModifiers() set (its synthetic release still
    carries the modifier). Release every modifier after each test, as a real keyboard would."""
    yield
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QWidget
    app = QApplication.instance()
    if app is None or app.keyboardModifiers() == Qt.NoModifier:
        return
    w = QWidget()
    for k in (Qt.Key_Shift, Qt.Key_Control, Qt.Key_Alt, Qt.Key_Meta):
        QTest.keyRelease(w, k, Qt.NoModifier)
    w.deleteLater()


# ----------------------------------------------------------------------------- a fitted demo project for the pages
@pytest.fixture(autouse=True)
def opened_folders(monkeypatch):
    """'Open folder' never starts the system's file manager in a test: the folders asked for are recorded."""
    from PySide6.QtGui import QDesktopServices
    asked: list = []
    monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(lambda url: asked.append(url.toLocalFile()) or True))
    yield asked


def relocate_project(src: Path, dst: Path) -> Path:
    """Copy a project folder with its outputs; the copied manifest records the copied input files (same sizes and
    dates), as if the run had been made there. Returns the copied project file."""
    import json
    shutil.copytree(src, dst)
    man = dst / "output" / "manifest.json"
    if man.is_file():
        old, new = os.path.normcase(str(src)), str(dst)

        def move(v):
            if isinstance(v, str) and os.path.normcase(v).startswith(old):
                return new + v[len(old):]
            if isinstance(v, list):
                return [move(x) for x in v]
            if isinstance(v, dict):
                return {k: move(x) for k, x in v.items()}
            return v
        data = move(json.loads(man.read_text(encoding="utf-8")))
        man.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return dst / "demo_project.json"


@pytest.fixture(scope="session")
def demo_built(tmp_path_factory) -> Path:
    """The engine's synthetic demo series, fitted once per session by the pipeline itself (describe, fit, robustness,
    tables; about three minutes). Read-only: a test that writes takes `demo_copy`. HALO_TEST_DEMO_DIR names a folder
    already built by `halo demo` + `halo fit` (+ describe) to reuse instead while developing the tests."""
    root = tmp_path_factory.mktemp("demo") / "series"
    ready = os.environ.get("HALO_TEST_DEMO_DIR")
    if ready and (Path(ready) / "output" / "fits.json").is_file():
        import json
        project = relocate_project(Path(ready).resolve(), root)
        out = root / "output"                   # as the session's own build: no figures step
        shutil.rmtree(out / "figures", ignore_errors=True)
        man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        man["steps"].pop("figures", None)
        (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
        return project
    from halosaxs.core import pipeline
    from halosaxs.demo import write_demo
    project = Path(write_demo(str(root)))
    pipeline.run(pipeline.ProjectConfig.load(str(project)), ["describe", "fit", "robustness", "tables"],
                 log=lambda _msg: None)
    return project


@pytest.fixture
def demo_copy(demo_built, tmp_path) -> Path:
    """A private copy of the fitted demo project (inputs, outputs, manifest) that a test may change."""
    return relocate_project(demo_built.parent, tmp_path / "series")


@pytest.fixture
def open_project(qapp, wait_for):
    """open_project(window, path): open a project and wait until its state is read and the pages are filled."""
    def opened(window, path, timeout: float = 120.0):
        assert window.open_project(Path(path))
        assert wait_for(lambda: window.state is not None and not window.loading and window.jobs.idle(), timeout)
        qapp.processEvents()
        return window.state
    return opened
