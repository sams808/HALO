"""The shell: the application and the main window build and close cleanly, every page is reached from the rail, from
View > Go to and with Ctrl+1..5, the menus hold what they should, and Settings writes only the temporary settings."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QStackedWidget, QToolButton

from halosaxs import APP_NAME, __version__
from halosaxs.app.main import MIN_SIZE, PERSPECTIVES, MainWindow

KEYS = [k for k, _t in PERSPECTIVES]


def _menu_texts(menu) -> list[str]:
    return [a.text().replace("&", "") for a in menu.actions() if not a.isSeparator()]


def test_perspectives_registry():
    assert PERSPECTIVES == [("project", "Project"), ("curves", "Curves"), ("models", "Models"),
                            ("robustness", "Robustness"), ("export", "Export")]


def test_app_identity(qapp):
    assert qapp is QApplication.instance()
    assert qapp.applicationName() == APP_NAME == "HALO" and qapp.organizationName() == "HALO"
    assert qapp.applicationVersion() == __version__
    assert qapp.property("halo_style_set") and qapp.styleSheet()        # HaloStyle and the style sheet are applied
    assert not qapp.windowIcon().isNull()


def test_window_builds_and_closes(qapp, window):
    win = window
    assert win.isVisible() and win.windowTitle() == APP_NAME
    assert (win.minimumWidth(), win.minimumHeight()) == MIN_SIZE
    assert win.state is None and win.project_path is None
    assert win.topbar.height() == 48 and win.topbar.objectName() == "topbar"
    assert isinstance(win.stack, QStackedWidget) and win.stack.count() == len(PERSPECTIVES)
    assert win.crumb.text() == "no project"
    assert win.taskbar.parentWidget() is win.statusBar() and not win.taskbar.isVisible()
    assert win.statusBar().currentMessage() == f"{APP_NAME} {__version__}"
    assert win.jobs.idle()
    assert win.close()
    qapp.processEvents()
    assert not win.isVisible()


def test_pages_are_placeholders_with_hooks(window):
    from halosaxs.app.pages import PAGES, Page
    from halosaxs.app.widgets import EmptyState
    assert list(window.pages) == KEYS == list(PAGES)
    for key, title in PERSPECTIVES:
        page = window.pages[key]
        assert isinstance(page, Page) and type(page) is PAGES[key] and getattr(window, key) is page
        assert page.key == key and page.title == title and page.sentence.endswith(".")
        assert isinstance(page.empty, EmptyState) and not page.empty.isHidden()
        assert title in page.empty.text() and page.sentence in page.empty.text()
        assert page.set_project(None) is None and page.refresh() is None      # no-op hooks
    assert [b.text() for b in window.project.empty.buttons] == ["Open…", "Open folder…", "New demo project…"]


@pytest.mark.parametrize("key", KEYS)
def test_rail_shows_each_page(qapp, window, key):
    b = window.rail_buttons[key]
    assert isinstance(b, QToolButton) and b.isCheckable() and b.autoExclusive()
    assert b.toolButtonStyle() == Qt.ToolButtonTextUnderIcon and not b.icon().isNull()
    QTest.mouseClick(b, Qt.LeftButton)
    qapp.processEvents()
    assert window.stack.currentWidget() is window.pages[key] and window.current_key() == key
    assert [k for k, rb in window.rail_buttons.items() if rb.isChecked()] == [key]
    assert window.pages[key].isVisible() and window.pages[key].empty.isVisible()


def test_rail_is_a_narrow_column_left_of_the_pages(qapp, window):
    rail = window.rail_buttons["project"].parentWidget()
    assert rail.objectName() == "rail" and rail.width() == 92
    assert rail.mapTo(window, rail.rect().topLeft()).x() == 0
    assert window.stack.mapTo(window, window.stack.rect().topLeft()).x() == 92
    assert window.settings_rail_btn.text() == "Settings" and not window.settings_rail_btn.isCheckable()


@pytest.mark.parametrize("size", ["normal", "large", "larger"])
def test_rail_labels_are_never_cut(qapp, window, size):
    """At every Text size each rail label fits its button (the rail widens for 'Robustness' at the largest size)."""
    from halosaxs.app import theme
    theme.apply_theme(qapp, appearance="light", text_size=size)
    qapp.processEvents()
    try:
        assert window.rail.width() >= 92 and (size != "normal" or window.rail.width() == 92)
        for b in list(window.rail_buttons.values()) + [window.settings_rail_btn]:
            assert b.fontMetrics().horizontalAdvance(b.text()) <= b.width() - 8, (size, b.text(), b.width())
            assert b.geometry().right() < window.rail.width()
        assert window.stack.mapTo(window, window.stack.rect().topLeft()).x() == window.rail.width()
    finally:
        theme.apply_theme(qapp, appearance="light", text_size="normal")


@pytest.mark.parametrize("n", range(1, 6))
def test_ctrl_number_shows_each_page(qapp, window, n):
    key = KEYS[n - 1]
    other = KEYS[n % len(KEYS)]
    action = window.goto_actions[key]
    assert action.shortcut() == QKeySequence(f"Ctrl+{n}")
    window.show_perspective(other)
    action.trigger()                                          # View > Go to
    assert window.current_key() == key
    window.show_perspective(other)
    window.activateWindow()
    qapp.processEvents()
    QTest.keyClick(window, getattr(Qt, f"Key_{n}"), Qt.ControlModifier)     # the key itself
    qapp.processEvents()
    assert window.current_key() == key and window.rail_buttons[key].isChecked()


def test_navigation_helpers(window):
    from halosaxs.app import nav
    assert nav.window_of(window.curves) is window and nav.window_of(None) is window
    nav.go(window.curves, "models")
    assert window.current_key() == "models"
    assert window.navigate("export") and window.current_key() == "export"
    assert not window.go_to("nowhere") and window.current_key() == "export"


def test_menus(window):
    assert [a.text().replace("&", "") for a in window.menuBar().actions()] == ["File", "View", "Help"]
    assert _menu_texts(window.menus["file"]) == ["Open…", "Open folder…", "Save project", "Save project as…", "Reload",
                                                 "Settings…", "Quit"]
    assert _menu_texts(window.menus["view"]) == ["Appearance", "Text size", "Go to", "Full screen"]
    assert _menu_texts(window.menus["help"]) == ["Method", "Keyboard shortcuts", f"About {APP_NAME}"]
    assert [a.text() for a in window.goto_actions.values()] == [t for _k, t in PERSPECTIVES]
    assert list(window.appearance_actions) == ["system", "light", "dark"]
    assert list(window.size_actions) == ["normal", "large", "larger"]
    assert window.open_action.shortcut() == QKeySequence(QKeySequence.Open)
    assert not window.reload_action.isEnabled() and "open a project first" in window.reload_action.toolTip()


def test_full_screen_toggles(qapp, window):
    window.fullscreen_action.trigger()
    qapp.processEvents()
    assert window.isFullScreen()
    window.fullscreen_action.trigger()
    qapp.processEvents()
    assert not window.isFullScreen()


def test_keyboard_shortcuts_dialog_lists_the_window(window, monkeypatch):
    from halosaxs.app import shortcuts
    shown = []
    monkeypatch.setattr(shortcuts.ShortcutsDialog, "exec", lambda self: shown.append(self) or 0)
    window.shortcuts_action.trigger()
    assert len(shown) == 1
    text = shown[0].text()
    for n, (_key, title) in enumerate(PERSPECTIVES, start=1):
        assert f"Go to\t{title}\t{QKeySequence(f'Ctrl+{n}').toString(QKeySequence.NativeText)}" in text
    assert "File\tOpen…\tCtrl+O" in text and "File\tSave project\tCtrl+S" in text and "General\tCancel the running task\tEsc" in text
    sections = [r[0] for r in shown[0].rows]
    assert sections.index("File") < sections.index("View") < sections.index("Go to") < sections.index("Help")


def test_shortcuts_added_from_a_page_reach_the_menus(window):
    from halosaxs.app import shortcuts
    hits = []
    a = shortcuts.add(window.curves, "Export tables…", "Ctrl+E", lambda: hits.append(1), menu="file", section="File")
    assert isinstance(a, QAction) and a in window.menus["file"].actions()
    texts = _menu_texts(window.menus["file"])
    assert texts.index("Export tables…") < texts.index("Settings…")
    a.trigger()
    assert hits == [1] and a in shortcuts.registered(window)
    with pytest.raises(ValueError):
        shortcuts.add(window.curves, "x", None, lambda: None, menu="edit")


def test_settings_dialog_writes_the_temporary_settings(qapp, window, tmp_path, monkeypatch):
    from halosaxs.app import theme
    from halosaxs.app.settings import settings
    from halosaxs.app.settings_dialog import SettingsDialog, get, on_settings_changed
    fired = []
    on_settings_changed(window, lambda: fired.append(1))
    shown = []

    def fake_exec(dialog):
        shown.append(dialog)
        dialog.appearance.setCurrentIndex(dialog.appearance.findData("dark"))
        dialog.text_size.setCurrentIndex(dialog.text_size.findData("large"))
        dialog.open_last.setChecked(False)
        dialog.accept()
        return 1
    monkeypatch.setattr(SettingsDialog, "exec", fake_exec)
    window.settings_action.trigger()
    assert len(shown) == 1 and fired == [1]
    assert get("appearance") == "dark" and get("text_size") == "large" and get("open_last_project") is False
    assert theme.scheme() == "dark" and theme.text_px() == 15
    assert window.appearance_actions["dark"].isChecked() and window.size_actions["large"].isChecked()
    ini = tmp_path / "settings" / "halo.ini"
    assert ini.is_file() and settings().fileName().replace("\\", "/") == ini.as_posix()
    window.appearance_actions["light"].trigger()
    window.size_actions["normal"].trigger()
    assert theme.scheme() == "light" and theme.text_px() == 13 and get("appearance") == "light"


def test_close_with_a_running_job_cancels_it(qapp, wait_for):
    import threading
    import time
    win = MainWindow()
    win.show()
    started = threading.Event()

    def fn(progress):
        for i in range(2000):
            progress(i, 2000, f"step {i}")
            started.set()
            time.sleep(0.005)
        return "finished"
    job = win.jobs.submit("long", fn, label="a long job", taskbar=win.taskbar)
    assert wait_for(started.is_set)
    assert win.taskbar.isVisible()
    t0 = time.monotonic()
    assert win.close()
    assert time.monotonic() - t0 < 3.0
    assert job.state == "cancelled" and not job.worker.isRunning()


def test_run_starts_and_returns_the_exit_code(tmp_path, monkeypatch):
    """run() in a process of its own: it opens the project given on the command line, quits from a timer and returns
    0 (the real exit code of the process: PySide6 can end every test and still crash at exit)."""
    import os
    import subprocess
    import sys
    import textwrap
    project = tmp_path / "series" / "project.json"
    project.parent.mkdir()
    project.write_text("{}", encoding="utf-8")
    code = textwrap.dedent("""
        import sys
        from PySide6.QtCore import QTimer
        from halosaxs.app import main

        def check():
            from PySide6.QtWidgets import QApplication
            win = next(w for w in QApplication.topLevelWidgets() if isinstance(w, main.MainWindow))
            print("CRUMB", win.crumb.text())
            print("PATH", win.project_path)
            win.close()

        real = main.MainWindow.show
        def show(self):
            real(self)
            QTimer.singleShot(200, check)
        main.MainWindow.show = show
        code = main.run([sys.argv[1]])
        print("RUN", code)
        sys.exit(code)
    """)
    env = dict(os.environ, HALO_SETTINGS_DIR=str(tmp_path / "settings"), HALO_LOG_DIR=str(tmp_path / "logs"),
               QT_QPA_PLATFORM="offscreen", PYTHONIOENCODING="utf-8")
    out = subprocess.run([sys.executable, "-c", code, str(project)], env=env, capture_output=True, text=True,
                         timeout=120, encoding="utf-8", errors="replace")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "CRUMB series ▸ project.json" in out.stdout and "RUN 0" in out.stdout, out.stdout + out.stderr
    assert (tmp_path / "logs" / "halo.log").is_file() and (tmp_path / "settings" / "halo.ini").is_file()
