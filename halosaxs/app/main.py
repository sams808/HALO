"""Main window: top bar (mark, name, crumb 'folder ▸ project file'), the rail of pages, the stacked pages, the status
bar with the progress strip, menus (File, View with Go to, Help with the documents, the shortcuts list and About), and
the window's background jobs (window.jobs).

    from halosaxs.app.main import run
    raise SystemExit(run(["project.json"]))

The pages are the classes of halosaxs.app.pages, in the order of PERSPECTIVES. The window holds the one shared
`state` object the pages read (halosaxs.app.state.ProjectState, None until a project is read) and the path of the open
project file (`project_path`).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QAction, QActionGroup, QFont, QFontDatabase, QKeySequence
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMenu, QPushButton,
                               QSizePolicy, QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from halosaxs import APP_NAME, __version__
from halosaxs.app import ORG_NAME, shortcuts
from halosaxs.app.about import AboutDialog
from halosaxs.app.icons import app_icon, mark_pixmap, two_state_icon
from halosaxs.app.jobs import JobManager, all_managers
from halosaxs.app.pages import PAGES
from halosaxs.app.settings import forget_project, recent_projects, remember_project
from halosaxs.app.settings_dialog import SettingsDialog, get as setting
from halosaxs.app.theme import TOKENS, apply_theme, follow_system, on_theme_changed
from halosaxs.app.widgets import (ElidedLabel, TaskBar, call_later, default_dir, guarded_write, remember_dir,
                                  set_enabled)

PERSPECTIVES = [
    ("project", "Project"), ("curves", "Curves"), ("models", "Models"), ("robustness", "Robustness"),
    ("export", "Export"),
]
MIN_SIZE = (1200, 760)                  # the smallest window every page fits without clipping
RAIL_WIDTH = 92                         # the rail at the normal text size
RAIL_LABEL_ROOM = 16                    # a rail button's padding and border around its label (style sheet: 2 x 4 px + focus)
CLOSE_WAIT_S = 5.0                      # closing waits at most this long for cancelled jobs to stop
EXIT_WAIT_S = 10.0                      # then the process waits at most this long in all for the threads still running
SEP = "▸"
PROJECT_FILTER = "HALO project (*.json);;All files (*)"
OPEN_FILTER = ("Anything HALO reads (*);;HALO project or results (*.json);;"
               "Curves (*.dat *.txt *.csv *.xy *.chi *.int *.asc);;All files (*)")


class ConfirmBar(QFrame):
    """A question asked in a bar under the top bar, never in a dialog: one sentence, the choices as buttons, and a
    way out. The window stays usable while it shows; a new question replaces the old one."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("card")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 8, 16, 8)
        lay.setSpacing(8)
        self.label = QLabel("")
        self.label.setWordWrap(True)
        lay.addWidget(self.label, 1)
        self.row = QHBoxLayout()
        self.row.setSpacing(8)
        lay.addLayout(self.row)
        self.buttons: list[QPushButton] = []
        self.setAccessibleName("question")
        self.hide()

    def ask(self, text: str, choices, cancel: str = "Cancel") -> None:
        """choices: [(button text, callable)]; the first is the highlighted one. `cancel` closes the bar only."""
        self.dismiss()
        self.label.setText(text)
        for k, (label, fn) in enumerate(list(choices) + [(cancel, None)]):
            b = QPushButton(label, self)
            if k == 0:
                b.setObjectName("primary")
            b.clicked.connect(lambda _=False, f=fn: self._chosen(f))
            self.row.addWidget(b)
            self.buttons.append(b)
        self.show()

    def _chosen(self, fn) -> None:
        self.dismiss()
        if fn is not None:
            fn()

    def choose(self, text: str) -> bool:
        """Press the button with this text (tests, shortcuts). False when there is none."""
        for b in self.buttons:
            if b.text() == text:
                b.click()
                return True
        return False

    def dismiss(self) -> None:
        for b in self.buttons:
            self.row.removeWidget(b)
            b.hide()
            b.deleteLater()
        self.buttons = []
        self.hide()

    def text(self) -> str:
        return self.label.text() if not self.isHidden() else ""


def _section(a: QAction, name: str) -> QAction:
    a.setProperty(shortcuts.PROP_SECTION, name)
    return a


class Crumb(QWidget):
    """'folder ▸ project file' in the top bar ('no project' until one is open); the full path is the tooltip."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("crumbbox")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.folder_label = ElidedLabel("", Qt.ElideMiddle)
        self.sep = QLabel(SEP)
        self.file_label = ElidedLabel("no project", Qt.ElideMiddle)
        for w in (self.folder_label, self.sep, self.file_label):
            w.setObjectName("crumb")
            lay.addWidget(w)
        for w in (self.folder_label, self.file_label):      # their text's width at most; they elide when the bar is narrow
            w.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        self.dirty_label = QLabel("· unsaved changes")
        self.dirty_label.setObjectName("crumb")
        self.dirty_label.setToolTip("The project was changed on the Project page and not saved yet (Ctrl+S saves it)")
        lay.addWidget(self.dirty_label)
        self.dirty_label.setVisible(False)
        lay.addStretch(1)
        self._path: Path | None = None
        self.set_path(None)

    def set_dirty(self, on: bool) -> None:
        self.dirty_label.setVisible(bool(on))

    def dirty(self) -> bool:
        return not self.dirty_label.isHidden()

    def parts(self) -> list[str]:
        if self._path is None:
            return []
        return [p for p in (self._path.parent.name, self._path.name) if p]

    def text(self) -> str:
        parts = self.parts()
        return f" {SEP} ".join(parts) if parts else "no project"

    def set_path(self, path: Path | None) -> None:
        self._path = Path(path) if path else None
        parts = self.parts()
        self.folder_label.setText(parts[0] if len(parts) > 1 else "")
        self.file_label.setText(parts[-1] if parts else "no project")
        for w in (self.folder_label, self.sep):
            w.setVisible(len(parts) > 1)
        tip = str(self._path) if self._path is not None else "File > Open project… opens a project file"
        for w in (self.folder_label, self.file_label):
            w.setToolTip(tip)
        self.setAccessibleName(f"project: {self.text()}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(app_icon())
        self.setMinimumSize(*MIN_SIZE)
        self.resize(1440, 900)
        self.jobs = JobManager(self)           # every background job of the window (jobs.of(widget) finds it)
        self.state = None                      # the one shared state the pages read (halosaxs.app.state.ProjectState)
        self.loading = False                   # the project file is being read (a job); the pages say so
        self._load_token = 0
        self._intake_token = 0
        self._curves_token = 0
        self.results_dir: Path | None = None   # an output folder opened on its own (read-only)
        self.last_sentence = ""                # what the last Open did, in one sentence
        self.last_plan = None
        self.project_path: Path | None = None  # the open project file

        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._top_bar())
        self.confirm = ConfirmBar()            # questions are asked here, never in a dialog
        outer.addWidget(self.confirm)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self._rail())
        self.stack = QStackedWidget()
        self.pages: dict[str, QWidget] = {}
        for key, _title in PERSPECTIVES:
            page = PAGES[key]()
            self.pages[key] = page
            setattr(self, key, page)           # window.curves, window.models, ...
            self.stack.addWidget(page)
        body.addWidget(self.stack, 1)
        outer.addLayout(body, 1)
        self.setCentralWidget(central)
        self.statusBar().showMessage(f"{APP_NAME} {__version__}")
        self.taskbar = TaskBar(self.statusBar(), host=self)     # progress and Cancel (Esc) of the running job
        self.statusBar().addPermanentWidget(self.taskbar)

        self._menus()
        shortcuts.adopt(self)                  # menu entries the pages added before they were inside the window
        self._help = None
        self.setAcceptDrops(True)              # a project file dropped on the window opens it
        on_theme_changed(self, lambda _s: (self._rail_icons(), self._fit_rail()))
        self._fit_rail()
        self.show_perspective(PERSPECTIVES[0][0])
        central.setFocusPolicy(Qt.ClickFocus)      # at start the focus rests on the page, not on a rail button
        central.setFocus()

    # ------------------------------------------------------------------ chrome
    def _top_bar(self) -> QWidget:
        bar = QWidget()
        self.topbar = bar
        bar.setObjectName("topbar")
        bar.setFixedHeight(48)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 0, 16, 0)
        lay.setSpacing(14)
        mark = QLabel()
        mark.setPixmap(mark_pixmap(28))
        mark.setAccessibleName(f"{APP_NAME} logo")
        lay.addWidget(mark)
        brand = QLabel(APP_NAME)
        brand.setObjectName("brand")
        lay.addWidget(brand)
        self.crumb = Crumb()
        lay.addWidget(self.crumb, 1)
        return bar

    def _rail_button(self, title: str, icon: str, tip: str) -> QToolButton:
        b = QToolButton()
        b.setObjectName("railbtn")
        b.setText(title)
        b.setToolTip(tip)
        b.setAccessibleName(title)
        b.setProperty("halo_icon", icon)
        b.setIcon(two_state_icon(icon, TOKENS["rail_text"], TOKENS["on_accent"]))
        b.setIconSize(QSize(22, 22))
        b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        return b

    def _rail(self) -> QWidget:
        rail = QWidget()
        self.rail = rail
        rail.setObjectName("rail")
        rail.setFixedWidth(RAIL_WIDTH)
        lay = QVBoxLayout(rail)
        lay.setContentsMargins(6, 10, 6, 10)
        lay.setSpacing(2)
        self.rail_buttons: dict[str, QToolButton] = {}
        for i, (key, title) in enumerate(PERSPECTIVES):
            tip = f"{title} (Ctrl+{i + 1}): {PAGES[key].sentence}".rstrip(": ")
            b = self._rail_button(title, key, shortcuts.native_text(tip))
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.clicked.connect(lambda _=False, k=key: self.show_perspective(k))
            lay.addWidget(b)
            self.rail_buttons[key] = b
        lay.addStretch(1)
        b = self._rail_button("Settings", "settings", "Settings (appearance, text size)")
        b.clicked.connect(self.show_settings)
        self.settings_rail_btn = b
        lay.addWidget(b)
        return rail

    def _action(self, menu: QMenu | None, text: str, slot, key=None, section: str = "General", tip: str = "") -> QAction:
        a = QAction(text, self)
        if key is not None:
            a.setShortcut(key if isinstance(key, QKeySequence) else QKeySequence(key))
        a.setMenuRole(QAction.NoRole)
        if tip:
            a.setStatusTip(tip)
            a.setToolTip(tip)
        a.triggered.connect(lambda _=False: slot())
        _section(a, section)
        if menu is not None:
            menu.addAction(a)
        else:
            self.addAction(a)
        return a

    def _menus(self) -> None:
        m = self.menuBar()
        self.menus: dict[str, object] = {}
        # ---- File
        file = m.addMenu("&File")
        self.menus["file"] = file
        self.open_action = self._action(file, "&Open…", self.choose_open, QKeySequence.Open, "File",
                                        "a project, a results file, or one or more curve files")
        self.open_folder_action = self._action(file, "Open &folder…", self.choose_folder, "Ctrl+Shift+O", "File",
                                               "a folder of curves, an output folder, or a folder of detector frames")
        self.save_action = self._action(file, "&Save project", self.save_project, QKeySequence.Save, "File",
                                        "write the changes made on the Project page to the project file")
        self.save_as_action = self._action(file, "Save project &as…", self.save_project_as, "Ctrl+Shift+S", "File",
                                           "write the project somewhere else and open it there")
        self.reload_action = self._action(file, "&Reload", self.reload, QKeySequence.Refresh, "File",
                                          "read the project file again")
        for a in (self.save_action, self.save_as_action, self.reload_action):
            set_enabled(a, False, "open a project first")
        self.menu_anchors = {"file": file.addSeparator()}      # shortcuts.add(menu='file') inserts above Settings
        a = self._action(file, "&Settings…", self.show_settings, QKeySequence.Preferences, "File")
        a.setMenuRole(QAction.PreferencesRole)          # macOS: the application menu's Settings entry
        self.settings_action = a
        file.addSeparator()
        a = self._action(file, "&Quit", self.close, QKeySequence.Quit, "File")
        a.setMenuRole(QAction.QuitRole)
        self.quit_action = a
        # ---- View
        view = m.addMenu("&View")
        self.menus["view"] = view
        appearance = view.addMenu("Appearance")
        group = QActionGroup(self)
        self.appearance_actions = {}
        for key, label in (("system", "Follow the system"), ("light", "Light"), ("dark", "Dark")):
            a = QAction(label, self, checkable=True)
            a.setActionGroup(group)
            a.triggered.connect(lambda _=False, k=key: self.set_appearance(k))
            appearance.addAction(a)
            self.appearance_actions[key] = a
        size = view.addMenu("Text size")
        group = QActionGroup(self)
        self.size_actions = {}
        for key, label in (("normal", "Normal"), ("large", "Large"), ("larger", "Larger")):
            a = QAction(label, self, checkable=True)
            a.setActionGroup(group)
            a.triggered.connect(lambda _=False, k=key: self.set_text_size(k))
            size.addAction(a)
            self.size_actions[key] = a
        self._sync_view_actions()
        view.addSeparator()
        goto = view.addMenu("&Go to")
        self.goto_actions: dict[str, QAction] = {}
        for i, (key, title) in enumerate(PERSPECTIVES):
            self.goto_actions[key] = self._action(goto, title, lambda k=key: self.go_to(k), f"Ctrl+{i + 1}", "Go to")
        self.menu_anchors["view"] = view.addSeparator()       # shortcuts.add(menu='view') inserts above Full screen
        self.fullscreen_action = self._action(view, "&Full screen", self.toggle_fullscreen, None, "View")
        self.fullscreen_action.setShortcuts(shortcuts.fullscreen_keys())      # F11; Ctrl+Cmd+F on macOS
        # ---- window actions without a menu entry
        self.primary_action = self._action(None, "Run the main action of the page", self.click_primary, "Ctrl+Return",
                                           "General", "clicks the highlighted button of the current page")
        # ---- Help
        help_ = m.addMenu("&Help")
        self.menus["help"] = help_
        from halosaxs.app.help import DOCS
        self.help_actions = {}
        for i, (name, title, tip) in enumerate(DOCS):
            key = QKeySequence.HelpContents if i == 0 else None      # F1: the first document
            self.help_actions[name] = self._action(help_, title, lambda n=name: self.show_help(n), key, "Help", tip)
        help_.addSeparator()
        self.shortcuts_action = self._action(help_, "&Keyboard shortcuts", self.show_shortcuts, "Ctrl+/", "Help",
                                             "every shortcut of the window")
        self.menu_anchors["help"] = help_.addSeparator()      # shortcuts.add(menu='help') inserts above About
        a = self._action(help_, f"&About {APP_NAME}", self.show_about, None, "Help")
        a.setMenuRole(QAction.AboutRole)
        self.about_action = a

    # ------------------------------------------------------------------ pages
    def current_key(self) -> str:
        return next((k for k, w in self.pages.items() if w is self.stack.currentWidget()), PERSPECTIVES[0][0])

    def show_perspective(self, key: str) -> None:
        self.stack.setCurrentWidget(self.pages[key])
        self.rail_buttons[key].setChecked(True)

    def go_to(self, key: str) -> bool:
        """Open a page from a shortcut or a link. False for a key that is not a page."""
        if key not in self.pages:
            return False
        self.show_perspective(key)
        return True

    def navigate(self, perspective: str, **target) -> bool:
        """Show a page (nav.go); `target` is passed to the page's own navigate(**target) when it has one."""
        if not self.go_to(perspective):
            return False
        fn = getattr(self.pages[perspective], "navigate", None)
        if target and callable(fn):
            fn(**target)
        return True

    def click_primary(self) -> bool:
        """Ctrl+Return: click the visible, enabled primary button of the current page."""
        page = self.stack.currentWidget()
        for b in page.findChildren(QPushButton, "primary"):
            if b.isVisible() and b.isEnabled():
                b.click()
                return True
        return False

    def _fit_rail(self) -> None:
        """The rail is RAIL_WIDTH wide, and wider when a label needs it at a larger Text size (a label is never cut)."""
        buttons = list(self.rail_buttons.values()) + [self.settings_rail_btn]
        need = 0
        for b in buttons:
            b.ensurePolished()
            need = max(need, b.fontMetrics().horizontalAdvance(b.text()) + RAIL_LABEL_ROOM)
        m = self.rail.layout().contentsMargins()
        self.rail.setFixedWidth(max(RAIL_WIDTH, need + m.left() + m.right()))

    def _rail_icons(self) -> None:
        for b in list(self.rail_buttons.values()) + [self.settings_rail_btn]:
            b.setIcon(two_state_icon(b.property("halo_icon"), TOKENS["rail_text"], TOKENS["on_accent"]))

    def toggle_fullscreen(self) -> None:
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    # ------------------------------------------------------------------ open anything
    def choose_open(self) -> bool:
        """File > Open…: any file or files (a project, results, curves). False when the dialog was cancelled."""
        paths, _filter = QFileDialog.getOpenFileNames(self, "Open", default_dir("project"), OPEN_FILTER)
        if not paths:
            return False
        remember_dir("project", paths[0])
        self.open_paths([Path(p) for p in paths])
        return True

    choose_project = choose_open               # the name the empty-state buttons know (nav.open_project_dialog)

    def choose_folder(self) -> bool:
        """File > Open folder…: a folder of curves, an output folder, a folder of detector frames."""
        folder = QFileDialog.getExistingDirectory(self, "Open folder", default_dir("project"))
        if not folder:
            return False
        remember_dir("project", Path(folder) / "x")
        self.open_paths([Path(folder)])
        return True

    def say(self, sentence: str, ms: int = 15000) -> None:
        """What was just done, in the status bar and on the Project page."""
        self.last_sentence = sentence
        self.statusBar().showMessage(sentence, ms)

    def open_paths(self, paths) -> None:
        """Whatever arrives (menu, drop, command line): halosaxs.app.intake works out what it is, in a job; then the
        project opens, the results open read-only, or a new project is written in the workspace around the curves.
        Unsaved changes are asked about first."""
        paths = [Path(p) for p in paths if p]
        if not paths:
            return
        if self.state is not None and self.state.dirty:
            self.confirm.ask("The project has unsaved changes.",
                             [("Save and continue", lambda: self.save_project() and self._inspect(paths)),
                              ("Discard them and continue", lambda: self._inspect(paths))], cancel="Keep editing")
            return
        self._inspect(paths)

    def _inspect(self, paths) -> None:
        from halosaxs.app import intake
        self._intake_token += 1
        token = self._intake_token
        label = paths[0].name if len(paths) == 1 else f"{len(paths)} items"
        self.jobs.submit(f"intake:{token}", lambda _progress: intake.inspect(paths),
                         on_done=lambda plan: self._inspected(token, plan), label=f"looking at {label}", taskbar=self.taskbar)

    def _inspected(self, token: int, plan) -> None:
        if token != self._intake_token:
            return
        self.last_plan = plan
        if plan.kind == "project":
            self.open_project(plan.project)
            self.say(plan.sentence)
        elif plan.kind == "results":
            self.open_results(plan.results)
            self.say(plan.sentence)
        elif plan.kind == "frames" and plan.files:
            # frames with the instrument's own 1D curves beside them: both readings are offered, neither is assumed
            self.confirm.ask(f"{plan.sentence}. The frames are the measurement; the 1D curves are the instrument's quick reduction.",
                             [("Reduce the frames (recommended)", lambda: self._create(plan)),
                              ("Open the instrument's 1D curves as they are", lambda: self._create(plan, as_curves=True))],
                             cancel="Cancel")
        elif plan.kind in ("curves", "frames"):
            st = self.state
            can_add = plan.kind == "curves" and st is not None and st.editable and bool(st.config.curves) and not self.loading
            if can_add:
                n = len(plan.files)
                self.confirm.ask(f"Add {'this curve' if n == 1 else f'these {n} curves'} to the open project '{st.name}'?",
                                 [("Add to this project", lambda: self.add_curves(plan.files)),
                                  ("New project", lambda: self._create(plan))], cancel="Cancel")
            else:
                self._create(plan)
        else:
            self.say(plan.sentence)
            self._tell_pages()

    def _create(self, plan, as_curves: bool = False) -> None:
        from halosaxs.app import intake
        from halosaxs.app.settings_dialog import workspace_dir
        ws = workspace_dir()

        def done(project) -> None:
            self.open_project(Path(project))
            self.say(plan.sentence)

        self.jobs.submit("create", lambda _progress: intake.create(plan, ws, as_curves), on_done=done,
                         label="writing the new project", taskbar=self.taskbar)

    def add_curves(self, files) -> None:
        """Add curve files to the open project (curves.files, an unsaved edit) and read the curves again."""
        st = self.state
        if st is None or not st.editable:
            return
        added, skipped = st.add_files(files)
        text = f"added {len(added)} curve{'s' if len(added) != 1 else ''} to '{st.name}' (not saved yet)"
        if skipped:
            text += f"; {len(skipped)} left out (already in the project, or the name of another curve)"
        self.say(text)
        self.state_edited(reload_curves=bool(added))

    # ------------------------------------------------------------------ project
    def open_project(self, path: Path, quiet: bool = False) -> bool:
        """Make `path` the open project: keep it in project_path and in the recent projects, show it in the crumb,
        tell every page (set_project, refresh) and read the project in a job (ProjectState.load); the pages are told
        again when the state is there. A missing file is said in the status bar (not at all with quiet=True) and
        dropped from the recent projects. fits.json / manifest.json open their folder as results."""
        path = Path(path)
        try:
            found = path.is_file()
            path = path.resolve()
        except OSError:
            found = False
        if not found:
            forget_project(path)
            if not quiet:
                self.statusBar().showMessage(f"{path} is not a file: nothing opened", 8000)
            return False
        if path.name.lower() in ("fits.json", "manifest.json"):
            return self.open_results(path.parent)
        return self._open(path, results=None)

    def open_results(self, folder: Path) -> bool:
        """Open an output folder on its own, read-only (its project file was not found)."""
        folder = Path(folder).resolve()
        mark = folder / ("fits.json" if (folder / "fits.json").is_file() else "manifest.json")
        if not mark.is_file():
            self.statusBar().showMessage(f"{folder} holds no results: nothing opened", 8000)
            return False
        return self._open(mark, results=folder)

    def _open(self, path: Path, results) -> bool:
        if self.state is not None and Path(self.state.path) != path:
            self.state = None                   # another project: its pages are empty until it is read
        self.confirm.dismiss()
        if path != self.project_path:
            self.last_sentence = ""
        self.project_path = path
        self.results_dir = results
        remember_project(path)
        remember_dir("project", path)
        self.crumb.set_path(path)
        self.setWindowTitle(f"{path.name} · {APP_NAME}")
        set_enabled(self.reload_action, True)
        self.loading = True
        self._tell_pages()
        self.statusBar().showMessage(f"project {path}", 6000)
        self._load_state()
        return True

    def reload(self) -> bool:
        """File > Reload: the project file, its curves and its outputs are read again (unsaved changes are asked
        about first, in the bar under the top bar)."""
        if self.project_path is None:
            self.statusBar().showMessage("open a project first", 4000)
            return False
        if self.state is not None and self.state.dirty:
            self.confirm.ask("Reload reads the project file again: the unsaved changes would be lost.",
                             [("Discard them and reload", self._reload_now)], cancel="Keep editing")
            return False
        return self._reload_now()

    def _reload_now(self) -> bool:
        if self.results_dir is not None:
            return self.open_results(self.results_dir)
        return self.open_project(self.project_path)

    def reload_outputs(self) -> None:
        """Read the outputs again after a run changed them. The project in memory (and its unsaved edits) is kept."""
        st = self.state
        if st is None or self.project_path is None:
            return
        if st.dirty:
            self.jobs.submit("outputs", lambda _progress: st.load_outputs(), on_done=lambda _r: self._tell_pages(),
                             label="reading the results")
        else:
            self._load_state()

    def _load_state(self) -> None:
        """Read the open project in a job; the newest request wins (an older one that ends later is dropped)."""
        from halosaxs.app.state import ProjectState
        self._load_token += 1
        token, path, results = self._load_token, self.project_path, self.results_dir
        fn = (lambda progress: ProjectState.load_results(results, progress)) if results is not None else \
            (lambda progress: ProjectState.load(path, progress))
        self.jobs.submit(f"load:{token}", fn, on_done=lambda st: self._loaded(token, st), label=f"reading {path.name}",
                         taskbar=self.taskbar, on_end=lambda _state: self._load_ended(token))

    def _load_ended(self, token: int) -> None:
        if token == self._load_token and self.loading:      # cancelled or failed: nothing is being read any more
            self.loading = False
            self._tell_pages()

    def _loaded(self, token: int, state) -> None:
        if token != self._load_token:
            return
        keep = self.state.selection.name if self.state is not None else ""
        names = state.names
        state.selection.set(keep if keep in names else (names[0] if names else ""))
        self.state = state
        self.loading = False
        self._tell_pages()

    def _tell_pages(self) -> None:
        st = self.state
        dirty = bool(st is not None and st.dirty)
        self.crumb.set_dirty(dirty)
        set_enabled(self.save_action, dirty, "nothing to save" if st is not None else "open a project first")
        set_enabled(self.save_as_action, bool(st is not None and st.editable), "open a project first")
        for page in self.pages.values():
            page.loading = self.loading
            page.set_project(self.state)
            page.refresh()

    # ------------------------------------------------------------------ editing and saving
    def state_edited(self, reload_curves: bool = False) -> None:
        """The Project page changed the project in memory: every page follows; the curves are read again (a job)
        when the change touches them (files added or removed, the unit of q)."""
        st = self.state
        if st is None:
            return
        if not reload_curves:
            self._tell_pages()
            return
        self._curves_token += 1
        token = self._curves_token

        def done(loaded) -> None:
            if token != self._curves_token or self.state is not st:
                return
            st.apply_curves(loaded)
            names = st.names
            if st.selection.name not in names:
                st.selection.set(names[0] if names else "")
            self._tell_pages()

        self.jobs.submit(f"curves:{token}", lambda _progress: st.read_curves(), on_done=done, label="reading the curves",
                         taskbar=self.taskbar)

    def save_project(self) -> bool:
        """File > Save project (Ctrl+S): the edits go to the project file (and typed contrasts to its samples table)."""
        st = self.state
        if st is None or not st.editable:
            self.statusBar().showMessage("nothing to save", 4000)
            return False
        if not st.dirty:
            self.statusBar().showMessage(f"{st.path.name} has no unsaved changes", 4000)
            return True
        with guarded_write(self, st.path.name) as g:
            st.save()
        if g.ok:
            self.say(f"saved {st.path}")
            self._tell_pages()
        return g.ok

    def save_project_as(self) -> bool:
        """File > Save project as…: write the project somewhere else (absolute data paths) and open it there."""
        st = self.state
        if st is None or not st.editable:
            return False
        target, _filter = QFileDialog.getSaveFileName(self, "Save project as", str(st.path), PROJECT_FILTER)
        if not target:
            return False
        target = Path(target if target.lower().endswith(".json") else target + ".json")
        with guarded_write(self, target.name) as g:
            st.save_as(target)
        if g.ok:
            st.dirty = False
            self.open_project(target)
            self.say(f"project saved as {target}; its results will go to the output folder next to it")
        return g.ok

    # ------------------------------------------------------------------ settings, theme, help
    def show_about(self) -> None:
        AboutDialog(self).exec()

    def show_settings(self) -> None:
        SettingsDialog(self).exec()
        self._sync_view_actions()

    def _sync_view_actions(self) -> None:
        for key, a in self.appearance_actions.items():
            a.setChecked(key == setting("appearance"))
        for key, a in self.size_actions.items():
            a.setChecked(key == setting("text_size"))

    def _set(self, key: str, value: str) -> None:
        from halosaxs.app.settings import settings
        s = settings()
        s.setValue(key, value)
        s.sync()
        apply_theme()
        self._sync_view_actions()

    def set_appearance(self, key: str) -> None:
        self._set("appearance", key)

    def set_text_size(self, key: str) -> None:
        self._set("text_size", key)

    def show_help(self, doc: str | None = None, anchor: str | None = None) -> None:
        from halosaxs.app.help import HelpWindow
        if self._help is None:
            self._help = HelpWindow(self)
        self._help.show_doc(doc, anchor)

    def show_shortcuts(self) -> None:
        d = shortcuts.ShortcutsDialog(self)
        self.shortcuts_dialog = d
        d.exec()

    # ------------------------------------------------------------------ files dropped on the window
    @staticmethod
    def _dropped_paths(event) -> list[Path]:
        md = event.mimeData()
        if md is None or not md.hasUrls():
            return []
        return [Path(url.toLocalFile()) for url in md.urls() if url.isLocalFile()]

    def dragEnterEvent(self, event) -> None:
        if self._dropped_paths(event):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        """Files or folders dropped anywhere on the window open like File > Open…."""
        paths = self._dropped_paths(event)
        if not paths:
            super().dropEvent(event)
            return
        event.acceptProposedAction()
        self.open_paths(paths)

    def closeEvent(self, event) -> None:
        """Cancel every job and wait at most CLOSE_WAIT_S in total behind a 'finishing …' status; a job still running
        after that is handed to the application (its thread is never destroyed while it runs)."""
        managers = all_managers(self)
        if any(not m.idle() for m in managers):
            self.statusBar().showMessage("finishing …")
            for m in managers:
                m.cancel_all()
            deadline = time.monotonic() + CLOSE_WAIT_S
            for m in managers:
                m.wait_idle(max(0, int((deadline - time.monotonic()) * 1000)))
            for m in managers:
                m.keep_running()
        super().closeEvent(event)


def fix_working_dir() -> Path | None:
    """At start: a working directory inside the frozen bundle (sys._MEIPASS, an .app) or '/' (a Finder start) becomes
    the home folder, so no relative path or dialog ever points into the installation. Returns the new folder."""
    try:
        cwd = Path.cwd().resolve()
    except OSError:
        cwd = None
    bad = cwd is None or cwd == Path(cwd.anchor) and cwd.anchor in ("/", "\\")
    base = getattr(sys, "_MEIPASS", None)
    if cwd is not None and base:
        try:
            cwd.relative_to(Path(base).resolve())
            bad = True
        except ValueError:
            pass
    if cwd is not None and any(p.suffix == ".app" for p in [cwd, *cwd.parents]):
        bad = True
    if bad:
        home = Path.home()
        try:
            os.chdir(home)
            return home
        except OSError:
            return None
    return None


class HaloApplication(QApplication):
    """The application object. On macOS a file sent with Finder's Open With, or dropped on the Dock icon, arrives as a
    QFileOpenEvent (an Apple Event, not in argv): it opens like `halo gui <file>`. One that arrives before the window
    is up waits in `pending` for open_at_start."""

    def __init__(self, argv: list[str]):
        super().__init__(argv)
        self.pending: list[Path] = []

    def event(self, e) -> bool:
        if e.type() == QEvent.FileOpen:
            path = e.file() or e.url().toLocalFile()
            if path:
                self.open_sent(Path(path))
            return True
        return super().event(e)

    def open_sent(self, path: Path) -> None:
        from halosaxs.app.nav import top_level_widgets
        wins = [w for w in top_level_widgets() if isinstance(w, MainWindow) and w.isVisible()]
        win = self.activeWindow() if self.activeWindow() in wins else (wins[-1] if wins else None)
        if win is None:
            self.pending.append(path)
        else:
            win.open_paths([path])


def create_app(argv: list[str] | None = None) -> QApplication:
    # the GUI thread gets the GIL back within 1 ms (not 5) while a job computes in pure Python: every Qt call it makes
    # releases the GIL, and waiting 5 ms each time froze the window for most of a second on slower machines
    sys.setswitchinterval(min(sys.getswitchinterval(), 0.001))
    app = QApplication.instance() or HaloApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(ORG_NAME)
    app.setApplicationVersion(__version__)
    app.setWindowIcon(app_icon())
    f = QFont()
    from halosaxs.app.theme import UI_FAMILIES
    families = list(UI_FAMILIES)
    if sys.platform == "darwin":                     # the system font (San Francisco), not Helvetica Neue
        families.insert(0, QFontDatabase.systemFont(QFontDatabase.GeneralFont).family())
    f.setFamilies(families)
    f.setPointSize(10)
    app.setFont(f)
    apply_theme(app)                 # Fusion + palette + style sheet of the light or dark scheme (Settings > appearance)
    follow_system(app)
    from halosaxs.app.widgets import install_no_wheel
    install_no_wheel(app)            # the wheel scrolls the page, never changes a number field or a list
    return app


def shutdown_app(app: QApplication, *windows: QWidget, wait_s: float = 30.0) -> bool:
    """Destroy the windows and the QApplication in a fixed order. Left to interpreter teardown, PySide6 >= 6.12
    segfaults on exit (module globals and the application die in an arbitrary order). Threads still running (jobs a
    closing window handed to the application) are waited for first, at most wait_s in all: a running QThread is never
    destroyed. False when one still runs then (nothing is destroyed: the caller ends the process, see run())."""
    import gc
    import logging
    import shiboken6
    from PySide6.QtCore import QThread
    for w in windows:
        if shiboken6.isValid(w):
            w.close()
    from halosaxs.app.nav import top_level_widgets
    for w in top_level_widgets():
        if shiboken6.isValid(w):
            w.close()
            w.deleteLater()
    app.processEvents()
    deadline = time.monotonic() + wait_s
    for t in app.findChildren(QThread):
        if shiboken6.isValid(t) and t.isRunning():
            t.wait(max(0, int((deadline - time.monotonic()) * 1000)))
    stuck = [getattr(t, "label", "") or t.objectName() for t in app.findChildren(QThread)
             if shiboken6.isValid(t) and t.isRunning()]
    if stuck:
        logging.getLogger("halosaxs.app").warning("still running %.0f s after the window closed: %s", wait_s, stuck)
        return False
    app.processEvents()
    gc.collect()
    app.processEvents()
    shiboken6.delete(app)
    return True


def open_at_start(win: MainWindow, project=None) -> None:
    """What to open once the window is up: the command-line paths (one project file opens at once; anything else,
    or several paths, goes through open_paths), else a file macOS sent before the window was up, else the last
    project when Settings asks for it (opened from the event loop; a missing one fails quietly)."""
    app = QApplication.instance()
    pending = app.pending if isinstance(app, HaloApplication) else []
    paths = [] if project is None else [Path(p) for p in (project if isinstance(project, (list, tuple)) else [project])]
    if len(paths) == 1 and paths[0].suffix.lower() == ".json" and paths[0].is_file():      # halo gui <project.json>
        win.open_project(paths[0])
    elif paths:                                 # curves, a folder, several things
        win.open_paths(paths)
    elif pending:                               # Finder's Open With, the Dock icon (the last one sent)
        win.open_paths([pending[-1]])
    elif setting("open_last_project"):
        rec = recent_projects()
        if rec:
            last = Path(rec[0])
            call_later(win, lambda: None if win.project_path is not None else win.open_project(last, quiet=True))
    pending.clear()


def run(argv: list[str] | None = None) -> int:
    """Start the interface and return the exit code. argv: the arguments after the program name (default
    sys.argv[1:]); the first one that is not an option is the project file to open."""
    from halosaxs.logsetup import setup_logging
    from halosaxs.app import crash
    args = [str(a) for a in (sys.argv[1:] if argv is None else argv)]
    given = [Path(a).absolute() for a in args if not a.startswith("-")]      # before the working directory may change
    project = given or None
    setup_logging()
    fix_working_dir()
    app = create_app([sys.argv[0] if sys.argv and sys.argv[0] else APP_NAME] + args)
    crash.install()
    win = MainWindow()
    win.show()
    open_at_start(win, project)
    code = app.exec()
    if not shutdown_app(app, win, wait_s=EXIT_WAIT_S):
        # a job stuck in one call (a share that does not answer): deleting the application under its running thread
        # would abort the process; end it now with the window's exit code instead
        end_process(code)
    return code


def end_process(code: int) -> None:
    """End the process at once with `code`, the logs flushed: no interpreter teardown and, on Windows, no DLL detach
    either (Qt's global destructors would run with the application and a thread still alive)."""
    import logging
    logging.shutdown()
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:                  # None in a windowed frozen app
            stream.flush()
    if sys.platform.startswith("win"):
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateProcess(k32.GetCurrentProcess(), code)
    os._exit(code)


if __name__ == "__main__":
    raise SystemExit(run())
