"""Settings dialog: the few defaults of the interface, stored in QSettings (see halosaxs.app.settings). What a fit
does is set in the project file, never here.

get(key) reads a setting with its default. on_settings_changed(owner, fn) calls fn() after the dialog is accepted.
A page adds its own defaults by putting them in DEFAULTS before the first get().
"""
from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QObject, Signal, Slot
from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QVBoxLayout, QWidget

from halosaxs.app.settings import settings

DEFAULTS = {
    "appearance": "system",          # system / light / dark
    "text_size": "normal",           # normal / large / larger
    "open_last_project": True,
    "workspace_dir": "",             # where new projects are written ("" = Documents/HALO)
}
APPEARANCES = (("system", "follow the system"), ("light", "light"), ("dark", "dark"))
TEXT_SIZE_LABELS = (("normal", "normal"), ("large", "large"), ("larger", "larger"))


def get(key: str):
    v = settings().value(key, DEFAULTS[key])
    d = DEFAULTS[key]
    if isinstance(d, bool):
        return v in (True, "true", "True", 1, "1")
    if isinstance(d, float):
        try:
            return float(v)
        except (TypeError, ValueError):
            return d
    return str(v)


def workspace_dir():
    """The folder new projects are written into (never the data folder): HALO_WORKSPACE_DIR, else the folder chosen in
    Settings, else Documents/HALO."""
    import os
    from pathlib import Path
    from halosaxs.app.intake import default_workspace
    if os.environ.get("HALO_WORKSPACE_DIR"):
        return Path(os.environ["HALO_WORKSPACE_DIR"])
    chosen = get("workspace_dir").strip()
    if chosen:
        return Path(chosen)
    from PySide6.QtCore import QStandardPaths
    docs = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
    return Path(docs) / "HALO" if docs else default_workspace()


class SettingsNotifier(QObject):
    changed = Signal()


def notifier() -> SettingsNotifier | None:
    """Lives as a child of the QApplication (never at module level)."""
    app = QCoreApplication.instance()
    if app is None:
        return None
    n = app.findChild(SettingsNotifier, "halo_settings_notifier")
    if n is None:
        n = SettingsNotifier(app)
        n.setObjectName("halo_settings_notifier")
    return n


class _Hook(QObject):
    def __init__(self, owner: QObject, fn):
        super().__init__(owner)
        self._fn = fn

    @Slot()
    def fire(self) -> None:
        try:
            self._fn()
        except RuntimeError:            # the owner's C++ side is already gone
            pass


def on_settings_changed(owner: QObject, fn) -> None:
    """Call fn() each time the Settings dialog is accepted, for as long as `owner` lives."""
    n = notifier()
    if n is not None:
        n.changed.connect(_Hook(owner, fn).fire)


class SettingsDialog(QDialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        from halosaxs import APP_NAME
        from halosaxs.app.widgets import explain_buttons
        self.setWindowTitle(f"{APP_NAME} settings")
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.form = form
        self.appearance = QComboBox()
        for key, label in APPEARANCES:
            self.appearance.addItem(label, key)
        self.appearance.setCurrentIndex(max(0, self.appearance.findData(get("appearance"))))
        self.appearance.setToolTip("Light or dark colours, or the choice of the system")
        form.addRow("appearance", self.appearance)
        self.text_size = QComboBox()
        for key, label in TEXT_SIZE_LABELS:
            self.text_size.addItem(label, key)
        self.text_size.setCurrentIndex(max(0, self.text_size.findData(get("text_size"))))
        self.text_size.setToolTip("The size of every text of the window, plots included")
        form.addRow("text size", self.text_size)
        self.open_last = QCheckBox("open the last project at start")
        self.open_last.setChecked(get("open_last_project"))
        form.addRow("", self.open_last)
        from PySide6.QtWidgets import QHBoxLayout, QLineEdit, QPushButton
        self.workspace = QLineEdit(get("workspace_dir"))
        self.workspace.setPlaceholderText(str(workspace_dir()))
        self.workspace.setToolTip("Where HALO writes the project it creates around curves you open (project.json, its "
                                  "samples table and its output folder). Never the folder of the data. Empty: Documents/HALO.")
        self.workspace.setAccessibleName("folder for new projects")
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._browse_workspace)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.workspace, 1)
        row.addWidget(browse)
        holder = QWidget()
        holder.setLayout(row)
        form.addRow("new projects in", holder)
        lay.addLayout(form)
        note = QLabel("What a fit does (options, references, contrasts, figures) is set in the project file, not here.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        lay.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        explain_buttons(buttons)
        lay.addWidget(buttons)
        self.setMinimumWidth(420)

    def _browse_workspace(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        folder = QFileDialog.getExistingDirectory(self, "Folder for new projects", self.workspace.text() or str(workspace_dir()))
        if folder:
            self.workspace.setText(folder)

    def accept(self) -> None:
        s = settings()
        s.setValue("workspace_dir", self.workspace.text().strip())
        s.setValue("open_last_project", self.open_last.isChecked())
        s.setValue("appearance", self.appearance.currentData())
        s.setValue("text_size", self.text_size.currentData())
        s.sync()
        from halosaxs.app.theme import apply_theme
        apply_theme()
        n = notifier()
        if n is not None:
            n.changed.emit()
        super().accept()
