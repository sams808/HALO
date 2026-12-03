"""About dialog: the mark, the name and version, what HALO is, the author and licence, the library versions."""
from __future__ import annotations

import platform
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from halosaxs import APP_NAME, __version__
from halosaxs.app.icons import mark_pixmap
from halosaxs.app.theme import TOKENS, on_theme_changed

DESCRIPTION = "Small-angle X-ray scattering of powders and glasses in absolute units"
AUTHOR = "Sami Soudani"
LICENCE = "MIT licence"
LIBRARIES = ("numpy", "scipy", "lmfit", "pandas", "matplotlib", "xraydb", "fabio", "PySide6", "pyqtgraph")


def library_versions() -> list[tuple[str, str]]:
    """(name, version) of each library HALO runs on, read from the installed distributions (nothing is imported);
    one that is not installed is left out."""
    from importlib import metadata
    out = []
    for name in LIBRARIES:
        try:
            out.append((name, metadata.version(name)))
        except metadata.PackageNotFoundError:
            continue
    return out


def versions_text() -> str:
    libs = " · ".join(f"{n} {v}" for n, v in library_versions())
    return (f"{APP_NAME} {__version__} · Python {sys.version.split()[0]} · {platform.system()} {platform.machine()}\n"
            f"{libs}")


class AboutDialog(QDialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        from halosaxs.app.widgets import explain_buttons
        self.setWindowTitle(f"About {APP_NAME}")
        lay = QVBoxLayout(self)
        lay.setSpacing(12)
        top = QHBoxLayout()
        mark = QLabel()
        mark.setPixmap(mark_pixmap(96))
        mark.setAccessibleName(f"{APP_NAME} logo")
        top.addWidget(mark)
        self.title = QLabel()
        self.title.setTextFormat(Qt.RichText)
        self.title.setWordWrap(True)
        top.addWidget(self.title, 1)
        lay.addLayout(top)
        self.versions = ver = QLabel(versions_text())
        ver.setObjectName("muted")
        ver.setWordWrap(True)
        ver.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(ver)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Close).setDefault(True)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        explain_buttons(buttons)
        lay.addWidget(buttons)
        self.setMinimumWidth(560)
        self._fill()
        on_theme_changed(self, lambda _s: self._fill())

    def text(self) -> str:
        """Everything the dialog says, as plain text (tests, screen readers)."""
        return (f"{APP_NAME}\n{DESCRIPTION}\nversion {__version__} · {AUTHOR} · {LICENCE}\n"
                f"{self.versions.text()}")

    def _fill(self) -> None:
        """The title block, whose muted line takes its colour from the theme."""
        self.title.setText(f"<b style='font-size:22px;letter-spacing:3px'>{APP_NAME}</b><br>{DESCRIPTION}<br>"
                           f"<span style='color:{TOKENS['muted']}'>version {__version__} · {AUTHOR} · {LICENCE}</span>")
