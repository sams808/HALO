"""The desktop interface of HALO (PySide6 + pyqtgraph; `pip install halo-saxs[gui]`).

Nothing here is imported by the engine (halosaxs.core) or by the command line unless the interface is started, and
importing this package does not import Qt.
"""
import sys
from pathlib import Path

ORG_NAME = "HALO"                    # QSettings organisation (see halosaxs.app.settings)


def resources_dir() -> Path:
    """The folder of the bundled files (style-sheet images, documents): the only way a module finds them.

    - frozen build (PyInstaller onedir): <sys._MEIPASS>/halosaxs/resources, or _internal/halosaxs/resources next to
      the executable; in a macOS .app, Contents/Resources/halosaxs/resources is tried as well;
    - source checkout or installed package: halosaxs/resources.
    """
    if getattr(sys, "frozen", False):
        candidates = []
        base = getattr(sys, "_MEIPASS", None)
        if base:
            candidates.append(Path(base) / "halosaxs" / "resources")
        exe = Path(sys.executable).resolve()
        candidates.append(exe.parent / "_internal" / "halosaxs" / "resources")
        candidates.append(exe.parent.parent / "Resources" / "halosaxs" / "resources")
        for c in candidates:
            if c.is_dir():
                return c
    return Path(__file__).resolve().parent.parent / "resources"
