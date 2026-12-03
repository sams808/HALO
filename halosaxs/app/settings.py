"""QSettings with an escape hatch for tests: HALO_SETTINGS_DIR -> an ini file there, never the user's real registry /
plist (QSettings(org, app) ignores setDefaultFormat, so the path form is the only safe one)."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QSettings

from halosaxs import APP_NAME
from halosaxs.app import ORG_NAME

RECENT_MAX = 10


def settings() -> QSettings:
    d = os.environ.get("HALO_SETTINGS_DIR")
    if d:
        Path(d).mkdir(parents=True, exist_ok=True)
        return QSettings(str(Path(d) / "halo.ini"), QSettings.IniFormat)
    return QSettings(ORG_NAME, APP_NAME)


def recent_projects() -> list[str]:
    """The project files opened last, most recent first."""
    v = settings().value("recent_projects", [])
    if isinstance(v, str):
        v = [v]
    return [str(p) for p in (v or []) if p]


def remember_project(path: Path) -> None:
    s = settings()
    lst = [str(path)] + [p for p in recent_projects() if p != str(path)]
    s.setValue("recent_projects", lst[:RECENT_MAX])
    s.sync()


def forget_project(path: Path) -> None:
    """Drop a project from the recent list (a file that no longer exists)."""
    s = settings()
    s.setValue("recent_projects", [p for p in recent_projects() if p != str(path)])
    s.sync()
