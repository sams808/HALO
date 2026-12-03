"""Jump to a page from anywhere: empty-state buttons, findings that point at another page.

    nav.go(self, "models")

The main window is found from the widget (also through a dialog's parent), so no page needs a reference to it.
"""
from __future__ import annotations

import gc
import logging

from PySide6.QtWidgets import QApplication, QWidget

log = logging.getLogger("halosaxs.nav")


def top_level_widgets() -> list[QWidget]:
    """QApplication.topLevelWidgets() with the garbage collector paused while the Python wrappers are made: a
    collection triggered by that allocation can delete a parentless, Python-owned widget (a dropped dialog, a plot
    menu) that the C++ list still points to, and the next wrapper then reads freed memory (segfault seen on Python
    3.11 CI). The returned list holds references, so nothing in it is collected afterwards."""
    if QApplication.instance() is None:
        return []
    enabled = gc.isenabled()
    gc.disable()
    try:
        return list(QApplication.topLevelWidgets())
    finally:
        if enabled:
            gc.enable()


def window_of(widget: QWidget | None):
    """The main window (the one with navigate()) that holds `widget`, else the application's only main window."""
    w = widget
    while w is not None:
        top = w.window()
        if hasattr(top, "navigate"):
            return top
        w = top.parentWidget()
    wins = [t for t in top_level_widgets() if hasattr(t, "navigate")]
    return wins[0] if len(wins) == 1 else None


def go(widget: QWidget | None, page: str, **target) -> None:
    """Show `page` (MainWindow.navigate); `target` is passed on to the page's own navigate(**target) when it has one."""
    win = window_of(widget)
    if win is None:
        log.info("nav.go(%s): no main window found", page)
        return
    win.navigate(page, **target)


def open_project_dialog(widget: QWidget | None) -> None:
    """The Open project… dialog of the main window (empty-state buttons)."""
    win = window_of(widget)
    if win is not None and hasattr(win, "choose_project"):
        win.choose_project()
    else:
        log.info("open project: no main window found")


def call(widget: QWidget | None, page: str, method: str) -> None:
    """Call a method of another page (for example from an empty-state button)."""
    win = window_of(widget)
    target = getattr(win, "pages", {}).get(page) if win is not None else None
    fn = getattr(target, method, None)
    if callable(fn):
        fn()
