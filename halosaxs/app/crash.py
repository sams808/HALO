"""Unexpected errors: logged to the log file and shown in a dialog with the details, instead of a silent failure
(the frozen app has no console). The hooks are installed by `halosaxs.app.main.run()` only, never in tests; failed
background jobs call show_error (rate-limited) themselves."""
from __future__ import annotations

import logging
import sys
import threading
import time
import traceback

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import QApplication, QMessageBox

log = logging.getLogger("halosaxs.crash")
_STATE = {"showing": False, "last": -1e9}
RATE_LIMIT_S = 3.0          # DEFAULT: at most one error dialog every 3 s (a failing loop never floods the screen)


def open_log_folder() -> None:
    from halosaxs.logsetup import log_dir
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_dir())))


def show_error(title: str, text: str, details: str = "") -> None:
    """A dialog with the message, the details (traceback) and 'Copy details' / 'Open log folder'."""
    if _STATE["showing"] or QApplication.instance() is None:
        log.info("error dialog not shown (one is open): %s", text)
        return
    now = time.monotonic()
    if now - _STATE["last"] < RATE_LIMIT_S:
        log.info("error dialog rate-limited: %s", text)
        return
    _STATE["last"] = now
    _STATE["showing"] = True
    try:
        box = QMessageBox(QApplication.activeWindow())
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle(title)
        box.setText(text)
        from halosaxs.logsetup import log_file
        box.setInformativeText(f"The details are in the log file:\n{log_file()}")
        if details:
            box.setDetailedText(details)
        copy = box.addButton("Copy details", QMessageBox.ActionRole)
        logs = box.addButton("Open log folder", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        box.exec()
        if box.clickedButton() is copy:
            QGuiApplication.clipboard().setText(f"{title}\n{text}\n\n{details}")
        elif box.clickedButton() is logs:
            open_log_folder()
    finally:
        _STATE["showing"] = False


def _hook(exc_type, exc, tb) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    details = "".join(traceback.format_exception(exc_type, exc, tb))
    log.error("unexpected error\n%s", details)
    QTimer.singleShot(0, lambda: show_error("HALO: unexpected error", f"{exc_type.__name__}: {exc}", details))


def _thread_hook(args) -> None:
    details = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
    log.error("unexpected error in thread %s\n%s", getattr(args.thread, "name", "?"), details)


def install() -> None:
    sys.excepthook = _hook
    threading.excepthook = _thread_hook
