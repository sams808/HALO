"""Window actions and menu entries added from anywhere, without editing main.py, and the Keyboard shortcuts dialog.

    shortcuts.add(self, "Fit the selected curve", "Ctrl+F", self.fit_selected, section="Models")
    shortcuts.add(self, "Export tables…", None, self.export_tables, menu="file", section="File")
    recent = shortcuts.add_menu(self, "Open recent", "file")

menu is one of the main window's menus ('file', 'view', 'help'). Without a menu, the action belongs to `owner` and its
shortcut works while `owner` is visible in the active window (Qt.WindowShortcut). The QActions are children of
`owner`, so they live exactly as long as it does; nothing is kept at module level. An owner that is not inside the
main window yet (a page built before the window adds it) is placed when the window calls adopt(). Every action added
here is listed by registered(window); the Keyboard shortcuts dialog reads every action of the window that has a
shortcut, grouped by `section`.
"""
from __future__ import annotations

import re
import sys
from typing import Callable

from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QMenu, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

MENUS = ("file", "view", "help")
PROP_REGISTERED = "halo_shortcut"         # set on every QAction made by add()
PROP_SECTION = "halo_section"             # its group in the shortcuts list
PROP_MENU = "halo_menu"                   # the main-window menu it belongs in ('' = none)
PROP_PLACED = "halo_placed"               # already inserted into that menu

# a modifier chord written in a text: 'Ctrl+Shift+A', 'Ctrl+PgUp', 'Alt+Up', 'Ctrl+/', 'Shift+Enter' (not 'Shift+click')
_CHORD = re.compile(r"\b((?:(?:Ctrl|Shift|Alt|Meta)\+)+(?:F\d{1,2}\b|PgUp\b|PgDown\b|Return\b|Enter\b|Up\b|Down\b|Left\b|"
                    r"Right\b|Del\b|Delete\b|Esc\b|Tab\b|Space\b|[A-Z0-9](?![A-Za-z])|[/\[\]+\-](?!\w)))")


# Ctrl written as a word, not in a chord: 'hold Ctrl', 'Ctrl-click', 'Ctrl+click' (a click, not a key)
_CTRL_CLICK = re.compile(r"\bCtrl\+(?=(?:click|drag)\b)")
_CTRL_WORD = re.compile(r"\bCtrl\b(?!\+)")


def native_text(text: str) -> str:
    """The shortcuts named in a user-visible text, written the way this platform writes them. Unchanged on Windows and
    Linux; on macOS, where Qt maps Ctrl to Command, 'Ctrl+Shift+A' reads '⇧⌘A' and 'Alt+Up' reads '⌥↑', as in the
    menus, and Ctrl written as a word reads ⌘ ('hold ⌘', '⌘-click': a Control-click is a right-click on a Mac).
    Texts and manuals are written with the Windows names; every place that shows one passes it
    through here."""
    if sys.platform != "darwin" or not text or "Ctrl" not in text and "+" not in text:
        return text
    if "+" in text:
        text = _CTRL_CLICK.sub("⌘-", text)
        text = _CHORD.sub(lambda m: _native_chord(m.group(1)) or m.group(1), text)
    return _CTRL_WORD.sub("⌘", text)


def _native_chord(chord: str) -> str:
    return QKeySequence(chord).toString(QKeySequence.NativeText)


def delete_keys() -> list[QKeySequence]:
    """Delete, plus Backspace on macOS, whose 'delete' key is Backspace (Fn+delete is the forward Delete)."""
    keys = [QKeySequence("Delete")]
    if sys.platform == "darwin":
        keys.append(QKeySequence("Backspace"))
    return keys


def fullscreen_keys() -> list[QKeySequence]:
    """Full screen: F11 on Windows and Linux; Ctrl+Cmd+F on macOS, where F11 shows the desktop (Mission Control) and
    is a volume key without fn. Qt writes Command as 'Ctrl' and Control as 'Meta' on macOS."""
    return [QKeySequence("Ctrl+Meta+F" if sys.platform == "darwin" else "F11")]


def _main_window(owner: QObject) -> QWidget | None:
    """The window with the `menus` dict (MainWindow) that owns `owner`, None while `owner` is not inside one yet."""
    w = owner if isinstance(owner, QWidget) else None
    while w is not None:
        top = w.window()
        if isinstance(getattr(top, "menus", None), dict):
            return top
        w = top.parentWidget()
    return None


def _menu_of(window: QWidget, name: str) -> QMenu | None:
    m = window.menus.get(name) if window is not None else None
    return m if isinstance(m, QMenu) else None


def _insert(window: QWidget, name: str, item) -> bool:
    """Put a QAction or a QMenu into the window's menu `name`, before its anchor (window.menu_anchors) when it has one."""
    menu = _menu_of(window, name)
    if menu is None:
        return False
    anchor = getattr(window, "menu_anchors", {}).get(name)
    if isinstance(item, QMenu):
        if anchor is not None:
            menu.insertMenu(anchor, item)
        else:
            menu.addMenu(item)
    else:
        if anchor is not None:
            menu.insertAction(anchor, item)
        else:
            menu.addAction(item)
    item.setProperty(PROP_PLACED, True)
    return True


def add(owner: QObject, text: str, key, slot: Callable, menu: str | None = None, section: str | None = None,
        context=Qt.WindowShortcut) -> QAction:
    """A QAction with a shortcut (`key`: a str, a QKeySequence, a StandardKey or None) that calls `slot`.

    With `menu`, it is an entry of that main-window menu; otherwise the owner carries it."""
    if menu is not None and menu not in MENUS:
        raise ValueError(f"menu must be one of {MENUS}, not {menu!r}")
    a = QAction(text, owner)
    if key is not None and key != "":
        a.setShortcut(key if isinstance(key, QKeySequence) else QKeySequence(key))
    a.setShortcutContext(context)
    a.setMenuRole(QAction.NoRole)
    a.triggered.connect(lambda _checked=False: slot())
    a.setProperty(PROP_REGISTERED, True)
    a.setProperty(PROP_SECTION, section or (menu.capitalize() if menu else "General"))
    a.setProperty(PROP_MENU, menu or "")
    if menu is None:
        if isinstance(owner, QWidget):
            owner.addAction(a)
    else:
        win = _main_window(owner)
        if win is not None:
            _insert(win, menu, a)
    return a


def add_menu(owner: QObject, title: str, menu: str) -> QMenu:
    """A submenu `title` in the main-window menu `menu` (for example File > Open recent), owned by `owner`."""
    if menu not in MENUS:
        raise ValueError(f"menu must be one of {MENUS}, not {menu!r}")
    m = QMenu(title, owner if isinstance(owner, QWidget) else None)
    m.setProperty(PROP_MENU, menu)
    win = _main_window(owner)
    if win is not None:
        _insert(win, menu, m)
    return m


def adopt(window: QWidget) -> int:
    """Place the menu entries and submenus added before their owner was inside `window`. Returns how many."""
    n = 0
    items = [a for a in window.findChildren(QAction) if a.property(PROP_REGISTERED)]
    items += [m for m in window.findChildren(QMenu) if m.property(PROP_MENU)]
    for item in items:
        name = item.property(PROP_MENU)
        if name and not item.property(PROP_PLACED) and _insert(window, name, item):
            n += 1
    return n


def registered(window: QWidget) -> list[QAction]:
    """Every action add() made for this window (its owners are inside it), in creation order."""
    return [a for a in window.findChildren(QAction) if a.property(PROP_REGISTERED)]


def section_of(action: QAction) -> str:
    return str(action.property(PROP_SECTION) or "General")


# ----------------------------------------------------------------------------- the Keyboard shortcuts dialog
SECTION_ORDER = ("File", "View", "Go to", "Help", "General")


def shortcut_rows(window) -> list[tuple[str, str, str, list]]:
    """[(section, action text, shortcut text, [actions])] for every visible QAction with a shortcut in the window,
    grouped by section (add()'s section, else the action's own), identical entries merged."""
    rows: dict[tuple[str, str, str], list] = {}
    for a in window.findChildren(QAction):
        seqs = [q for q in a.shortcuts() if not q.isEmpty()]
        if not seqs or not a.isVisible():
            continue
        text = a.text().replace("&", "").strip() or a.toolTip() or "(unnamed)"
        keys = ", ".join(q.toString(QKeySequence.NativeText) for q in seqs)
        rows.setdefault((section_of(a), text, keys), []).append(a)
    order = {name: i for i, name in enumerate(SECTION_ORDER)}
    return [(sec, t, k, acts) for (sec, t, k), acts in sorted(rows.items(), key=lambda kv: (order.get(kv[0][0], 50),
                                                                                             kv[0][0]))]


class ShortcutsDialog(QDialog):
    """Help > Keyboard shortcuts: generated from the window's actions, so it is never out of date."""

    def __init__(self, window, parent: QWidget | None = None):
        super().__init__(parent or window)
        from halosaxs import APP_NAME
        from halosaxs.app.widgets import explain_buttons
        self.setWindowTitle(f"{APP_NAME} keyboard shortcuts")
        self.rows = shortcut_rows(window)
        lay = QVBoxLayout(self)
        self.table = QTableWidget(len(self.rows), 3)
        self.table.setHorizontalHeaderLabels(["Section", "Action", "Shortcut"])
        self.table.setAccessibleName("keyboard shortcuts")
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        for r, (section, text, keys, _acts) in enumerate(self.rows):
            for c, v in enumerate((section, text, keys)):
                self.table.setItem(r, c, QTableWidgetItem(v))
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.table, 1)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        box.rejected.connect(self.reject)
        box.accepted.connect(self.accept)
        explain_buttons(box)
        lay.addWidget(box)
        self.resize(560, 560)

    def text(self) -> str:
        return "\n".join(f"{sec}\t{t}\t{k}" for sec, t, k, _a in self.rows)
