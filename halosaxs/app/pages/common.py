"""What the five pages share: number formats, the data table (sortable, right-click copy), the curve list with its
chips, the legend row under a plot, log-log drawing helpers and the one way a page starts engine work.

Nothing here computes a result: the formats turn the engine's numbers into text, the drawing helpers turn its arrays
into log coordinates (I q⁴ is the same presentation transform the engine's own fit figures use).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSize, QUrl, Qt, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QGuiApplication, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QListWidget, QListWidgetItem, QMenu,
                               QRadioButton, QSizePolicy, QTableWidget, QTableWidgetItem, QWidget)

from halosaxs.app import theme
from halosaxs.app.widgets import Chip, ElidedLabel, FlowLayout

DASH = "–"                           # a missing value
Q_UNIT = "Å⁻¹"
Q_LABEL = f"q ({Q_UNIT})"
I_LABEL = "I (cm⁻¹)"
IQ4_LABEL = "I·q⁴ (cm⁻¹ Å⁻⁴)"
NO_STRUCTURE = "no structure detected"

COMPONENT_NAMES = {"grain": "grain law", "flat": "flat level", "oz": "Ornstein-Zernike term"}
COMPONENT_FAMILY = {"sph": "SPH", "ts": "TS", "dab": "DAB", "uni": "UNI", "uni2": "UNI2"}


# ----------------------------------------------------------------------------- formats
def missing(v) -> bool:
    if v is None:
        return True
    try:
        return isinstance(v, (float, np.floating)) and math.isnan(float(v))
    except (TypeError, ValueError):
        return False


def num(v, sig: int = 4) -> str:
    """A number with `sig` significant digits ('–' when missing)."""
    if missing(v) or (isinstance(v, str) and not v.strip()):
        return DASH
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, str):
        return v
    v = float(v)
    if math.isinf(v):
        return "∞" if v > 0 else "−∞"
    return f"{v:.{sig}g}".replace("-", "−")


def fixed(v, digits: int = 1) -> str:
    """A number with a fixed count of decimals (BIC and its differences: '54274.8', never '5.427e+04')."""
    if missing(v):
        return DASH
    return f"{float(v):.{digits}f}".replace("-", "−")


def pm(v, err, sig: int = 4) -> str:
    """value ± standard error (the value alone when the error is missing)."""
    if missing(v):
        return DASH
    if missing(err):
        return num(v, sig)
    return f"{num(v, sig)} ± {num(err, 2)}"


def percent(v, digits: int = 1) -> str:
    """A relative change as a signed percentage."""
    if missing(v):
        return DASH
    x = 100.0 * float(v)
    if abs(x) < 0.5 * 10 ** -digits:
        x = 0.0
    return f"{x:+.{digits}f} %".replace("-", "−")


def bounds(lo, hi) -> str:
    if missing(lo) and missing(hi):
        return DASH
    return f"{num(lo)} … {num(hi)}"


def size_text(n) -> str:
    if n is None:
        return DASH
    n = float(n)
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return DASH


def value_text(v) -> str:
    """An option value as the project file writes it."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(value_text(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {value_text(x)}" for k, x in v.items()) + "}"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def model_title(state, curve: str, key: str) -> str:
    """The engine's plain title of a candidate ('TS' -> 'Teubner-Strey'), read from its comparison table."""
    df = getattr(state, "comparison", None)
    if df is not None and len(df) and "title" in df:
        rows = df[(df["curve"] == curve) & (df["model"] == key)]
        if len(rows) and isinstance(rows.iloc[0]["title"], str):
            return rows.iloc[0]["title"]
    return key


def component_name(key: str) -> str:
    from halosaxs.core.fit_workflow import FAMILY_TITLES
    if key in COMPONENT_NAMES:
        return COMPONENT_NAMES[key]
    return FAMILY_TITLES.get(COMPONENT_FAMILY.get(key, key), key)


def retained_text(cr) -> str:
    """What a curve's list chip says: the retained model's key, or 'no structure detected' when it is the base."""
    return cr.retained if cr.structural else NO_STRUCTURE


def gate_chip(cr, info=None) -> tuple[str, str]:
    """(text, tone) of the gate of a curve, in the engine's words."""
    if cr is None:
        if info is not None and not info.reference:
            return "not fitted", "muted"
        return "not fitted", "muted"
    g = cr.gate
    if g.method == "is reference":
        return "reference", "muted"
    if g.method == "no reference":
        return "no reference", "muted"
    if g.method == "none":
        return "gate disabled", "muted"
    return ("gate passed", "ok") if g.passed else ("gate not passed", "muted")


# ----------------------------------------------------------------------------- the data table
class _Item(QTableWidgetItem):
    """A cell that sorts by its number when it has one."""

    def __lt__(self, other) -> bool:
        a, b = self.data(Qt.UserRole + 1), other.data(Qt.UserRole + 1)
        if a is not None and b is not None:
            try:
                return float(a) < float(b)
            except (TypeError, ValueError):
                pass
        if a is None and b is not None:
            return False                        # missing values after the numbers
        if b is None and a is not None:
            return True
        return self.text().lower() < other.text().lower()


def cell(text, sort=None, tone: str | None = None, tip: str = "", bold: bool = False, icon: bool = True,
         right: bool = False, edit: bool = False) -> dict:
    return {"text": str(text), "sort": sort, "tone": tone, "tip": tip, "bold": bold, "icon": icon, "right": right,
            "edit": edit}


def fcell(v, digits: int = 1, **kw) -> dict:
    """A right-aligned fixed-decimal cell that sorts by its value."""
    return cell(fixed(v, digits), sort=None if missing(v) else float(v), right=True, **kw)


def ncell(v, sig: int = 4, **kw) -> dict:
    """A right-aligned number cell that sorts by its value."""
    return cell(num(v, sig), sort=None if missing(v) else float(v), right=True, **kw)


STRETCH_FLOOR = 110                  # the stretching column of a table is never narrower than this (px at normal size)


class DataTable(QTableWidget):
    """A read-only table: sortable, whole rows selected, right-click → Copy cell / Copy row / Copy table
    (tab-separated, with the header). Rows carry a key (row_key) that survives sorting."""

    row_picked = Signal(str)
    cell_edited = Signal(str, str, str)      # row key, column title, the text typed (cells filled with edit=True)

    def __init__(self, sortable: bool = True, parent: QWidget | None = None):
        super().__init__(0, 0, parent)
        self._sortable = sortable
        self._filling = False
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setAlternatingRowColors(True)
        self.setWordWrap(False)
        self.verticalHeader().setVisible(False)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.itemSelectionChanged.connect(self._picked)
        self.itemChanged.connect(self._changed)
        self.horizontalHeader().setHighlightSections(False)
        self.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        theme.on_theme_changed(self, lambda _s: theme.refill_tones(self))

    # ------------------------------------------------------------------ filling
    def fill(self, headers: list, rows: list, keys: list | None = None, stretch: int | None = None,
             header_tips: list | None = None) -> None:
        """headers: the column titles; rows: lists of cells (a str, or cell(...)); keys: one per row."""
        self._filling = True
        try:
            self.setSortingEnabled(False)
            editable = False
            self.clear()
            self.setColumnCount(len(headers))
            self.setRowCount(len(rows))
            self.setHorizontalHeaderLabels([str(h) for h in headers])
            for c, tip in enumerate(header_tips or []):
                if tip and self.horizontalHeaderItem(c) is not None:
                    self.horizontalHeaderItem(c).setToolTip(tip)
            for r, row in enumerate(rows):
                for c, spec in enumerate(row):
                    d = spec if isinstance(spec, dict) else cell(spec)
                    it = _Item(d["text"])
                    if d["sort"] is not None:
                        it.setData(Qt.UserRole + 1, d["sort"])
                    if d["right"]:
                        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    if d["tip"]:
                        it.setToolTip(d["tip"])
                    elif len(d["text"]) > 16:
                        it.setToolTip(d["text"])
                    if d["bold"]:
                        f = QFont(it.font())
                        f.setBold(True)
                        it.setFont(f)
                    if d["tone"]:
                        theme.set_item_tone(it, d["tone"], icon=d["icon"])
                    if d.get("edit"):
                        editable = True
                    else:
                        it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                    if c == 0:
                        it.setData(Qt.UserRole, keys[r] if keys else str(r))
                    self.setItem(r, c, it)
            head = self.horizontalHeader()
            for c in range(len(headers)):
                head.setSectionResizeMode(c, QHeaderView.ResizeToContents)
            self.setEditTriggers((QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
                                  | QAbstractItemView.SelectedClicked) if editable else QAbstractItemView.NoEditTriggers)
            self._stretch = (len(headers) - 1 if stretch is None else stretch) if headers else -1
            self._place_stretch()
            self.setSortingEnabled(self._sortable)
            if self._sortable:
                head.setSortIndicator(-1, Qt.AscendingOrder)
        finally:
            self._filling = False

    def _place_stretch(self) -> None:
        """One column takes the free width (its text elides, the full text is its tooltip); when not even
        STRETCH_FLOOR pixels are left for it, every column keeps its content width and the table scrolls sideways."""
        s = getattr(self, "_stretch", -1)
        head = self.horizontalHeader()
        if s < 0 or s >= self.columnCount():
            return
        want = max(self.sizeHintForColumn(s), head.sectionSizeHint(s))
        others = sum(max(self.sizeHintForColumn(c), head.sectionSizeHint(c)) for c in range(self.columnCount()) if c != s)
        room = self.viewport().width() - others
        mode = QHeaderView.Stretch if room >= min(want, theme.px(STRETCH_FLOOR)) else QHeaderView.ResizeToContents
        if head.sectionResizeMode(s) != mode:
            head.setSectionResizeMode(s, mode)

    def resizeEvent(self, ev) -> None:          # noqa: N802
        super().resizeEvent(ev)
        self._place_stretch()

    # ------------------------------------------------------------------ rows and keys
    def row_key(self, row: int) -> str:
        it = self.item(row, 0)
        return "" if it is None else str(it.data(Qt.UserRole))

    def keys(self) -> list[str]:
        return [self.row_key(r) for r in range(self.rowCount())]

    def row_of(self, key: str) -> int:
        return next((r for r in range(self.rowCount()) if self.row_key(r) == str(key)), -1)

    def current_key(self) -> str:
        rows = sorted({i.row() for i in self.selectedIndexes()})
        cur = self.currentRow()
        if cur in rows:                         # with several rows selected: the one clicked last
            return self.row_key(cur)
        return self.row_key(rows[0]) if rows else ""

    def select_key(self, key: str, quiet: bool = False) -> bool:
        r = self.row_of(key)
        if r < 0:
            return False
        was = self._filling
        self._filling = quiet or was
        try:
            self.selectRow(r)
        finally:
            self._filling = was
        return True

    def _picked(self) -> None:
        if not self._filling:
            key = self.current_key()
            if key:
                self.row_picked.emit(key)

    def _changed(self, item) -> None:
        if not self._filling and item is not None:
            self.cell_edited.emit(self.row_key(item.row()), self.headers()[item.column()], item.text())

    def selected_keys(self) -> list[str]:
        """The keys of every selected row, top to bottom."""
        return [self.row_key(r) for r in sorted({i.row() for i in self.selectedIndexes()})]

    def select_keys(self, keys) -> None:
        """Select these rows without telling anyone (after a refill)."""
        was = self._filling
        self._filling = True
        try:
            self.clearSelection()
            mode = self.selectionMode()
            self.setSelectionMode(QAbstractItemView.MultiSelection)
            for k in keys:
                r = self.row_of(k)
                if r >= 0:
                    self.selectRow(r)
            self.setSelectionMode(mode)
        finally:
            self._filling = was

    def edit_cell(self, key: str, header: str, text: str) -> None:
        """Type `text` into a cell as the user would (the edit is announced through cell_edited)."""
        r, hs = self.row_of(key), self.headers()
        if r >= 0 and header in hs:
            self.item(r, hs.index(header)).setText(text)

    # ------------------------------------------------------------------ text
    def headers(self) -> list[str]:
        return [self.horizontalHeaderItem(c).text() if self.horizontalHeaderItem(c) else "" for c in range(self.columnCount())]

    def cell_text(self, row: int, col: int) -> str:
        it = self.item(row, col)
        return "" if it is None else it.text()

    def text_of(self, key: str, header: str) -> str:
        """The text of the cell in the row `key`, column titled `header`."""
        r, hs = self.row_of(key), self.headers()
        return self.cell_text(r, hs.index(header)) if r >= 0 and header in hs else ""

    def row_text(self, row: int) -> str:
        return "\t".join(self.cell_text(row, c) for c in range(self.columnCount()))

    def table_text(self) -> str:
        lines = ["\t".join(self.headers())] + [self.row_text(r) for r in range(self.rowCount())]
        return "\n".join(lines)

    def all_text(self) -> str:
        return self.table_text()

    # ------------------------------------------------------------------ copy
    def copy_cell(self, row: int, col: int) -> str:
        return _to_clipboard(self.cell_text(row, col))

    def copy_row(self, row: int) -> str:
        return _to_clipboard(self.row_text(row))

    def copy_table(self) -> str:
        return _to_clipboard(self.table_text())

    def context_actions(self, row: int, col: int) -> list:
        acts = []
        if row >= 0 and col >= 0:
            acts.append(("Copy cell", lambda: self.copy_cell(row, col)))
            acts.append(("Copy row", lambda: self.copy_row(row)))
        acts.append(("Copy table", self.copy_table))
        return acts

    def _menu(self, pos) -> None:
        idx = self.indexAt(pos)
        menu = QMenu(self)
        for text, fn in self.context_actions(idx.row(), idx.column()):
            menu.addAction(text).triggered.connect(lambda _=False, f=fn: f())
        menu.exec(self.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def keyPressEvent(self, ev) -> None:        # noqa: N802
        if ev.matches(QKeySequence.Copy):
            rows = sorted({i.row() for i in self.selectedIndexes()})
            if rows:
                self.copy_row(rows[0])
                ev.accept()
                return
        super().keyPressEvent(ev)

    def fit_rows(self, min_rows: int = 1, max_rows: int = 8) -> int:
        """As tall as its rows need (between min_rows and max_rows; more rows scroll), so a short table leaves no
        empty band under it and a long one does not push the plots off the page. Returns the height."""
        n = min(max(self.rowCount(), min_rows), max_rows)
        row = self.rowHeight(0) if self.rowCount() else self.verticalHeader().defaultSectionSize()
        h = self.horizontalHeader().sizeHint().height() + n * row + 2 * self.frameWidth() + 4
        self.setFixedHeight(h)
        return h


def _to_clipboard(text: str) -> str:
    QGuiApplication.clipboard().setText(text)
    return text


# ----------------------------------------------------------------------------- the curve list
class CurveList(QListWidget):
    """The curves of the project, each with a chip. picked(name) when the user chooses one; several can be selected
    (Ctrl / Shift click) where a page overlays them."""

    picked = Signal(str)
    selection_changed = Signal()

    def __init__(self, multi: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection if multi else QAbstractItemView.SingleSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setUniformItemSizes(False)
        self.setMinimumWidth(220)
        self._quiet = False
        self._chips: dict[str, Chip] = {}
        self.currentItemChanged.connect(self._current)
        self.itemSelectionChanged.connect(lambda: None if self._quiet else self.selection_changed.emit())
        self.setAccessibleName("curves of the project")

    def set_rows(self, rows: list) -> None:
        """rows: [(name, chip text, tone, tooltip)]. The selection is kept by name."""
        keep = self.current()
        self._quiet = True
        try:
            self.clear()
            self._chips = {}
            for name, text, tone, tip in rows:
                it = QListWidgetItem()
                it.setData(Qt.UserRole, name)
                it.setToolTip(tip or name)
                w = QWidget()
                lay = QHBoxLayout(w)
                lay.setContentsMargins(8, 4, 8, 4)
                lay.setSpacing(8)
                label = ElidedLabel(name, Qt.ElideMiddle)
                label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
                label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
                chip = Chip(text, tone)
                chip.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
                chip.setAttribute(Qt.WA_TransparentForMouseEvents, True)
                lay.addWidget(label, 1)
                lay.addWidget(chip)
                w.setAttribute(Qt.WA_TransparentForMouseEvents, True)
                it.setSizeHint(QSize(100, max(w.sizeHint().height(), theme.px(30))))
                self.addItem(it)
                self.setItemWidget(it, w)
                self._chips[name] = chip
            if keep:
                self.select(keep)
        finally:
            self._quiet = False

    def names(self) -> list[str]:
        return [self.item(i).data(Qt.UserRole) for i in range(self.count())]

    def chip_text(self, name: str) -> str:
        c = self._chips.get(name)
        return c.text() if c is not None else ""

    def chip_tone(self, name: str) -> str:
        c = self._chips.get(name)
        return str(c.property("chip")) if c is not None else ""

    def current(self) -> str:
        it = self.currentItem()
        return str(it.data(Qt.UserRole)) if it is not None else ""

    def selected(self) -> list[str]:
        """The selected names in list order (the current one alone when nothing else is selected)."""
        out = [self.item(i).data(Qt.UserRole) for i in range(self.count()) if self.item(i).isSelected()]
        return out or ([self.current()] if self.current() else [])

    def select(self, name: str) -> bool:
        """Make `name` the current curve without telling anyone (the shared selection calls this)."""
        for i in range(self.count()):
            if self.item(i).data(Qt.UserRole) == name:
                if self.currentRow() != i or not self.item(i).isSelected():
                    was = self._quiet
                    self._quiet = True
                    try:
                        self.setCurrentRow(i)
                    finally:
                        self._quiet = was
                return True
        return False

    def pick(self, name: str) -> bool:
        """Choose `name` as a click would (tells the pages)."""
        for i in range(self.count()):
            if self.item(i).data(Qt.UserRole) == name:
                self.setCurrentRow(i)
                return True
        return False

    def _current(self, cur, _prev) -> None:
        if not self._quiet and cur is not None:
            self.picked.emit(str(cur.data(Qt.UserRole)))


# ----------------------------------------------------------------------------- legends, toggles
def _line_pixmap(colour: str, style=Qt.SolidLine, symbol: bool = False, band: bool = False, w: int = 26, h: int = 12) -> QPixmap:
    pm = QPixmap(w * 2, h * 2)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    if band:
        p.setPen(Qt.NoPen)
        p.setBrush(theme.with_alpha(colour, 0.28))
        p.drawRect(1, 2, w - 2, h - 4)
    elif symbol:
        p.setPen(theme.mk_pen(colour, 1.2))
        p.setBrush(QColor(colour))
        p.drawEllipse(w // 2 - 3, h // 2 - 3, 6, 6)
        p.drawLine(w // 2, 1, w // 2, h - 1)
    else:
        pen = theme.mk_pen(colour, 2.0, style)
        p.setPen(pen)
        p.drawLine(1, h // 2, w - 1, h // 2)
    p.end()
    return pm


class LegendRow(QWidget):
    """The legend of a plot as a wrapping row under it: it never covers the data. entries: [(text, colour, kind)]
    with kind a Qt pen style, 'points' or 'band'."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._lay = FlowLayout(self, spacing=14)
        self._entries: list = []
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

    def set_entries(self, entries: list) -> None:
        self._entries = list(entries)
        while self._lay.count():
            it = self._lay.takeAt(0)
            old = it.widget() if it is not None else None
            if old is not None:
                old.hide()
                old.setParent(None)
                old.deleteLater()
        for text, colour, kind in entries:
            w = QWidget(self)
            lay = QHBoxLayout(w)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(5)
            sw = QLabel()
            sw.setPixmap(_line_pixmap(colour, kind if kind not in ("points", "band") else Qt.SolidLine,
                                      symbol=kind == "points", band=kind == "band"))
            lab = QLabel(text)
            lab.setObjectName("muted")
            lay.addWidget(sw)
            lay.addWidget(lab)
            self._lay.addWidget(w)
            w.show()
        self._lay.invalidate()
        self._fit()

    def texts(self) -> list[str]:
        return [e[0] for e in self._entries]

    def _fit(self) -> None:
        """As tall as its wrapped lines need at its width (a fixed height: the layout above never guesses)."""
        w = self.width() if self.width() > 50 else 600
        h = self._lay.heightForWidth(w) if self._entries else 0
        if h != self.minimumHeight() or h != self.maximumHeight():
            self.setFixedHeight(h)

    def resizeEvent(self, ev) -> None:          # noqa: N802
        super().resizeEvent(ev)
        self._fit()

    def sizeHint(self) -> QSize:                # noqa: N802
        return QSize(200, self.minimumHeight())

    def minimumSizeHint(self) -> QSize:         # noqa: N802
        return QSize(120, self.minimumHeight())


class ScaleToggle(QWidget):
    """I or I·q⁴ on the vertical axis (a structure invisible in I·q⁴ is usually not there)."""

    changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.i_btn = QRadioButton("I")
        self.iq4_btn = QRadioButton("I·q⁴")
        self.i_btn.setToolTip("Intensity against q, both logarithmic")
        self.iq4_btn.setToolTip("I·q⁴ against q: the grain law becomes nearly flat, a structure stands out")
        self.i_btn.setChecked(True)
        lay.addWidget(self.i_btn)
        lay.addWidget(self.iq4_btn)
        self.iq4_btn.toggled.connect(lambda on: self.changed.emit(bool(on)))

    def iq4(self) -> bool:
        return self.iq4_btn.isChecked()

    def set_iq4(self, on: bool) -> None:
        (self.iq4_btn if on else self.i_btn).setChecked(True)


# ----------------------------------------------------------------------------- drawing on log axes
def scaled(q, y, iq4: bool):
    """y, or y·q⁴ for the I·q⁴ view (a presentation transform, as in the engine's fit figures)."""
    q, y = np.asarray(q, float), np.asarray(y, float)
    return y * q ** 4 if iq4 else y


def log_points(q, y):
    """(q, y, n_not_drawn): the points a log-log plot can show (finite, q > 0, y > 0)."""
    q, y = np.asarray(q, float), np.asarray(y, float)
    ok = np.isfinite(q) & np.isfinite(y) & (q > 0) & (y > 0)
    return q[ok], y[ok], int((~ok).sum()), ok


def add_curve(plot, q, y, pen, name: str | None = None):
    """A line on a log-log plot; returns the item (its getData() is the plotted q, y)."""
    import pyqtgraph as pg
    qq, yy, _n, _ok = log_points(q, y)
    item = pg.PlotDataItem(qq, yy, pen=pen, name=name, connect="finite")
    plot.addItem(item)
    return item


def add_points(plot, q, y, err=None, colour: str | None = None, size: int = 5, name: str | None = None):
    """Data points with error bars on a log-log plot. Returns (points item, error-bar item or None, n_not_drawn)."""
    import pyqtgraph as pg
    colour = colour or theme.pc("data")
    qq, yy, n_bad, ok = log_points(q, y)
    bars = None
    if err is not None and len(qq):
        e = np.asarray(err, float)[ok]
        e = np.where(np.isfinite(e) & (e > 0), e, 0.0)
        ly = np.log10(yy)
        top = np.log10(yy + e) - ly
        low = yy - e
        bottom = np.where(low > 0, ly - np.log10(np.where(low > 0, low, 1.0)), 1.5)   # down to the axis when σ ≥ I
        bars = pg.ErrorBarItem(x=np.log10(qq), y=ly, top=top, bottom=bottom, beam=0.0,
                               pen=theme.mk_pen(theme.with_alpha(colour, 0.55), 1.0))
        plot.addItem(bars)
    pts = pg.PlotDataItem(qq, yy, pen=None, symbol="o", symbolSize=size, symbolBrush=QColor(colour),
                          symbolPen=theme.mk_pen(colour, 0.8), name=name)
    plot.addItem(pts)
    return pts, bars, n_bad


def clear_plot(plot) -> None:
    pi = plot.getPlotItem()
    for it in list(pi.items):
        pi.removeItem(it)
    for it in list(pi.getViewBox().addedItems):
        pi.getViewBox().removeItem(it)


def reset_plot(plot) -> None:
    """Empty a plot (its hint sentence too) and let it follow its next data."""
    from halosaxs.app.widgets import set_plot_hint
    set_plot_hint(plot, None)
    clear_plot(plot)
    plot.getPlotItem().enableAutoRange()


SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
_AXIS = []


def decade_label(k: int) -> str:
    """10^k as a reader writes it: 0.001 … 1000 in full, a power of ten beyond."""
    if -4 <= k <= 4:
        return f"{10.0 ** k:g}"
    return "10" + str(k).translate(SUPERSCRIPT)


def log_axis(orientation: str):
    """An axis whose logarithmic ticks read 0.01, 0.02, 0.05, 0.1 (decades always, 2 and 5 where there is room),
    without pyqtgraph's '(x0.001)' prefix. Linear when its plot is linear. The class is made on first use
    (pyqtgraph is imported only once the application exists)."""
    if not _AXIS:
        import pyqtgraph as pg

        class LogAxis(pg.AxisItem):
            def __init__(self, orientation: str):
                super().__init__(orientation)
                self.enableAutoSIPrefix(False)
                self._label_minor = False

            def tickValues(self, minVal, maxVal, size):       # noqa: N802, N803
                if not self.logMode:
                    return super().tickValues(minVal, maxVal, size)
                lo, hi = sorted((float(minVal), float(maxVal)))
                if not (math.isfinite(lo) and math.isfinite(hi)) or hi - lo <= 0 or hi - lo > 60:
                    return []
                per_decade = float(size) / (hi - lo)
                room = 130.0 if self.orientation in ("bottom", "top") else 90.0
                self._label_minor = per_decade >= room
                decades = range(int(math.floor(lo)), int(math.ceil(hi)) + 1)
                step = max(1, int(math.ceil((hi - lo) * 22.0 / max(float(size), 1.0))))
                major = [float(d) for d in decades if lo <= d <= hi and d % step == 0]
                minor = [d + math.log10(k) for d in decades for k in range(2, 10) if lo <= d + math.log10(k) <= hi]
                return [(1.0, major), (0.1, minor if per_decade >= 40.0 else [])]

            def tickStrings(self, values, scale, spacing):    # noqa: N802
                if not self.logMode:
                    return super().tickStrings(values, scale, spacing)
                out = []
                for v in values:
                    k = int(round(v))
                    if abs(v - k) < 1e-6:
                        out.append(decade_label(k))
                        continue
                    m = int(round(10 ** (v - math.floor(v))))
                    out.append(f"{10.0 ** v:.1g}" if self._label_minor and m in (2, 5) and -4 <= v <= 4 else "")
                return out

        _AXIS.append(LogAxis)
    return _AXIS[0](orientation)


def log_plot(x: str = Q_LABEL, y: str = I_LABEL, log_y: bool = True):
    """A themed plot with logarithmic axes and no in-plot legend (the page puts a LegendRow under it)."""
    w = theme.make_plot(x=x, y=y, axis_items={"bottom": log_axis("bottom"), "left": log_axis("left")})
    pi = w.getPlotItem()
    pi.setLogMode(x=True, y=log_y)
    pi.showGrid(x=True, y=True, alpha=0.18)
    pi.setMenuEnabled(True)
    w.setAccessibleName(f"plot of {y} against {x}")
    return w


def not_drawn_note(n: int, what: str = "I") -> str:
    if not n:
        return ""
    return f"{n} point{'s' if n != 1 else ''} with {what} ≤ 0 not drawn (logarithmic axis)"


# ----------------------------------------------------------------------------- files and jobs
def open_folder(path) -> bool:
    """Show a folder in the system's file manager."""
    p = Path(path)
    if not p.is_dir():
        return False
    return bool(QDesktopServices.openUrl(QUrl.fromLocalFile(str(p))))


def window_state_reload(widget) -> bool:
    """Ask the main window to read the project again (after a run changed the outputs)."""
    from halosaxs.app import nav
    win = nav.window_of(widget)
    if win is not None and hasattr(win, "reload_outputs"):
        win.reload_outputs()
        return True
    return False


def engine_busy(widget) -> bool:
    from halosaxs.app import jobs
    from halosaxs.app.state import ENGINE_JOB
    j = jobs.of(widget).job(ENGINE_JOB)
    return j is not None and j.is_running()


def say(widget, text: str, ms: int = 8000) -> None:
    """A sentence in the status bar of the window."""
    from halosaxs.app import nav
    win = nav.window_of(widget)
    if win is not None:
        win.statusBar().showMessage(text, ms)


def submit_engine(widget, fn, label: str, on_done=None, on_end=None, draws: bool = False):
    """Start work that writes into the output folder, as the window's one 'engine' job: nothing else may write there
    while it runs (a second request is refused with a sentence, never queued behind it). Returns the job, or None
    when one is already running."""
    from halosaxs.app import jobs, nav
    from halosaxs.app.state import ENGINE_JOB
    if engine_busy(widget):
        say(widget, "A run is writing into the output folder: wait for it, or cancel it (Esc), first.")
        return None
    win = nav.window_of(widget)
    return jobs.of(widget).submit(ENGINE_JOB, fn, on_done=on_done, on_end=on_end, label=label,
                                  taskbar=getattr(win, "taskbar", None), pause_gc=draws)


def rel_to(path, root) -> str:
    try:
        return os.path.relpath(str(path), str(root)).replace("\\", "/")
    except ValueError:
        return str(path)
