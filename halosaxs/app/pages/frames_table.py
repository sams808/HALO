"""The frames inventory of a raw-frame project: one row per detector frame.

    table = FramesTable()
    table.set_rows(rows, editable_roles=False)       # rows: a list of dicts, or a DataFrame, with the keys of COLUMNS
    table.set_rows(from_inventory(inventory_df))     # the engine's inventory.csv (halosaxs.core.frames.inventory_table)

The widget knows nothing of where the rows come from: a plain list of dicts with the keys file, role, sample, spot,
configuration, distance_m, exposure_s, date (missing keys show as empty). With editable_roles=True the Role column
can be typed in (one of `roles`); the change is announced by role_changed(file, role) and kept in .edits, and it is
the owner's business to give it to the engine. 'Unclassified only' keeps the frames without a usable role.
"""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from halosaxs.app.pages.common import DataTable, cell, missing, num
from halosaxs.app.widgets import call_later

COLUMNS = (("file", "File"), ("role", "Role"), ("sample", "Sample"), ("spot", "Spot"), ("configuration", "Configuration"),
           ("distance_m", "Distance (m)"), ("exposure_s", "Exposure (s)"), ("date", "Date"))
ROLES = ("sample", "empty", "dark", "direct beam", "calibrant", "standard", "ignore")
UNCLASSIFIED = ("", "unknown", "unclassified", "other", "none", "nan")


def from_inventory(df) -> list[dict]:
    """Rows from the engine's frames inventory (inventory.csv): rel -> file, name -> sample; no spot there."""
    rows = []
    if df is None:
        return rows
    for _i, r in df.iterrows():
        get = lambda k: (None if k not in r or missing(r[k]) else r[k])      # noqa: E731
        rows.append({"file": get("rel") or get("path") or "", "role": get("role") or "", "sample": get("name") or "",
                     "spot": get("spot") or "", "configuration": get("configuration") or "",
                     "distance_m": get("distance_m"), "exposure_s": get("exposure_s"), "date": get("date") or ""})
    return rows


def unclassified(role) -> bool:
    return str(role if role is not None else "").strip().lower() in UNCLASSIFIED


class FramesTable(QWidget):
    role_changed = Signal(str, str)          # file, new role

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.rows: list[dict] = []
        self.edits: dict[str, str] = {}
        self.roles = ROLES
        self.editable_roles = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        top = QHBoxLayout()
        self.count = QLabel("")
        self.count.setObjectName("muted")
        self.only_box = QCheckBox("Unclassified only")
        self.only_box.setToolTip("Show only the frames whose role could not be told")
        self.only_box.toggled.connect(lambda _on: self._fill())
        top.addWidget(self.count, 1)
        top.addWidget(self.only_box)
        lay.addLayout(top)
        self.table = DataTable()
        self.table.setAccessibleName("frames inventory")
        self.table.cell_edited.connect(self._typed)
        lay.addWidget(self.table, 1)
        self.message = QLabel("")
        self.message.setObjectName("muted")
        self.message.setWordWrap(True)
        self.message.setVisible(False)
        lay.addWidget(self.message)

    def set_rows(self, rows, editable_roles: bool = False, roles=ROLES) -> None:
        if hasattr(rows, "to_dict"):
            rows = rows.to_dict(orient="records")
        self.rows = [dict(r) for r in (rows or [])]
        self.edits = {}
        self.editable_roles, self.roles = bool(editable_roles), tuple(roles)
        self._fill()

    def role_of(self, row: dict) -> str:
        return self.edits.get(str(row.get("file", "")), str(row.get("role") or ""))

    def shown(self) -> list[dict]:
        return [r for r in self.rows if not self.only_box.isChecked() or unclassified(self.role_of(r))]

    def _fill(self) -> None:
        rows, keys = [], []
        for r in self.shown():
            role = self.role_of(r)
            line = []
            for key, _title in COLUMNS:
                v = r.get(key)
                if key == "role":
                    line.append(cell(role or "unclassified", tone="warn" if unclassified(role) else None, icon=False,
                                     edit=self.editable_roles, tip="one of: " + ", ".join(self.roles) if self.editable_roles else ""))
                elif key in ("distance_m", "exposure_s"):
                    line.append(cell(num(v), sort=None if missing(v) else float(v), right=True))
                else:
                    line.append(cell("" if missing(v) else str(v)))
            rows.append(line)
            keys.append(str(r.get("file", "")))
        self.table.fill([t for _k, t in COLUMNS], rows, keys, stretch=0)
        n, u = len(self.rows), sum(1 for r in self.rows if unclassified(self.role_of(r)))
        self.count.setText(f"{n} frame{'s' if n != 1 else ''}" + (f", {u} unclassified" if u else "") if n else "no frame listed yet")

    def _typed(self, file: str, header: str, text: str) -> None:
        if header != "Role" or not self.editable_roles:
            return
        role = text.strip().lower()
        if role not in self.roles:
            self.message.setText(f"'{text}' is not a role: one of {', '.join(self.roles)}. The role was not changed.")
            self.message.setVisible(True)
            call_later(self, self._fill)            # after this signal: the cell that sent it is rebuilt
            return
        self.message.setVisible(False)
        self.edits[file] = role
        call_later(self, self._fill)
        self.role_changed.emit(file, role)
