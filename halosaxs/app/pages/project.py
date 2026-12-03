"""The Project page: what the project is, what the engine read, what has been run, the Run… action, and the place
where an analysis is set up on screen (references, contrasts, fit options, the curves of the project).

Reads: ProjectConfig (name, paths), the curves as the pipeline loads them (state.curves), the manifest (steps run),
state.stale (results against the current inputs), state.notices() (the checks of the guide) and the fit options
against their defaults. Every edit goes through ProjectState (set_references, set_rule, set_contrast, set_option,
add_files, remove_curves, set_q_unit) and stays in memory until File > Save project. Run… calls pipeline.run in the
window's one engine job.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QFrame, QGridLayout, QHBoxLayout, QLabel, QMenu, QPlainTextEdit, QPushButton, QScrollArea,
                               QTabWidget, QVBoxLayout, QWidget)

from halosaxs.app.pages.base import Page
from halosaxs.app.pages.common import (DASH, DataTable, Q_UNIT, cell, engine_busy, ncell, num, open_folder, say,
                                       submit_engine, window_state_reload)
from halosaxs.app.pages.frames_table import FramesTable, from_inventory
from halosaxs.app.pages.project_edit import ContrastPanel, OptionsEditor, RulePanel
from halosaxs.app.state import run_pipeline
from halosaxs.app.widgets import (Card, Chip, ElidedLabel, call_later, default_dir, explain_buttons, flow_row, remember_dir,
                                  set_enabled)

STEP_WORDS = {
    "inventory": "list the detector frames and pair each sample with its empty (writes inventory.csv, pairs.csv)",
    "reduce": "reduce the paired frames to curves (sector reduction, per-mm normalisation)",
    "describe": "model-free descriptors of every curve",
    "fit": "base fits, gate, candidates and selection (a curve that passes the gate takes minutes)",
    "robustness": "the retained models refitted on perturbed data",
    "figures": "the figures of the series (figures block of the project)",
    "tables": "the tables (summary, models, parameters, robustness)",
}
DEFAULT_STEPS = ("fit", "robustness", "figures", "tables")       # what `halo fit` runs
NEEDS_FIT = ("robustness", "tables")
NONE = "none"
CONTRAST_HEADER = "Contrast (10¹⁰ cm⁻²)"


def default_steps(state) -> tuple:
    """What Run… proposes: for a raw-frame project the next step of the reduction, else what `halo fit` runs."""
    if state is not None and state.is_frames and not state.curves:
        done = [s for s, *_ in state.steps_run()]
        return ("inventory",) if "inventory" not in done else ("reduce",)
    return DEFAULT_STEPS


class RunDialog(QDialog):
    """Choose the steps of a run. Nothing runs until Run is pressed."""

    def __init__(self, state, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Run")
        lay = QVBoxLayout(self)
        lay.setSpacing(10)
        head = QLabel("Steps to run, in this order:")
        lay.addWidget(head)
        self.checks: dict[str, QCheckBox] = {}
        steps = state.run_steps() if state is not None else ()
        chosen = default_steps(state)
        for step in steps:
            box = QCheckBox(f"{step}: {STEP_WORDS[step]}")
            box.setChecked(step in chosen)
            box.setAccessibleName(step)
            self.checks[step] = box
            lay.addWidget(box)
        out = state.out_dir if state is not None else None
        note = QLabel(f"Outputs go to {out}. A run replaces the outputs of the same steps there; "
                      "to keep an earlier run, save the project under another name first.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        lay.addWidget(note)
        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setObjectName("muted")
        lay.addWidget(self.hint)
        self.box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.box.button(QDialogButtonBox.Ok).setText("Run")
        self.box.button(QDialogButtonBox.Ok).setObjectName("primary")
        self.box.accepted.connect(self.accept)
        self.box.rejected.connect(self.reject)
        explain_buttons(self.box)
        lay.addWidget(self.box)
        self._has_fit = bool(state is not None and state.has_results)
        for box in self.checks.values():
            box.toggled.connect(self._check)
        self._check()

    def steps(self) -> list[str]:
        return [s for s, b in self.checks.items() if b.isChecked()]

    def _check(self) -> None:
        steps = self.steps()
        why = missing_step(steps, self._has_fit)
        ok = bool(steps) and not why
        self.hint.setText(why or ("" if steps else "Select at least one step."))
        set_enabled(self.box.button(QDialogButtonBox.Ok), ok, why or "select at least one step")


def missing_step(steps, has_fit: bool) -> str:
    """Why this set of steps cannot run ('' when it can): robustness and tables read the fit's results."""
    need = [s for s in steps if s in NEEDS_FIT]
    if need and "fit" not in steps and not has_fit:
        return f"{' and '.join(need)} read the results of the fit step: select fit as well."
    return ""


class ProjectPage(Page):
    key = "project"
    title = "Project"
    sentence = "The project file, its curves and samples table, and where the results are written."

    def empty_text(self) -> str:
        return (f"{self.title}\n{self.sentence}\nOpen a project, a results folder, or your curves: any text table "
                "with q and I. Or drop files or a folder on the window.")

    def empty_buttons(self) -> list:
        from halosaxs.app import nav
        return [("Open…", lambda: nav.open_project_dialog(self)), ("Open folder…", self._open_folder),
                ("New demo project…", self.new_demo)]

    def _open_folder(self) -> None:
        from halosaxs.app import nav
        win = nav.window_of(self)
        if win is not None and hasattr(win, "choose_folder"):
            win.choose_folder()

    # ------------------------------------------------------------------ widgets
    def build(self) -> None:
        self.run_log: list[str] = []
        self._jobs_hooked = None
        self._filling = False
        lay = QVBoxLayout(self.content)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        self.run_btn = QPushButton("Run…")
        self.run_btn.setObjectName("primary")
        self.run_btn.setToolTip("Choose the steps to run")
        self.run_btn.clicked.connect(self.choose_run)
        self.out_btn = QPushButton("Open output folder")
        self.out_btn.setToolTip("Show the output folder in the file manager")
        self.out_btn.clicked.connect(self.open_output)
        self.demo_btn = QPushButton("New demo project…")
        self.demo_btn.setToolTip("Write the synthetic demo series (5 curves) into a folder you choose and open it")
        self.demo_btn.clicked.connect(lambda: self.new_demo())
        self.reload_btn = QPushButton("Reload")
        self.reload_btn.setToolTip("Read the project file, its curves and its outputs again")
        self.reload_btn.clicked.connect(self.reload)
        self.stale_chip = Chip("no results yet", "muted")
        self.stale_label = ElidedLabel("", Qt.ElideRight)
        self.stale_label.setObjectName("muted")
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(flow_row(self.run_btn, self.out_btn, self.demo_btn, self.reload_btn, spacing=8))
        row.addSpacing(8)
        row.addWidget(self.stale_chip)
        row.addWidget(self.stale_label, 1)
        lay.addLayout(row)

        # what the last Open did, and the one next thing to do
        self.intake_label = ElidedLabel("", Qt.ElideMiddle)        # one line; the whole sentence is its tooltip
        self.intake_label.setObjectName("muted")
        lay.addWidget(self.intake_label)
        self.next_row = QWidget()
        nr = QHBoxLayout(self.next_row)
        nr.setContentsMargins(0, 0, 0, 0)
        nr.setSpacing(8)
        self.next_chip = Chip("next", "ok")
        self.next_label = QLabel("")
        self.next_label.setWordWrap(True)
        nr.addWidget(self.next_chip, 0, Qt.AlignTop)
        nr.addWidget(self.next_label, 1)
        lay.addWidget(self.next_row)

        grid = QGridLayout()
        grid.setSpacing(12)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)
        lay.addLayout(grid, 1)

        # ---- what the project is
        self.info_card = Card("Project")
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(4)
        form.setLabelAlignment(Qt.AlignLeft)
        self.fields: dict[str, QLabel] = {}
        for key, label in (("name", "Name"), ("file", "Project file"), ("curves", "Curves"), ("units", "Units"),
                           ("samples", "Samples table"), ("series", "Series table"), ("output", "Output folder"),
                           ("steps", "Steps run")):
            w = ElidedLabel("", Qt.ElideMiddle) if key not in ("steps", "units") else QLabel("")
            if key in ("steps", "units"):
                w.setWordWrap(True)
            w.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lab = QLabel(label)
            lab.setObjectName("muted")
            form.addRow(lab, w)
            self.fields[key] = w
        self.info_form = form
        self.info_card.body.addLayout(form)
        self.info_card.body.addStretch(1)
        grid.addWidget(self.info_card, 0, 0)

        # ---- notices
        self.notice_card = Card("Before trusting a run")
        self.notice_box = QWidget()
        self.notice_lay = QVBoxLayout(self.notice_box)
        self.notice_lay.setContentsMargins(0, 0, 14, 0)
        self.notice_lay.setSpacing(6)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(self.notice_box)
        scroll.viewport().setAutoFillBackground(False)
        self.notice_box.setAutoFillBackground(False)
        self.notice_card.body.addWidget(scroll, 1)
        self._notices: list = []
        self.notice_buttons: dict[str, QPushButton] = {}
        grid.addWidget(self.notice_card, 0, 1)

        # ---- the frames of a raw-frame project (above the curves; hidden for a project of reduced curves)
        self.frames_card = Card("Frames")
        self.frames_table = FramesTable()
        self.frames_card.body.addWidget(self.frames_table, 1)
        self.frames_note = QLabel("")
        self.frames_note.setObjectName("muted")
        self.frames_note.setWordWrap(True)
        self.frames_card.body.addWidget(self.frames_note)
        grid.addWidget(self.frames_card, 1, 0, 1, 2)
        grid.setRowStretch(1, 2)
        grid.setRowStretch(2, 3)

        # ---- the curves, their references and contrasts
        self.curves_card = Card("Curves")
        self.curves_count = QLabel("")
        self.curves_count.setObjectName("muted")
        self.curves_card.header.addWidget(self.curves_count)
        self.ref_btn = QPushButton("Set reference…")
        self.ref_btn.setToolTip("Give one reference (or none) to every selected curve")
        self.ref_menu = QMenu(self.ref_btn)
        self.ref_btn.setMenu(self.ref_menu)
        self.mark_btn = QPushButton("Mark as reference")
        self.mark_btn.setToolTip("The selected curve becomes the reference of every curve that has none (and has none itself)")
        self.mark_btn.clicked.connect(lambda: self.mark_reference())
        self.rule_btn = QPushButton("Rule…")
        self.rule_btn.setToolTip("Give references from the curve names by a rule, with a preview")
        self.rule_btn.clicked.connect(lambda: self.tabs.setCurrentWidget(self.rule_panel))
        self.contrast_btn = QPushButton("Compute contrast…")
        self.contrast_btn.setToolTip("Compute the contrast of a phase in the sample and use it for the selected curves")
        self.contrast_btn.clicked.connect(lambda: self.tabs.setCurrentWidget(self.contrast_panel))
        self.remove_btn = QPushButton("Remove from project")
        self.remove_btn.setToolTip("Take the selected curves out of the project. The files stay on the disk.")
        self.remove_btn.clicked.connect(lambda: self.remove_selected())
        self.curves_card.body.addWidget(flow_row(self.ref_btn, self.mark_btn, self.rule_btn, self.contrast_btn,
                                                 self.remove_btn, spacing=8))
        self.curves_table = DataTable(sortable=False)
        self.curves_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.curves_table.setAccessibleName("curves of the project")
        self.curves_table.setMinimumHeight(110)
        self.curves_table.row_picked.connect(self._row_picked)
        self.curves_table.cell_edited.connect(self._cell_edited)
        self.curves_card.body.addWidget(self.curves_table, 1)
        self.curves_hint = QLabel("Reference: choose in the column. Contrast: double-click the cell and type a value. "
                                  "Ctrl or Shift click selects several curves.")
        self.curves_hint.setObjectName("muted")
        self.curves_hint.setWordWrap(True)
        self.curves_card.body.addWidget(self.curves_hint)
        grid.addWidget(self.curves_card, 2, 0)

        # ---- options, the reference rule, the contrast, the log of the last run
        self.tabs = QTabWidget()
        self.options = OptionsEditor()
        self.options.edited.connect(lambda: self._edited())
        self.options_table = self.options.table
        self.options_note = self.options.note
        self.tabs.addTab(self.options, "Fit options")
        self.rule_panel = RulePanel()
        self.rule_panel.applied.connect(self._rule_applied)
        self.tabs.addTab(self.rule_panel, "Reference rule")
        self.contrast_panel = ContrastPanel()
        self.contrast_panel.use.connect(lambda v: self.set_contrast(self.selected(), v))
        self.tabs.addTab(self.contrast_panel, "Contrast")
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("The engine's log of the last run from this window appears here.")
        self.log_view.setAccessibleName("log of the last run")
        self.tabs.addTab(self.log_view, "Last run")
        from halosaxs.app.widgets import size_to_current_tab
        size_to_current_tab(self.tabs)          # a tall tab (the contrast form) does not stretch the page for the others
        self.options_card = Card("Set up the analysis")
        self.options_card.body.addWidget(self.tabs, 1)
        grid.addWidget(self.options_card, 2, 1)

    # ------------------------------------------------------------------ filling
    def refresh(self) -> None:
        self._hook_jobs()
        if self.no_project():
            return
        st = self.state
        self.show_content()
        cfg = st.config
        f = self.fields
        f["name"].setText(st.name)
        f["file"].setText(str(st.path) + ("  (results only)" if st.read_only else ""))
        n = len(st.curves)
        f["curves"].setText(f"{n} curve{'s' if n != 1 else ''} · {st.curves_source()}" if not st.read_only else "not loaded (results only)")
        f["units"].setText(st.units_line() or DASH)
        f["samples"].setText(str(st.resolved("samples_table") or "none"))
        f["series"].setText(str(st.resolved("series_table") or "none"))
        for key in ("samples", "series"):           # a table the project does not have takes no line
            self.info_form.setRowVisible(f[key], st.resolved(f"{key}_table") is not None)
        f["output"].setText(str(st.out_dir))
        from halosaxs import __version__
        steps = st.steps_run()
        f["steps"].setText("\n".join(f"{s} · {when} · {num(sec, 3)} s" + (f" · HALO {ver}" if ver and ver != __version__ else "")
                                     for s, when, sec, ver in steps) if steps else "none yet: Run… writes the first results")
        self.stale_chip.setText({"none": "no results yet", "match": "results up to date", "stale": "results out of date"}[st.stale.kind])
        self.stale_chip.set_kind({"none": "muted", "match": "ok", "stale": "warn"}[st.stale.kind])
        self.stale_label.setText("" if st.stale.kind == "none" else st.stale.sentence)
        self.stale_label.setToolTip("\n".join([st.stale.sentence] + st.stale.details))
        self.run_btn.setText("Run again…" if st.stale.kind == "stale" else "Run…")
        from halosaxs.app import nav
        win = nav.window_of(self)
        sentence = getattr(win, "last_sentence", "") if win is not None else ""
        self.intake_label.setText(sentence)
        self.intake_label.setVisible(bool(sentence))
        nxt = st.next_step()
        self.next_label.setText(nxt)
        self.next_row.setVisible(bool(nxt))
        self._fill_notices()
        self._fill_frames()
        self._fill_curves()
        self.options.set_state(st)
        self.rule_panel.set_state(st)
        self._sync_buttons()

    def _fill_notices(self) -> None:
        while self.notice_lay.count():
            it = self.notice_lay.takeAt(0)
            if it.widget() is not None:
                it.widget().hide()
                it.widget().deleteLater()
        self._notices = self.state.notices()
        self.notice_buttons = {}
        if not self._notices:
            lab = QLabel("Nothing to flag: every curve has a σ column, the gate windows lie inside the measured range "
                         "and at least two reference curves set the gate threshold." if self.state.references_used() else
                         "Nothing to flag in the files themselves.")
            lab.setWordWrap(True)
            lab.setObjectName("muted")
            self.notice_lay.addWidget(lab)
        for n in self._notices:
            w = QWidget()
            row = QHBoxLayout(w)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            chip = Chip("check" if n.tone == "warn" else "note", n.tone)
            lab = QLabel(n.text)
            lab.setWordWrap(True)
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
            row.addWidget(chip, 0, Qt.AlignTop)
            row.addWidget(lab, 1)
            if n.action and self.state.editable:
                b = QPushButton(n.action[0])
                b.setToolTip("Declare the unit of q for every curve of the project and read the curves again")
                b.clicked.connect(lambda _=False, key=n.action[1]: self.do_action(key))
                row.addWidget(b, 0, Qt.AlignTop)
                self.notice_buttons[n.action[0]] = b
            self.notice_lay.addWidget(w)
        self.notice_lay.addStretch(1)

    def _fill_frames(self) -> None:
        st = self.state
        self.frames_card.setVisible(st.is_frames)
        if not st.is_frames:
            return
        rows = from_inventory(st.inventory)
        self.frames_table.set_rows(rows, editable_roles=False)
        roots = ", ".join(str(st.config.resolve(r)) for r in st.config.frames_roots)
        self.frames_card.set_title(f"Frames ({len(rows)})" if rows else "Frames")
        self.frames_note.setText(f"From inventory.csv of the inventory step. Frames folder: {roots}. Roles come from the "
                                 "file names (empty_pattern, calibrant_pattern of the project)." if rows else
                                 f"Not inventoried yet: Run… the inventory step lists the frames of {roots} here.")

    def notice_texts(self) -> list[str]:
        return [n.text for n in self._notices]

    def _fill_curves(self) -> None:
        st = self.state
        keep = self.curves_table.selected_keys()
        can = st.editable
        rows, keys = [], []
        for name, c in st.curves.items():
            users = st.used_by(name)
            rows.append([
                cell(name, bold=True),
                cell(c.columns_text, tip=f"{c.path}\ncolumns used: {c.columns_text}"),
                ncell(c.n_points, 6),
                cell(f"{num(c.q_min)} – {num(c.q_max)}", sort=c.q_min),
                cell("yes") if c.has_sigma else cell("no", tone="warn", tip="σ taken as 3 % of I", icon=False),
                cell("yes" if c.has_dq else "no", tip="" if c.has_dq else "no resolution column: the fit is not smeared"),
                cell(c.reference or NONE),
                cell(f"{len(users)} curve{'s' if len(users) != 1 else ''}" if users else "", tip=", ".join(users)),
                cell(num(c.contrast) if c.contrast is not None else "", sort=c.contrast, right=True, edit=can,
                     tip="particle contrast given to the fit; double-click to type a value, empty for none"),
                ncell(c.n_dropped, 6) if c.n_dropped else cell("0", sort=0, right=True),
            ])
            keys.append(name)
        self._filling = True
        try:
            self.curves_table.fill(["Curve", "Columns read", "Points", f"q range ({Q_UNIT})", "σ", "dQ", "Reference",
                                    "Reference of", CONTRAST_HEADER, "Dropped"], rows, keys, stretch=1,
                                   header_tips=["", "the columns the loader used: their names, or by position", "points kept on load",
                                                "", "has an uncertainty column", "has a resolution column (Gaussian σ of q)",
                                                "the curve its gate compares with", "curves that use this one as their reference",
                                                "particle contrast given to the fit",
                                                "rows dropped on load: text lines, non-finite q or I, or q ≤ 0"])
            col = self.curves_table.headers().index("Reference")
            self.ref_combos: dict[str, QComboBox] = {}
            if can:
                for r, name in enumerate(keys):
                    combo = QComboBox()
                    combo.addItem(NONE)
                    combo.addItems([n for n in keys if n != name])
                    combo.setCurrentText(st.curves[name].reference or NONE)
                    combo.setToolTip(f"The reference curve of {name}")
                    combo.setAccessibleName(f"reference of {name}")
                    combo.activated.connect(lambda _i, n=name, c=combo: self._combo_chosen(n, c.currentText()))
                    self.curves_table.setCellWidget(r, col, combo)
                    self.ref_combos[name] = combo
            self.curves_table.select_keys(keep)
        finally:
            self._filling = False
        n = len(st.curves)
        self.curves_count.setText(st.curves_error if st.curves_error else f"{n} curve{'s' if n != 1 else ''}")
        self.ref_menu.clear()
        for ref in [NONE] + keys:
            self.ref_menu.addAction(ref).triggered.connect(lambda _=False, r=ref: self.set_reference(self.selected(), r))
        if not keep:
            self.select_curve(self.selected_name())
        self._selection_moved()

    def select_curve(self, name: str) -> None:
        if self.state is not None and name and name not in self.curves_table.selected_keys():
            self.curves_table.select_key(name, quiet=True)
            self._selection_moved()

    def selected(self) -> list[str]:
        """The curves selected in the table."""
        return [k for k in self.curves_table.selected_keys() if self.state is not None and k in self.state.curves]

    def _row_picked(self, name: str) -> None:
        if not self._filling:
            self.choose(name)
            self._selection_moved()

    def _selection_moved(self) -> None:
        st = self.state
        self.contrast_panel.set_targets(self.selected(), bool(st is not None and st.editable))
        self._sync_buttons()

    # ------------------------------------------------------------------ edits
    def _edited(self, reload_curves: bool = False) -> None:
        """The state changed: the window marks it unsaved and every page follows (after this event, so a widget
        that sent the edit is not rebuilt under its own signal)."""
        from halosaxs.app import nav
        win = nav.window_of(self)

        def go() -> None:
            if win is not None and hasattr(win, "state_edited"):
                win.state_edited(reload_curves)
            else:
                if reload_curves and self.state is not None:
                    self.state.apply_curves(self.state.read_curves())
                self.refresh()
        call_later(self, go)

    def _combo_chosen(self, name: str, text: str) -> None:
        if not self._filling:
            self.set_reference([name], text)

    def set_reference(self, names, reference: str | None) -> int:
        """Give `reference` (a curve name; 'none' or None for none) to the curves `names`."""
        st = self.state
        if st is None or not st.editable:
            return 0
        ref = None if reference in (None, "", NONE) else reference
        n = st.set_references(list(names), ref)
        if n:
            say(self, f"reference of {n} curve{'s' if n != 1 else ''} set to {ref or 'none'} (not saved yet)")
            self._edited()
        return n

    def mark_reference(self, name: str | None = None) -> int:
        st = self.state
        name = name or (self.selected()[0] if self.selected() else "")
        if st is None or not st.editable or not name:
            return 0
        n = st.mark_reference(name)
        say(self, f"{name} is now the reference of {n} curve{'s' if n != 1 else ''} that had none (not saved yet)")
        self._edited()
        return n

    def _rule_applied(self) -> None:
        pat, _rep = self.state.rule()
        say(self, f"reference rule applied: {pat}" if pat else "reference rule removed")
        self._edited()

    def _cell_edited(self, name: str, header: str, text: str) -> None:
        if self._filling or header != CONTRAST_HEADER:
            return
        t = text.strip().replace("−", "-").replace(",", ".")
        if not t or t in (DASH, "-"):
            self.set_contrast([name], None)
            return
        try:
            value = float(t)
        except ValueError:
            say(self, f"'{text}' is not a number: the contrast of {name} was not changed")
            self._edited()
            return
        self.set_contrast([name], value)

    def set_contrast(self, names, value) -> int:
        """Type a contrast (10¹⁰ cm⁻²) for curves, or None to clear it."""
        st = self.state
        if st is None or not st.editable:
            return 0
        n = st.set_contrast(list(names), value)
        if n:
            say(self, f"contrast of {n} curve{'s' if n != 1 else ''} " + (f"set to {num(value)} × 10¹⁰ cm⁻²" if value is not None else "cleared")
                + " (not saved yet; it goes to the samples table)")
            self._edited()
        return n

    def remove_selected(self, names=None) -> int:
        st = self.state
        names = list(names) if names is not None else self.selected()
        if st is None or not st.editable or not names or not st.config.curves:
            return 0
        n = st.remove_curves(names)
        if n:
            say(self, f"{n} curve{'s' if n != 1 else ''} removed from the project (the files are untouched; not saved yet)")
            self._edited(reload_curves=True)
        return n

    def do_action(self, key: str) -> None:
        """The action offered with a notice ('q_unit:1/nm', 'q_unit:1/A', 'q_unit:' for what the files say)."""
        st = self.state
        if st is None or not st.editable or not key.startswith("q_unit:"):
            return
        unit = key.split(":", 1)[1] or None
        st.set_q_unit(unit)
        say(self, {"1/nm": "q declared in nm⁻¹: every q is divided by 10 (not saved yet)",
                   "1/A": "q declared in Å⁻¹ (not saved yet)"}.get(unit, "q taken as written in the files, in Å⁻¹ (not saved yet)"))
        self._edited(reload_curves=True)

    # ------------------------------------------------------------------ buttons
    def _hook_jobs(self) -> None:
        from halosaxs.app import jobs
        m = jobs.of(self)
        if self._jobs_hooked is not m:
            self._jobs_hooked = m
            m.changed.connect(self._sync_buttons)

    def _sync_buttons(self) -> None:
        st = self.state
        busy = engine_busy(self)
        usable = st is not None and st.ok
        frames = bool(usable and st.is_frames)
        ready = usable and not st.read_only and (bool(st.curves) or frames)
        why = "a run is in progress" if busy else "results only: open the project file to run it" if usable and st.read_only \
            else "the project has no curves" if usable else "open a project first"
        set_enabled(self.run_btn, bool(ready) and not busy, why)
        set_enabled(self.out_btn, bool(usable), "open a project first")
        set_enabled(self.reload_btn, st is not None, "open a project first")
        sel = self.selected() if usable else []
        can = bool(usable and st.editable and st.curves)
        ro = "results only: nothing can be edited" if usable and st.read_only else "no curves"
        set_enabled(self.ref_btn, can and bool(sel), ro if not can else "select curves in the table")
        set_enabled(self.mark_btn, can and len(sel) == 1, ro if not can else "select one curve in the table")
        set_enabled(self.rule_btn, can, ro)
        set_enabled(self.contrast_btn, can, ro)
        set_enabled(self.remove_btn, can and bool(sel) and bool(st.config.curves) and len(sel) < len(st.curves),
                    ro if not can else "select some, not all, of the curves" if st.config.curves else
                    "the curves of a raw-frame project come from the reduce step")

    # ------------------------------------------------------------------ actions
    def reload(self) -> None:
        from halosaxs.app import nav
        win = nav.window_of(self)
        if win is not None and hasattr(win, "reload"):
            win.reload()

    def open_output(self) -> bool:
        st = self.state
        if st is None or not st.ok:
            return False
        if not st.out_dir.is_dir():
            say(self, "The output folder does not exist yet: the first run creates it.")
            return False
        return open_folder(st.out_dir)

    def choose_run(self) -> bool:
        """Run…: the steps dialog, then run_steps. False when it was cancelled."""
        if self.state is None or not self.state.ok:
            return False
        d = RunDialog(self.state, self)
        self.run_dialog = d
        if d.exec() != QDialog.Accepted:
            return False
        return self.run_steps(d.steps()) is not None

    def run_steps(self, steps):
        """pipeline.run(config, steps) as the window's engine job; unsaved edits are saved first (the engine reads
        the project and its samples table from the disk). The outputs are read again when it ends (also after a
        cancel or a failure: whatever earlier steps wrote is on disk). Returns the job, or None when nothing ran."""
        st = self.state
        if st is None or not st.ok or st.read_only:
            return None
        steps = [s for s in st.run_steps() if s in steps]
        if not steps:
            return None
        why = missing_step(steps, st.has_results)
        if why:
            say(self, why)
            return None
        if engine_busy(self):
            return submit_engine(self, None, "")        # says why not, starts nothing
        if st.dirty:
            from halosaxs.app import nav
            win = nav.window_of(self)
            try:
                if win is not None and hasattr(win, "save_project"):
                    if not win.save_project():
                        return None
                else:
                    st.save()
            except OSError as exc:
                say(self, f"the project could not be saved, so nothing was run: {exc}")
                return None
        cfg = st.config
        self.run_log = []
        return submit_engine(self, lambda progress: run_pipeline(cfg, steps, progress), "running " + ", ".join(steps),
                             on_done=self._ran, on_end=self._run_ended, draws="figures" in steps)

    def _ran(self, lines) -> None:
        self.run_log = list(lines or [])
        self.log_view.setPlainText("\n".join(self.run_log))
        say(self, "run finished: " + (self.run_log[-1].strip() if self.run_log else "done"))

    def _run_ended(self, state: str) -> None:
        if state == "cancelled":
            say(self, "run cancelled: the steps that had finished keep their outputs, the cancelled step wrote nothing")
        if not window_state_reload(self) and self.state is not None:
            self.state.load_outputs()
            self.refresh()

    def new_demo(self, folder: str | None = None) -> bool:
        """Write the engine's synthetic demo series into a folder and open it."""
        from halosaxs.app import jobs, nav
        if folder is None:
            folder = QFileDialog.getExistingDirectory(self, "Folder for the demo project", default_dir("demo"))
        if not folder:
            return False
        remember_dir("demo", Path(folder) / "x.json")
        target = Path(folder) / "demo_project.json"
        win = nav.window_of(self)

        def opened(path) -> None:
            if win is not None:
                win.open_project(Path(path))

        if target.is_file():
            say(self, f"{target} exists already: opened as it is, nothing written")
            opened(target)
            return True

        def write(_progress):
            from halosaxs.demo import write_demo
            return write_demo(str(folder))

        jobs.of(self).submit("demo", write, on_done=opened, label="writing the demo project",
                             taskbar=getattr(win, "taskbar", None))
        return True
