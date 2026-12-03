"""The Project page: what the project is, what the engine will read, what has been run, and the Run… action.

Reads: ProjectConfig (name, paths), the curves as the pipeline loads them (state.curves), the manifest (steps run),
state.stale (results against the current inputs), state.notices() (the checks of the guide) and the fit options
against their defaults. Run… calls pipeline.run in the window's one engine job.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout,
                               QLabel, QPlainTextEdit, QPushButton, QScrollArea, QFrame, QTabWidget, QVBoxLayout, QWidget)

from halosaxs.app.pages.base import Page
from halosaxs.app.pages.common import (DASH, DataTable, Q_UNIT, cell, engine_busy, ncell, num, open_folder, say,
                                       submit_engine, value_text, window_state_reload)
from halosaxs.app.state import RUN_STEPS, run_pipeline
from halosaxs.app.widgets import (Card, Chip, ElidedLabel, default_dir, explain_buttons, flow_row, remember_dir,
                                  set_enabled)

STEP_WORDS = {
    "describe": "model-free descriptors of every curve",
    "fit": "base fits, gate, candidates and selection (a curve that passes the gate takes minutes)",
    "robustness": "the retained models refitted on perturbed data",
    "figures": "the figures of the series (figures block of the project)",
    "tables": "the tables (summary, models, parameters, robustness)",
}
DEFAULT_STEPS = ("fit", "robustness", "figures", "tables")       # what `halo fit` runs
NEEDS_FIT = ("robustness", "tables")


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
        for step in RUN_STEPS:
            box = QCheckBox(f"{step}: {STEP_WORDS[step]}")
            box.setChecked(step in DEFAULT_STEPS)
            box.setAccessibleName(step)
            self.checks[step] = box
            lay.addWidget(box)
        out = state.out_dir if state is not None else None
        note = QLabel(f"Outputs go to {out}. A run replaces the outputs of the same steps there; "
                      "to keep an earlier run, copy the project file and change output_dir.")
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
        return [s for s in RUN_STEPS if self.checks[s].isChecked()]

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

    def empty_buttons(self) -> list:
        from halosaxs.app import nav
        return [("Open project…", lambda: nav.open_project_dialog(self)), ("New demo project…", self.new_demo)]

    # ------------------------------------------------------------------ widgets
    def build(self) -> None:
        self.run_log: list[str] = []
        self._jobs_hooked = None
        lay = QVBoxLayout(self.content)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        self.run_btn = QPushButton("Run…")
        self.run_btn.setObjectName("primary")
        self.run_btn.setToolTip("Choose the steps to run (describe, fit, robustness, figures, tables)")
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

        grid = QGridLayout()
        grid.setSpacing(12)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)
        grid.setRowStretch(1, 1)
        lay.addLayout(grid, 1)

        # ---- what the project is
        self.info_card = Card("Project")
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(5)
        form.setLabelAlignment(Qt.AlignLeft)
        self.fields: dict[str, ElidedLabel] = {}
        for key, label in (("name", "Name"), ("file", "Project file"), ("curves", "Curves"), ("samples", "Samples table"),
                           ("series", "Series table"), ("output", "Output folder"), ("steps", "Steps run")):
            w = ElidedLabel("", Qt.ElideMiddle) if key != "steps" else QLabel("")
            if key == "steps":
                w.setWordWrap(True)
            w.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lab = QLabel(label)
            lab.setObjectName("muted")
            form.addRow(lab, w)
            self.fields[key] = w
        self.info_card.body.addLayout(form)
        self.info_card.body.addStretch(1)
        grid.addWidget(self.info_card, 0, 0)

        # ---- notices
        self.notice_card = Card("Before trusting a run")
        self.notice_box = QWidget()
        self.notice_lay = QVBoxLayout(self.notice_box)
        self.notice_lay.setContentsMargins(0, 0, 0, 0)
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
        grid.addWidget(self.notice_card, 0, 1)

        # ---- the curves
        self.curves_card = Card("Curves")
        self.curves_count = QLabel("")
        self.curves_count.setObjectName("muted")
        self.curves_card.header.addWidget(self.curves_count)
        self.curves_table = DataTable()
        self.curves_table.setAccessibleName("curves of the project")
        self.curves_table.row_picked.connect(self.choose)
        self.curves_card.body.addWidget(self.curves_table, 1)
        grid.addWidget(self.curves_card, 1, 0)

        # ---- fit options and the log of the last run
        self.tabs = QTabWidget()
        self.options_table = DataTable()
        self.options_table.setAccessibleName("fit options")
        opt = QWidget()
        ol = QVBoxLayout(opt)
        ol.setContentsMargins(0, 8, 0, 0)
        ol.setSpacing(6)
        self.options_note = QLabel("")
        self.options_note.setObjectName("muted")
        self.options_note.setWordWrap(True)
        ol.addWidget(self.options_note)
        ol.addWidget(self.options_table, 1)
        self.tabs.addTab(opt, "Fit options")
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("The engine's log of the last run from this window appears here.")
        self.log_view.setAccessibleName("log of the last run")
        self.tabs.addTab(self.log_view, "Last run")
        self.options_card = Card("Fit options (read-only)")
        self.options_card.body.addWidget(self.tabs, 1)
        grid.addWidget(self.options_card, 1, 1)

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
        f["file"].setText(str(st.path))
        n = len(st.curves)
        where = str(st.curves_dir) if st.curves_dir is not None else DASH
        if cfg.curves:
            pattern = str(dict(cfg.curves).get("pattern", "*.dat"))
            f["curves"].setText(f"{n} curve{'s' if n != 1 else ''} · {where} · {pattern}")
        else:
            f["curves"].setText(f"{n} curve{'s' if n != 1 else ''} · reduced from raw frames into {where}")
        f["samples"].setText(str(st.resolved("samples_table") or "none"))
        f["series"].setText(str(st.resolved("series_table") or "none"))
        f["output"].setText(str(st.out_dir))
        steps = st.steps_run()
        f["steps"].setText("\n".join(f"{s} · {when} · {num(sec, 3)} s" for s, when, sec in steps) if steps
                           else "none yet: Run… writes the first results")
        self.stale_chip.setText({"none": "no results yet", "match": "results up to date", "stale": "results out of date"}[st.stale.kind])
        self.stale_chip.set_kind({"none": "muted", "match": "ok", "stale": "warn"}[st.stale.kind])
        self.stale_label.setText("" if st.stale.kind == "none" else st.stale.sentence)
        self.stale_label.setToolTip("\n".join([st.stale.sentence] + st.stale.details))
        self._fill_notices()
        self._fill_curves()
        self._fill_options()
        self._sync_buttons()

    def _fill_notices(self) -> None:
        while self.notice_lay.count():
            it = self.notice_lay.takeAt(0)
            if it.widget() is not None:
                it.widget().deleteLater()
        self._notices = self.state.notices()
        if not self._notices:
            lab = QLabel("Nothing to flag: every curve has a σ column, the gate windows lie inside the measured range "
                         "and at least two reference curves set the gate threshold.")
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
            self.notice_lay.addWidget(w)
        self.notice_lay.addStretch(1)

    def notice_texts(self) -> list[str]:
        return [n.text for n in self._notices]

    def _fill_curves(self) -> None:
        st = self.state
        refs = set(st.references_used())
        rows, keys = [], []
        for name, c in st.curves.items():
            ref = c.reference or ("is a reference" if name in refs else "none")
            rows.append([
                cell(name, bold=True),
                ncell(c.n_points, 6),
                cell(f"{num(c.q_min)} – {num(c.q_max)}", sort=c.q_min),
                cell("yes") if c.has_sigma else cell("no", tone="warn", tip="σ taken as 3 % of I", icon=False),
                cell("yes" if c.has_dq else "no", tip="" if c.has_dq else "no resolution column: the fit is not smeared"),
                cell(ref),
                ncell(c.contrast),
                ncell(c.n_dropped, 6) if c.n_dropped else cell("0", sort=0, right=True),
            ])
            keys.append(name)
        self.curves_table.fill(["Curve", "Points", f"q range ({Q_UNIT})", "σ", "dQ", "Reference",
                                "Contrast (10¹⁰ cm⁻²)", "Dropped"], rows, keys, stretch=5,
                               header_tips=["", "points kept on load", "", "has an uncertainty column",
                                            "has a resolution column (Gaussian σ of q)", "the curve its gate compares with",
                                            "particle contrast given to the fit", "rows dropped on load: non-finite q or I, or q ≤ 0"])
        n = len(st.curves)
        self.curves_count.setText(st.curves_error if st.curves_error else f"{n} curve{'s' if n != 1 else ''}")
        self.select_curve(self.selected_name())

    def _fill_options(self) -> None:
        rows, keys = [], []
        opts = self.state.option_rows()
        for k, v, d, differs in opts:
            rows.append([cell(k, bold=differs), cell(value_text(v), bold=differs),
                         cell("changed", tone="warn", icon=False, sort=0) if differs else cell("default", sort=1),
                         cell(value_text(d))])
            keys.append(k)
        self.options_table.fill(["Option", "Value", "Differs", "Default"], rows, keys)
        changed = [k for k, _v, _d, differs in opts if differs]
        if self.state.options_error:
            self.options_note.setText(f"The fit options could not be read: {self.state.options_error}")
        elif changed:
            self.options_note.setText(f"{len(changed)} option{'s' if len(changed) != 1 else ''} differ from the defaults: "
                                      f"{', '.join(changed)}. Report the change with the results.")
        else:
            self.options_note.setText("Every option is at its default (the recommended values).")

    def select_curve(self, name: str) -> None:
        if self.state is not None and name:
            self.curves_table.select_key(name, quiet=True)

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
        ready = st is not None and st.ok and bool(st.curves)
        why = "a run is in progress" if busy else ("the project has no curves" if st is not None and st.ok else "open a project first")
        set_enabled(self.run_btn, ready and not busy, why)
        set_enabled(self.out_btn, st is not None and st.ok, "open a project first")
        set_enabled(self.reload_btn, st is not None, "open a project first")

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
        """pipeline.run(config, steps) as the window's engine job; the outputs are read again when it ends (also after
        a cancel or a failure: whatever earlier steps wrote is on disk). Returns the job, or None when nothing ran."""
        st = self.state
        steps = [s for s in RUN_STEPS if s in steps]
        if st is None or not st.ok or not steps:
            return None
        why = missing_step(steps, st.has_results)
        if why:
            say(self, why)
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
