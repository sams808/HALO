"""The Export page: figures, tables, per-curve fit files and SasView-ready curves, written by the engine into the
project's output folder, and the comparison with another run.

Each action calls the engine's own writer in the window's one engine job:
  figures   pipeline.run(config with figures.formats / dpi / style, ['figures'])
  tables    pipeline.run(config with tables.formats, ['tables'])
  fit CSVs  pipeline.write_curve_fits(WorkflowResult.load(fits.json), <output>/fits)
  SasView   sector_batch.export_sasview(load_reduced_folder(<output>/curves), <output>/curves_sasview)
  compare   halosaxs.compare.compare_outputs(other folder, this output folder)
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QPlainTextEdit,
                               QPushButton, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from halosaxs.app import nav
from halosaxs.app.pages.base import Page
from halosaxs.app.pages.common import (DataTable, cell, engine_busy, open_folder, rel_to, say, size_text, submit_engine,
                                       window_state_reload)
from halosaxs.app.state import run_pipeline, with_block
from halosaxs.app.widgets import Card, Chip, default_dir, page_scroll, remember_dir, set_enabled

FIGURE_FORMATS = ("pdf", "svg", "png")
TABLE_FORMATS = ("xlsx", "csv", "md")
DEFAULT_DPI = 600


def _file_rows(paths) -> list[tuple]:
    """[(path, size, modified)] of files just written (read on the worker thread)."""
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append((str(p), int(st.st_size), time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))))
        except OSError:
            out.append((str(p), None, None))
    return out


def _step_outputs(out_dir, step: str) -> list[tuple]:
    from halosaxs.core.pipeline import Manifest
    info = (Manifest(str(out_dir)).data.get("steps") or {}).get(step) or {}
    return [(str(o.get("path")), o.get("size"), o.get("mtime")) for o in (info.get("outputs") or [])]


class ExportPage(Page):
    key = "export"
    title = "Export"
    sentence = "The figures and tables of the series, and where they were written."

    def empty_buttons(self) -> list:
        return [("Go to Project", lambda: nav.go(self, "project"))]

    # ------------------------------------------------------------------ widgets
    def build(self) -> None:
        self._jobs_hooked = None
        self.last_written: list[str] = []       # the files of the last export from this page
        self.session_files: dict[str, tuple] = {}       # files written outside the pipeline steps: path -> (what, size, date)
        self.comparison = None
        lay = QHBoxLayout(self.content)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 4, 0)
        ll.setSpacing(12)

        # ---- figures
        self.fig_card = Card("Figures")
        self.fig_formats = {f: QCheckBox(f) for f in FIGURE_FORMATS}
        row = QHBoxLayout()
        row.setSpacing(14)
        for f, box in self.fig_formats.items():
            box.setToolTip(f"Write every figure as .{f}")
            box.toggled.connect(self._sync_buttons)
            row.addWidget(box)
        row.addStretch(1)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        self.dpi = QSpinBox()
        self.dpi.setRange(72, 1200)
        self.dpi.setSingleStep(50)
        self.dpi.setValue(DEFAULT_DPI)
        self.dpi.setSuffix(" dpi")
        self.dpi.setToolTip("Resolution of the raster formats (png)")
        self.style = QComboBox()
        self.style.setToolTip("The figure style preset of the engine")
        fw = QWidget()
        fw.setLayout(row)
        form.addRow("Formats", fw)
        form.addRow("Resolution", self.dpi)
        form.addRow("Style", self.style)
        self.fig_card.body.addLayout(form)
        self.fig_note = QLabel("")
        self.fig_note.setObjectName("muted")
        self.fig_note.setWordWrap(True)
        self.fig_card.body.addWidget(self.fig_note)
        self.fig_btn = QPushButton("Write figures")
        self.fig_btn.setObjectName("primary")
        self.fig_btn.clicked.connect(lambda: self.write_figures())
        self.fig_card.body.addWidget(self.fig_btn, 0, Qt.AlignLeft)
        ll.addWidget(self.fig_card)

        # ---- tables
        self.tab_card = Card("Tables")
        self.tab_formats = {f: QCheckBox(f) for f in TABLE_FORMATS}
        row = QHBoxLayout()
        row.setSpacing(14)
        for f, box in self.tab_formats.items():
            box.toggled.connect(self._sync_buttons)
            row.addWidget(box)
        row.addStretch(1)
        self.tab_formats["xlsx"].setToolTip("One workbook: summary, models, parameters, robustness, notes")
        self.tab_formats["csv"].setToolTip("The summary as .csv, and one .csv per further sheet")
        self.tab_formats["md"].setToolTip("The summary as a Markdown table with the method notes")
        self.tab_card.body.addLayout(row)
        self.tab_note = QLabel("Summary (one row per curve), models (every candidate and its verdict), parameters, robustness.")
        self.tab_note.setObjectName("muted")
        self.tab_note.setWordWrap(True)
        self.tab_card.body.addWidget(self.tab_note)
        self.tab_btn = QPushButton("Write tables")
        self.tab_btn.clicked.connect(lambda: self.write_tables())
        self.tab_card.body.addWidget(self.tab_btn, 0, Qt.AlignLeft)
        ll.addWidget(self.tab_card)

        # ---- curves
        self.curve_card = Card("Curve files")
        note = QLabel("Per-curve fit files: q, I, the retained model, the normalised residual and one column per component "
                      "(fits/<curve>_fit.csv). SasView-ready curves: three-column files of the curves HALO reduced itself.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        self.curve_card.body.addWidget(note)
        self.fits_btn = QPushButton("Write per-curve fit CSVs")
        self.fits_btn.clicked.connect(lambda: self.write_fit_csvs())
        self.sasview_btn = QPushButton("Write SasView-ready curves")
        self.sasview_btn.clicked.connect(lambda: self.write_sasview())
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.fits_btn)
        row.addWidget(self.sasview_btn)
        row.addStretch(1)
        self.curve_card.body.addLayout(row)
        ll.addWidget(self.curve_card)

        # ---- compare
        self.cmp_card = Card("Compare with another run")
        note = QLabel("Does another output folder of the same project hold the same results? Reads both fits.json and "
                      "the summary and robustness tables; writes nothing.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        self.cmp_card.body.addWidget(note)
        self.cmp_btn = QPushButton("Compare with another run…")
        self.cmp_btn.clicked.connect(lambda: self.compare_with())
        self.cmp_card.body.addWidget(self.cmp_btn, 0, Qt.AlignLeft)
        ll.addWidget(self.cmp_card)
        ll.addStretch(1)
        scroll = page_scroll(left)
        scroll.setMinimumWidth(430)
        scroll.setMaximumWidth(520)
        lay.addWidget(scroll, 0)

        # ---- what was written, and the comparison
        right = QSplitter(Qt.Vertical)
        right.setChildrenCollapsible(False)
        self.files_card = Card("Files in the output folder")
        self.folder_btn = QPushButton("Open folder")
        self.folder_btn.setToolTip("Show the output folder in the file manager")
        self.folder_btn.clicked.connect(self.open_output)
        self.files_card.header.addWidget(self.folder_btn)
        self.files_note = QLabel("")
        self.files_note.setObjectName("muted")
        self.files_note.setWordWrap(True)
        self.files_card.body.addWidget(self.files_note)
        self.files_table = DataTable()
        self.files_table.setAccessibleName("files written into the output folder")
        self.files_card.body.addWidget(self.files_table, 1)
        right.addWidget(self.files_card)

        self.report_card = Card("Comparison")
        self.cmp_chip = Chip("", "muted")
        self.report_card.header.addWidget(self.cmp_chip)
        self.cmp_label = QLabel("No comparison yet.")
        self.cmp_label.setObjectName("muted")
        self.cmp_label.setWordWrap(True)
        self.report_card.body.addWidget(self.cmp_label)
        self.cmp_text = QPlainTextEdit()
        self.cmp_text.setReadOnly(True)
        self.cmp_text.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.cmp_text.setAccessibleName("comparison report")
        self.report_card.body.addWidget(self.cmp_text, 1)
        right.addWidget(self.report_card)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 2)
        lay.addWidget(right, 1)
        self.cmp_chip.setVisible(False)
        self._filled_for = None

    # ------------------------------------------------------------------ filling
    def refresh(self) -> None:
        self._hook_jobs()
        if self.no_project():
            return
        st = self.state
        self.show_content()
        if self._filled_for != str(st.path):        # the project's own settings, once per project
            self._filled_for = str(st.path)
            from halosaxs.core.style import STYLE_PRESETS
            spec = dict(st.config.figures or {})
            formats = [str(f) for f in spec.get("formats", FIGURE_FORMATS)]
            for f, box in self.fig_formats.items():
                box.setChecked(f in formats)
            self.dpi.setValue(int(spec.get("dpi", DEFAULT_DPI)))
            self.style.clear()
            self.style.addItems(list(STYLE_PRESETS))
            self.style.setCurrentText(str(spec.get("style", "Publication")))
            tf = [str(f) for f in dict(st.config.tables or {}).get("formats", TABLE_FORMATS)]
            for f, box in self.tab_formats.items():
                box.setChecked(f in tf)
            self.session_files = {}
            self.last_written = []
            self.comparison = None
            self.cmp_chip.setVisible(False)
            self.cmp_label.setText("No comparison yet.")
            self.cmp_text.setPlainText("")
        notes = []
        if not st.resolved("series_table"):
            notes.append("No series table: the curve grid and the trends figure are skipped (they need one).")
        if not st.has_results:
            notes.append("No fit results yet: the fit panels are skipped.")
        self.fig_note.setText(" ".join(notes) or "Curve grid, fit panels (I and I·q⁴ as the project asks) and trends.")
        self._fill_files()
        self._sync_buttons()

    def _fill_files(self) -> None:
        st = self.state
        out = st.out_dir
        rows, keys, seen = [], [], set()
        new = {os.path.normcase(p) for p in self.last_written}

        def add(path, what, size, when) -> None:
            k = os.path.normcase(str(path))
            if k in seen:
                return
            seen.add(k)
            is_new = k in new
            rows.append([cell(rel_to(path, out), bold=is_new), cell(what),
                         cell(size_text(size), sort=-1 if size is None else float(size), right=True), cell(when or "–"),
                         cell("just written", tone="ok") if is_new else cell("")])
            keys.append(str(path))

        for path, (what, size, when) in self.session_files.items():
            add(path, what, size, when)
        steps = dict((st.manifest or {}).get("steps") or {})
        for step in ("figures", "tables", "fit", "robustness", "describe", "reduce", "inventory"):
            for o in (steps.get(step) or {}).get("outputs") or []:
                if o.get("path"):
                    add(o["path"], step, o.get("size"), o.get("mtime"))
        self.files_table.fill(["File", "Written by", "Size", "Modified", ""], rows, keys, stretch=0)
        self.files_card.set_title(f"Files in the output folder ({len(rows)})")
        self.files_note.setText(str(out) if rows else f"{out}: nothing written yet. The buttons on the left, or Run… on the "
                                                       "Project page, write the first files.")

    def written(self) -> list[str]:
        """The files of the last export, as listed."""
        return list(self.last_written)

    # ------------------------------------------------------------------ buttons
    def _hook_jobs(self) -> None:
        from halosaxs.app import jobs
        m = jobs.of(self)
        if self._jobs_hooked is not m:
            self._jobs_hooked = m
            m.changed.connect(self._sync_buttons)

    def _sync_buttons(self, *_a) -> None:
        st = self.state
        if st is None or not st.ok:
            return
        busy = engine_busy(self)
        wait = "a run is in progress"
        if st.read_only:                        # results opened without their project: nothing is written there
            why = "results only: open the project file to write from it"
            for b in (self.fig_btn, self.tab_btn, self.fits_btn, self.sasview_btn):
                set_enabled(b, False, why)
            set_enabled(self.cmp_btn, st.has_results, "no fits.json in this folder")
            set_enabled(self.folder_btn, True)
            return
        has_fig = any(b.isChecked() for b in self.fig_formats.values())
        has_tab = any(b.isChecked() for b in self.tab_formats.values())
        set_enabled(self.fig_btn, bool(st.curves) and has_fig and not busy,
                    wait if busy else "select at least one format" if not has_fig else "the project has no curves")
        need_fit = "run the fit step first (Project ▸ Run…)"
        set_enabled(self.tab_btn, st.has_results and has_tab and not busy,
                    wait if busy else need_fit if not st.has_results else "select at least one format")
        set_enabled(self.fits_btn, st.has_results and not busy, wait if busy else need_fit)
        reduced = self._reduced_dir()
        set_enabled(self.sasview_btn, reduced is not None and not busy,
                    wait if busy else "this project reads curves reduced elsewhere: the engine writes SasView files only "
                                      "from curves it reduced from raw frames (the reduce step)")
        set_enabled(self.cmp_btn, st.has_results, need_fit)
        set_enabled(self.folder_btn, True)

    def _reduced_dir(self) -> Path | None:
        st = self.state
        if st is None or not st.ok or st.config.curves:
            return None
        d = st.out_dir / "curves"
        return d if d.is_dir() else None

    def open_output(self) -> bool:
        st = self.state
        if st is None or not st.ok:
            return False
        if not st.out_dir.is_dir():
            say(self, "The output folder does not exist yet: the first export creates it.")
            return False
        return open_folder(st.out_dir)

    # ------------------------------------------------------------------ the exports
    def _start(self, fn, label: str, draws: bool = False):
        return submit_engine(self, fn, label, on_done=self._wrote, on_end=self._ended, draws=draws)

    def _wrote(self, result) -> None:
        what, rows, in_manifest = result
        self.last_written = [r[0] for r in rows]
        if not in_manifest:
            for path, size, when in rows:
                self.session_files[path] = (what, size, when)
        n = len(rows)
        say(self, f"{what}: wrote {n} file{'s' if n != 1 else ''} → {self.state.out_dir}" if self.state is not None else "")

    def _ended(self, _state: str) -> None:
        if not window_state_reload(self) and self.state is not None:
            self.state.load_outputs()
            self.refresh()

    def write_figures(self, formats=None, dpi: int | None = None, style: str | None = None):
        st = self.state
        if st is None or not st.ok:
            return None
        formats = [f for f in FIGURE_FORMATS if (f in formats if formats is not None else self.fig_formats[f].isChecked())]
        if not formats:
            return None
        cfg = with_block(st.config, "figures", formats=formats, dpi=int(dpi or self.dpi.value()),
                         style=str(style or self.style.currentText() or "Publication"))
        out = st.out_dir

        def job(progress):
            run_pipeline(cfg, ["figures"], progress)
            return "figures", _step_outputs(out, "figures"), True
        return self._start(job, "writing the figures", draws=True)

    def write_tables(self, formats=None):
        st = self.state
        if st is None or not st.ok or not st.has_results:
            return None
        formats = [f for f in TABLE_FORMATS if (f in formats if formats is not None else self.tab_formats[f].isChecked())]
        if not formats:
            return None
        cfg = with_block(st.config, "tables", formats=formats)
        out = st.out_dir

        def job(progress):
            run_pipeline(cfg, ["tables"], progress)
            return "tables", _step_outputs(out, "tables"), True
        return self._start(job, "writing the tables")

    def write_fit_csvs(self):
        st = self.state
        if st is None or not st.ok or not st.has_results:
            return None
        out = st.out_dir

        def job(progress):
            from halosaxs.core import pipeline
            from halosaxs.core.fit_workflow import WorkflowResult
            progress(0, 1, "per-curve fit files")
            result = WorkflowResult.load(str(out / "fits.json"))
            paths = pipeline.write_curve_fits(result, str(out / "fits"))
            progress(1, 1, "done")
            return "per-curve fit CSVs", _file_rows(paths), False
        return self._start(job, "writing the per-curve fit CSVs")

    def write_sasview(self):
        src = self._reduced_dir()
        if src is None:
            return None
        out = self.state.out_dir

        def job(progress):
            from halosaxs.core import sector_batch as sb
            progress(0, 1, "SasView-ready curves")
            results = sb.load_reduced_folder(str(src), pattern=r".*\.dat$", exclude_pattern=sb.SASVIEW_SUFFIX)
            paths = sb.export_sasview(results, str(out / "curves_sasview"))
            progress(1, 1, "done")
            return "SasView-ready curves", _file_rows(paths), False
        return self._start(job, "writing the SasView-ready curves")

    # ------------------------------------------------------------------ compare
    def compare_with(self, folder: str | None = None):
        """Compare another output folder (the stored run) with this project's output folder."""
        from halosaxs.app import jobs
        st = self.state
        if st is None or not st.ok or not st.has_results:
            return None
        if folder is None:
            folder = QFileDialog.getExistingDirectory(self, "Output folder of the other run", default_dir("compare", st.out_dir.parent))
        if not folder:
            return None
        remember_dir("compare", Path(folder) / "x.json")
        other, mine = Path(folder), st.out_dir
        if not (other / "fits.json").is_file():
            self._show_comparison(other, None, f"{other} holds no fits.json: it is not an output folder of a fit.")
            return None

        def job(_progress):
            from halosaxs.compare import compare_outputs
            return compare_outputs(str(other), str(mine))

        win = nav.window_of(self)
        return jobs.of(self).submit("compare", job, on_done=lambda c: self._show_comparison(other, c, ""),
                                    label="comparing the two runs", taskbar=getattr(win, "taskbar", None))

    def _show_comparison(self, other: Path, comparison, problem: str) -> None:
        self.comparison = comparison
        if comparison is None:
            self.cmp_chip.setVisible(False)
            self.cmp_label.setText(problem)
            self.cmp_text.setPlainText("")
            return
        verdict = str(comparison.verdict)
        self.cmp_chip.setText(verdict.upper())
        self.cmp_chip.set_kind({"identical": "ok", "equivalent": "muted", "different": "warn"}.get(verdict, "muted"))
        self.cmp_chip.setVisible(True)
        self.cmp_label.setText(f"stored run: {other}\nthis run: {self.state.out_dir}")
        self.cmp_text.setPlainText("\n".join(comparison.lines()))
