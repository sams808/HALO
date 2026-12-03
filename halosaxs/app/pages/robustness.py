"""The Robustness page: how the parameters of the retained model move under the robustness variants.

Reads: WorkflowResult.robustness (one row per curve, variant and parameter: main value, value, relative change,
within_tol, at_bound, points, χ²_red), fit_workflow.robust_flags (robust_primary, robust_second, the failures as the
engine names them) and the units of fit_workflow.parameters_table. The step itself is pipeline.run(['robustness']).
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSplitter, QVBoxLayout, QWidget

from halosaxs.app import nav
from halosaxs.app.pages.base import Page
from halosaxs.app.pages.common import (DASH, NO_STRUCTURE, Q_UNIT, CurveList, DataTable, cell, engine_busy, missing, num,
                                       percent, pm, submit_engine, window_state_reload)
from halosaxs.app.state import run_pipeline
from halosaxs.app.widgets import Card, Chip, set_enabled

DEFAULT_VARIANTS = ("stat", "qmax", "noedge", "nosmear", "offset")       # pipeline.step_robustness's default


def variant_words(options) -> dict[str, str]:
    """What each variant perturbs (docs/METHOD.md, section 3.7), with the project's own limits."""
    qmax = f"{options.robust_qmax:g}" if options is not None else "robust_qmax"
    return {
        "stat": "weights from the statistical σ only (skipped when the curve has none)",
        "qmax": f"only q ≤ {qmax} {Q_UNIT}",
        "noedge": "last point removed",
        "nosmear": "unsmeared fit without the flagged low-q points (or above nosmear_qmin)",
        "offset": "a known calibration offset applied to tagged curves (offset_variant)",
    }


class RobustnessPage(Page):
    key = "robustness"
    title = "Robustness"
    sentence = "How the retained sizes move under the robustness variants."

    def empty_buttons(self) -> list:
        return [("Go to Project", lambda: nav.go(self, "project"))]

    # ------------------------------------------------------------------ widgets
    def build(self) -> None:
        self._jobs_hooked = None
        lay = QHBoxLayout(self.content)
        lay.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        lay.addWidget(split)

        left = Card("Curves")
        self.list = CurveList()
        self.list.picked.connect(self.choose)
        left.body.addWidget(self.list, 1)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(10)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([290, 1000])

        top = QHBoxLayout()
        top.setSpacing(10)
        self.chip = Chip("", "muted")
        self.statement = QLabel("")
        self.statement.setWordWrap(True)
        self.statement.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.run_btn = QPushButton("Run robustness")
        self.run_btn.setToolTip("Refit the retained models on perturbed data (the robustness step of the pipeline)")
        self.run_btn.clicked.connect(self.run_robustness)
        top.addWidget(self.chip, 0, Qt.AlignTop)
        top.addWidget(self.statement, 1)
        top.addWidget(self.run_btn, 0, Qt.AlignTop)
        rl.addLayout(top)

        self.matrix_card = Card("Parameters under each variant")
        self.matrix = DataTable(sortable=False)
        self.matrix.setAccessibleName("parameter values under each robustness variant")
        self.matrix_card.body.addWidget(self.matrix, 1)
        self.matrix_note = QLabel("")
        self.matrix_note.setObjectName("muted")
        self.matrix_note.setWordWrap(True)
        self.matrix_card.body.addWidget(self.matrix_note)
        rl.addWidget(self.matrix_card, 1)

        self.legend_card = Card("What each variant perturbs")
        self.legend_label = QLabel("")
        self.legend_label.setWordWrap(True)
        self.legend_label.setTextFormat(Qt.PlainText)
        self.legend_card.body.addWidget(self.legend_label)
        self.rule_label = QLabel("")
        self.rule_label.setWordWrap(True)
        self.rule_label.setObjectName("muted")
        self.legend_card.body.addWidget(self.rule_label)
        rl.addWidget(self.legend_card)
        self.filler = QWidget()                 # takes the matrix's place when a curve has nothing to show
        rl.addWidget(self.filler, 1)
        self.filler.setVisible(False)
        self.matrix_params: list[str] = []
        self.matrix_variants: list[str] = []

    # ------------------------------------------------------------------ what the engine says
    def variants(self) -> list[str]:
        """The variants of the project (those of the recorded robustness step when there is one)."""
        st = self.state
        if st is None or not st.ok:
            return []
        rec = (((st.manifest or {}).get("steps") or {}).get("robustness") or {}).get("options") or {}
        v = rec.get("variants") or (st.config.fit or {}).get("robustness_variants") or DEFAULT_VARIANTS
        return [str(x) for x in v]

    def flags(self, name: str) -> dict:
        from halosaxs.core.fit_workflow import robust_flags
        st = self.state
        if st is None or not st.has_robustness:
            return {}
        return robust_flags(st.result.robustness, name)

    def status(self, name: str) -> tuple[str, str]:
        """(chip text, tone) of a curve."""
        st = self.state
        cr = st.curve_result(name) if st is not None else None
        if cr is None:
            return "not fitted", "muted"
        if not cr.structural:
            return "nothing to test", "muted"
        fl = self.flags(name)
        if not fl:
            return "not run", "muted"
        if not fl.get("robust_primary"):
            return "not robust", "warn"
        if fl.get("robust_second") is False:
            return "second population not robust", "warn"
        return "robust", "ok"

    # ------------------------------------------------------------------ filling
    def refresh(self) -> None:
        self._hook_jobs()
        if self.no_project():
            return
        st = self.state
        if not st.has_results:
            why = f"fits.json could not be read: {st.result_error}" if st.result_error else \
                "Robustness refits the retained models, so the fit step comes first: Project ▸ Run…"
            self.show_empty(f"No fit results yet.\n{why}", self.empty_buttons())
            return
        self.show_content()
        rows = []
        for name in st.names:
            text, tone = self.status(name)
            rows.append((name, text, tone, f"{name}: {text}"))
        self.list.set_rows(rows)
        words = variant_words(st.result.options)
        vs = self.variants()
        self.legend_label.setText("\n".join(f"{v}:  {words.get(v, 'see the project file')}" for v in vs))
        tol = st.result.options.robust_tol
        self.rule_label.setText(f"A parameter is robust when every variant keeps it within max({100 * tol:g} %, 2σ) of the "
                                "main value and off its bounds. Each variant is refitted from the retained solution.")
        self.select_curve(self.selected_name())
        self._sync_buttons()

    def current(self) -> str:
        return self.list.current()

    def select_curve(self, name: str) -> None:
        st = self.state
        if st is None or not st.has_results:
            return
        self.list.select(name)
        self._fill(self.current())

    def _fill(self, name: str) -> None:
        st = self.state
        cr = st.curve_result(name)
        text, tone = self.status(name)
        self.chip.setText(text)
        self.chip.set_kind(tone)
        self.matrix_params, self.matrix_variants = [], []
        self.matrix_card.set_title(f"Parameters of {name} under each variant" if name else "Parameters under each variant")
        shown = cr is not None and cr.structural and bool(self.flags(name))
        self.matrix_card.setVisible(shown)
        self.filler.setVisible(not shown)
        if not shown:
            self.matrix.fill([], [])
            self.matrix.setVisible(False)
            if cr is None:
                self.statement.setText(f"{name} is not in fits.json.")
                self.matrix_note.setText("")
            elif not cr.structural:
                self.statement.setText(f"{name}: {NO_STRUCTURE} (retained model {cr.retained}, the base). Robustness refits "
                                       "retained structural models only, so there is nothing to test here.")
                self.matrix_note.setText("")
            else:
                self.statement.setText(f"{name}: retained model {cr.retained}. The robustness step has not been run "
                                       "on these results. Run robustness refits the retained model of every "
                                       "structural curve on the perturbed data listed below.")
                self.matrix_note.setText("")
            return
        fl = self.flags(name)
        df = st.result.robustness
        sub = df[df["curve"] == name]
        ran = [v for v in dict.fromkeys(sub["variant"].tolist())]
        order = [v for v in self.variants() if v in ran] + [v for v in ran if v not in self.variants()]
        params = [p for p in dict.fromkeys(sub["param"].tolist()) if p != "(fit)"]
        units = {}
        if st.parameters is not None and len(st.parameters):
            pp = st.parameters[(st.parameters["curve"] == name) & (st.parameters["model"] == cr.retained)]
            units = {str(r["param"]): ("" if missing(r["unit"]) else str(r["unit"])) for _i, r in pp.iterrows()}
        rows, keys = [], []
        for p in params:
            pr = sub[sub["param"] == p]
            first = pr.iloc[0]
            unit = units.get(p, "")
            row = [cell(f"{p} ({unit})" if unit else p, bold=True),
                   cell(pm(first["main"], first["main_stderr"]), sort=float(first["main"]), right=True)]
            for v in order:
                hit = pr[pr["variant"] == v]
                if not len(hit):
                    row.append(cell(DASH, tip="no refit of this parameter in this variant"))
                    continue
                r = hit.iloc[0]
                ok, at = bool(r["within_tol"]), bool(r["at_bound"])
                words = ("within tolerance" if ok else "outside tolerance") + (", at a bound" if at else "")
                text = f"{num(r['value'])}  ({percent(r['rel_change'])})" + ("  at bound" if at else "")
                tip = (f"{p} in {v}: {pm(r['value'], r['stderr'])}, {percent(r['rel_change'], 2)} from the main value: {words}. "
                       f"{int(r['n_points'])} points fitted, χ²_red {num(r['chi2_red'], 3)}.")
                row.append(cell(text, tone="ok" if ok and not at else "warn", tip=tip, right=True))
            rows.append(row)
            keys.append(p)
        # the variant fits themselves
        info_rows = (("points fitted", lambda r: f"{int(r['n_points'])}" + (f"  ({r['excluded']})" if int(r['n_excluded']) else "")),
                     ("χ²_red of the refit", lambda r: num(r["chi2_red"], 3)))
        for label, fmt in info_rows:
            row = [cell(label), cell(num(sub.iloc[0]["chi2_red_main"], 3) if label.startswith("χ") else "", right=True)]
            for v in order:
                hit = sub[(sub["variant"] == v) & (sub["param"] != "(fit)")]
                failed = sub[(sub["variant"] == v) & (sub["param"] == "(fit)")]
                if len(failed):
                    row.append(cell(str(failed.iloc[0].get("note", "failed")), tone="warn", icon=False))
                else:
                    row.append(cell(fmt(hit.iloc[0]) if len(hit) else DASH, right=True))
            rows.append(row)
            keys.append(label)
        self.matrix.fill(["Parameter (unit)", "Main fit ± s.e."] + list(order), rows, keys,
                         header_tips=["free parameters of the retained model, in the units of the fit (lengths in Å)",
                                      "the retained fit: value ± standard error"]
                         + [variant_words(st.result.options).get(v, v) for v in order])
        self.matrix.setVisible(True)
        self.matrix_params, self.matrix_variants = params, list(order)
        fails = str(fl.get("robustness_failures") or "")
        parts = [f"{name}: retained model {cr.retained}.",
                 "Primary structure: " + ("robust" if fl.get("robust_primary") else "not robust") + "."]
        if fl.get("robust_second") is not None:
            parts.append("Second population: " + ("robust" if fl.get("robust_second") else "not robust") + ".")
        if fails:
            parts.append("Outside tolerance or at a bound (parameter:variant, as the engine names them): "
                         + ", ".join(fails.split(";")) + ".")
        else:
            parts.append("Every parameter stayed within tolerance and off its bounds in every variant.")
        skipped = [v for v in self.variants() if v not in ran]
        if skipped:
            parts.append(f"Not applied to this curve (skipped by the engine): {', '.join(skipped)}.")
        self.statement.setText(" ".join(parts))
        self.matrix_note.setText("Each cell: the value in the variant and its change from the main fit. ✓ within tolerance, "
                                 "! outside tolerance or at a bound.")

    # ------------------------------------------------------------------ run
    def _hook_jobs(self) -> None:
        from halosaxs.app import jobs
        m = jobs.of(self)
        if self._jobs_hooked is not m:
            self._jobs_hooked = m
            m.changed.connect(self._sync_buttons)

    def _sync_buttons(self) -> None:
        st = self.state
        busy = engine_busy(self)
        ready = st is not None and st.ok and st.has_results and not st.read_only
        any_structural = ready and any(c.structural for c in st.result.curves.values())
        why = "a run is in progress" if busy else ("no curve has a retained structural model" if ready else "run the fit step first")
        set_enabled(self.run_btn, bool(any_structural) and not busy, why)
        self.run_btn.setText("Run robustness again" if ready and st.has_robustness else "Run robustness")
        self.run_btn.setObjectName("" if ready and st.has_robustness else "primary")
        self.run_btn.style().unpolish(self.run_btn)
        self.run_btn.style().polish(self.run_btn)

    def run_robustness(self):
        """The robustness step of the pipeline, as the window's engine job; the outputs are read again when it ends."""
        st = self.state
        if st is None or not st.ok or not st.has_results or st.read_only:
            return None
        cfg = st.config
        return submit_engine(self, lambda progress: run_pipeline(cfg, ["robustness"], progress), "running robustness",
                             on_end=self._ended)

    def _ended(self, _state: str) -> None:
        if not window_state_reload(self) and self.state is not None:
            self.state.load_outputs()
            self.refresh()
