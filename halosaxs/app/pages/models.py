"""The Models page: every candidate the engine tried on a curve, and the fit of the one selected.

Reads: fit_workflow.comparison_table (key, title, χ²_red, BIC, ΔBIC against the base, status, at bound, verdict,
retained), fit_workflow.parameters_table (value, standard error, bounds, at-bound flag, unit), fit_workflow.summary_table
(next best model and its ΔBIC), the PhysFitResult of the selected candidate (q, I, model, components, residual) and
CurveResult.derived / contrast / phi_max for the retained model. Nothing is fitted, selected or derived here.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSplitter, QVBoxLayout, QWidget

from halosaxs.app import nav, theme
from halosaxs.app.pages.base import Page
from halosaxs.app.pages.common import (I_LABEL, IQ4_LABEL, NO_STRUCTURE, Q_LABEL, Q_UNIT, CurveList, DataTable, LegendRow,
                                       ScaleToggle, add_curve, add_points, bounds, cell, component_name, fcell, fixed, missing,
                                       model_title, ncell, not_drawn_note, num, pm, reset_plot, retained_text, scaled)
from halosaxs.app.state import SIGMA_FALLBACK
from halosaxs.app.widgets import Card, Chip

BASES = ("B0", "B1")
STRUCT = (("sph", "spheres"), ("ts", "Teubner-Strey"), ("dab", "Debye"), ("uni", "unified level"),
          ("uni2", "second population"))
AREA = "10¹⁰ cm⁻²"


def derived_rows(cr, options) -> list[tuple[str, str, str]]:
    """[(quantity, value ± standard error, unit)] of CurveResult.derived, in reading order. Only what the engine
    stored: a missing or non-finite entry gives no row."""
    d = dict(cr.derived or {})
    rows: list[tuple[str, str, str]] = []
    used: set[str] = {"sph_absolute"}

    def take(key: str, label: str, unit: str = "", err: str | None = None) -> None:
        used.add(key)
        if err:
            used.add(err)
        if key in d and not missing(d[key]) and not isinstance(d[key], (bool, np.bool_)):
            rows.append((label, pm(d[key], d.get(err) if err else None), unit))

    take("grain_p", "grain law: exponent p", "", "grain_p_err")
    take("highq_C", "high-q term: level", "cm⁻¹", "highq_C_err")
    take("highq_at_report_q", f"high-q term at q = {options.report_q:g} {Q_UNIT}", "cm⁻¹")
    take("oz_xi_A", "Ornstein-Zernike term: ξ", "Å")
    for pre, name in STRUCT:
        take(f"{pre}_d_nm", f"{name}: spacing d", "nm", f"{pre}_d_err_nm")
        take(f"{pre}_xi_nm", f"{name}: correlation length ξ", "nm", f"{pre}_xi_err_nm")
        take(f"{pre}_d_over_xi", f"{name}: d / ξ")
        take(f"{pre}_fa", f"{name}: amphiphilicity factor f_a")
        take(f"{pre}_R_nm", f"{name}: mean radius R", "nm", f"{pre}_R_err_nm")
        take(f"{pre}_sig", f"{name}: relative width σ_R / R")
        take(f"{pre}_Dn_nm", f"{name}: number-mean diameter", "nm")
        take(f"{pre}_Dvol_nm", f"{name}: volume-weighted diameter", "nm")
        take(f"{pre}_Lvol_nm", f"{name}: volume-weighted Scherrer length", "nm")
        take(f"{pre}_Rg_nm", f"{name}: radius of gyration Rg", "nm", f"{pre}_Rg_err_nm")
        if pre in ("uni", "uni2"):
            take(f"{pre}_d", f"{name}: Porod exponent d")
            take(f"{pre}_pf", f"{name}: polydispersity factor pf")
        if pre == "sph":
            absolute = bool(d.get("sph_absolute"))
            take("sph_amplitude", f"{name}: amplitude " + ("φ" if absolute else "φ·Δρ² (no contrast: relative scale)"),
                 "" if absolute else "10²⁰ cm⁻⁴")
            used.add("sph_phi_hs")
            if not missing(d.get("sph_phi_hs")) and float(d.get("sph_phi_hs") or 0.0) != 0.0:
                rows.append((f"{name}: hard-sphere volume fraction φ_HS", num(d["sph_phi_hs"]), ""))
        take(f"{pre}_Q_cm_invA3", f"{name}: invariant Q", "cm⁻¹ Å⁻³")
        take(f"{pre}_phi1phi_drho2_1e20cm4", f"{name}: two-phase product φ(1−φ)Δρ²", "10²⁰ cm⁻⁴")
        take(f"{pre}_drho_min_1e10cm2", f"{name}: Δρ_min (smallest contrast able to give Q)", AREA)
        take(f"{pre}_phi", f"{name}: volume fraction φ (for the given contrast)")
        take(f"{pre}_phi_alt", f"{name}: volume fraction φ (alternative contrast)")
    for key, v in d.items():                    # anything a newer engine adds is shown under its own name
        if key not in used and not missing(v) and not isinstance(v, (bool, np.bool_, str)):
            rows.append((key, num(v), ""))
    if cr.structural:
        if not missing(cr.contrast):
            rows.append(("contrast Δρ (given, a hypothesis)", num(cr.contrast), AREA))
        if not missing(cr.contrast_alt):
            rows.append(("alternative contrast Δρ", num(cr.contrast_alt), AREA))
        if not missing(cr.phi_max):
            rows.append(("φ_max (stoichiometric ceiling of the phase)", num(cr.phi_max), ""))
    return rows


class ModelsPage(Page):
    key = "models"
    title = "Models"
    sentence = "The candidate models tried on each curve that passes the gate, and why one was retained or rejected."

    def empty_buttons(self) -> list:
        return [("Go to Project", lambda: nav.go(self, "project"))]

    # ------------------------------------------------------------------ widgets
    def build(self) -> None:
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
        self.verdict_chip = Chip("", "muted")
        self.statement = QLabel("")
        self.statement.setWordWrap(True)
        self.statement.setTextInteractionFlags(Qt.TextSelectableByMouse)
        top.addWidget(self.verdict_chip, 0, Qt.AlignTop)
        top.addWidget(self.statement, 1)
        rl.addLayout(top)


        self.cand_card = Card("Candidates")
        self.cand_note = QLabel("sorted by BIC, lowest first")
        self.cand_note.setObjectName("muted")
        self.cand_card.header.addWidget(self.cand_note)
        self.cand_table = DataTable()
        self.cand_table.setAccessibleName("candidate models of the curve")
        self.cand_table.row_picked.connect(self.show_candidate)
        self.cand_card.body.addWidget(self.cand_table)
        rl.addWidget(self.cand_card, 0)

        low = QSplitter(Qt.Horizontal)
        low.setChildrenCollapsible(False)
        rl.addWidget(low, 1)

        # ---- the fit of the selected candidate
        self.fit_card = Card("Fit")
        self.scale = ScaleToggle()
        self.scale.changed.connect(lambda _on: self.draw())
        self.fit_card.header.addWidget(self.scale)
        self.plot = log_plot_pair()
        self.fit_card.body.addWidget(self.plot[0], 5)
        self.legend = LegendRow()
        self.fit_card.body.addWidget(self.legend)
        self.fit_card.body.addWidget(self.plot[1], 2)
        self.caption = QLabel("")
        self.caption.setObjectName("muted")
        self.caption.setWordWrap(True)
        self.fit_card.body.addWidget(self.caption)
        self.fit_plot, self.resid_plot = self.plot
        low.addWidget(self.fit_card)

        # ---- its parameters and the derived quantities
        side = QSplitter(Qt.Vertical)
        side.setChildrenCollapsible(False)
        self.par_card = Card("Parameters")
        self.par_chip = Chip("", "muted")
        self.par_card.header.addWidget(self.par_chip)
        self.par_table = DataTable(sortable=False)
        self.par_table.setAccessibleName("parameters of the selected candidate")
        self.par_card.body.addWidget(self.par_table, 1)
        side.addWidget(self.par_card)
        self.der_card = Card("Derived quantities")
        self.der_table = DataTable(sortable=False)
        self.der_table.setAccessibleName("derived quantities of the retained model")
        self.der_note = QLabel("")
        self.der_note.setObjectName("muted")
        self.der_note.setWordWrap(True)
        self.der_card.body.addWidget(self.der_table, 1)
        self.der_card.body.addWidget(self.der_note)
        side.addWidget(self.der_card)
        low.addWidget(side)
        low.setStretchFactor(0, 1)
        low.setStretchFactor(1, 1)
        low.setSizes([500, 530])

        self.candidate = ""                     # the key of the candidate shown
        self.drawn: dict = {}
        theme.on_theme_changed(self, lambda _s: self.draw())

    # ------------------------------------------------------------------ filling
    def refresh(self) -> None:
        if self.no_project():
            return
        st = self.state
        if not st.has_results:
            why = f"fits.json could not be read: {st.result_error}" if st.result_error else \
                "The fit step writes them: Project ▸ Run…"
            self.show_empty(f"No fit results yet.\n{why}", self.empty_buttons())
            return
        self.show_content()
        rows = []
        for name in st.names:
            cr = st.curve_result(name)
            if cr is None:
                rows.append((name, "not fitted", "muted", f"{name}: not in fits.json"))
            else:
                rows.append((name, retained_text(cr), "ok" if cr.structural else "muted",
                             f"{name}: retained {cr.retained}" if cr.structural else f"{name}: {NO_STRUCTURE}"))
        self.list.set_rows(rows)
        self.select_curve(self.selected_name())

    def current(self) -> str:
        return self.list.current()

    def select_curve(self, name: str) -> None:
        st = self.state
        if st is None or not st.has_results:
            return
        self.list.select(name)
        cr = st.curve_result(self.current())
        self._fill_statement(cr)
        self._fill_candidates(cr)
        self.show_candidate(cr.retained if cr is not None else "")

    def _fill_statement(self, cr) -> None:
        st, name = self.state, self.current()
        if cr is None:
            self.verdict_chip.setText("not fitted")
            self.verdict_chip.set_kind("muted")
            self.statement.setText(f"{name} is not in fits.json: run the fit step again (Project ▸ Run…).")
            return
        parts = []
        f = cr.retained_fit
        title = model_title(st, name, cr.retained)
        if cr.structural:
            self.verdict_chip.setText(f"retained: {cr.retained}")
            self.verdict_chip.set_kind("ok")
            base = cr.fits[cr.base]
            parts.append(f"Retained model: {cr.retained} ({title}), χ²_red {num(f.redchi, 3)}, ΔBIC {fixed(base.bic - f.bic)} "
                         f"against the base {cr.base}.")
        else:
            self.verdict_chip.setText(NO_STRUCTURE)
            self.verdict_chip.set_kind("muted")
            parts.append(f"No structure detected: the retained model is the base {cr.retained} ({title}), "
                         f"χ²_red {num(f.redchi, 3)}.")
            g = cr.gate
            if g.method == "reference" and not g.passed:
                parts.append("The gate did not pass, so no structural candidate was fitted.")
            elif g.note:
                parts.append(g.note[0].upper() + g.note[1:] + ".")
        row = None
        if st.summary is not None and "curve" in st.summary:
            hit = st.summary[st.summary["curve"] == name]
            row = hit.iloc[0] if len(hit) else None
        if row is not None and cr.structural:
            nxt, d = row.get("next_best"), row.get("dBIC_next_minus_retained")
            if isinstance(nxt, str) and nxt and not missing(d) and float(d) < float(st.result.options.dbic_min):
                parts.append(f"The data do not distinguish {cr.retained} ({title}) from {nxt} ({model_title(st, name, nxt)}): "
                             f"ΔBIC {fixed(d)} is below {st.result.options.dbic_min:g}. Report the size scale, not the "
                             "morphology.")
        if cr.gate.method in ("none", "no reference") and cr.structural:
            parts.append(f"Not corroborated by a reference ({cr.gate.note}).")
        if f.n_excluded:
            parts.append(f"{f.n_excluded} point{'s' if f.n_excluded != 1 else ''} excluded from the fit ({f.excluded_reason}).")
        info = st.curves.get(name)
        if info is not None and not info.has_sigma:
            parts.append(f"No σ column: {SIGMA_FALLBACK}.")
        self.statement.setText(" ".join(parts))

    def _fill_candidates(self, cr) -> None:
        st, name = self.state, self.current()
        rows, keys = [], []
        df = st.comparison
        if cr is not None and df is not None and len(df):
            sub = df[df["curve"] == name]
            sub = sub.assign(_bic=sub["BIC"] if "BIC" in sub else np.nan).sort_values("_bic", na_position="last", kind="stable")
            for _i, r in sub.iterrows():
                key = str(r["model"])
                kept = bool(r.get("retained"))
                status = str(r.get("status", ""))
                failed = "BIC" not in r or missing(r.get("BIC"))
                reason = "" if missing(r.get("verdict")) else str(r.get("verdict", ""))
                if kept and key in BASES:
                    verdict, tone = f"retained · {NO_STRUCTURE}", "muted"
                elif kept:
                    verdict, tone = "retained", "ok"
                elif key in BASES:
                    verdict, tone = "base", None
                elif reason == "ok":
                    verdict, tone = "not retained", None
                    reason = "ok (passed the rules; the retained model has the lower BIC)"
                else:
                    verdict, tone = "rejected", None
                    reason = reason or status
                at = "" if missing(r.get("at_bound")) else str(r.get("at_bound") or "")
                title = "" if missing(r.get("title")) else str(r.get("title"))
                rows.append([
                    cell(key, bold=kept),
                    cell(title, bold=kept),
                    ncell(None if failed else r.get("chi2_red"), 3),
                    fcell(None if failed else r.get("dBIC_vs_base")),
                    fcell(None if failed else r.get("BIC")),
                    cell(DASH_ if failed else ("yes" if status == "ok" else "no"), tip=status),
                    cell(at.replace(";", ", ") if at else "none", tone="warn" if at else None, icon=False),
                    cell(verdict, tone=tone, bold=kept, icon=tone == "ok"),
                    cell(reason, tip=reason),
                ])
                keys.append(key)
        self.cand_table.fill(["Model", "Title", "χ²_red", "ΔBIC vs base", "BIC", "Converged", "At a bound", "Verdict",
                              "Reason recorded by the engine"], rows, keys,
                             header_tips=["the candidate's key", "", "reduced χ² (on the floored weights)",
                                          "BIC(base) − BIC(model): positive when the model beats the preferred base",
                                          "χ² + k ln n", "", "free parameters at a bound", "", ""])
        n = len(rows)
        self.cand_table.fit_rows(min_rows=2, max_rows=6)
        self.cand_card.set_title(f"Candidates of {name}" if name else "Candidates")
        self.cand_note.setText(f"{n} tried, sorted by BIC (lowest first)" if n > 1 else "only the base was fitted" if n else "")

    # ------------------------------------------------------------------ one candidate
    def show_candidate(self, key: str) -> None:
        st = self.state
        cr = st.curve_result(self.current()) if st is not None else None
        if cr is None:
            self.candidate = ""
        else:
            self.candidate = key if key in cr.fits and not isinstance(cr.fits[key], str) else cr.retained
        self.cand_table.select_key(self.candidate, quiet=True)
        self.draw()
        self._fill_parameters(cr)
        self._fill_derived(cr)

    def _status(self, cr, key: str) -> tuple[str, str]:
        if key == cr.retained:
            return ("retained" if cr.structural else f"retained · {NO_STRUCTURE}"), ("ok" if cr.structural else "muted")
        if key in BASES:
            return "base", "muted"
        return "not retained: not a result", "muted"

    def draw(self) -> None:
        import pyqtgraph as pg
        st = self.state
        reset_plot(self.fit_plot)
        reset_plot(self.resid_plot)
        self.drawn = {}
        self.legend.set_entries([])
        self.caption.setText("")
        cr = st.curve_result(self.current()) if st is not None and st.has_results else None
        key = self.candidate
        if cr is None or not key or key not in cr.fits or isinstance(cr.fits[key], str):
            self.fit_card.set_title("Fit")
            return
        f = cr.fits[key]
        name = self.current()
        iq4 = self.scale.iq4()
        self.fit_card.set_title(f"{name}: {key} ({model_title(st, name, key)})")
        self.fit_plot.setLabel("left", IQ4_LABEL if iq4 else I_LABEL)
        self.resid_plot.setLabel("bottom", Q_LABEL)
        self.resid_plot.setLabel("left", "norm. resid.")
        # σ is not stored with the fit: taken from the input curve at the fitted q values
        info = st.curves.get(name)
        sig = None
        if info is not None and info.curve.sigma is not None:
            lookup = dict(zip(np.asarray(info.curve.q, float).tolist(), np.asarray(info.curve.sigma, float).tolist()))
            sig = np.array([lookup.get(x, np.nan) for x in np.asarray(f.q, float).tolist()], float)
            if not np.isfinite(sig).any():
                sig = None
        ink = theme.pc("data")
        pts, bars, n_bad = add_points(self.fit_plot, f.q, scaled(f.q, f.I, iq4),
                                      None if sig is None else scaled(f.q, sig, iq4), colour=ink)
        entries = [("data (± σ)" if sig is not None else "data", ink, "points")]
        comps = {}
        order = [k for k in ("grain", "flat", "oz", "sph", "ts", "dab", "uni", "uni2") if k in f.components] + \
                [k for k in f.components if k not in ("grain", "flat", "oz", "sph", "ts", "dab", "uni", "uni2")]
        slots = [0, 2, 3, 4, 5]                 # the series colours without the one the total model uses
        styles = [Qt.DashLine, Qt.DotLine, Qt.DashDotLine]
        for i, ck in enumerate(order):
            colour, style = theme.curve(slots[i % len(slots)]), styles[i % len(styles)]
            comps[ck] = add_curve(self.fit_plot, f.q, scaled(f.q, f.components[ck], iq4), theme.mk_pen(colour, 1.5, style))
            entries.append((component_name(ck), colour, style))
        total = add_curve(self.fit_plot, f.q, scaled(f.q, f.model, iq4), theme.mk_pen(theme.pc("fit"), 2.2))
        total.setZValue(6)
        pts.setZValue(7)
        entries.insert(1, (f"model {key} (total)", theme.pc("fit"), Qt.SolidLine))
        # the data set the view: a component far below the curve must not flatten it
        yy = scaled(f.q, f.I, iq4)
        ok = np.isfinite(yy) & (yy > 0)
        if ok.any():
            lo, hi = float(np.log10(yy[ok].min())), float(np.log10(yy[ok].max()))
            pad = 0.06 * max(hi - lo, 0.5)
            self.fit_plot.getPlotItem().getViewBox().setYRange(lo - 2.5 * pad, hi + pad, padding=0)
        # residuals
        band = pg.LinearRegionItem(values=(-1.0, 1.0), orientation="horizontal", movable=False,
                                   brush=theme.with_alpha(theme.pc("band"), 0.16), pen=pg.mkPen(None))
        band.setZValue(-10)
        self.resid_plot.addItem(band)
        self.resid_plot.addItem(pg.InfiniteLine(pos=0.0, angle=0, movable=False, pen=theme.role_pen("marker", 1.0)))
        res = pg.PlotDataItem(np.asarray(f.q, float), np.asarray(f.residual, float), pen=None, symbol="o", symbolSize=5,
                              symbolBrush=pg.mkBrush(ink), symbolPen=theme.mk_pen(ink, 0.6))
        self.resid_plot.addItem(res)
        r = np.asarray(f.residual, float)
        top = max(3.0, float(np.nanmax(np.abs(r))) * 1.15) if np.isfinite(r).any() else 3.0
        self.resid_plot.getPlotItem().getViewBox().setYRange(-top, top, padding=0)
        self.legend.set_entries(entries + [("residual band ± 1", theme.pc("band"), "band")])
        notes = [not_drawn_note(n_bad, "I")]
        if sig is None:
            notes.append("no σ column: no error bars" if info is not None else "input curve not loaded: no error bars")
        if st.stale.kind == "stale":
            notes.append("the inputs changed since the fit: the error bars are those of the current file")
        if f.smeared:
            notes.append("model smeared with the dQ column")
        self.caption.setText(" · ".join(x for x in notes if x))
        self.caption.setVisible(bool(self.caption.text()))
        self.drawn = {"key": key, "data": pts, "bars": bars, "total": total, "components": comps, "residual": res}

    def _fill_parameters(self, cr) -> None:
        st, name, key = self.state, self.current(), self.candidate
        rows, keys = [], []
        df = st.parameters if st is not None else None
        if cr is not None and key and df is not None and len(df):
            sub = df[(df["curve"] == name) & (df["model"] == key)]
            for _i, r in sub.iterrows():
                free = bool(r["free"])
                at = bool(r["at_bound"]) and free
                unit = "" if missing(r.get("unit")) else str(r.get("unit") or "")
                rows.append([
                    cell(str(r["param"])),
                    cell(pm(r["value"], r["stderr"]) if free else num(r["value"]), sort=float(r["value"]), right=True),
                    cell(unit),
                    cell(bounds(r["lower"], r["upper"]) if free else "fixed"),
                    cell("at bound", tone="warn", icon=False) if at else cell("no" if free else ""),
                ])
                keys.append(str(r["param"]))
        self.par_table.fill(["Parameter", "Value ± s.e.", "Unit", "Bounds", "At a bound"], rows, keys,
                            header_tips=["", "fitted value ± standard error (a fixed parameter has none)",
                                         "as the engine reports it (lengths in Å inside the fit)",
                                         "lower … upper bound of a free parameter", ""])
        if cr is not None and key:
            text, tone = self._status(cr, key)
            self.par_card.set_title(f"Parameters of {key}")
            self.par_chip.setText(text)
            self.par_chip.set_kind(tone)
            self.par_chip.setVisible(True)
        else:
            self.par_card.set_title("Parameters")
            self.par_chip.setVisible(False)

    def _fill_derived(self, cr) -> None:
        st, key = self.state, self.candidate
        rows = []
        if cr is not None and key == cr.retained:
            rows = [[cell(a), cell(b, right=True), cell(c)] for a, b, c in derived_rows(cr, st.result.options)]
        self.der_table.fill(["Quantity", "Value ± s.e.", "Unit"], rows, [r[0]["text"] for r in rows], stretch=0)
        self.der_table.setVisible(bool(rows))
        if cr is None:
            self.der_note.setText("")
        elif key != cr.retained:
            self.der_note.setText(f"The engine reports derived quantities for the retained model only ({cr.retained}). "
                                  f"{key} was not retained: its parameters are not a result.")
        elif not cr.structural:
            self.der_note.setText(f"{NO_STRUCTURE[0].upper()}{NO_STRUCTURE[1:]}: the base has a grain law and a high-q term, "
                                  "and no structural quantity.")
        else:
            self.der_note.setText("Lengths in nm as the engine reports them. Volume fractions hold only for the given contrast.")
        self.der_note.setVisible(bool(self.der_note.text()))


DASH_ = "–"


def log_plot_pair():
    """The fit plot and, under it, the residual plot on the same q axis (left axes of equal width)."""
    from halosaxs.app.pages.common import log_plot
    top = log_plot()
    low = log_plot(y="norm. resid.", log_y=False)
    top.setLabel("bottom", "")
    top.getPlotItem().getAxis("bottom").setStyle(showValues=False)
    for w in (top, low):
        w.getPlotItem().getAxis("left").setWidth(theme.px(70))
    low.setXLink(top)
    theme.min_height(top, 210)
    theme.min_height(low, 125)
    top.setAccessibleName("fit of the selected candidate")
    low.setAccessibleName("normalised residuals of the selected candidate")
    return top, low
