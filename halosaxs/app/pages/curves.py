"""The Curves page: each curve next to its reference, and the gate.

Reads: the input curves (state.curves: q, I, σ as loaded by the engine), and for a fitted project the GateResult of
the curve (ratio_q, ratio, ratio_err, peak, q_peak, run, null_max, note), WorkflowResult.null_pairs and the options'
gate_window / norm_qmax / gate_span; the model-free descriptors from descriptors.csv through tables.modelfree_sheet.
Nothing is computed here: the ratio and its uncertainty are the arrays the engine stored.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QSplitter, QVBoxLayout, QWidget

from halosaxs.app import nav, theme
from halosaxs.app.pages.base import Page
from halosaxs.app.pages.common import (DASH, I_LABEL, IQ4_LABEL, Q_LABEL, Q_UNIT, CurveList, DataTable, LegendRow,
                                       ScaleToggle, add_curve, add_points, cell, gate_chip, log_plot, missing,
                                       not_drawn_note, num, reset_plot, scaled)
from halosaxs.app.state import SIGMA_FALLBACK
from halosaxs.app.widgets import Card, Chip, set_plot_hint

RATIO_LABEL = "R(q) = curve / reference"


class CurvesPage(Page):
    key = "curves"
    title = "Curves"
    sentence = "Each curve next to its reference: the baseline, the ratio, and whether the gate passes."

    def empty_buttons(self) -> list:
        return [("Go to Project", lambda: nav.go(self, "project"))]

    # ------------------------------------------------------------------ widgets
    def build(self) -> None:
        lay = QHBoxLayout(self.content)
        lay.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        lay.addWidget(split)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(12)
        list_card = Card("Curves")
        self.list = CurveList(multi=True)
        self.list.picked.connect(self.choose)
        self.list.selection_changed.connect(self._selection_changed)
        list_card.body.addWidget(self.list, 1)
        hint = QLabel("Ctrl or Shift click selects several curves to overlay.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        list_card.body.addWidget(hint)
        ll.addWidget(list_card, 1)
        self.desc_card = Card("Model-free descriptors")
        self.desc_table = DataTable(sortable=False)
        self.desc_table.setAccessibleName("model-free descriptors of the curve")
        self.desc_note = QLabel("")
        self.desc_note.setObjectName("muted")
        self.desc_note.setWordWrap(True)
        self.desc_card.body.addWidget(self.desc_table)
        self.desc_card.body.addWidget(self.desc_note)
        ll.addWidget(self.desc_card, 0)
        split.addWidget(left)

        right = QSplitter(Qt.Vertical)
        right.setChildrenCollapsible(False)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([300, 1000])

        # ---- the curve and its reference
        self.curve_card = Card("Curve")
        self.scale = ScaleToggle()
        self.scale.changed.connect(lambda _on: self.draw_curve())
        self.overlay_box = QCheckBox("Overlay the selected curves")
        self.overlay_box.setToolTip("Draw every curve selected in the list on the same axes (without the reference)")
        self.overlay_box.toggled.connect(lambda _on: self.draw_curve())
        self.curve_card.header.addWidget(self.overlay_box)
        self.curve_card.header.addWidget(self.scale)
        self.plot = log_plot()
        theme.min_height(self.plot, 220)
        self.curve_card.body.addWidget(self.plot, 1)
        self.legend = LegendRow()
        self.curve_card.body.addWidget(self.legend)
        self.caption = QLabel("")
        self.caption.setObjectName("muted")
        self.caption.setWordWrap(True)
        self.curve_card.body.addWidget(self.caption)
        right.addWidget(self.curve_card)

        # ---- the gate
        bottom = QWidget()
        bl = QHBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(12)
        self.gate_card = Card("Gate: ratio to the reference")
        self.gate_chip = Chip("", "muted")
        self.gate_card.header.addWidget(self.gate_chip)
        self.gate_plot = log_plot(y=RATIO_LABEL)
        theme.min_height(self.gate_plot, 180)
        self.gate_card.body.addWidget(self.gate_plot, 1)
        self.gate_legend = LegendRow()
        self.gate_card.body.addWidget(self.gate_legend)
        self.gate_caption = QLabel("")
        self.gate_caption.setObjectName("muted")
        self.gate_caption.setWordWrap(True)
        self.gate_card.body.addWidget(self.gate_caption)
        bl.addWidget(self.gate_card, 3)

        self.facts_card = Card("Gate facts")
        self.facts_label = QLabel("")
        self.facts_label.setWordWrap(True)
        self.facts_label.setTextFormat(Qt.RichText)
        self.facts_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.facts_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.facts_card.body.addWidget(self.facts_label)
        self.facts_card.body.addStretch(1)
        self.facts: dict[str, str] = {}
        bl.addWidget(self.facts_card, 2)
        right.addWidget(bottom)
        right.setStretchFactor(0, 4)
        right.setStretchFactor(1, 5)
        right.setSizes([330, 430])

        self.drawn: dict = {}                   # what the plots show (the tests and the caption read it)
        self.gate_drawn: dict = {}
        theme.on_theme_changed(self, lambda _s: self.redraw())

    # ------------------------------------------------------------------ filling
    def refresh(self) -> None:
        if self.no_project():
            return
        st = self.state
        if not st.curves:
            self.show_empty("No curve could be loaded.\n" + (st.curves_error or "The curves folder of the project is empty."),
                            self.empty_buttons())
            return
        self.show_content()
        rows = []
        for name, info in st.curves.items():
            text, tone = gate_chip(st.curve_result(name), info)
            tip = f"{name}: reference {info.reference}" if info.reference else name
            rows.append((name, text, tone, tip))
        self.list.set_rows(rows)
        self.select_curve(self.selected_name())

    def select_curve(self, name: str) -> None:
        if self.state is None or not self.state.curves:
            return
        if name not in self.state.curves:
            name = next(iter(self.state.curves))
        self.list.select(name)
        self.redraw()

    def _selection_changed(self) -> None:
        if self.overlay_box.isChecked():
            self.draw_curve()

    def redraw(self) -> None:
        if self.state is None or not self.state.curves or not self.content.isVisibleTo(self):
            return
        self.draw_curve()
        self.draw_gate()
        self.fill_facts()
        self.fill_descriptors()

    def current(self) -> str:
        name = self.list.current()
        return name if name in (self.state.curves if self.state else {}) else ""

    # ------------------------------------------------------------------ the curve
    def draw_curve(self) -> None:
        st, name = self.state, self.current()
        reset_plot(self.plot)
        self.drawn = {}
        if st is None or not name:
            return
        iq4 = self.scale.iq4()
        self.plot.setLabel("left", IQ4_LABEL if iq4 else I_LABEL)
        self.plot.setLabel("bottom", Q_LABEL)
        overlay = self.overlay_box.isChecked() and len(self.list.selected()) > 1
        names = self.list.selected() if overlay else [name]
        entries, notes, n_bad = [], [], 0
        for k, n in enumerate(names):
            info = st.curves[n]
            c = info.curve
            colour = theme.curve(k) if overlay else theme.pc("data")
            err = None if c.sigma is None else scaled(c.q, c.sigma, iq4)
            pts, bars, bad = add_points(self.plot, c.q, scaled(c.q, c.intensity, iq4), err, colour=colour)
            n_bad += bad
            self.drawn[n] = {"points": pts, "bars": bars}
            entries.append((n if overlay else f"{n} (± σ)" if c.sigma is not None else n, colour, "points"))
            if c.sigma is None:
                notes.append(f"{n}: no σ column ({SIGMA_FALLBACK})")
        if not overlay:
            info = st.curves[name]
            ref = st.curves.get(info.reference) if info.reference else None
            if ref is not None:
                item = add_curve(self.plot, ref.curve.q, scaled(ref.curve.q, ref.curve.intensity, iq4),
                                 theme.role_pen("reference", 1.6))
                self.drawn["reference"] = {"name": ref.name, "line": item}
                entries.append((f"reference: {ref.name}", theme.pc("reference"), theme.role_dash("reference")))
            elif name in st.references_used():
                notes.append(f"{name} is a reference curve: it gets no structural term")
            else:
                notes.append(f"{name} has no reference curve")
        self.curve_card.set_title("Curves overlaid" if overlay else f"{name} and its reference" if "reference" in self.drawn else name)
        self.legend.set_entries(entries)
        note = not_drawn_note(n_bad, "I")
        self.caption.setText(" · ".join([x for x in notes + [note] if x]))
        self.caption.setVisible(bool(self.caption.text()))

    # ------------------------------------------------------------------ the gate
    def draw_gate(self) -> None:
        import pyqtgraph as pg
        st, name = self.state, self.current()
        plot = self.gate_plot
        reset_plot(plot)
        self.gate_drawn = {}
        self.gate_legend.set_entries([])
        self.gate_caption.setText("")
        cr = st.curve_result(name) if st is not None and name else None
        text, tone = gate_chip(cr, st.curves.get(name) if st is not None else None)
        self.gate_chip.setText(text)
        self.gate_chip.set_kind(tone)
        if cr is None:
            set_plot_hint(plot, "Not fitted yet. Run the fit step (Project ▸ Run…) to see the ratio to the reference.")
            return
        g = cr.gate
        if g.ratio_q is None or g.ratio is None:
            set_plot_hint(plot, g.note or "No ratio: the gate was not evaluated for this curve.")
            return
        plot.setLabel("left", RATIO_LABEL)
        plot.setLabel("bottom", Q_LABEL)
        o = st.result.options
        q = np.asarray(g.ratio_q, float)
        r = np.asarray(g.ratio, float)
        e = np.asarray(g.ratio_err, float) if g.ratio_err is not None else np.full_like(r, np.nan)
        ok = np.isfinite(q) & np.isfinite(r) & (q > 0) & (r > 0)
        n_bad = int((np.isfinite(r) & ~ok).sum())
        n_nan = int((~np.isfinite(r)).sum())
        lo_w, hi_w = float(o.gate_window[0]), float(o.gate_window[1])
        inside = ok & (q >= lo_w) & (q <= hi_w)
        vals = [1.0] + list(r[inside]) + ([float(g.null_max)] if np.isfinite(g.null_max) else [])
        y_lo, y_hi = min(min(vals), 0.5) / 1.6, max(max(vals), 2.0) * 1.8
        entries = []
        # the gate window
        region = pg.LinearRegionItem(values=(np.log10(lo_w), np.log10(hi_w)), movable=False,
                                     brush=theme.with_alpha(theme.pc("region"), 0.10), pen=theme.mk_pen(theme.pc("region"), 0.8, Qt.DotLine))
        region.setZValue(-20)
        plot.addItem(region)
        entries.append((f"gate window {lo_w:g} – {hi_w:g} {Q_UNIT}", theme.pc("region"), "band"))
        # the uncertainty band (clipped to the axis where the ratio's uncertainty exceeds the ratio)
        if ok.any():
            ee = np.where(np.isfinite(e[ok]), e[ok], 0.0)
            up = np.clip(r[ok] + ee, y_lo / 10, y_hi * 10)
            dn = np.clip(r[ok] - ee, y_lo / 10, y_hi * 10)
            c1 = pg.PlotCurveItem(np.log10(q[ok]), np.log10(up), pen=pg.mkPen(None))
            c2 = pg.PlotCurveItem(np.log10(q[ok]), np.log10(dn), pen=pg.mkPen(None))
            band = pg.FillBetweenItem(c1, c2, brush=theme.with_alpha(theme.pc("band"), 0.22))
            band.setZValue(-10)
            for it in (c1, c2, band):
                plot.addItem(it)
            entries.append(("± uncertainty of the ratio", theme.pc("band"), "band"))
        # the ratio itself: the engine's arrays
        ink = theme.pc("data")
        line = pg.PlotDataItem(q[ok], r[ok], pen=theme.mk_pen(ink, 1.3), symbol="o", symbolSize=4,
                               symbolBrush=pg.mkBrush(ink), symbolPen=theme.mk_pen(ink, 0.6))
        plot.addItem(line)
        entries.insert(0, ("ratio R(q)", ink, Qt.SolidLine))
        # the excess run
        run_item = None
        if g.run is not None:
            m = ok & (q >= g.run.q_lo * (1 - 1e-9)) & (q <= g.run.q_hi * (1 + 1e-9))
            if m.any():
                col = theme.pc("fit")
                run_item = pg.PlotDataItem(q[m], r[m], pen=theme.mk_pen(col, 3.0), symbol="o", symbolSize=6,
                                           symbolBrush=pg.mkBrush(col), symbolPen=theme.mk_pen(col, 0.6))
                run_item.setZValue(5)
                plot.addItem(run_item)
                entries.append((f"excess run ({g.run.n} point{'s' if g.run.n != 1 else ''})", col, Qt.SolidLine))
        # R = 1 and the null maximum
        one = pg.InfiniteLine(pos=0.0, angle=0, movable=False, pen=theme.role_pen("marker", 1.2))
        plot.addItem(one)
        entries.append(("R = 1", theme.pc("marker"), theme.role_dash("marker")))
        null_line = None
        if np.isfinite(g.null_max) and g.null_max > 0:
            null_line = pg.InfiniteLine(pos=float(np.log10(g.null_max)), angle=0, movable=False,
                                        pen=theme.role_pen("baseline", 1.4))
            plot.addItem(null_line)
            entries.append((f"null maximum {num(g.null_max, 3)}", theme.pc("baseline"), theme.role_dash("baseline")))
        vb = plot.getPlotItem().getViewBox()
        vb.setYRange(float(np.log10(y_lo)), float(np.log10(y_hi)), padding=0)
        vb.enableAutoRange(axis="x")
        self.gate_legend.set_entries(entries)
        notes = []
        if n_nan:
            notes.append(f"{n_nan} point{'s' if n_nan != 1 else ''} without a ratio (the engine stored none there)")
        if n_bad:
            notes.append(not_drawn_note(n_bad, "R"))
        if np.isfinite(g.peak) and g.peak > y_hi:
            notes.append("the peak lies above the axis range")
        self.gate_caption.setText(" · ".join(notes))
        self.gate_caption.setVisible(bool(notes))
        self.gate_drawn = {"line": line, "run": run_item, "region": region, "null": null_line, "one": one,
                           "mask": ok, "q": g.ratio_q, "ratio": g.ratio, "err": g.ratio_err}

    def fill_facts(self) -> None:
        st, name = self.state, self.current()
        self.facts = {}
        cr = st.curve_result(name) if st is not None and name else None
        info = st.curves.get(name) if st is not None else None
        rows: list[tuple[str, str]] = []
        if cr is None:
            rows.append(("Gate", "not fitted yet"))
            if info is not None:
                rows.append(("Reference", info.reference or "none"))
        else:
            g, o = cr.gate, st.result.options
            verdict = {"is reference": "not evaluated (reference curve)", "no reference": "not evaluated (no reference)",
                       "none": "disabled"}.get(g.method, "passed" if g.passed else "not passed")
            rows.append(("Gate", verdict))
            rows.append(("Reference", cr.reference or "none"))
            if g.method == "reference":
                rows.append(("Peak of the ratio", f"{num(g.peak)} at q = {num(g.q_peak)} {Q_UNIT}"))
                if g.run is not None:
                    rows.append(("Excess run", f"{num(g.run.q_lo)} – {num(g.run.q_hi)} {Q_UNIT}, spans ×{num(g.run.span, 3)} "
                                               f"in q ({g.run.n} point{'s' if g.run.n != 1 else ''}; needed ≥ ×{num(o.gate_span, 3)})"))
                else:
                    rows.append(("Excess run", "none above the uncertainty"))
                if np.isfinite(g.null_max):
                    pairs = st.result.null_pairs
                    how = f"from {pairs} reference pair{'s' if pairs != 1 else ''}" if pairs else "set in the options"
                    rows.append(("Null maximum", f"{num(g.null_max)} ({how})"))
                else:
                    rows.append(("Null maximum", "not available"))
                rows.append(("Gate window", f"{o.gate_window[0]:g} – {o.gate_window[1]:g} {Q_UNIT}, normalised at q ≤ {o.norm_qmax:g} {Q_UNIT}"))
            if g.note:
                rows.append(("Note", g.note))
            if not missing(cr.fit_gate_span):
                rows.append(("Base residual run", f"spans ×{num(cr.fit_gate_span, 3)} in q (diagnostic only, never decides)"))
        import html
        muted = theme.TOKENS["muted"]
        cells = []
        for label, text in rows:
            self.facts[label] = text
            cells.append(f'<tr><td style="color:{muted}; padding:1px 14px 3px 0; white-space:nowrap;">{html.escape(label)}</td>'
                         f'<td style="padding:1px 0 3px 0;">{html.escape(text)}</td></tr>')
        self.facts_label.setText('<table cellspacing="0" cellpadding="0">' + "".join(cells) + "</table>")

    def fill_descriptors(self) -> None:
        st, name = self.state, self.current()
        mf = st.modelfree if st is not None else None
        rows = []
        if mf is not None and "Sample" in mf and name:
            hit = mf[mf["Sample"].astype(str) == name]
            if len(hit):
                for col, v in hit.iloc[0].items():
                    if col == "Sample" or missing(v) or (isinstance(v, str) and not v.strip()):
                        continue
                    rows.append([cell(str(col)), cell(num(v) if not isinstance(v, str) else v)])
        self.desc_table.fill(["Descriptor", "Value"], rows, [r[0]["text"] for r in rows], stretch=0)
        self.desc_table.fit_rows(min_rows=1, max_rows=8)
        self.desc_table.setVisible(bool(rows))
        if mf is None:
            self.desc_note.setText("Not computed yet: the describe step (Project ▸ Run…) writes descriptors.csv.")
        elif not rows:
            self.desc_note.setText(f"descriptors.csv has no row for {name}." if name else DASH)
        else:
            self.desc_note.setText("From descriptors.csv, as the engine's model-free sheet reports them (no model).")
