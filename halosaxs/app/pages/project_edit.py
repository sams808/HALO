"""The editors of the Project page: the fit options, the reference rule with its live preview, and the contrast
computed from a phase and a sample.

Each one changes the project through ProjectState (set_option, set_rule, set_contrast): the same keys a user would
write in the project file. What a rule or a formula means is asked of the engine (pipeline.references_for,
halosaxs.core.contrast); nothing is worked out here.
"""
from __future__ import annotations

import json
import re

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QToolButton, QVBoxLayout,
                               QWidget)

from halosaxs.app import theme
from halosaxs.app.pages.common import DataTable, cell, num, value_text
from halosaxs.app.state import DEFAULT_VARIANTS
from halosaxs.app.widgets import call_later, flow_row, set_enabled

# the guide's own cautions (AGENTS.md, section 7, "When to change")
CAUTIONS = {
    "dbic_min": "Do not lower.",
    "oz_xi_bounds": "Do not raise the cap: a larger ξ absorbs nanometre structure.",
    "floor": "Raise if systematic errors exceed 3 %. Do not lower to sharpen ΔBIC.",
}
FAMILY_WORDS = {"sphere": "spheres (SPH)", "sphere_py": "spheres + S(q) (SPHPY)", "teubner_strey": "Teubner-Strey (TS)",
                "debye": "Debye (DAB)", "unified": "unified level (UNI)"}
AREA = "10¹⁰ cm⁻²"


def option_meanings() -> dict[str, str]:
    """{option: its meaning} from the options table of the bundled method document (docs/METHOD.md, section 5)."""
    from halosaxs.app import resources_dir
    out: dict[str, str] = {}
    try:
        text = (resources_dir() / "docs" / "METHOD.md").read_text(encoding="utf-8")
    except OSError:
        return out
    for m in re.finditer(r"^\| `(\w+)` \| (.*?) \| (.*?) \|\s*$", text, flags=re.M):
        out.setdefault(m.group(1), m.group(3).replace("`", "").strip())
    return out


def parse_value(text: str, default):
    """What the user typed for an option, as the project file would hold it: JSON when it is JSON (0.05, true,
    null, [0.006, 0.1]), else a bare word, or bare words between brackets ([flat, oz])."""
    t = str(text).strip()
    try:
        return json.loads(t)
    except (ValueError, TypeError):
        pass
    low = t.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("null", "none", ""):
        return None
    if t.startswith("[") and t.endswith("]") or (isinstance(default, list) and "," in t):
        parts = [x.strip().strip("'\"") for x in t.strip("[]").split(",") if x.strip()]
        out = []
        for x in parts:
            try:
                out.append(json.loads(x))
            except (ValueError, TypeError):
                out.append(x)
        return out
    return t.strip("'\"")


# ----------------------------------------------------------------------------- fit options
class OptionsEditor(QWidget):
    """Every fit option with its meaning, its default and its value. A value is typed in its cell (Enter); what the
    engine refuses is said under the table and the cell keeps its old value."""

    edited = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = None
        self._meanings = option_meanings()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(6)
        self.note = QLabel("")
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        self.family_boxes: dict[str, QCheckBox] = {}
        for key, words in FAMILY_WORDS.items():
            b = QCheckBox(words)
            b.setToolTip(f"Offer the '{key}' family to curves that pass the gate (option families)")
            b.clicked.connect(self._families_clicked)
            self.family_boxes[key] = b
        fam = QLabel("Model families")
        fam.setObjectName("muted")
        lay.addWidget(flow_row(fam, *self.family_boxes.values(), spacing=10))
        self.variant_boxes: dict[str, QCheckBox] = {}
        for key in DEFAULT_VARIANTS:
            b = QCheckBox(key)
            b.setToolTip(f"Run the '{key}' robustness variant (fit.robustness_variants)")
            b.clicked.connect(self._variants_clicked)
            self.variant_boxes[key] = b
        var = QLabel("Robustness variants")
        var.setObjectName("muted")
        lay.addWidget(flow_row(var, *self.variant_boxes.values(), spacing=10))
        self.table = DataTable(sortable=False)
        self.table.setAccessibleName("fit options")
        self.table.cell_edited.connect(self._typed)
        self.table.row_picked.connect(self._show_meaning)
        self.table.setMinimumHeight(theme.px(96))
        lay.addWidget(self.table, 1)
        self._texts: dict[str, str] = {}
        self.meaning = QLabel("")
        self.meaning.setWordWrap(True)
        self.meaning.setObjectName("muted")
        lay.addWidget(self.meaning)
        self.error = QLabel("")
        self.error.setWordWrap(True)
        theme.set_tone(self.error, "bad")
        self.error.setVisible(False)
        lay.addWidget(self.error)
        self.reset_all = QPushButton("Reset all to the defaults")
        self.reset_all.clicked.connect(self.reset_everything)
        row = QHBoxLayout()
        hint = QLabel("Double-click a value to change it.")
        hint.setObjectName("muted")
        row.addWidget(hint, 1)
        row.addWidget(self.reset_all)
        lay.addLayout(row)

    def set_state(self, state) -> None:
        self.state = state
        self.fill()

    def fill(self) -> None:
        st = self.state
        rows, keys = [], []
        opts = st.option_rows() if st is not None else []
        can = bool(st is not None and st.editable)
        for k, v, d, differs in opts:
            meaning = self._meanings.get(k, "")
            if k in CAUTIONS:
                meaning = f"{meaning} Guide: {CAUTIONS[k]}".strip()
            self._texts[k] = meaning
            rows.append([cell(k, bold=differs), cell(value_text(v), bold=differs, edit=can,
                                                     tip=f"{value_text(v)}  (changed; the default is {value_text(d)})" if differs else ""),
                         cell(value_text(d)), cell(""),
                         cell(meaning, tone="warn" if k in CAUTIONS else None, icon=False, tip=meaning)])
            keys.append(k)
        keep = self.table.current_key()
        self.table.fill(["Option", "Value", "Default", "", "Meaning"], rows, keys,
                        header_tips=["bold when it differs from the default", "double-click to change",
                                     "the recommended value", "back to the default", "from the method document; select a row to read it whole"])
        from PySide6.QtWidgets import QHeaderView
        self.table._stretch = -1                    # the widths below are this table's own
        head = self.table.horizontalHeader()
        for col in (1, 2):                          # long lists elide (their tooltip has them whole): the meaning stays in view
            head.setSectionResizeMode(col, QHeaderView.Interactive)
            head.resizeSection(col, theme.px(90))
        head.setSectionResizeMode(3, QHeaderView.Fixed)
        head.resizeSection(3, theme.px(72))
        head.setSectionResizeMode(4, QHeaderView.Stretch)
        if keep:
            self.table.select_key(keep, quiet=True)
        self._show_meaning(self.table.current_key())
        for r, (k, _v, _d, differs) in enumerate(opts):
            if differs and can:
                b = QToolButton()
                b.setText("Reset")
                b.setToolTip(f"Set {k} back to its default")
                b.setAccessibleName(f"reset {k}")
                b.clicked.connect(lambda _=False, key=k: self.reset(key))
                self.table.setCellWidget(r, 3, b)
        changed = [k for k, _v, _d, differs in opts if differs]
        if st is not None and st.options_error:
            self.note.setText(f"The fit options could not be read: {st.options_error}")
        elif changed:
            self.note.setText(f"{len(changed)} option{'s' if len(changed) != 1 else ''} differ from the defaults: "
                              f"{', '.join(changed)}. Report the change with the results.")
        else:
            self.note.setText("Every option is at its default (the recommended values).")
        cur = dict((k, v) for k, v, _d, _x in opts)
        for key, b in self.family_boxes.items():
            b.setChecked(key in (cur.get("families") or []))
            b.setEnabled(can)
        variants = st.variants() if st is not None and st.ok else []
        for key, b in self.variant_boxes.items():
            b.setChecked(key in variants)
            b.setEnabled(can)
        set_enabled(self.reset_all, can and bool(changed), "every option is at its default" if can else "read-only")

    def _show_meaning(self, key: str) -> None:
        text = self._texts.get(key, "")
        self.meaning.setText(f"{key}: {text}" if key and text else "Select an option to read what it does.")

    def reset_buttons(self) -> list[str]:
        return [self.table.row_key(r) for r in range(self.table.rowCount()) if self.table.cellWidget(r, 3) is not None]

    def _say(self, text: str) -> None:
        self.error.setText(text)
        self.error.setVisible(bool(text))

    def _typed(self, key: str, header: str, text: str) -> None:
        if header == "Value":
            call_later(self, lambda: self.set_value(key, text))      # after this signal: the table is refilled

    def set_value(self, key: str, text: str) -> bool:
        """Set an option from typed text. False (and the reason under the table) when the engine refuses it."""
        st = self.state
        if st is None or not st.editable:
            return False
        from halosaxs.core.fit_workflow import WorkflowOptions
        default = WorkflowOptions().to_dict().get(key)
        err = st.set_option(key, parse_value(text, default))
        self._say(f"{key}: {err}. The value was not changed." if err else "")
        if err:
            self.fill()
            return False
        self.edited.emit()
        return True

    def reset(self, key: str) -> None:
        from halosaxs.core.fit_workflow import WorkflowOptions
        if self.state is not None and self.state.editable:
            self.state.set_option(key, WorkflowOptions().to_dict()[key])
            self._say("")
            self.edited.emit()

    def reset_everything(self) -> None:
        if self.state is not None and self.state.editable:
            self.state.reset_options()
            self._say("")
            self.edited.emit()

    def _families_clicked(self) -> None:
        chosen = [k for k, b in self.family_boxes.items() if b.isChecked()]
        if not chosen:
            self._say("families: at least one model family is needed. The value was not changed.")
            self.fill()
            return
        err = self.state.set_option("families", chosen)
        self._say(f"families: {err}" if err else "")
        self.edited.emit()

    def _variants_clicked(self) -> None:
        self.state.set_variants([k for k, b in self.variant_boxes.items() if b.isChecked()])
        self.edited.emit()


# ----------------------------------------------------------------------------- the reference rule
class RulePanel(QWidget):
    """A rule that gives each curve its reference from its name: a regular expression matched against the whole name
    and a replacement that writes the reference's name. The table shows what the engine makes of it, live."""

    applied = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(6)
        intro = QLabel("A curve whose whole name matches the pattern gets, as its reference, the name the replacement "
                       "writes. Explicit choices in the Reference column win over the rule.")
        intro.setObjectName("muted")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(10)
        self.pattern = QLineEdit()
        self.pattern.setPlaceholderText(r"^(?P<stem>.*?)\d+$")
        self.pattern.setToolTip("A regular expression matched against the whole curve name")
        self.pattern.setAccessibleName("pattern of the reference rule")
        self.replace = QLineEdit()
        self.replace.setPlaceholderText(r"\g<stem>0")
        self.replace.setToolTip(r"The name of the reference: text, with \1 or \g<name> for the groups of the pattern")
        self.replace.setAccessibleName("replacement of the reference rule")
        form.addRow("Pattern", self.pattern)
        form.addRow("Replacement", self.replace)
        lay.addLayout(form)
        self.suggest_btn = QPushButton("Suggest")
        self.suggest_btn.setToolTip("Propose a rule from the curve names when there is an obvious one (never applied by itself)")
        self.suggest_btn.clicked.connect(self.suggest)
        self.apply_btn = QPushButton("Apply rule")
        self.apply_btn.setObjectName("primary")
        self.apply_btn.clicked.connect(self.apply)
        self.clear_btn = QPushButton("Remove the rule")
        self.clear_btn.clicked.connect(self.clear)
        lay.addWidget(flow_row(self.suggest_btn, self.apply_btn, self.clear_btn, spacing=8))
        self.message = QLabel("")
        self.message.setWordWrap(True)
        lay.addWidget(self.message)
        self.preview = DataTable(sortable=False)
        self.preview.setMinimumHeight(theme.px(96))
        self.preview.setAccessibleName("what the rule would give")
        lay.addWidget(self.preview, 1)
        self.pattern.textChanged.connect(self.refresh_preview)
        self.replace.textChanged.connect(self.refresh_preview)
        self.mapping: dict = {}
        self.error = ""

    def set_state(self, state) -> None:
        fresh = state is not self.state
        self.state = state
        if state is not None and state.ok and (fresh or not (self.pattern.text() or self.replace.text())):
            pat, rep = state.rule()
            self.pattern.setText(pat)
            self.replace.setText(rep)
        self.refresh_preview()

    def refresh_preview(self) -> None:
        st = self.state
        self.mapping, self.error = {}, ""
        rows, keys = [], []
        pat, rep = self.pattern.text(), self.replace.text()
        can = bool(st is not None and st.editable and st.curves)
        if st is not None and st.ok and st.curves and pat:
            self.mapping, why, self.error = st.preview_rule(pat, rep)
            if not self.error:
                for name in st.curves:
                    ref = self.mapping.get(name)
                    rows.append([cell(name, bold=True), cell(ref) if ref else cell("none", tone="muted", icon=False),
                                 cell("" if ref else why.get(name, ""))])
                    keys.append(name)
        self.preview.fill(["Curve", "Reference it would get", "Why none"], rows, keys)
        n = sum(1 for v in self.mapping.values() if v)
        if self.error:
            theme.set_tone(self.message, "bad")
            self.message.setText(self.error)
        elif not pat:
            theme.set_tone(self.message, "muted")
            self.message.setText("Type a pattern, or press Suggest." if can else "")
        else:
            theme.set_tone(self.message, "muted")
            total = len(st.curves)
            self.message.setText(f"Preview: {n} of {total} curves would get a reference; {total - n} would not "
                                 "(references themselves, and names the pattern does not match).")
        set_enabled(self.apply_btn, can and bool(pat) and not self.error and n > 0,
                    "the rule gives no curve a reference" if can and pat and not self.error else "type a valid pattern first")
        set_enabled(self.suggest_btn, can, "no curves to read names from")
        set_enabled(self.clear_btn, can and bool(st.rule()[0]), "the project has no rule")

    def suggest(self) -> bool:
        st = self.state
        s = st.suggest_rule() if st is not None and st.ok else None
        if s is None:
            self.pattern.clear()
            self.replace.clear()
            theme.set_tone(self.message, "muted")
            self.message.setText("No obvious rule in these names (no families of names ending in a number with a common "
                                 "lowest member). Type a pattern, or choose references in the Reference column.")
            return False
        self.pattern.setText(s[0])
        self.replace.setText(s[1])
        self.message.setText(f"Suggested: {s[2]} {self.message.text()}")
        return True

    def apply(self) -> bool:
        st = self.state
        if st is None or not st.editable or not st.set_rule(self.pattern.text(), self.replace.text()):
            return False
        self.applied.emit()
        return True

    def clear(self) -> None:
        if self.state is not None and self.state.editable:
            self.state.clear_rule()
            self.pattern.clear()
            self.replace.clear()
            self.applied.emit()


# ----------------------------------------------------------------------------- contrast from a phase and a sample
class ContrastPanel(QWidget):
    """The contrast of a phase in a sample, from their formulas and densities, by the engine's functions
    (halosaxs.core.contrast): both scattering-length densities, their difference, and the largest volume fraction of
    the phase the sample's composition allows. 'Use' types the contrast into the selected curves."""

    use = Signal(float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(6)
        intro = QLabel("The contrast is a hypothesis about what scatters: the phase you name, in the sample as its "
                       "matrix. Or type a value directly in the Contrast column.")
        intro.setObjectName("muted")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(10)
        self.phase = QLineEdit()
        self.phase.setPlaceholderText("BiPO4")
        self.phase.setToolTip("The formula of the phase (the particles, or the minority phase)")
        self.phase_density = QLineEdit()
        self.phase_density.setPlaceholderText("6.3")
        self.sample = QLineEdit()
        self.sample.setPlaceholderText("60(SiO2)20(Na2O)20(B2O3)")
        self.sample.setToolTip("The composition of the sample: a formula, or amounts of formulas such as 60(SiO2)40(Na2O)")
        self.sample_density = QLineEdit()
        self.sample_density.setPlaceholderText("2.5")
        for w, name in ((self.phase, "phase formula"), (self.phase_density, "phase density"),
                        (self.sample, "sample composition"), (self.sample_density, "sample density")):
            w.setAccessibleName(name)
            w.textChanged.connect(self.compute)
        form.addRow("Phase formula", self.phase)
        form.addRow("Phase density (g cm⁻³)", self.phase_density)
        form.addRow("Sample composition", self.sample)
        form.addRow("Sample density (g cm⁻³)", self.sample_density)
        lay.addLayout(form)
        self.table = DataTable(sortable=False)
        self.table.setAccessibleName("computed contrast")
        lay.addWidget(self.table)
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setObjectName("muted")
        lay.addWidget(self.message)
        self.use_btn = QPushButton("Use for the selected curves")
        self.use_btn.setObjectName("primary")
        self.use_btn.clicked.connect(self._use)
        lay.addWidget(self.use_btn, 0, Qt.AlignLeft)
        lay.addStretch(1)
        self.values: dict = {}
        self.targets: list[str] = []
        self.can_edit = False
        self.compute()

    def set_targets(self, names, can_edit: bool) -> None:
        self.targets, self.can_edit = list(names), bool(can_edit)
        self._sync()

    def compute(self) -> None:
        """Ask the engine; a formula it cannot read is said in one calm line."""
        self.values = {}
        texts = [w.text().strip() for w in (self.phase, self.phase_density, self.sample, self.sample_density)]
        problem = ""
        if all(texts):
            try:
                rho_p, rho_s = float(texts[1].replace(",", ".")), float(texts[3].replace(",", "."))
                if rho_p <= 0 or rho_s <= 0:
                    raise ValueError("a density must be above zero")
                from halosaxs.core import contrast as ct
                self.values = {"sld_phase": ct.sld_1e10cm2(texts[0], rho_p), "sld_sample": ct.sld_1e10cm2(texts[2], rho_s),
                               "contrast": ct.phase_contrast_1e10cm2(texts[0], rho_p, texts[2], rho_s),
                               "ceiling": ct.stoichiometric_ceiling(texts[0], rho_p, texts[2], rho_s)}
            except Exception as exc:                # noqa: BLE001  an unreadable formula or number, said calmly
                self.values = {}
                reason = re.sub(r"\s+", " ", str(exc)).strip() or type(exc).__name__
                problem = f"Not computed: a formula or a density could not be read ({reason})."
        v = self.values
        rows = []
        if v:
            rows = [[cell("SLD of the phase"), cell(num(v["sld_phase"]), right=True), cell(AREA)],
                    [cell("SLD of the sample (matrix)"), cell(num(v["sld_sample"]), right=True), cell(AREA)],
                    [cell("Contrast Δρ = SLD(phase) − SLD(sample)", bold=True), cell(num(v["contrast"]), right=True, bold=True), cell(AREA)],
                    [cell("Stoichiometric ceiling φ_max"), cell(num(v["ceiling"]), right=True), cell("volume fraction")]]
        self.table.fill(["Quantity", "Value", "Unit"], rows, [r[0]["text"] for r in rows], stretch=0)
        self.table.fit_rows(min_rows=4, max_rows=4)
        self.problem = problem
        self._sync()

    def _sync(self) -> None:
        n = len(self.targets)
        if self.problem:
            self.message.setText(self.problem)
        elif not self.values:
            self.message.setText("Fill the four fields: X-ray scattering-length densities from the electron densities, "
                                 "valid while the phase is dilute.")
        else:
            self.message.setText(f"The contrast would be typed into {', '.join(self.targets[:4])}{' …' if n > 4 else ''}. "
                                 "The ceiling is shown for your own check; it is not stored." if n else
                                 "Select the curves it applies to in the Curves table.")
        why = "read-only" if not self.can_edit else "compute a contrast first" if not self.values else "select curves in the table"
        set_enabled(self.use_btn, bool(self.values) and n > 0 and self.can_edit, why)

    def _use(self) -> None:
        if self.values:
            self.use.emit(float(self.values["contrast"]))
