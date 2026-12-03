"""Theme readability: the token contrast tables of both schemes (WCAG 2.1), the one series palette, the style sheet,
the indicators, the plot styler, and the main window in light, then dark, then light again. Plus the test that keeps
colour literals out of halosaxs/app."""
import io
import math
import re
import tokenize
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor

from halosaxs.app import theme

# text pairs: >= 4.5:1 (WCAG 2.1 AA body text)
TEXT_PAIRS = ([("ink", b) for b in ("paper", "card", "alt", "header", "sunken")]
              + [("muted", b) for b in ("paper", "card", "alt", "header", "muted_bg", "select")]
              + [("disabled", b) for b in ("card", "paper", "alt", "header", "action_disabled_bg")]
              + [("placeholder", "card"), ("link", "paper"), ("link", "card"), ("select_fg", "select"),
                 ("on_action", "action"), ("on_action", "action_dark"), ("tooltip_fg", "tooltip_bg"),
                 ("chrome_text", "night"), ("crumb", "night"), ("rail_text", "rail"), ("rail_text", "rail_hover"),
                 ("on_accent", "accent"), ("plot_fg", "plot_bg"), ("map_fg", "map_bg")]
              + [(f"{k}_fg", b) for k in ("ok", "warn", "bad") for b in (f"{k}_bg", "card", "alt")])
# UI parts and lines: >= 3:1
UI_PAIRS = [("edge", "card"), ("edge", "paper"), ("edge", "alt"), ("edge", "header"), ("focus", "card"), ("focus", "paper"),
            ("plot_axis", "plot_bg"), ("map_axis", "map_bg"), ("plot_ink", "plot_bg"), ("plot_bad", "plot_bg"),
            ("action", "card")]


@pytest.mark.parametrize("name", ["LIGHT", "DARK"])
def test_text_pairs_read(name):
    t = getattr(theme, name)
    low = [(fg, bg, round(theme.contrast(t[fg], t[bg]), 2)) for fg, bg in TEXT_PAIRS if theme.contrast(t[fg], t[bg]) < 4.5]
    assert not low, f"{name}: text below 4.5:1 {low}"


@pytest.mark.parametrize("name", ["LIGHT", "DARK"])
def test_ui_pairs_read(name):
    t = getattr(theme, name)
    low = [(fg, bg, round(theme.contrast(t[fg], t[bg]), 2)) for fg, bg in UI_PAIRS if theme.contrast(t[fg], t[bg]) < 3.0]
    assert not low, f"{name}: UI parts below 3:1 {low}"


def test_contrast_is_the_wcag_ratio():
    assert theme.contrast("#000000", "#FFFFFF") == pytest.approx(21.0)
    assert theme.contrast("#FFFFFF", "#FFFFFF") == pytest.approx(1.0)
    assert theme.contrast("#777777", "#FFFFFF") == pytest.approx(4.48, abs=0.01)      # the textbook near-miss grey


def test_token_tables_match():
    assert set(theme.LIGHT) == set(theme.DARK)
    assert all(QColor(v).isValid() for t in (theme.LIGHT, theme.DARK) for v in t.values())
    assert "accent" in theme.LIGHT and theme.contrast(theme.DARK["on_action"], theme.DARK["action"]) >= 4.5
    # the image area, the rail and the top bar stay navy in both schemes
    assert theme.LIGHT["map_bg"] == theme.DARK["map_bg"] and theme.LIGHT["map_fg"] == theme.DARK["map_fg"]


def test_one_series_palette():
    assert theme.PAL is theme.CURVES and len(theme.CURVES) == 6
    assert [theme.pal(i) for i in range(8)] == [theme.curve(i) for i in range(8)]
    for c in theme.CURVES:
        for bg in (theme.LIGHT["plot_bg"], theme.DARK["plot_bg"], theme.LIGHT["map_bg"]):
            assert theme.contrast(c, bg) >= 3.0, (c, bg, round(theme.contrast(c, bg), 2))
    for labels, bg in ((theme.LABELS_LIGHT, theme.LIGHT["plot_bg"]), (theme.LABELS_DARK, theme.DARK["plot_bg"])):
        assert len(labels) == 6
        assert all(theme.contrast(c, bg) >= 4.5 for c in labels), [(c, round(theme.contrast(c, bg), 2)) for c in labels]
    series = {(theme.curve(i), theme.dash(i)) for i in range(24)}
    assert len(series) == 24                                  # 24 distinct colour + dash pairs
    assert theme.dash(6) != theme.dash(0)                     # the 7th series is not a copy of the 1st


def test_categorical_colours():
    c20 = theme.categorical(20)
    assert len(c20) == 20 and len(set(c20)) == 20 and c20[:6] == theme.CURVES
    assert theme.categorical(3) == theme.CURVES[:3] and theme.categorical(25)[20] == c20[0]
    for c in c20:
        for bg in (theme.LIGHT["map_bg"], theme.LIGHT["plot_bg"], theme.DARK["plot_bg"]):
            assert theme.contrast(c, bg) >= 3.0, (c, bg, round(theme.contrast(c, bg), 2))

    def lab(c):
        L, C, h = theme._to_oklch(c)
        return L, C * math.cos(h), C * math.sin(h)
    near = min((math.dist(lab(a), lab(b)), a, b) for i, a in enumerate(c20) for b in c20[i + 1:])
    assert near[0] >= 0.10, near


@pytest.mark.parametrize("name", ["LIGHT", "DARK"])
def test_plot_roles_read(name, qapp):
    theme.apply_theme(qapp, appearance=name.lower())
    try:
        t = getattr(theme, name)
        for role in theme.ROLES:
            assert theme.contrast(theme.pc(role), t["plot_bg"]) >= 3.0, (role, theme.pc(role))
            assert theme.role_pen(role).color().name().upper() == theme.pc(role).upper()
        assert theme.pc("no such role") == t["plot_fg"]
    finally:
        theme.apply_theme(qapp, appearance="light")


def _map_colours(name: str) -> list[str]:
    import pyqtgraph as pg
    lut = pg.colormap.get(name).getLookupTable(nPts=256)
    return [QColor(int(r), int(g), int(b)).name() for r, g, b in lut[:, :3]]


def test_image_outlines_read_on_every_colour_of_a_colour_map():
    """An outline over its casing (theme.map_casing): one of its strokes reaches 3:1 on every colour of the map, and
    each stroke stands out from the one it sits on."""
    def outline(colour: str, m: str) -> float:
        parts = [c for c, _px in theme.map_casing(colour)] + [colour]                   # outermost first
        seen = max(theme.contrast(p, m) for p in parts)
        apart = min(theme.contrast(a, b) for a, b in zip(parts, parts[1:]))
        return min(seen, apart)
    worst = min((outline(c, m), name, c, m) for name in ("viridis", "magma", "inferno", "plasma", "cividis")
                for m in _map_colours(name) for c in theme.CURVES)
    assert worst[0] >= 3.0, worst


def test_export_tokens_are_light_on_white(qapp):
    theme.apply_theme(qapp, appearance="dark")
    try:
        ex = theme.export_tokens()
        assert ex["plot_bg"] == "#FFFFFF" and ex["ink"] == theme.LIGHT["ink"] and ex["curves"] == theme.CURVES
        assert ex["labels"] == theme.LABELS_LIGHT
        assert theme.tokens()["plot_bg"] == theme.DARK["plot_bg"]
    finally:
        theme.apply_theme(qapp, appearance="light")


def test_system_appearance_follows_the_os(qapp, monkeypatch):
    calls = []
    hints = qapp.styleHints()
    real = hints.setColorScheme
    monkeypatch.setattr(type(hints), "setColorScheme", lambda self, s: (calls.append(s), real(s)))
    theme.apply_theme(qapp, appearance="dark")
    assert calls[-1] == Qt.ColorScheme.Dark                   # title bars and native dialogs follow an explicit choice
    assert theme.apply_theme(qapp, appearance="system") == theme.system_scheme()
    assert calls[-1] == Qt.ColorScheme.Unknown                # 'system' hands the scheme back to the OS
    theme.apply_theme(qapp, appearance="light")
    assert calls[-1] == Qt.ColorScheme.Light
    assert theme.scheme() == "light" and theme.TOKENS["paper"] == theme.LIGHT["paper"]


@pytest.mark.parametrize("name", ["LIGHT", "DARK"])
def test_qss_formats(name):
    t = getattr(theme, name)
    css = theme.qss(t, 13)
    assert css.count("{") == css.count("}") and "{t[" not in css
    for key in ("paper", "card", "ink", "focus", "placeholder", "action_disabled_bg", "sunken", "crumb", "header",
                "accent", "night", "rail"):
        assert t[key] in css, key
    assert "QToolButton:checked" in css and "QPushButton#primary:disabled" in css and "QAbstractScrollArea::corner" in css
    assert "QScrollArea#pageview" in css and "placeholder-text-color" in css
    for kind in ("ok", "warn", "bad", "muted"):
        assert f'QLabel[chip="{kind}"]' in css and f'QLabel[tone="{kind}"]' in css
    for url in re.findall(r'url\("([^"]+)"\)', css):
        assert Path(url).is_file(), url                       # the arrows of the spin boxes, combo boxes and headers
    big = theme.qss(t, 17)
    assert "font-size: 17px" in big                          # every px value scales with the text size


@pytest.mark.parametrize("sch", ["light", "dark"])
def test_both_schemes_apply(qapp, sch):
    assert theme.apply_theme(qapp, appearance=sch) == sch
    t = theme.LIGHT if sch == "light" else theme.DARK
    try:
        assert theme.scheme() == sch and theme.is_dark() == (sch == "dark") and theme.TOKENS == t
        pal = qapp.palette()
        assert pal.color(pal.ColorRole.Window).name().upper() == t["paper"]
        assert pal.color(pal.ColorRole.WindowText).name().upper() == t["ink"]
        assert pal.color(pal.ColorGroup.Disabled, pal.ColorRole.Text).name().upper() == t["disabled"]
        assert qapp.styleSheet() == theme.qss(t, 13)
        assert theme.LABELS == (theme.LABELS_LIGHT if sch == "light" else theme.LABELS_DARK)
    finally:
        theme.apply_theme(qapp, appearance="light")


def test_status_and_swatch_helpers(qapp):
    from PySide6.QtWidgets import QTableWidget, QTableWidgetItem
    theme.apply_theme(qapp, appearance="light")
    assert theme.status_text("ok") == ("✓", "ok") and theme.status_text("bad")[0] == "✗" and theme.status_text("warn")[0] == "!"
    assert theme.tone_of("ok") == "ok" and theme.tone_of("anything else") == "muted" and theme.tone_of(None) == "muted"
    assert theme.status_brush("bad").color().name().upper() == theme.LIGHT["bad_fg"]
    assert not theme.swatch_icon(theme.curve(1), theme.dash(1)).isNull() and not theme.status_icon("warn").isNull()
    tw = QTableWidget(1, 1)
    it = QTableWidgetItem("invalid")
    theme.set_item_tone(it, "bad")
    tw.setItem(0, 0, it)
    theme.apply_theme(qapp, appearance="dark")
    theme.refill_tones(tw)
    assert tw.item(0, 0).foreground().color().name().upper() == theme.DARK["bad_fg"]
    theme.apply_theme(qapp, appearance="light")
    theme.refill_tones(tw)
    assert tw.item(0, 0).foreground().color().name().upper() == theme.LIGHT["bad_fg"]
    tw.deleteLater()


def _colours(img) -> set[str]:
    return {img.pixelColor(x, y).name().upper() for x in range(img.width()) for y in range(img.height())}


@pytest.mark.parametrize("sch", ["light", "dark"])
def test_indicators_always_show_a_box(qapp, sch):
    """HaloStyle draws check boxes and item-view check indicators from the tokens in both schemes."""
    from PySide6.QtWidgets import QCheckBox, QListWidget, QListWidgetItem, QVBoxLayout, QWidget
    theme.apply_theme(qapp, appearance=sch)
    t = theme.TOKENS
    w = QWidget()
    lay = QVBoxLayout(w)
    on = QCheckBox("on")
    on.setChecked(True)
    off = QCheckBox("off")
    on.setFocusPolicy(Qt.NoFocus)
    off.setFocusPolicy(Qt.NoFocus)
    lw = QListWidget()
    lw.setFocusPolicy(Qt.NoFocus)
    for state in (Qt.Checked, Qt.Unchecked):
        it = QListWidgetItem("row")
        it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
        it.setCheckState(state)
        lw.addItem(it)
    for x in (on, off, lw):
        lay.addWidget(x)
    w.resize(260, 220)
    w.show()
    qapp.processEvents()
    assert t["action"] in _colours(on.grab().toImage())
    assert t["edge"] in _colours(off.grab().toImage())
    view = _colours(lw.viewport().grab().toImage())
    assert t["action"] in view and t["edge"] in view           # checked and unchecked rows both show a box
    w.close()
    w.deleteLater()
    theme.apply_theme(qapp, appearance="light")


def test_pixel_metrics_stay_in_cpp(qapp):
    """The application style has no Python pixelMetric (Qt asks for metrics hundreds of thousands of times per
    restyle). Check boxes and radio buttons still get px(16) from the style sheet, at every text size."""
    from PySide6.QtWidgets import QCheckBox, QRadioButton, QStyle
    assert "pixelMetric" not in vars(theme.HaloStyle)
    cb, rb = QCheckBox("x"), QRadioButton("y")
    for size, want in (("normal", 16), ("large", 18), ("larger", 21)):
        theme.apply_theme(qapp, appearance="light", text_size=size)
        st = qapp.style()
        assert theme.px(16) == want
        assert st.pixelMetric(QStyle.PM_IndicatorWidth, None, cb) == st.pixelMetric(QStyle.PM_IndicatorHeight, None, cb) == want
        assert st.pixelMetric(QStyle.PM_ExclusiveIndicatorWidth, None, rb) == want
    theme.apply_theme(qapp, appearance="light", text_size="normal")
    cb.deleteLater()
    rb.deleteLater()


@pytest.mark.parametrize("sch", ["light", "dark"])
def test_a_disabled_unticked_box_still_shows(qapp, sch):
    from PySide6.QtWidgets import QCheckBox
    theme.apply_theme(qapp, appearance=sch)
    t = theme.TOKENS
    off = QCheckBox("flagged")
    off.setEnabled(False)
    off.setFocusPolicy(Qt.NoFocus)
    off.resize(160, 30)
    off.show()
    qapp.processEvents()
    img = off.grab().toImage()
    assert t["edge"] in _colours(img) and t["action_disabled_bg"] in _colours(img)
    assert theme.contrast(t["edge"], t["paper"]) >= 3.0 and theme.contrast(t["edge"], t["action_disabled_bg"]) >= 3.0
    off.close()
    off.deleteLater()
    theme.apply_theme(qapp, appearance="light")


def test_make_plot_and_legend(qapp):
    import pyqtgraph as pg
    theme.apply_theme(qapp, appearance="light")
    w = theme.make_plot(title="a title", x="q (1/Å)", y="I (1/cm)", legend="inside")
    pi = w.getPlotItem()
    assert w.property("halo_plot_kind") == "plot" and w.backgroundBrush().color().name().upper() == theme.LIGHT["plot_bg"]
    ax = pi.getAxis("bottom")
    assert ax.style["tickFont"].pixelSize() == 12 and ax.labelStyle["font-size"] == "13px"
    assert pi.titleLabel.opts["size"] == "14px"
    assert not pi.legend.isVisible()                          # hidden while empty
    pi.plot([0, 1], [0, 1], pen=theme.pen(0), name="one")
    assert pi.legend.isVisible() and pi.legend.items[0][1].opts["color"] in (theme.LIGHT["plot_fg"], QColor(theme.LIGHT["plot_fg"]))
    pi.legend.clear()
    assert not pi.legend.isVisible()
    out = theme.make_plot(legend="outside")
    assert isinstance(out.getPlotItem().legend, pg.LegendItem)
    theme.apply_theme(qapp, appearance="dark", text_size="larger")
    assert ax.style["tickFont"].pixelSize() == round(12 * 17 / 13)
    assert w.backgroundBrush().color().name().upper() == theme.DARK["plot_bg"]        # restyled live
    assert ax.textPen().color().name().upper() == theme.DARK["plot_fg"]
    theme.apply_theme(qapp, appearance="light", text_size="normal")
    w.deleteLater()
    out.deleteLater()


def test_plots_with_legends_survive_garbage_collection(tmp_path):
    """In a process of its own, with pyqtgraph imported after the application exists (as when a page makes the first
    plot): plots with legends and named curves are deleted, their garbage collected, the application shut down, and
    the process exits with code 0. A legend that owned itself through its auto-hide wrappers ended this with an
    access violation in the collector."""
    import os
    import subprocess
    import sys
    import textwrap
    code = textwrap.dedent("""
        import gc
        import sys
        from PySide6.QtCore import QCoreApplication, QEvent
        from halosaxs.app import theme
        from halosaxs.app.main import create_app, shutdown_app
        assert "pyqtgraph" not in sys.modules          # imported with the first theme, once the application exists
        app = create_app(["halo-plots"])
        assert "pyqtgraph" in sys.modules

        def make(n):
            for i in range(n):
                w = theme.make_plot(title="t", x="q", y="I", legend="inside" if i % 2 else "outside")
                item = w.getPlotItem()
                curves = [item.plot([0, 1], [k, k + 1], pen=theme.pen(k), name=f"curve {k}") for k in range(3)]
                if i % 3 == 0:
                    item.legend.clear()
                if i % 3 == 1:
                    item.removeItem(curves[0])
                if i % 4 == 0:
                    w.show()
                    app.processEvents()
                    w.close()
                w.deleteLater()

        for sch in ("light", "dark", "light"):
            make(8)
            theme.apply_theme(app, appearance=sch)
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            app.processEvents()
            gc.collect()
        print("COLLECTED")
        ok = shutdown_app(app)
        print("SHUTDOWN", ok)
    """)
    env = dict(os.environ, HALO_SETTINGS_DIR=str(tmp_path / "settings"), HALO_LOG_DIR=str(tmp_path / "logs"),
               QT_QPA_PLATFORM="offscreen")
    out = subprocess.run([sys.executable, "-X", "faulthandler", "-c", code], env=env, capture_output=True, text=True,
                         timeout=180, encoding="utf-8", errors="replace")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "COLLECTED" in out.stdout and "SHUTDOWN True" in out.stdout, out.stdout + out.stderr


def _pixel(widget, x: int, y: int) -> str:
    return widget.grab().toImage().pixelColor(x, y).name().upper()


def test_window_light_dark_light(qapp, window):
    """The chrome is painted from the tokens in each scheme, the rail icons follow, and the round trip restores the
    same colours."""
    seen = []
    for sch in ("light", "dark", "light"):
        theme.apply_theme(qapp, appearance=sch)
        qapp.processEvents()
        t = theme.LIGHT if sch == "light" else theme.DARK
        rail = window.rail_buttons["project"].parentWidget()
        got = (_pixel(window.topbar, window.topbar.width() - 4, 4), _pixel(rail, 2, rail.height() // 2),
               _pixel(window.curves, 4, 4), _pixel(window.rail_buttons["project"], 6, 6))
        assert got == (t["night"], t["rail"], t["paper"], t["accent"]), sch       # the selected page: an accent pill
        page = window.pages[window.current_key()]
        assert _pixel(page.empty, page.empty.width() // 2, 4) == t["card"]
        seen.append(got)
    assert seen[0] == seen[2] and seen[0] != seen[1]


# ----------------------------------------------------------------------------- no colour literals in halosaxs/app
FORBIDDEN = ("Qt.red", "Qt.darkYellow", "Qt.darkGreen", 'background="w"', "background='w'")
HEX = re.compile(r"#(?:[0-9A-Fa-f]{8}|[0-9A-Fa-f]{6}|[0-9A-Fa-f]{3})\b")


def test_no_colour_literals_outside_theme():
    app_dir = Path(theme.__file__).resolve().parent
    string_types = {tokenize.STRING} | ({tokenize.FSTRING_MIDDLE} if hasattr(tokenize, "FSTRING_MIDDLE") else set())
    bad = []
    files = sorted(app_dir.rglob("*.py"))
    assert len(files) >= 20
    for p in files:
        if p.name in ("theme.py", "icons.py"):
            continue
        src = p.read_text(encoding="utf-8")
        bad += [(p.name, name) for name in FORBIDDEN if name in src]
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type in string_types and HEX.search(tok.string):
                bad.append((p.name, tok.start[0], tok.string[:60]))
    assert not bad, bad
