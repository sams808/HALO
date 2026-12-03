"""Help: the documentation window opens the bundled METHOD.md (heading anchors, search, theme reload), and About says
the name, the version, the author, the licence and the library versions."""
import sys
from pathlib import Path

from PySide6.QtCore import Qt

from halosaxs import APP_NAME, __version__

REPO = Path(__file__).resolve().parents[2]


def test_resources_are_bundled():
    from halosaxs.app import resources_dir
    from halosaxs.app.help import DEFAULT_DOC, DOCS, docs_dir
    assert resources_dir().is_dir() and resources_dir().name == "resources" and resources_dir().parent.name == "halosaxs"
    assert DEFAULT_DOC == "METHOD.md" and [d[0] for d in DOCS] == ["METHOD.md"]
    for name, title, tip in DOCS:
        assert (docs_dir() / name).is_file() and title and tip
    for name in ("up_light.svg", "up_dark.svg", "down_light.svg", "down_dark.svg"):
        assert (resources_dir() / "ui" / name).is_file()


def test_bundled_method_is_the_repository_method():
    """halosaxs/resources/docs/METHOD.md is a copy of docs/METHOD.md: an edit of one must reach the other."""
    from halosaxs.app.help import docs_dir
    assert (docs_dir() / "METHOD.md").read_bytes() == (REPO / "docs" / "METHOD.md").read_bytes()


def test_help_opens_the_method(qapp, window):
    from halosaxs.app.help import HelpWindow, headings, section_of, slug
    window.help_actions["METHOD.md"].trigger()               # Help > Method
    qapp.processEvents()
    h = window._help
    assert isinstance(h, HelpWindow) and h.isVisible() and h.current_doc() == "METHOD.md"
    assert h.windowTitle() == f"{APP_NAME} documentation · Method"
    text = h.browser.toPlainText()
    assert "HALO: physical fitting of SAXS curves" in text and "Is there anything else to fit?" in text
    assert len(text) > 10000                                  # the whole document, not a 'Not available' page
    assert h.list.count() == 1 and h.list.currentItem().text() == "Method"
    # inline code and code blocks are drawn in the fixed font, at the code size
    from halosaxs.app import theme
    doc = h.browser.document()
    cur = doc.find("halosaxs.core.fit_workflow")
    assert not cur.isNull() and cur.charFormat().font().pixelSize() == theme.px(12)
    body = doc.find("For every curve it answers three questions")
    assert not body.isNull() and body.charFormat().font().families() != cur.charFormat().font().families()
    if sys.platform == "win32":
        assert cur.charFormat().font().families()[0] == "Consolas"
    # every heading has its anchor, and a section opens at it
    heads = headings()
    assert "1-input-data" in heads and "3-method" in heads and section_of("3-method") == "3"
    assert slug("3. Method") == "3-method"
    window.show_help("METHOD.md", "8-limits-and-good-practice")
    qapp.processEvents()
    assert h.current_anchor() == "8-limits-and-good-practice" and h.browser.verticalScrollBar().value() > 0
    assert window._help is h                                  # one window, reused
    # search, with wrap-around
    h.find_edit.setText("robustness")
    assert h.find() and h.find_info.text() == ""
    h.find_edit.setText("no such words in the method")
    assert not h.find() and h.find_info.text() == "not found"


def test_help_follows_the_theme(qapp, window):
    from halosaxs.app import theme
    window.show_help()
    qapp.processEvents()
    h = window._help
    assert h.current_doc() == "METHOD.md"                     # the default document
    theme.apply_theme(qapp, appearance="dark")
    qapp.processEvents()
    try:
        assert h.current_doc() == "METHOD.md" and "physical fitting" in h.browser.toPlainText()
        block = h.browser.document().begin()
        assert block.blockFormat().headingLevel() == 1
        assert block.begin().fragment().charFormat().foreground().color().name().upper() == theme.DARK["ink"]
    finally:
        theme.apply_theme(qapp, appearance="light")


def test_a_missing_document_says_so(qapp, window):
    window.show_help("NOT_THERE.md")
    qapp.processEvents()
    assert "Not available" in window._help.browser.toPlainText()


def test_help_from_a_card(qapp, window):
    from halosaxs.app.widgets import Card
    card = Card("Reference gate", window.curves.body, help_anchor="3-method")
    assert card.help_btn is not None and card.help_btn.accessibleName() == "Help on Reference gate"
    card.help_btn.click()
    qapp.processEvents()
    assert window._help.isVisible() and window._help.current_anchor() == "3-method"


def test_about_shows_the_version(qapp, window, monkeypatch):
    import PySide6
    from halosaxs.app import about
    shown = []
    monkeypatch.setattr(about.AboutDialog, "exec", lambda self: shown.append(self) or 0)
    window.about_action.trigger()                            # Help > About HALO
    assert len(shown) == 1
    d = shown[0]
    text = d.text()
    assert d.windowTitle() == "About HALO"
    assert f"version {__version__}" in text and __version__ in d.title.text()
    assert "Small-angle X-ray scattering of powders and glasses in absolute units" in text
    assert "Sami Soudani" in text and "MIT" in text
    assert f"PySide6 {PySide6.__version__}" in text and "numpy " in text and "pyqtgraph " in text
    assert d.title.textFormat() == Qt.RichText and "Sami Soudani" in d.title.text()
    libs = dict(about.library_versions())
    assert {"numpy", "scipy", "lmfit", "PySide6", "pyqtgraph"} <= set(libs)
    d.deleteLater()
