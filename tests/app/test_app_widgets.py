"""The shared widgets and helpers: cards, chips, empty states, wrapping rows, elided labels, plain error texts,
file-dialog folders, guarded writes, deferred calls and the no-wheel filter."""
import errno
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (QApplication, QDialogButtonBox, QLabel, QMessageBox, QPushButton, QScrollArea, QSpinBox,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from halosaxs.app import theme, widgets


def test_card_and_chip(qapp):
    host = QWidget()
    card = widgets.Card("1 · Curves", host)
    assert card.objectName() == "card" and card.title.text() == "1 · Curves" and card.help_btn is None
    card.set_title("2 · Reference")
    assert card.title.text() == "2 · Reference"
    chip = widgets.Chip("passes", "ok", host)
    assert chip.property("chip") == "ok" and chip.text() == "passes"
    chip.set_kind("no such kind")
    assert chip.property("chip") == "muted"
    host.resize(300, 120)
    lay = QVBoxLayout(host)
    lay.addWidget(card)
    lay.addWidget(chip)
    chip.set_kind("bad")
    host.show()
    qapp.processEvents()
    img = chip.grab().toImage()
    colours = {img.pixelColor(x, y).name().upper() for x in range(img.width()) for y in range(img.height())}
    assert theme.TOKENS["bad_bg"] in colours                  # coloured by the style sheet from the tokens
    host.close()
    host.deleteLater()


def test_empty_state_is_centred_and_follows_its_panel(qapp):
    panel = QWidget()
    panel.resize(900, 600)
    hits = []
    empty = widgets.EmptyState("Nothing here yet.", [("Open project…", lambda: hits.append("open")),
                                                    ("Go to Curves", lambda: hits.append("go"))], icon="curves",
                               parent=panel)
    assert empty.isHidden()
    panel.show()
    empty.set_shown(True)
    qapp.processEvents()
    g = empty.geometry()
    assert empty.isVisible() and abs(g.center().x() - 450) <= 1 and 0 < g.top() <= 160 and g.bottom() < 600
    assert [b.text() for b in empty.buttons] == ["Open project…", "Go to Curves"]
    assert empty.buttons[0].objectName() == "primary" and empty.buttons[1].objectName() != "primary"
    assert empty.buttons[0].accessibleName() == "Open project" and empty.buttons[1].toolTip() == "Open the Curves page"
    assert not empty.icon.pixmap().isNull()
    empty.buttons[1].click()
    assert hits == ["go"]
    panel.resize(500, 400)
    qapp.processEvents()
    assert abs(empty.geometry().center().x() - 250) <= 1      # re-centred after the resize
    assert widgets.covered(QLabel("x", panel)) is True
    empty.set_content("Other words.")
    assert empty.text() == "Other words." and empty.buttons == []
    empty.set_shown(False)
    assert empty.isHidden()
    panel.close()
    panel.deleteLater()


def test_flow_layout_wraps_instead_of_clipping(qapp):
    host = QWidget()
    lay = widgets.FlowLayout(host, spacing=6)
    buttons = [QPushButton(f"button number {i}") for i in range(6)]
    for b in buttons:
        lay.addWidget(b)
    w1 = buttons[0].sizeHint().width()
    host.resize(6 * w1 + 60, 200)
    host.show()
    qapp.processEvents()
    assert len({b.y() for b in buttons}) == 1                  # one line when there is room
    one_line = lay.heightForWidth(6 * w1 + 60)
    host.resize(2 * w1 + 12, 300)
    qapp.processEvents()
    assert len({b.y() for b in buttons}) == 3                  # three lines of two
    assert all(b.geometry().right() <= host.width() for b in buttons)
    assert lay.heightForWidth(2 * w1 + 12) > 2 * one_line
    host.close()
    host.deleteLater()


def test_elided_label_keeps_its_full_text(qapp):
    lab = widgets.ElidedLabel("C:/data/a_very_long_folder_name/another_long_folder/project_file_name.json")
    lab.resize(120, 24)
    lab.show()
    qapp.processEvents()
    assert lab.elided() and lab.text().endswith("project_file_name.json") and lab.toolTip() == lab.text()
    assert lab.minimumSizeHint().width() == 40
    lab.resize(2000, 24)
    qapp.processEvents()
    assert not lab.elided()
    lab.close()
    lab.deleteLater()


def test_plain_error_says_it_in_plain_words(tmp_path):
    pe = widgets.plain_error
    assert pe(PermissionError(13, "Permission denied")) == \
        "HALO may not write here (a read-only folder, or a file open in another program)"
    assert pe(FileNotFoundError(2, "No such file")) == \
        "the file or folder is missing (moved, or on a share that is not reachable now)"
    assert pe(OSError(errno.ENOSPC, "No space left on device")) == "the disk is full"
    assert pe("Traceback (most recent call last):\n  File x\nValueError: no curve matches the pattern.") == \
        "no curve matches the pattern"
    assert pe("halosaxs.core.loader.CurveError: two q columns") == "two q columns"
    assert pe("OSError: [Errno 22] Invalid argument") == "Invalid argument"
    assert pe("") == "unknown error" and pe(None) == "unknown error"
    inside = tmp_path / "curves" / "a.dat"
    assert pe(f"ValueError: cannot read {str(inside)!r}", tmp_path) == \
        f"cannot read {Path('curves') / 'a.dat'}"
    lab = QLabel()
    text = widgets.say_failure(lab, "Fit failed", "Traceback\nValueError: bad contrast")
    assert text == lab.text() == "Fit failed: bad contrast" and lab.toolTip() == "ValueError: bad contrast"
    lab.deleteLater()


def test_set_enabled_says_why(qapp):
    b = QPushButton("Fit")
    b.setToolTip("Fit the selected curve")
    widgets.set_enabled(b, False, "open a project first")
    assert not b.isEnabled() and b.toolTip() == "Fit the selected curve\nNot available: open a project first"
    widgets.set_enabled(b, True)
    assert b.isEnabled() and b.toolTip() == "Fit the selected curve"
    b.deleteLater()


def test_file_dialog_folders(qapp, tmp_path):
    out = tmp_path / "output"
    out.mkdir()
    home_default = widgets.default_dir("export")
    assert Path(home_default).is_dir()                        # ~/Documents or the home folder: never a bare name
    assert widgets.default_dir("export", out) == str(out)     # the project's folder when one is given
    widgets.remember_dir("export", out / "table.csv")
    assert widgets.default_dir("export") == str(out)          # then the last folder used for this kind
    assert widgets.default_dir("curves") == home_default      # kinds are kept apart
    assert widgets.default_path("export", "table.csv") == str(out / "table.csv")
    widgets.remember_dir("export", tmp_path / "deleted_later" / "x.csv")
    assert widgets.default_dir("export", out) == str(out)     # a remembered folder that does not exist is skipped


def test_default_dir_starts_in_the_open_project(qapp, window, tmp_path):
    p = tmp_path / "series" / "project.json"
    p.parent.mkdir()
    p.write_text("{}", encoding="utf-8")
    assert window.open_project(p)
    assert widgets.default_dir("export") == str(p.resolve().parent)


def test_guarded_write_and_notify_saved(qapp, tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda parent, title, text: said.append((title, text))))
    target = tmp_path / "table.csv"
    with widgets.guarded_write(None, "table.csv") as g:
        target.write_text("q,I\n", encoding="utf-8")
    assert g.ok and said == []
    with widgets.guarded_write(None, "table.csv") as g:
        raise PermissionError(13, "Permission denied", str(target))
    assert not g.ok and isinstance(g.error, PermissionError)
    assert said == [("Could not write", "Could not write table.csv: Permission denied. Is it open in another program?")]
    with widgets.guarded_write(None, "table.csv") as g:
        raise PermissionError(13, "Permission denied", str(tmp_path))
    assert said[-1][1] == "Could not write table.csv: Permission denied. Is the folder read-only?"
    lab = QLabel()
    plain = widgets.notify_saved(lab, [target, tmp_path / "table.svg"])
    assert plain == f"wrote table.csv, table.svg → {tmp_path}"
    assert "Open folder" in lab.text() and lab.openExternalLinks()
    assert widgets.notify_saved(lab, []) == ""
    lab.deleteLater()


def test_call_later_dies_with_its_context(qapp, wait_for):
    hits = []
    ctx = QWidget()
    widgets.call_later(ctx, lambda: hits.append("a"), 0)
    assert wait_for(lambda: hits == ["a"], 5)
    gone = QWidget()
    widgets.call_later(gone, lambda: hits.append("never"), 20)
    import shiboken6
    shiboken6.delete(gone)
    widgets.call_later(ctx, lambda: hits.append("b"), 40)
    assert wait_for(lambda: "b" in hits, 5) and hits == ["a", "b"]
    ctx.deleteLater()


def test_page_scroll_and_fit_columns(qapp):
    inner = QWidget()
    wide = QPushButton("a wide control")
    wide.setMinimumWidth(420)
    QVBoxLayout(inner).addWidget(wide)
    area = widgets.page_scroll(inner)
    assert isinstance(area, QScrollArea) and area.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
    assert area.minimumSizeHint().width() >= 420              # never narrower than its page
    tree = QTreeWidget()
    tree.setHeaderLabels(["Curve", "Gate", "Retained model"])
    for i in range(4):
        QTreeWidgetItem(tree, [f"sample_{i}", "passes", "sphere population with a structure factor"])
    keeper = widgets.fit_columns(tree, first_chars=10)
    tree.resize(360, 200)
    tree.show()
    qapp.processEvents()
    keeper.refit()
    head = tree.header()
    assert sum(head.sectionSize(i) for i in range(3)) <= tree.viewport().width() + 1      # every column in view
    assert head.sectionSize(1) >= head.sectionSizeHint(1) - 1  # the header word stays readable
    tree.close()
    tree.deleteLater()
    area.deleteLater()


def test_reorder_helpers():
    assert widgets.moved_block([1, 2], 0, 5) == [0, 1] and widgets.moved_block([0], 5, 5) == [4]
    assert widgets.step_target([1, 2], -1, 5) == 0 and widgets.step_target([0], -1, 5) is None
    assert widgets.step_target([3], 1, 5) == 5 and widgets.step_target([4], 1, 5) is None
    assert widgets.breakable("a_b") == "a_\u200bb"


def test_explain_buttons(qapp):
    box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    widgets.explain_buttons(box)
    ok = box.button(QDialogButtonBox.Ok)
    assert ok.toolTip() == "Apply and close" and ok.accessibleName() == "OK"
    assert box.button(QDialogButtonBox.Cancel).toolTip() == "Close without changing anything"
    box.deleteLater()


def test_the_wheel_never_changes_a_field(qapp):
    assert widgets.install_no_wheel(qapp) is widgets.install_no_wheel(qapp)      # installed once, by create_app
    host = QWidget()
    lay = QVBoxLayout(host)
    spin = QSpinBox()
    spin.setRange(0, 100)
    spin.setValue(50)
    lay.addWidget(spin)
    host.show()
    spin.setFocus()
    qapp.processEvents()
    pos = QPointF(spin.rect().center())
    ev = QWheelEvent(pos, QPointF(spin.mapToGlobal(QPoint(5, 5))), QPoint(0, 0), QPoint(0, 120), Qt.NoButton,
                     Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(spin, ev)
    assert spin.value() == 50
    host.close()
    host.deleteLater()


def test_plot_hint(qapp):
    plot = theme.make_plot()
    widgets.set_plot_hint(plot, "Open a project to see its curves.")
    item = plot.getPlotItem()
    assert item._halo_hint.textItem.toPlainText() == "Open a project to see its curves."
    assert not item.getAxis("left").isVisible()
    widgets.set_plot_hint(plot, None)
    assert item.getAxis("left").isVisible() and item._halo_hint.scene() is None
    plot.deleteLater()
