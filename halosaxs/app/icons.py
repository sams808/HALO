"""Rail and action icons: inline stroke SVG rendered to QIcon in the colour asked for (no icon files to ship), and the
application mark (a placeholder drawn here until HALO has its own artwork: halosaxs/resources/halo_mark_<size>.png
files, when present, are used instead)."""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from halosaxs.app import resources_dir

_PATHS = {
    # the pages of the rail
    "project": '<path d="M3 6a1 1 0 0 1 1-1h5l2 2h9a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z"/>',
    "curves": '<path d="M4 3v17h17"/><path d="M7 6c1 6 3 9 6 10s5 1.2 7 1.3"/>',
    "models": '<circle cx="8" cy="9" r="4.5"/><circle cx="16.5" cy="15.5" r="3.5"/><path d="M11.5 12l2.2 1.6"/>',
    "robustness": '<path d="M12 3l8 3v6c0 4.6-3.2 7.9-8 9-4.800-1.100-8-4.400-8-9V6z"/><path d="M8.5 12l2.5 2.500 4.500-5"/>',
    "export": '<path d="M12 3v12M7.500 10.500L12 15l4.500-4.500M4 17v3h16v-3"/>',
    # actions
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1'
                'M4.9 19.1L7 17M17 7l2.1-2.1"/>',
    "folder": '<path d="M3 6a1 1 0 0 1 1-1h5l2 2h9a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z"/>',
    "refresh": '<path d="M20 12a8 8 0 1 1-2.3-5.7M20 4v5h-5"/>',
    "check": '<path d="M4 12l5 5L20 6"/>',
    "table": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M3 15h18M9 4v16"/>',
    "figure": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M6 16l4-5 3 3 2-2.500 3 4.500"/>',
    "undo": '<path d="M9 14L4 9l5-5 M4 9h10a6 6 0 0 1 0 12h-3"/>',
}

# the placeholder mark: a rounded navy square, two scattering rings and the direct beam
_MARK = ('<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 64 64">'
         '<rect x="2" y="2" width="60" height="60" rx="14" fill="#0A1430"/>'
         '<circle cx="32" cy="32" r="22" fill="none" stroke="#38E0C2" stroke-width="2.500" opacity="0.45"/>'
         '<circle cx="32" cy="32" r="13.500" fill="none" stroke="#38E0C2" stroke-width="4"/>'
         '<circle cx="32" cy="32" r="4" fill="#F4FFF8"/></svg>')
MARK_SIZES = (16, 32, 64, 128, 256, 512)


def svg(name: str, colour: str = "#C9D6F0", size: int = 22) -> str:
    body = _PATHS[name]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{colour}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{body}</svg>')


def _render(text: str, px: int) -> QPixmap:
    renderer = QSvgRenderer(QByteArray(text.encode()))
    img = QImage(QSize(px, px), QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    renderer.render(p)
    p.end()
    return QPixmap.fromImage(img)


def icon(name: str, colour: str = "#C9D6F0", size: int = 22) -> QIcon:
    """A fresh QIcon each call: never cache Qt objects at module level, they would outlive the QApplication
    at interpreter exit and crash PySide6 (>= 6.12) on shutdown."""
    ic = QIcon()
    for s in (size, size * 2):
        ic.addPixmap(_render(svg(name, colour, size), s))
    return ic


def two_state_icon(name: str, normal: str, checked: str, size: int = 22) -> QIcon:
    """Rail icon: `normal` colour when unchecked, `checked` colour when the page is selected."""
    ic = QIcon()
    for colour, mode_state in ((normal, (QIcon.Normal, QIcon.Off)), (checked, (QIcon.Normal, QIcon.On)),
                               (checked, (QIcon.Active, QIcon.On)), (checked, (QIcon.Selected, QIcon.On))):
        for s in (size, size * 2):
            ic.addPixmap(_render(svg(name, colour, size), s), *mode_state)
    return ic


def _mark_file(size: int):
    p = resources_dir() / f"halo_mark_{size}.png"
    return p if p.exists() else None


def app_icon() -> QIcon:
    ic = QIcon()
    for s in MARK_SIZES:
        p = _mark_file(s)
        if p is not None:
            ic.addFile(str(p), QSize(s, s))
        elif s <= 256:
            ic.addPixmap(_render(_MARK.format(s=s), s))
    return ic


def mark_pixmap(size: int) -> QPixmap:
    """The mark at `size` logical pixels (drawn at twice that for sharp high-DPI screens)."""
    p = _mark_file(next((s for s in MARK_SIZES if s >= size * 2), MARK_SIZES[-1]))
    if p is not None:
        pm = QPixmap(str(p))
        if not pm.isNull():
            pm = pm.scaled(size * 2, size * 2, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            pm.setDevicePixelRatio(2.0)
            return pm
    pm = _render(_MARK.format(s=size * 2), size * 2)
    pm.setDevicePixelRatio(2.0)
    return pm
