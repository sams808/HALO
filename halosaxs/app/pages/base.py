"""The common base of the pages of the main window.

A page is one entry of the rail (halosaxs.app.main.PERSPECTIVES). The window builds each page once, puts it in its
QStackedWidget and calls set_project(state) then refresh() whenever a project is opened, read or reloaded. `state` is
the window's shared halosaxs.app.state.ProjectState (None while no project is open or while it is being read:
`loading` then says which).

A page builds its widgets in build(), inside self.content; it shows either that content or the EmptyState card
(show_empty / show_content). The curve the user selected is shared through state.selection: choose(name) sets it for
every page, select_curve(name) is called on every page when it changes.
"""
from __future__ import annotations

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from halosaxs.app.widgets import EmptyState, page_scroll


class Page(QWidget):
    key = ""                 # the page's key in PERSPECTIVES ('project', 'curves', ...); also its icon name
    title = ""               # the title in the rail and at the top of the page
    sentence = ""            # one sentence: what the page is for
    loading = False          # the window is reading the project (set by the window before set_project)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName(f"page_{self.key}")
        self.state = None
        self._selection = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(12)
        self.heading = QLabel(self.title)
        self.heading.setObjectName("h1")
        lay.addWidget(self.heading)
        self.body = QWidget()                    # the page's content goes here; the empty-state card lies over it
        lay.addWidget(self.body, 1)
        body_lay = QVBoxLayout(self.body)
        body_lay.setContentsMargins(0, 0, 0, 0)
        body_lay.setSpacing(0)
        self.content = QWidget()                 # the page's own widgets (hidden while the empty state shows)
        self.scroll = page_scroll(self.content)  # a window too low for them scrolls the page, never squeezes a plot
        body_lay.addWidget(self.scroll)
        self.empty = EmptyState(self.empty_text(), self.empty_buttons(), icon=self.key or None, parent=self.body)
        self.build()
        self.show_empty()

    # ------------------------------------------------------------------ for the subclasses
    def build(self) -> None:
        """Create the page's widgets inside self.content (nothing in a placeholder page)."""

    def empty_text(self) -> str:
        return f"{self.title}\n{self.sentence}" if self.sentence else self.title

    def empty_buttons(self) -> list:
        """[(text, callable)] of the empty-state card (the next step from here)."""
        return []

    def select_curve(self, name: str) -> None:
        """The shared selection changed: show `name` (called on every page)."""

    # ------------------------------------------------------------------ empty state or content
    def show_empty(self, text: str | None = None, buttons: list | None = None) -> None:
        self.content.setVisible(False)
        self.empty.set_content(self.empty_text() if text is None else text,
                               self.empty_buttons() if buttons is None else buttons)
        self.empty.set_shown(True)

    def show_content(self) -> None:
        self.empty.set_shown(False)
        self.content.setVisible(True)

    def no_project(self) -> bool:
        """Show the empty state that fits when there is no usable project; True when it did."""
        st = self.state
        if st is None:
            if self.loading:
                self.show_empty("Reading the project …", [])
            else:
                self.show_empty()
            return True
        if not st.ok:
            self.show_empty(f"{st.path.name} could not be read as a HALO project.\n{st.error}", self.empty_buttons())
            return True
        return False

    # ------------------------------------------------------------------ the shared selection
    def choose(self, name: str) -> None:
        """The user picked a curve on this page: every page follows."""
        if self.state is not None and name:
            self.state.selection.set(name)

    def selected_name(self) -> str:
        """The shared selection, or the first curve when nothing was chosen yet."""
        st = self.state
        if st is None:
            return ""
        names = st.names
        cur = st.selection.name
        if cur in names:
            return cur
        return names[0] if names else ""

    def _selected(self, name: str) -> None:
        self.select_curve(name)

    # ------------------------------------------------------------------ hooks called by the window
    def set_project(self, state) -> None:
        """A project was opened, read, reloaded or closed: `state` is the window's shared state (None without one)."""
        if self._selection is not None:
            try:
                self._selection.changed.disconnect(self._selected)
            except (RuntimeError, TypeError):
                pass
        self.state = state
        self._selection = state.selection if state is not None else None
        if self._selection is not None:
            self._selection.changed.connect(self._selected)

    def refresh(self) -> None:
        """Draw the page again from self.state (called after a reload and when results change)."""
        self.no_project()
