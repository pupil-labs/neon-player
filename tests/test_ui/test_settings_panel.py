import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel
from pytestqt.qtbot import QtBot
from qt_property_widgets.expander import Expander

from pupil_labs.neon_player.ui.settings_panel import SettingsPanel
from tests.conftest import MockNeonPlayerApp


@pytest.fixture
def panel(qtbot: QtBot, qapp: MockNeonPlayerApp) -> SettingsPanel:
    panel = SettingsPanel()
    qtbot.addWidget(panel)
    for title in ("Audio", "Blinks"):
        panel.plugin_list_widget.add_expander(title, QLabel(title), True)
    panel.show()
    qapp.setActiveWindow(panel)
    return panel


def hidden_expanders(panel: SettingsPanel) -> set[str]:
    return {
        expander.title
        for expander in panel.plugin_list_widget.findChildren(Expander)
        if expander.isHidden()
    }


def test_searchbar_is_hidden_by_default(panel: SettingsPanel) -> None:
    assert not panel.plugin_list_widget.searchbar_visibility


def test_focus_search_shows_and_focuses_searchbar(
    qtbot: QtBot, panel: SettingsPanel
) -> None:
    panel.focus_search()
    panel.search_input.setText("blink")
    panel.search_input.deselect()

    panel.focus_search()

    assert panel.plugin_list_widget.searchbar_visibility
    qtbot.waitUntil(panel.search_input.hasFocus)
    assert panel.search_input.selectedText() == "blink"


def test_hide_searchbar_clears_text(panel: SettingsPanel) -> None:
    panel.focus_search()
    panel.search_input.setText("blink")

    panel.hide_searchbar()

    assert panel.search_input.text() == ""
    assert hidden_expanders(panel) == set()
    assert not panel.plugin_list_widget.searchbar_visibility


def test_search_filters_plugins(panel: SettingsPanel) -> None:
    panel.focus_search()
    panel.search_input.setText("blink")
    assert hidden_expanders(panel) == {"Audio"}


def test_escape_clears_text_then_hides_searchbar(
    qtbot: QtBot, panel: SettingsPanel
) -> None:
    panel.focus_search()
    panel.search_input.setText("blink")

    qtbot.keyClick(panel.search_input, Qt.Key.Key_Escape)
    assert panel.search_input.text() == ""
    assert hidden_expanders(panel) == set()
    assert panel.plugin_list_widget.searchbar_visibility

    qtbot.keyClick(panel.search_input, Qt.Key.Key_Escape)
    assert not panel.plugin_list_widget.searchbar_visibility


def test_recording_unload_clears_and_hides_searchbar(
    panel: SettingsPanel, qapp: MockNeonPlayerApp
) -> None:
    panel.focus_search()
    panel.search_input.setText("blink")

    qapp.recording_unloaded.emit()

    assert panel.search_input.text() == ""
    assert hidden_expanders(panel) == set()
    assert not panel.plugin_list_widget.searchbar_visibility


@pytest.mark.parametrize("already_focused", [False, True])
def test_focus_search_scrolls_searchbar_into_view(
    qtbot: QtBot, panel: SettingsPanel, already_focused: bool
) -> None:
    for i in range(30):
        panel.plugin_list_widget.add_expander(f"Plugin {i}", QLabel("content"), True)
    panel.resize(400, 200)
    if already_focused:
        # Scrolling (e.g. with the mouse wheel) keeps focus in the search bar.
        panel.focus_search()
        qtbot.waitUntil(panel.search_input.hasFocus)

    top_expanders = [
        expander
        for expander in panel.plugin_list_widget.findChildren(Expander)
        if expander.title in ("Audio", "Blinks")
    ]

    def scrolled_away_from_searchbar() -> bool:
        # The search bar may be hidden, so check the expanders right below it.
        scrollbar = panel.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
        return all(e.visibleRegion().isEmpty() for e in top_expanders)

    # The scroll range grows while the expander layout settles.
    qtbot.waitUntil(scrolled_away_from_searchbar)

    panel.focus_search()

    assert not panel.search_input.visibleRegion().isEmpty()
