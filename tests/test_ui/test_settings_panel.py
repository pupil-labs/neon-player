from PySide6.QtWidgets import QGridLayout, QLabel, QLineEdit, QScrollArea
from pytestqt.qtbot import QtBot
from qt_property_widgets.widgets import BoolWidget, FlagsWidget

from pupil_labs.neon_player.settings import RecordingSettings
from pupil_labs.neon_player.ui.settings_panel import PluginManagerWidget
from tests.conftest import MockNeonPlayerApp


def _visible_labels(form: FlagsWidget) -> list[str]:
    layout = form.layout()
    assert isinstance(layout, QGridLayout)
    labels: list[str] = []
    for row in range(layout.rowCount()):
        item = layout.itemAtPosition(row, 0)
        if item is not None:
            widget = item.widget()
            if isinstance(widget, QLabel) and not widget.isHidden():
                labels.append(widget.text())
    return labels


def test_plugin_selector_scrolls_when_many_plugins_installed(
    qapp: MockNeonPlayerApp,
    qtbot: QtBot,
) -> None:
    settings = RecordingSettings()
    settings._enabled_plugins = {f"ExtraPlugin{i:02d}": False for i in range(30)}
    qapp.recording_settings = settings

    manager = PluginManagerWidget()
    qtbot.addWidget(manager)
    menu = manager._create_plugin_menu()
    qtbot.addWidget(menu)

    scroll = menu.findChild(QScrollArea, "PluginSelectorScrollArea")
    assert scroll is not None
    assert scroll.height() <= PluginManagerWidget.MAX_LIST_HEIGHT
    form = scroll.findChild(FlagsWidget)
    assert form is not None
    assert form.sizeHint().height() > scroll.height()


def test_plugin_selector_filter_and_toggle_preserves_filter(
    qapp: MockNeonPlayerApp,
    qtbot: QtBot,
) -> None:
    settings = RecordingSettings()
    settings._enabled_plugins = {
        "AlphaPlugin": False,
        "BetaPlugin": False,
        "GammaPlugin": True,
    }
    qapp.recording_settings = settings

    manager = PluginManagerWidget()
    qtbot.addWidget(manager)
    menu = manager._create_plugin_menu()
    qtbot.addWidget(menu)

    search = menu.findChild(QLineEdit, "PluginFilterInput")
    form = menu.findChild(FlagsWidget)
    assert search is not None
    assert form is not None

    search.setText("beta")
    visible = _visible_labels(form)
    assert len(visible) == 1
    assert "BetaPlugin" in visible[0]

    # Toggling a checkbox rebuilds FlagsWidget rows; the filter must stay applied.
    layout = form.layout()
    assert isinstance(layout, QGridLayout)
    toggles = [
        layout.itemAtPosition(r, 1).widget()
        for r in range(layout.rowCount())
        if layout.itemAtPosition(r, 1) is not None
        and not layout.itemAtPosition(r, 1).widget().isHidden()
    ]
    assert len(toggles) == 1
    assert isinstance(toggles[0], BoolWidget)
    toggles[0].value = True
    assert settings.enabled_plugins["BetaPlugin"] is True
    visible_after = _visible_labels(form)
    assert len(visible_after) == 1
    assert "BetaPlugin" in visible_after[0]

    # Non-matching query hides the form and shows empty state.
    search.setText("zzzz-no-match")
    assert form.isHidden()

    # Clearing query restores all rows.
    search.clear()
    assert not form.isHidden()
    assert len(_visible_labels(form)) >= 3
