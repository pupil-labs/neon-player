import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QLineEdit, QListWidget
from pytestqt.qtbot import QtBot

from pupil_labs.neon_player.plugins.gaze import GazeDataPlugin
from pupil_labs.neon_player.settings import RecordingSettings
from pupil_labs.neon_player.ui.main_window import MainWindow
from pupil_labs.neon_player.ui.settings_panel import PluginManagerWidget
from tests.conftest import MockNeonPlayerApp


def _visible_keys(list_widget: QListWidget) -> list[str]:
    return [
        str(list_widget.item(i).data(Qt.ItemDataRole.UserRole))
        for i in range(list_widget.count())
        if not list_widget.item(i).isHidden()
    ]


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

    list_widget = menu.findChild(QListWidget, "PluginSelectorList")
    assert list_widget is not None
    assert list_widget.height() <= PluginManagerWidget.MAX_LIST_HEIGHT
    assert list_widget.count() >= 30


def test_plugin_selector_filter_keyboard_and_click_toggle(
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

    search = menu.findChild(QLineEdit, "PluginFilterInput")
    list_widget = menu.findChild(QListWidget, "PluginSelectorList")
    assert search is not None
    assert list_widget is not None

    # Filter selects first visible match automatically; Enter toggles it.
    search.setText("beta")
    assert _visible_keys(list_widget) == ["BetaPlugin"]
    qtbot.keyClick(search, Qt.Key.Key_Return)
    assert settings.enabled_plugins["BetaPlugin"] is True
    assert _visible_keys(list_widget) == ["BetaPlugin"]

    # Escape clears active filter instead of closing immediately.
    qtbot.keyClick(search, Qt.Key.Key_Escape)
    assert search.text() == ""
    assert len(_visible_keys(list_widget)) >= 3

    # Down arrow navigates visible rows and Enter toggles the newly selected row.
    first_key = str(list_widget.currentItem().data(Qt.ItemDataRole.UserRole))
    qtbot.keyClick(search, Qt.Key.Key_Down)
    second_item = list_widget.currentItem()
    second_key = str(second_item.data(Qt.ItemDataRole.UserRole))
    assert second_key != first_key
    before = settings.enabled_plugins[second_key]
    qtbot.keyClick(search, Qt.Key.Key_Return)
    assert settings.enabled_plugins[second_key] is (not before)

    # Clicking an item toggles it as well.
    list_widget.itemClicked.emit(second_item)
    assert settings.enabled_plugins[second_key] is before

    # Non-matching query hides the list.
    search.setText("zzzz-no-match")
    assert list_widget.isHidden()


def test_plugin_selector_distinguishes_builtin_external_and_missing_plugins(
    qapp: MockNeonPlayerApp,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ExternalDemoPlugin(GazeDataPlugin):
        label = "External Demo"

    _ExternalDemoPlugin.__module__ = "external_demo_plugin"
    monkeypatch.setattr(
        GazeDataPlugin,
        "known_classes",
        [*GazeDataPlugin.known_classes, _ExternalDemoPlugin],
    )
    settings = RecordingSettings()
    settings._enabled_plugins = {
        GazeDataPlugin.__name__: True,
        _ExternalDemoPlugin.__name__: False,
        "MissingDemoPlugin": False,
    }
    qapp.recording_settings = settings

    manager = PluginManagerWidget()
    qtbot.addWidget(manager)
    menu = manager._create_plugin_menu()

    list_widget = menu.findChild(QListWidget, "PluginSelectorList")
    assert list_widget is not None
    rows = {
        str(list_widget.item(i).data(Qt.ItemDataRole.UserRole)): list_widget.item(i)
        for i in range(list_widget.count())
    }
    assert (
        list_widget.itemWidget(rows[GazeDataPlugin.__name__]).property("pluginKind")
        == "builtin"
    )
    assert (
        list_widget.itemWidget(rows[_ExternalDemoPlugin.__name__]).property(
            "pluginKind"
        )
        == "external"
    )
    assert (
        list_widget.itemWidget(rows["MissingDemoPlugin"]).property("pluginKind")
        == "missing"
    )


def test_plugin_selector_shortcut_registered_in_tools_menu(
    qtbot: QtBot,
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    action = window.get_action("&Tools/&Plugins")
    assert action.shortcut() == QKeySequence("Ctrl+P")
    assert not action.isEnabled()

    shortcuts = window.shortcut_manager.collect_shortcuts([])
    assert shortcuts["Tools"]["Plugins"].keys == [QKeySequence("Ctrl+P")]
