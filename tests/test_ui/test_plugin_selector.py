from collections.abc import Callable

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QListWidget, QWidget
from pytestqt.qtbot import QtBot
from qt_property_widgets.widgets import FlagsWidget, PropertyWidget

from pupil_labs.neon_player.plugins.gaze import GazeDataPlugin
from pupil_labs.neon_player.settings import RecordingSettings
from pupil_labs.neon_player.ui.plugin_selector import (
    PluginSelectorMenu,
    PluginSelectorWidget,
)
from tests.conftest import MockNeonPlayerApp

OpenMenu = Callable[[dict[str, bool]], tuple[RecordingSettings, PluginSelectorMenu]]


@pytest.fixture
def open_menu(
    qapp: MockNeonPlayerApp, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> OpenMenu:
    # qtbot.addWidget holds only a weak reference; the closure keeps the menu's
    # parent alive for the test's duration.
    anchors: list[QWidget] = []

    def _open(
        enabled_plugins: dict[str, bool],
    ) -> tuple[RecordingSettings, PluginSelectorMenu]:
        settings = RecordingSettings()
        settings._enabled_plugins = enabled_plugins
        monkeypatch.setattr(qapp, "recording_settings", settings)

        anchor = QWidget()
        qtbot.addWidget(anchor)
        anchors.append(anchor)
        return settings, PluginSelectorMenu(anchor)

    return _open


def _visible_keys(list_widget: QListWidget) -> list[str]:
    return [
        str(list_widget.item(i).data(Qt.ItemDataRole.UserRole))
        for i in range(list_widget.count())
        if not list_widget.item(i).isHidden()
    ]


def test_plugin_selector_scrolls_when_many_plugins_installed(
    open_menu: OpenMenu,
) -> None:
    _, menu = open_menu({f"ExtraPlugin{i:02d}": False for i in range(30)})

    list_widget = menu.selector.list_widget
    assert list_widget.height() <= PluginSelectorWidget.MAX_LIST_HEIGHT
    assert list_widget.count() >= 30


def test_plugin_selector_size_hint_covers_its_content(open_menu: OpenMenu) -> None:
    _, menu = open_menu({"AlphaPlugin": False, "BetaPlugin": True})

    assert menu.selector.sizeHint().height() >= menu.selector.list_widget.height()
    assert menu.sizeHint().width() >= menu.selector.list_widget.minimumWidth()


def test_plugin_selector_selects_first_row_on_open(
    open_menu: OpenMenu,
    qtbot: QtBot,
) -> None:
    settings, menu = open_menu({"AlphaPlugin": False, "BetaPlugin": False})
    first_key = _visible_keys(menu.selector.list_widget)[0]

    qtbot.keyClick(menu.selector.search_input, Qt.Key.Key_Return)

    assert settings.enabled_plugins[first_key] is True


def test_plugin_selector_toggle_updates_recording_settings(
    open_menu: OpenMenu,
    qtbot: QtBot,
) -> None:
    settings, menu = open_menu({"AlphaPlugin": False})
    menu.selector.search_input.setText("AlphaPlugin")

    with qtbot.waitSignal(settings.changed, timeout=1000):
        qtbot.keyClick(menu.selector.search_input, Qt.Key.Key_Return)

    assert settings.enabled_plugins["AlphaPlugin"] is True
    assert menu.selector.value is not settings.enabled_plugins


def test_plugin_selector_filter_keyboard_and_click_toggle(
    open_menu: OpenMenu,
    qtbot: QtBot,
) -> None:
    settings, menu = open_menu(
        {"AlphaPlugin": False, "BetaPlugin": False, "GammaPlugin": True}
    )
    search = menu.selector.search_input
    list_widget = menu.selector.list_widget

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


def test_plugin_selector_escape_on_empty_filter_closes_menu(
    open_menu: OpenMenu,
    qtbot: QtBot,
) -> None:
    _, menu = open_menu({"AlphaPlugin": False})
    anchor = menu.parentWidget()
    assert anchor is not None
    menu.popup(anchor.mapToGlobal(anchor.rect().center()))
    qtbot.waitUntil(menu.isVisible)
    hides: list[bool] = []
    menu.aboutToHide.connect(lambda: hides.append(True))

    # Check synchronously: an offscreen popup may also close itself once an
    # event loop spins, which would mask a missing close.
    qtbot.keyClick(menu.selector.search_input, Qt.Key.Key_Escape)

    assert hides == [True]


def test_plugin_selector_value_reset_rebuilds_rows_and_legend(
    open_menu: OpenMenu,
) -> None:
    _, menu = open_menu({"AlphaPlugin": False, "MissingDemo": False})
    selector = menu.selector

    selector.value = {"AlphaPlugin": True, "MissingDemo": False, "OtherMissing": True}

    assert selector.list_widget.count() == 3
    assert len(selector.findChildren(QLabel, "PluginKindSwatch")) == 1
    assert selector.list_widget.currentRow() == 0
    row_height = PluginSelectorWidget.ROW_HEIGHT
    assert selector.list_widget.height() == 3 * (row_height + 2) + 4


def test_plugin_selector_distinguishes_builtin_external_and_missing_plugins(
    open_menu: OpenMenu,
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
    _, menu = open_menu(
        {
            GazeDataPlugin.__name__: True,
            _ExternalDemoPlugin.__name__: False,
            "MissingDemoPlugin": False,
        }
    )

    list_widget = menu.selector.list_widget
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


def test_plugin_selector_is_not_default_widget_for_flag_dicts() -> None:
    # Defining PluginSelectorWidget registers it for its `value` type, so other
    # dict[str, bool] properties (eye state, XDF) must keep the checkbox widget.
    widget_class = PropertyWidget.get_widget_class_from_value_class(dict[str, bool])

    assert widget_class is FlagsWidget
