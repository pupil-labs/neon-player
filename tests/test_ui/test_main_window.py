import logging
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QLabel, QMainWindow, QMenu
from pytestqt.qtbot import QtBot

from pupil_labs.neon_player.history import RecordingHistory
from pupil_labs.neon_player.ui.main_window import MainWindow, StatusBarLogHandler
from tests.conftest import MockNeonPlayerApp


def test_main_window_on_update_available(qtbot: QtBot) -> None:
    main_window = MainWindow()
    qtbot.addWidget(main_window)

    assert main_window.statusBar().isHidden()
    assert main_window.update_pill.isHidden()

    with qtbot.waitExposed(main_window):

        def shows_update_pill() -> None:
            assert main_window.statusBar().isVisible()
            assert main_window.update_pill.isVisible()

        main_window.show()
        main_window.on_update_available("7.0.0", "url")
        qtbot.waitUntil(shows_update_pill)


def test_main_window_dismissed_update_records_version(
    qtbot: QtBot,
    qapp: MockNeonPlayerApp,
) -> None:
    main_window = MainWindow()
    qtbot.addWidget(main_window)

    qapp.settings.last_displayed_update_version = "6.0.0"
    with qtbot.waitExposed(main_window):
        main_window.show()
        main_window.on_update_available("7.0.0", "url")

    qtbot.mouseClick(main_window.update_pill.dismiss_btn, Qt.MouseButton.LeftButton)

    assert main_window.update_pill.isHidden()
    assert qapp.settings.last_displayed_update_version == "7.0.0"


@pytest.mark.parametrize(
    ("keys", "enter"),
    [
        ((Qt.Key.Key_Down, Qt.Key.Key_Up), Qt.Key.Key_Return),
        ((Qt.Key.Key_J, Qt.Key.Key_K), Qt.Key.Key_Enter),
    ],
)
def test_recent_recordings_keyboard_navigation(
    qtbot: QtBot,
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    keys: tuple[Qt.Key, ...],
    enter: Qt.Key,
) -> None:
    paths = [tmp_path / str(i) for i in range(3)]
    for path in paths:
        path.mkdir()
    history = RecordingHistory.from_dict(
        {
            str(path): {"name": path.name, "last_opened": f"2026-01-0{i + 1}"}
            for i, path in enumerate(paths)
        }
    )
    monkeypatch.setattr(qapp, "recording_history", history)
    window = MainWindow()
    qtbot.addWidget(window)
    with qtbot.waitExposed(window):
        window.show()
    qapp.setActiveWindow(window)
    button = window.splash_widget.browse_button
    button.setFocus()
    qtbot.waitUntil(button.hasFocus)

    qtbot.keyClick(button, Qt.Key.Key_R)
    assert window.greeting_switcher.currentWidget() is window.recent_widget
    table = window.recent_widget.table
    assert table.hasFocus()
    assert table.currentRow() == 0

    down, up = keys
    for key, row in ((up, 0), (down, 1), (up, 0), (down, 1)):
        qtbot.keyClick(table, key)
        assert table.currentRow() == row

    with patch.object(qapp, "load") as load:
        qtbot.keyClick(table, enter)
    load.assert_called_once_with(paths[1])

    # R must not reset selection while browsing the list.
    qtbot.keyClick(table, Qt.Key.Key_R)
    assert table.currentRow() == 1


def test_recent_recordings_keyboard_empty_history(
    qtbot: QtBot,
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qapp, "recording_history", RecordingHistory())
    window = MainWindow()
    qtbot.addWidget(window)
    with qtbot.waitExposed(window):
        window.show()
    qapp.setActiveWindow(window)
    button = window.splash_widget.recent_button
    button.setFocus()
    qtbot.waitUntil(button.hasFocus)

    with patch.object(qapp, "load") as load:
        qtbot.keyClick(button, Qt.Key.Key_R)
        assert window.greeting_switcher.currentWidget() is window.recent_widget
        assert window.recent_widget.empty_history_label.isVisible()
        qtbot.keyClick(qapp.focusWidget(), Qt.Key.Key_Return)
    load.assert_not_called()


def test_menu_lookup_keeps_missing_and_existing_menus_distinct(qtbot: QtBot) -> None:
    window = MainWindow.__new__(MainWindow)
    QMainWindow.__init__(window)
    qtbot.addWidget(window)
    assert window.get_menu("Timeline", auto_create=False) is None
    menu = window.get_menu("Timeline")
    assert isinstance(menu, QMenu)
    assert window.get_menu("Timeline", auto_create=False) is menu


def test_status_log_handler_removed_when_label_is_destroyed(qtbot: QtBot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    handler = window.log_status_handler
    root_logger = logging.getLogger()
    assert handler in root_logger.handlers

    window.status_label.deleteLater()
    qtbot.waitUntil(lambda: handler not in root_logger.handlers)
    root_logger.warning("Logging remains usable after status label destruction")


def test_status_log_handler_updates_on_main_thread(qtbot: QtBot) -> None:
    label = QLabel()
    qtbot.addWidget(label)
    handler = StatusBarLogHandler(label)
    update_threads: list[QThread] = []
    process_record = handler.process_record

    def capture_update(record: logging.LogRecord) -> None:
        update_threads.append(QThread.currentThread())
        process_record(record)

    handler._dispatcher.process_record = capture_update
    try:
        record = logging.makeLogRecord({"msg": "worker status", "levelname": "INFO"})
        worker = threading.Thread(
            target=handler.handle,
            args=(record,),
        )
        worker.start()
        worker.join(timeout=1)
        assert not worker.is_alive()
        assert update_threads == []
        qtbot.waitUntil(lambda: label.text() == "worker status")
        assert update_threads == [label.thread()]

        handler.handle(logging.makeLogRecord({"msg": "pending", "levelname": "INFO"}))
        handler.close()
        with patch.object(label, "setText") as set_text:
            qtbot.wait(10)
        set_text.assert_not_called()
    finally:
        handler.close()


def test_recording_tools_require_a_recording(qtbot: QtBot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    actions = [
        window.get_action("Tools/Reset docks"),
        window.get_action("Timeline/Reset view"),
        window.get_action("Tools/Browse recording folder"),
        window.get_action("Tools/Browse recording settings and cache folder"),
    ]
    assert all(not action.isEnabled() for action in actions)
    window.on_recording_opened()
    assert all(action.isEnabled() for action in actions)
    window.on_recording_closed()
    assert all(not action.isEnabled() for action in actions)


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


def test_toggle_sidebar_action_and_shortcut(qtbot: QtBot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    action = window.get_action("&Tools/Toggle &sidebar")
    assert action.shortcut() == QKeySequence("Ctrl+S")
    assert not action.isEnabled()

    shortcuts = window.shortcut_manager.collect_shortcuts([])
    assert shortcuts["Tools"]["Toggle sidebar"].keys == [QKeySequence("Ctrl+S")]

    window.show()
    window.settings_dock.show()
    window.toggle_sidebar()
    assert window.settings_dock.isHidden()
    window.toggle_sidebar()
    assert not window.settings_dock.isHidden()


def test_search_sidebar_action_and_escape_behavior(qtbot: QtBot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    action = window.get_action("&Tools/Search &sidebar")
    assert action.shortcut() == QKeySequence("Ctrl+F")
    assert not action.isEnabled()

    shortcuts = window.shortcut_manager.collect_shortcuts([])
    assert shortcuts["Tools"]["Search sidebar"].keys == [QKeySequence("Ctrl+F")]

    window.show()
    window.settings_dock.hide()
    window.settings_panel.plugin_list_widget.add_expander(
        "Audio", QLabel("audio"), True
    )
    window.settings_panel.plugin_list_widget.add_expander(
        "Blinks", QLabel("blinks"), True
    )

    window.focus_sidebar_search()
    assert not window.settings_dock.isHidden()
    assert window.settings_panel.plugin_list_widget.searchbar_visibility

    search = window.settings_panel.plugin_list_widget.search_widget
    search.setText("blink")
    qtbot.keyClick(search, Qt.Key.Key_Escape)
    assert search.text() == ""
    assert window.settings_panel.plugin_list_widget.searchbar_visibility

    qtbot.keyClick(search, Qt.Key.Key_Escape)
    assert not window.settings_panel.plugin_list_widget.searchbar_visibility
