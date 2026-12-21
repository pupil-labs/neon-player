from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QDialogButtonBox,
    QDoubleSpinBox,
    QGridLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QScrollArea,
    QSpinBox,
    QTableWidgetItem,
    QTextEdit,
    QWidget,
)
from pytestqt.qtbot import QtBot

from pupil_labs.neon_player.managers.shortcuts import ShortcutEntry
from pupil_labs.neon_player.plugins import Plugin
from pupil_labs.neon_player.plugins.events import EventsPlugin, EventType
from pupil_labs.neon_player.ui.main_window import MainWindow
from pupil_labs.neon_player.ui.overlays import OVERLAY_TOGGLE_SHORTCUTS
from pupil_labs.neon_player.ui.shortcuts import ShortcutsDialog
from tests.conftest import MockNeonPlayerApp


def test_overlay_shortcuts_use_standard_native_reference(qtbot: QtBot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.resize(1600, 1000)
    entries = window.shortcut_manager.collect_shortcuts([])[
        "Overlays (PiP / icons focused)"
    ]
    assert all(entry.builtin for entry in entries.values())
    keys = [entry.keys[0] for entry in entries.values()]
    assert keys == [
        *(QKeySequence(key) for key in OVERLAY_TOGGLE_SHORTCUTS.values()),
        QKeySequence(Qt.Key.Key_Shift),
    ]
    assert "hold while dragging" in list(entries)[-1]
    dialog = ShortcutsDialog({"Overlays (PiP / icons focused)": entries}, window)
    qtbot.addWidget(dialog)
    dialog.show()
    badges = dialog.findChildren(QLabel, "ShortcutKey")
    assert [badge.text() for badge in badges] == [
        key.toString(QKeySequence.NativeText) for key in keys
    ]
    assert all(badge.text() for badge in badges)
    assert all(not badge.property("plugin") for badge in badges)


def test_standard_shortcuts_fit_or_scroll_at_small_player_height(qtbot: QtBot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.resize(1600, 600)
    window.show()
    window.show_shortcuts()
    dialog = window.findChild(ShortcutsDialog)
    assert dialog is not None
    cap = round(window.height() * 0.9)
    assert dialog.height() <= cap
    scroll = dialog.findChild(QScrollArea)
    assert scroll is not None
    # Native font/control metrics decide whether this content needs scrolling.
    assert scroll.verticalScrollBar().maximum() == 0 or dialog.height() == cap


@pytest.mark.parametrize("player_height", [800, 1000])
def test_shortcut_dialog_stays_compact_when_content_fits(
    qtbot: QtBot, player_height: int
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    heights = []
    for height in (player_height, player_height + 100):
        window.resize(1600, height)
        window.show_shortcuts()
        dialog = window.findChild(ShortcutsDialog)
        assert dialog is not None
        assert dialog.height() < round(window.height() * 0.9)
        scroll = dialog.findChild(QScrollArea)
        assert scroll is not None
        assert scroll.verticalScrollBar().maximum() == 0
        heights.append(dialog.height())
        dialog.reject()
        qtbot.waitUntil(lambda: window.findChild(ShortcutsDialog) is None)
    assert heights[0] == heights[1]


@pytest.mark.parametrize("width", [720, 900])
def test_shortcut_dialog_fits_final_viewport_and_preserves_manual_resize(
    qtbot: QtBot, width: int
) -> None:
    player = QWidget()
    qtbot.addWidget(player)
    player.resize(1600, 1000)
    dialog = ShortcutsDialog(
        {
            f"Group {group}": {
                f"Action {i}: go to the next item without changing the selection": (
                    ShortcutEntry([QKeySequence("X")])
                )
                for i in range(3)
            }
            for group in range(3)
        },
        player,
    )
    qtbot.addWidget(dialog)
    initial_height = dialog.height()
    # Model screen constraints and control metrics finalized after construction.
    dialog.resize(width, initial_height)
    buttons = dialog.findChild(QDialogButtonBox)
    assert buttons is not None
    buttons.setMinimumHeight(buttons.sizeHint().height() + 11)
    dialog.show()
    qtbot.wait(10)
    scroll = dialog.findChild(QScrollArea)
    assert scroll is not None
    content = scroll.widget()
    assert content is not None
    assert initial_height < dialog.height() < round(player.height() * 0.9)
    assert scroll.verticalScrollBar().maximum() == 0
    assert scroll.viewport().height() == content.heightForWidth(
        scroll.viewport().width()
    )

    manual_height = dialog.height() + 30
    dialog.resize(dialog.width(), manual_height)
    qtbot.wait(10)
    assert dialog.height() == manual_height


@pytest.mark.parametrize("shift", [Qt.NoModifier, Qt.ShiftModifier])
def test_shortcuts_menu_and_question_mark(
    qtbot: QtBot, qapp: MockNeonPlayerApp, shift: Qt.KeyboardModifier
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    qapp.setActiveWindow(window)
    button = window.splash_widget.browse_button
    button.setFocus()
    qtbot.waitUntil(button.hasFocus)
    if not window.menuBar().isNativeMenuBar():
        assert not window.menuBar().isHidden()
    action = window.get_action("Help/Keyboard shortcuts")
    assert action.isVisible()
    assert action.isEnabled()

    qtbot.keyClick(button, Qt.Key.Key_Question, shift)
    dialog = window.findChild(ShortcutsDialog)
    assert dialog is not None
    assert dialog.isVisible()
    labels = [label.text() for label in dialog.findChildren(QLabel)]
    assert "Playback" in labels
    assert "Recent recordings" in labels
    assert "Space" in labels
    assert all(
        badge.height() >= badge.minimumSizeHint().height()
        for badge in dialog.findChildren(QLabel, "ShortcutKey")
    )
    qtbot.keyClick(dialog, Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: window.findChild(ShortcutsDialog) is None)

    window.get_action("Help/Keyboard shortcuts").trigger()
    dialog = window.findChild(ShortcutsDialog)
    assert dialog is not None
    assert dialog.isVisible()
    dialog.reject()


@pytest.mark.parametrize(
    "editor_type",
    [QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox],
)
def test_question_mark_does_not_interrupt_text_entry(
    qtbot: QtBot, qapp: MockNeonPlayerApp, editor_type: type
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    editor = editor_type()
    if isinstance(editor, QComboBox):
        editor.setEditable(True)
    window.greeting_switcher.addWidget(editor)
    window.greeting_switcher.setCurrentWidget(editor)
    window.show()
    qapp.setActiveWindow(window)
    editor.setFocus()
    qtbot.waitUntil(editor.hasFocus)

    qtbot.keyClicks(editor, "?")
    assert window.findChild(ShortcutsDialog) is None
    if isinstance(editor, QLineEdit):
        assert editor.text() == "?"
    elif isinstance(editor, (QTextEdit, QPlainTextEdit)):
        assert editor.toPlainText() == "?"
    elif isinstance(editor, QComboBox):
        assert editor.currentText() == "?"

    window.greeting_switcher.setCurrentWidget(window.splash_widget)
    button = window.splash_widget.browse_button
    button.setFocus()
    qtbot.waitUntil(button.hasFocus)
    qtbot.keyClick(button, Qt.Key.Key_Question)
    dialog = window.findChild(ShortcutsDialog)
    assert dialog is not None
    assert dialog.isVisible()
    dialog.reject()


@pytest.mark.parametrize("external", [False, True])
def test_plugin_shortcuts_refresh_on_open(
    qtbot: QtBot,
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
    external: bool,
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    plugin = EventsPlugin()
    if external:
        monkeypatch.setattr(EventsPlugin, "__module__", "external_plugin")
    event = EventType.from_name("trial.begin")
    event.shortcut = "x"
    unbound = EventType.from_name("unbound")
    plugin._event_types_by_name = {event.name: event, unbound.name: unbound}
    monkeypatch.setattr(qapp, "plugins", [plugin])
    assert Plugin.get_shortcuts(plugin) == {}
    assert plugin.get_shortcuts() == {
        "Create trial.begin (timeline focused)": [QKeySequence("x")]
    }

    def labels_on_open() -> list[str]:
        window.show_shortcuts()
        dialog = window.findChild(ShortcutsDialog)
        assert dialog is not None
        badges = dialog.findChildren(QLabel, "ShortcutKey")
        assert any(badge.property("plugin") for badge in badges) == (
            external and bool(qapp.plugins)
        )
        assert any(not badge.property("plugin") for badge in badges)
        labels = [label.text() for label in dialog.findChildren(QLabel)]
        dialog.reject()
        qtbot.waitUntil(lambda: window.findChild(ShortcutsDialog) is None)
        return labels

    assert "X" in labels_on_open()
    event.shortcut = "y"
    labels = labels_on_open()
    assert "Y" in labels
    assert "X" not in labels
    qapp.plugins.clear()
    assert "Events" not in labels_on_open()


def test_shortcut_groups_stack_without_shared_row_gaps(qtbot: QtBot) -> None:
    dialog = ShortcutsDialog(
        {
            "Tall group": {
                f"Action {i}": ShortcutEntry([QKeySequence(str(i))]) for i in range(8)
            },
            "Short group": {"One action": ShortcutEntry([QKeySequence("A")])},
            "Another group": {"Another action": ShortcutEntry([QKeySequence("B")])},
            "Stacked group": {"Stacked action": ShortcutEntry([QKeySequence("C")])},
        }
    )
    qtbot.addWidget(dialog)
    dialog.show()
    assert dialog.height() < 500
    labels = {label.text(): label for label in dialog.findChildren(QLabel)}
    short = labels["Short group"].mapTo(dialog, labels["Short group"].rect().topLeft())
    stacked = labels["Stacked group"].mapTo(
        dialog, labels["Stacked group"].rect().topLeft()
    )
    last = labels["Action 7"].mapTo(dialog, labels["Action 7"].rect().topLeft())
    assert stacked.x() == short.x()
    assert short.y() < stacked.y() < last.y()

    dialog.resize(dialog.width(), 750)
    qtbot.wait(10)
    assert labels["One action"].height() < 40


def test_plugin_colors_do_not_recolor_builtin_keys_in_shared_group(
    qtbot: QtBot,
) -> None:
    dialog = ShortcutsDialog(
        {
            "Playback": {
                "Play": ShortcutEntry([QKeySequence("Space")]),
                "Next camera frame": ShortcutEntry(
                    [QKeySequence("Shift+L")], builtin=False
                ),
            }
        },
    )
    qtbot.addWidget(dialog)
    badges = {
        badge.text(): badge for badge in dialog.findChildren(QLabel, "ShortcutKey")
    }
    assert (
        badges[
            QKeySequence("Shift+L").toString(QKeySequence.SequenceFormat.NativeText)
        ].property("plugin")
        is True
    )
    assert badges["Space"].property("plugin") is False


@pytest.mark.parametrize("player_height", [None, 800])
def test_large_shortcut_groups_remain_scrollable(
    qtbot: QtBot, player_height: int | None
) -> None:
    player = QWidget() if player_height is not None else None
    if player is not None:
        qtbot.addWidget(player)
        player.resize(1600, player_height)
    dialog = ShortcutsDialog(
        {
            "Many events": {
                f"Create event {i}": ShortcutEntry([QKeySequence("X")])
                for i in range(100)
            }
        },
        player,
    )
    expected_height = round(player.height() * 0.9) if player is not None else 600
    assert dialog.height() == expected_height
    qtbot.addWidget(dialog)
    dialog.show()
    scroll = dialog.findChild(QScrollArea)
    assert scroll is not None
    qtbot.waitUntil(lambda: scroll.verticalScrollBar().maximum() > 0)
    assert dialog.height() <= expected_height


def test_shortcut_dialog_grows_past_old_cap_only_when_content_requires_it(
    qtbot: QtBot,
) -> None:
    player = QWidget()
    qtbot.addWidget(player)
    player.resize(1600, 1000)
    dialog = ShortcutsDialog(
        {
            "Events": {
                f"Create event {i}": ShortcutEntry([QKeySequence("X")])
                for i in range(20)
            }
        },
        player,
    )
    qtbot.addWidget(dialog)
    assert 600 < dialog.height() < round(player.height() * 0.9)


def test_alternative_shortcuts_have_separate_native_right_aligned_badges(
    qtbot: QtBot,
) -> None:
    keys = [QKeySequence("/"), QKeySequence("Shift+H"), QKeySequence("Ctrl+K, Ctrl+C")]
    dialog = ShortcutsDialog(
        {"External camera": {"Alternatives": ShortcutEntry(keys, builtin=False)}},
    )
    qtbot.addWidget(dialog)
    badges = dialog.findChildren(QLabel, "ShortcutKey")
    assert [badge.text() for badge in badges] == [
        key.toString(QKeySequence.SequenceFormat.NativeText) for key in keys
    ]
    assert all(badge.property("plugin") for badge in badges)
    section = dialog.findChild(QGridLayout)
    assert section is not None
    assert section.itemAtPosition(1, 1).alignment() & Qt.AlignmentFlag.AlignRight
    assert section.itemAtPosition(1, 1).layout().count() == len(keys)


def test_legacy_plugin_strings_use_native_key_symbols(
    qtbot: QtBot, qapp: MockNeonPlayerApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    plugin = EventsPlugin()
    monkeypatch.setattr(EventsPlugin, "__module__", "external_plugin")
    monkeypatch.setattr(
        plugin, "get_shortcuts", lambda: {"Previous external camera frame": "Shift+H"}
    )
    monkeypatch.setattr(qapp, "plugins", [plugin])
    window.show_shortcuts()
    dialog = window.findChild(ShortcutsDialog)
    assert dialog is not None
    expected = QKeySequence("Shift+H").toString(QKeySequence.SequenceFormat.NativeText)
    badges = dialog.findChildren(QLabel, "ShortcutKey")
    assert [badge.text() for badge in badges if badge.property("plugin")] == [expected]
    dialog.reject()


def test_recent_navigation_shortcuts_are_separate_actions(qtbot: QtBot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    with patch("pupil_labs.neon_player.ui.main_window.ShortcutsDialog") as dialog:
        window.show_shortcuts()
    groups = dialog.call_args.args[0]
    recent = groups["Recent recordings"]
    assert recent["Move selection up"].keys == [
        QKeySequence(Qt.Key.Key_Up),
        QKeySequence("K"),
    ]
    assert recent["Move selection down"].keys == [
        QKeySequence(Qt.Key.Key_Down),
        QKeySequence("J"),
    ]
    assert recent["Search (table focused)"].keys == [QKeySequence("/")]
    assert "Move selection up / down" not in recent


def test_question_mark_opens_from_read_only_recent_table(
    qtbot: QtBot, qapp: MockNeonPlayerApp
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.greeting_switcher.setCurrentWidget(window.recent_widget)
    table = window.recent_widget.table
    table.setRowCount(1)
    window.show()
    qapp.setActiveWindow(window)
    table.setFocus()
    qtbot.waitUntil(table.hasFocus)
    qtbot.keyClick(table, Qt.Key.Key_Question)
    dialog = window.findChild(ShortcutsDialog)
    assert dialog is not None
    assert dialog.isVisible()
    dialog.reject()
    qtbot.waitUntil(lambda: window.findChild(ShortcutsDialog) is None)

    # An actual editor inside the table must still receive typed question marks.
    item = QTableWidgetItem("")
    table.setItem(0, 0, item)
    table.openPersistentEditor(item)
    editor = table.findChild(QLineEdit)
    assert editor is not None
    qapp.setActiveWindow(window)
    editor.setFocus()
    qtbot.waitUntil(editor.hasFocus)
    qtbot.keyClicks(editor, "?")
    assert editor.text() == "?"
    assert window.findChild(ShortcutsDialog) is None


def test_builtin_groups_preserve_plugin_menu_entries(qtbot: QtBot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    for group in ("Welcome", "Recent recordings"):
        window.register_action(f"{group}/Plugin action in {group}", "Ctrl+J")
    window.show_shortcuts()
    dialog = window.findChild(ShortcutsDialog)
    assert dialog is not None
    labels = [label.text() for label in dialog.findChildren(QLabel)]
    assert "Plugin action in Welcome" in labels
    assert "Plugin action in Recent recordings" in labels
    assert "Open selected recording" in labels
    dialog.reject()


def test_playback_actions_require_a_recording(qtbot: QtBot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    assert all(not action.isEnabled() for action in window.playback_actions)
    assert window.get_action("Help/Keyboard shortcuts").isEnabled()
    window.on_recording_opened()
    assert all(action.isEnabled() for action in window.playback_actions)
    window.on_recording_closed()
    assert all(not action.isEnabled() for action in window.playback_actions)


@pytest.mark.parametrize("shift", [Qt.NoModifier, Qt.ShiftModifier])
def test_question_mark_preserves_configured_timeline_event(
    qtbot: QtBot,
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
    shift: Qt.KeyboardModifier,
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(qapp, "main_window", window, raising=False)
    monkeypatch.setattr(qapp, "args", SimpleNamespace(job=None))
    plugin = EventsPlugin()
    event = EventType.from_name("trial.begin")
    event.shortcut = "?"
    plugin._event_types_by_name = {event.name: event}
    window.timeline_dock.show()
    window.show()
    qapp.setActiveWindow(window)
    timeline = window.timeline
    timeline.setFocus()
    qtbot.waitUntil(timeline.hasFocus)
    with patch.object(plugin, "_add_event") as add_event:
        qtbot.keyClick(timeline, Qt.Key.Key_Question, shift)
        add_event.assert_called_once_with(event)
    assert window.findChild(ShortcutsDialog) is None

    # Changing the binding restores ? help without reopening the recording.
    event.shortcut = "X"
    qtbot.keyClick(timeline, Qt.Key.Key_Question, shift)
    dialog = window.findChild(ShortcutsDialog)
    assert dialog is not None
    dialog.reject()
    plugin.deleteLater()
