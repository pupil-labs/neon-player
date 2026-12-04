import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QMenuBar
from pytestqt.qtbot import QtBot

from pupil_labs.neon_player.managers.shortcuts import (
    ShortcutEntry,
    ShortcutManager,
    menu_shortcuts,
)
from pupil_labs.neon_player.plugins import Plugin
from pupil_labs.neon_player.plugins.events import EventsPlugin


def test_menu_shortcuts_follow_registered_actions(qtbot: QtBot) -> None:
    menu = QMenuBar()
    qtbot.addWidget(menu)
    playback = menu.addMenu("&Playback")
    play = playback.addAction("&Play / Pause")
    play.setShortcut("Space")
    playback.addAction("No shortcut")
    camera_menu = playback.addMenu("External camera")
    camera = camera_menu.addAction("Next frame")
    camera.setShortcuts([QKeySequence("Shift+L"), QKeySequence("Ctrl+L")])

    groups = menu_shortcuts(menu)
    assert groups["Playback"] == {
        "Play / Pause": ShortcutEntry([QKeySequence("Space")])
    }
    assert groups["Playback / External camera"]["Next frame"] == ShortcutEntry(
        camera.shortcuts()
    )
    camera_menu.removeAction(camera)
    play.setShortcut("P")
    assert menu_shortcuts(menu) == {
        "Playback": {"Play / Pause": ShortcutEntry([QKeySequence("P")])}
    }


def test_collect_merges_menu_builtin_and_plugin_shortcuts(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    menu = QMenuBar()
    qtbot.addWidget(menu)
    menu.addMenu("&Help").addAction("&About").setShortcut("F1")
    builtin = Plugin()
    external = Plugin()
    monkeypatch.setattr(
        builtin, "get_shortcuts", lambda: {"Builtin": [Qt.Key.Key_B, "Shift+B"]}
    )
    monkeypatch.setattr(builtin, "get_label", lambda: "Help")
    monkeypatch.setattr(
        external,
        "get_shortcuts",
        lambda: {"External": "Shift+H", "Tuple": ("K", Qt.Key.Key_Up)},
    )
    monkeypatch.setattr(external, "get_label", lambda: "External camera")
    monkeypatch.setattr(
        "pupil_labs.neon_player.managers.shortcuts._is_builtin",
        lambda plugin: plugin is builtin,
    )

    groups = ShortcutManager(menu).collect_shortcuts([builtin, external])

    assert groups["Help"] == {
        "About": ShortcutEntry([QKeySequence("F1")]),
        "Keyboard shortcuts (outside text fields)": ShortcutEntry([QKeySequence("?")]),
        "Builtin": ShortcutEntry([QKeySequence(Qt.Key.Key_B), QKeySequence("Shift+B")]),
    }
    assert groups["External camera"] == {
        "External": ShortcutEntry([QKeySequence("Shift+H")], builtin=False),
        "Tuple": ShortcutEntry(
            [QKeySequence("K"), QKeySequence(Qt.Key.Key_Up)], builtin=False
        ),
    }
    assert groups["Recent recordings"]["Open selected recording"].keys == [
        QKeySequence(Qt.Key.Key_Return),
        QKeySequence(Qt.Key.Key_Enter),
    ]


def test_collect_marks_only_external_plugins_as_non_builtin(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    menu = QMenuBar()
    qtbot.addWidget(menu)
    plugin = EventsPlugin()
    monkeypatch.setattr(plugin, "get_shortcuts", lambda: {"Create event": "X"})
    manager = ShortcutManager(menu)

    entry = manager.collect_shortcuts([plugin])["Events"]["Create event"]
    assert entry.builtin

    monkeypatch.setattr(EventsPlugin, "__module__", "external_plugin")
    entry = manager.collect_shortcuts([plugin])["Events"]["Create event"]
    assert not entry.builtin


def test_collect_skips_plugins_whose_shortcuts_fail(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    menu = QMenuBar()
    qtbot.addWidget(menu)
    broken = Plugin()
    working = Plugin()

    def fail() -> dict:
        raise RuntimeError("boom")

    monkeypatch.setattr(broken, "get_shortcuts", fail)
    monkeypatch.setattr(broken, "get_label", lambda: "Broken")
    monkeypatch.setattr(working, "get_shortcuts", lambda: {"Works": "W"})
    monkeypatch.setattr(working, "get_label", lambda: "Working")

    groups = ShortcutManager(menu).collect_shortcuts([broken, working])

    assert "Broken" not in groups
    assert groups["Working"]["Works"].keys == [QKeySequence("W")]
    assert "Could not read shortcuts for Broken" in caplog.text
