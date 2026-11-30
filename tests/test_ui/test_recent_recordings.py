from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtCore import Qt
from pytestqt.qtbot import QtBot

from pupil_labs.neon_player.history import RecordingHistory
from pupil_labs.neon_player.ui.main_window import MainWindow
from tests.conftest import MockNeonPlayerApp


@pytest.fixture
def recent_window(
    qtbot: QtBot,
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> MainWindow:
    recordings = {}
    for i, (name, wearer) in enumerate(
        (("Forest walk", "Alice"), ("Studio", "Bob"), ("Forest ride", "Carol"))
    ):
        path = tmp_path / f"folder-{i}"
        path.mkdir()
        recordings[str(path)] = {
            "name": name,
            "wearer": wearer,
            "last_opened": f"2026-01-0{3 - i}",
        }
    monkeypatch.setattr(
        qapp, "recording_history", RecordingHistory.from_dict(recordings)
    )
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    window.activateWindow()
    window.on_show_recent_action()
    qtbot.waitUntil(window.isActiveWindow)
    return window


@pytest.mark.parametrize(
    ("query", "rows"),
    [
        (" sTuDio ", [1]),
        ("bOB", [1]),
        ("/FOLDER-1", [1]),
        ("forest", [0, 2]),
        ("2026-01", []),
        ("no match", []),
    ],
    ids=["recording-name", "wearer", "path", "multiple", "exclude-dates", "none"],
)
def test_recent_search_fields(
    qtbot: QtBot, recent_window: MainWindow, query: str, rows: list[int]
) -> None:
    recent = recent_window.recent_widget
    qtbot.keyClick(recent.table, Qt.Key.Key_Slash)
    assert recent.search_input.hasFocus()
    assert recent.search_input.text() == ""
    qtbot.keyClicks(recent.search_input, query)
    assert recent.search_input.text() == query
    assert [
        row
        for row in range(recent.table.rowCount())
        if not recent.table.isRowHidden(row)
    ] == rows
    assert recent.table.currentRow() == (rows[0] if rows else -1)


def test_recent_search_navigation_and_clear(
    qtbot: QtBot, qapp: MockNeonPlayerApp, recent_window: MainWindow, tmp_path: Path
) -> None:
    recent = recent_window.recent_widget
    qtbot.keyClick(recent.table, Qt.Key.Key_Slash)
    qtbot.keyClicks(recent.search_input, "forest")
    qtbot.keyClick(recent.search_input, Qt.Key.Key_Return)
    assert recent.table.hasFocus()
    qtbot.keyClick(recent.table, Qt.Key.Key_J)
    assert recent.table.currentRow() == 2
    with patch.object(qapp, "load") as load:
        qtbot.keyClick(recent.table, Qt.Key.Key_Return)
    load.assert_called_once_with(tmp_path / "folder-2")

    qtbot.keyClick(recent.table, Qt.Key.Key_Slash)
    assert recent.search_input.selectedText() == "forest"
    qtbot.keyClicks(recent.search_input, "absent")
    with patch.object(qapp, "load") as load:
        qtbot.keyClick(recent.search_input, Qt.Key.Key_Return)
        qtbot.keyClick(recent.table, Qt.Key.Key_Down)
        qtbot.keyClick(recent.table, Qt.Key.Key_Return)
    load.assert_not_called()

    qtbot.keyClick(recent.table, Qt.Key.Key_Escape)
    assert recent.search_input.text() == ""
    assert recent.table.hasFocus()
    assert all(not recent.table.isRowHidden(row) for row in range(3))
    assert recent.table.currentRow() == 0
    qtbot.keyClick(recent.table, Qt.Key.Key_Slash)
    qtbot.keyClicks(recent.search_input, "Bob")
    qtbot.keyClick(recent.search_input, Qt.Key.Key_Escape)
    assert recent.search_input.text() == ""
    assert recent.table.hasFocus()


def test_recent_search_survives_refresh_and_sort(recent_window: MainWindow) -> None:
    recent = recent_window.recent_widget
    recent.search_input.setText("Bob")
    recent_window.on_show_splash_action()
    recent_window.on_show_recent_action()
    assert recent.table.currentRow() == 1
    assert recent.table.isRowHidden(0)
    recent.table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
    visible_names = [
        recent.table.item(row, 0).text()
        for row in range(recent.table.rowCount())
        if not recent.table.isRowHidden(row)
    ]
    assert visible_names == ["Studio"]
    assert recent.table.item(recent.table.currentRow(), 0).text() == "Studio"


def test_recent_search_empty_history(
    qtbot: QtBot, qapp: MockNeonPlayerApp, recent_window: MainWindow
) -> None:
    recent = recent_window.recent_widget
    qapp.recording_history.recent_recordings.clear()
    recent.update_recent_recordings()
    recent.search_input.setText("anything")
    assert recent.empty_history_label.isVisible()
    with patch.object(qapp, "load") as load:
        qtbot.keyClick(recent.search_input, Qt.Key.Key_Return)
    load.assert_not_called()
