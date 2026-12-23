from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PySide6.QtCore import QSize
from PySide6.QtGui import QGuiApplication, QPaintEvent
from PySide6.QtWidgets import QWidget
from pytestqt.qtbot import QtBot

from pupil_labs.neon_player.ui.video_render_widget import ScalingWidget
from tests.conftest import MockNeonPlayerApp


def test_scaling_widget_adjust_size_fits_and_schedules_update(
    qtbot: QtBot,
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    widget = ScalingWidget(None)
    qtbot.addWidget(widget)
    widget.source_size = QSize(1600, 1200)
    monkeypatch.setattr(qapp, "recording", SimpleNamespace())

    with (
        patch.object(widget, "repaint") as repaint_mock,
        patch.object(widget, "update") as update_mock,
    ):
        widget.resize(1200, 600)
        widget.adjust_size()

    repaint_mock.assert_not_called()
    update_mock.assert_called()
    # Aspect ratio 4:3 inside 1200x600 -> height-bound scale = 0.5, centered x offset.
    assert widget.scale == pytest.approx(0.5)
    assert widget.offset.x() == pytest.approx(200.0)
    assert widget.offset.y() == pytest.approx(0.0)


class PaintRecordingWidget(ScalingWidget):
    def __init__(self) -> None:
        super().__init__(None)
        self.painted: list[tuple[float, float, float]] = []

    def paintEvent(self, event: QPaintEvent) -> None:
        self.painted.append((self.scale, self.offset.x(), self.offset.y()))
        super().paintEvent(event)


def test_scaling_widget_resize_paints_once_with_new_fit(
    qtbot: QtBot, qapp: MockNeonPlayerApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qapp, "recording", SimpleNamespace())
    # Mirror the app: the video widget is a child resized by its container.
    container = QWidget()
    qtbot.addWidget(container)
    container.resize(1600, 800)
    widget = PaintRecordingWidget()
    widget.setParent(container)
    widget.source_size = QSize(1600, 1200)
    widget.resize(800, 600)
    container.show()
    qtbot.waitExposed(container)
    qtbot.wait(50)
    widget.painted.clear()

    widget.resize(1200, 600)
    qtbot.wait(50)

    if QGuiApplication.platformName() == "offscreen":
        # The offscreen platform may skip GL paints; any paint must use the new fit.
        assert len(widget.painted) <= 1
    else:
        assert len(widget.painted) == 1
    for scale, x, y in widget.painted:
        assert scale == pytest.approx(0.5)
        assert x == pytest.approx(200.0)
        assert y == pytest.approx(0.0)
