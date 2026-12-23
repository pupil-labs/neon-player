from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PySide6.QtCore import QSize
from pytestqt.qtbot import QtBot

from pupil_labs.neon_player.ui.video_render_widget import ScalingWidget
from tests.conftest import MockNeonPlayerApp


def test_scaling_widget_preserves_aspect_ratio_and_defers_repaint_on_resize(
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
