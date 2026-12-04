from unittest.mock import patch

from PySide6.QtCore import QObject, QSize
from PySide6.QtGui import QResizeEvent
from pytestqt.qtbot import QtBot

from pupil_labs.neon_player.ui.video_render_widget import ScalingWidget


def test_scene_resize_ignores_non_widget_children(qtbot: QtBot) -> None:
    widget = ScalingWidget(None)
    qtbot.addWidget(widget)
    animation = QObject(widget)
    with (
        patch.object(widget, "adjust_size"),
        patch.object(widget, "update_child_position") as update_position,
    ):
        widget.resizeEvent(QResizeEvent(QSize(640, 480), QSize(320, 240)))
    update_position.assert_called_once_with(widget.fps_label)
    assert animation in widget.children()
