from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from PySide6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QIcon,
    QMouseEvent,
    QMoveEvent,
    QPainter,
    QPaintEvent,
    QPixmap,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizeGrip,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from qt_property_widgets.widgets import PropertyForm

from pupil_labs import neon_player
from pupil_labs.neon_player import Plugin
from pupil_labs.neon_player.ui.timeline_dock_tooltips import (
    TimelineBarSeriesHover,
    TimelineTooltipContext,
    TimelineTooltipWidget,
)
from pupil_labs.neon_player.ui.video_render_widget import VideoRenderWidget

if TYPE_CHECKING:
    from pupil_labs.neon_player.plugins.surface_tracking.tracked_surface import (
        TrackedSurface,
    )


def marker_visibility_tooltip(context: TimelineTooltipContext) -> str:
    if len(context.series) != 1 or not isinstance(
        context.series[0], TimelineBarSeriesHover
    ):
        return ""

    entry = context.series[0]
    if entry.value is None:
        return ""

    marker_count = int(entry.value)
    suffix = "s" if marker_count > 1 else ""
    return f"{marker_count} detected marker{suffix}"


class SurfaceTimelineTooltip(TimelineTooltipWidget):
    """Static key for the event colors used in Surface Tracking timelines."""

    ENTRIES = (
        ("#3273FF", "Surface localized"),
        ("#73F7FF", "Gaze on surface"),
    )

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        for color, text in self.ENTRIES:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            swatch = QLabel(self)
            swatch.setObjectName("surfaceTimelineTooltipSwatch")
            swatch.setFixedSize(14, 14)
            swatch.setStyleSheet(f"background-color: {color}; border-radius: 3px;")
            label = QLabel(text, self)
            row.addWidget(swatch)
            row.addWidget(label)
            layout.addLayout(row)

    def update_tooltip(self, context: TimelineTooltipContext) -> None:
        """Static legend; hover context is unused."""


class MarkerEditWidget(QPushButton):
    def __init__(self, marker_uid: str) -> None:
        super().__init__()
        self.setCheckable(True)
        self.marker_uid = marker_uid
        self.surface: TrackedSurface | None = None

        icon = QIcon()
        icon.addPixmap(
            QPixmap(neon_player.asset_path("add.svg")),
            QIcon.Mode.Normal,
            QIcon.State.Off,
        )
        icon.addPixmap(
            QPixmap(neon_player.asset_path("remove.svg")),
            QIcon.Mode.Normal,
            QIcon.State.On,
        )
        self.setIcon(icon)
        self.setIconSize(QSize(24, 24))

        self.setStyleSheet("""
            QPushButton {
                border: none;
                background: transparent;
                padding: 0px;
            }
        """)

        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self.clicked.connect(self.on_clicked)

    def set_surface(self, surface: "TrackedSurface") -> None:
        self.surface = surface
        tracker_surface = surface.tracker_surface
        self.setChecked(
            tracker_surface is not None
            and int(self.marker_uid) in tracker_surface.markers
        )
        self._update_tooltip(self.isChecked())

    def _update_tooltip(self, checked: bool) -> None:
        surface = self.surface
        surface_name = surface.name if surface is not None else ""
        surface_name = surface_name or "Unnamed surface"
        if checked:
            self.setToolTip(f"Remove Marker ID {self.marker_uid} from {surface_name}")
        else:
            self.setToolTip(f"Add Marker ID {self.marker_uid} to {surface_name}")

    def on_clicked(self) -> None:
        surface = self.surface
        assert surface is not None, "Surface must be set before editing a marker"
        if self.isChecked():
            surface.add_marker(self.marker_uid)
        else:
            surface.remove_marker(self.marker_uid)


class SurfaceHandle(QWidget):
    position_changed = Signal(QPointF)

    def __init__(self, surface: "TrackedSurface", corner_id: tuple[int, int]) -> None:
        super().__init__()
        self.surface = surface
        self.corner_id = corner_id
        self.moved = False
        self.position_changed_debounce_timer = QTimer()
        self.position_changed_debounce_timer.setInterval(1000)
        self.position_changed_debounce_timer.setSingleShot(True)
        self.position_changed_debounce_timer.timeout.connect(self.emit_new_position)

        self.new_pos: QPointF | None = None
        self.scene_pos = np.array([0.0, 0.0])
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self.starting_angles = {
            (0, 0): 0,
            (1, 0): 270,
            (1, 1): 180,
            (0, 1): 90,
        }

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        pen = painter.pen()
        pen.setColor("#039be5")
        pen.setWidth(3)
        painter.setPen(pen)
        painter.setBrush("#fff")
        painter.drawEllipse(3, 3, self.width() - 4, self.height() - 4)
        painter.end()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.moved = True
            pos = self.mapToParent(event.pos())
            parent = self.parentWidget()
            assert isinstance(parent, VideoRenderWidget), (
                "Surface handle requires a video widget parent"
            )
            self.new_pos = parent.map_point(pos)
            parent.set_child_scaled_center(self, self.new_pos.x(), self.new_pos.y())
            self.setCursor(Qt.CursorShape.BlankCursor)

        neon_player.instance().main_window.video_widget.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if not (event.buttons() & Qt.MouseButton.LeftButton) and self.moved:
            self.position_changed_debounce_timer.start()
            self.setCursor(Qt.CursorShape.PointingHandCursor)

        self.moved = False

    def set_scene_pos(self, scene_pos: npt.NDArray[np.float64]) -> None:
        self.scene_pos = scene_pos
        parent = self.parentWidget()
        assert isinstance(parent, VideoRenderWidget), (
            "Surface handle requires a video widget parent"
        )
        parent.set_child_scaled_center(self, *scene_pos)
        self.show()

    def emit_new_position(self) -> None:
        assert self.new_pos is not None, "New position must be set before emitting it"
        self.position_changed.emit(self.new_pos)


class SurfaceViewWidget(QWidget):
    def __init__(
        self,
        surface: "TrackedSurface",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setMinimumSize(80, 60)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.surface = surface
        self.surface.changed.connect(self.refit_rect)
        self.surface.surface_location_changed.connect(self.update)
        neon_player.instance().position_changed.connect(self.update)
        for name in ("GazeDataPlugin", "ExternalCameraPlugin"):
            plugin = Plugin.get_instance_by_name(name)
            if plugin is not None:
                plugin.changed.connect(self.update)

        self.tracker_plugin = surface.tracker_plugin

    def refit_rect(self) -> None:
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        width, height = self.surface.preview_options.render_size
        if (
            width <= 0
            or height <= 0
            or self.tracker_plugin.is_time_gray()
            or self.surface.location is None
        ):
            painter.fillRect(self.rect(), Qt.GlobalColor.gray)
        else:
            painter.fillRect(self.rect(), Qt.GlobalColor.black)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            scale = min(self.width() / width, self.height() / height)
            painter.translate(
                (self.width() - width * scale) / 2,
                (self.height() - height * scale) / 2,
            )
            painter.scale(scale, scale)
            self.surface.render(painter, neon_player.instance().current_ts)
        painter.end()


class SurfacePipWidget(SurfaceViewWidget):
    """A movable, resizable surface preview above the scene video."""

    def __init__(self, surface: "TrackedSurface", parent: QWidget) -> None:
        super().__init__(surface, parent)
        self._restoring_geometry = True
        self._restored_geometry = QRect()
        self.setWindowFlags(Qt.WindowType.SubWindow)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet("background: transparent;")
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self._drag_offset: QPoint | None = None
        self.grip = QSizeGrip(self)
        self.grip.setFixedSize(16, 16)
        parent.installEventFilter(self)
        self._restoring_geometry = False
        self.restore_geometry()

    def _scene_rect(self) -> QRect:
        parent = self.parentWidget()
        if parent is None:
            return QRect()
        recording = neon_player.instance().recording
        if isinstance(parent, VideoRenderWidget) and recording is not None:
            width, height = recording.scene.width, recording.scene.height
            if width and height:
                scale = min(parent.width() / width, parent.height() / height)
                return QRect(
                    int((parent.width() - width * scale) / 2),
                    int((parent.height() - height * scale) / 2),
                    round(width * scale),
                    round(height * scale),
                )
        return parent.rect()

    def restore_geometry(self) -> None:
        scene = self._scene_rect()
        if scene.isEmpty():
            return
        self._restoring_geometry = True
        try:
            x, y, width, height = self.surface.pip_geometry
            pixel_width = max(1, round(width * scene.width()))
            pixel_height = max(1, round(height * scene.height()))
            self.setMinimumSize(min(80, pixel_width), min(60, pixel_height))
            self.setGeometry(
                scene.x() + round(x * scene.width()),
                scene.y() + round(y * scene.height()),
                pixel_width,
                pixel_height,
            )
            self._keep_in_bounds()
            self._restored_geometry = self.geometry()
        finally:
            self._restoring_geometry = False

    def _save_geometry(self) -> None:
        scene = self._scene_rect()
        if self._restoring_geometry or scene.isEmpty():
            return
        # Showing a restored widget can emit deferred move/resize events.
        if self.geometry() == self._restored_geometry:
            return
        self.surface.pip_geometry = (
            (self.x() - scene.x()) / scene.width(),
            (self.y() - scene.y()) / scene.height(),
            self.width() / scene.width(),
            self.height() / scene.height(),
        )

    def _keep_in_bounds(self) -> None:
        scene = self._scene_rect()
        if scene.isEmpty():
            return
        restoring = self._restoring_geometry
        self._restoring_geometry = True
        try:
            self.resize(
                min(self.width(), scene.width()), min(self.height(), scene.height())
            )
            self.move(
                max(scene.x(), min(self.x(), scene.x() + scene.width() - self.width())),
                max(
                    scene.y(), min(self.y(), scene.y() + scene.height() - self.height())
                ),
            )
        finally:
            self._restoring_geometry = restoring

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        try:
            if not self.tracker_plugin.is_time_gray():
                self.surface.render_pip(
                    painter, QRectF(self.rect()), neon_player.instance().current_ts
                )
        finally:
            painter.end()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self.restore_geometry()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.grip.move(
            self.width() - self.grip.width(), self.height() - self.grip.height()
        )
        if not self._restoring_geometry:
            self._keep_in_bounds()
            self._save_geometry()

    def moveEvent(self, event: QMoveEvent) -> None:
        super().moveEvent(event)
        if not self._restoring_geometry:
            self._keep_in_bounds()
            self._save_geometry()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.position().toPoint()
            self.raise_()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (
            self._drag_offset is not None
            and event.buttons() & Qt.MouseButton.LeftButton
        ):
            self.move(self.pos() + event.position().toPoint() - self._drag_offset)
            self._keep_in_bounds()
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_offset = None
        event.accept()


class SurfaceViewWindow(QSplitter):
    def __init__(self, surface: "TrackedSurface") -> None:
        super().__init__()

        self.view_widget = SurfaceViewWidget(surface)
        self.view_widget.setMinimumWidth(400)
        self.addWidget(self.view_widget)

        self.options_widget = PropertyForm(surface.preview_options)
        options_layout = self.options_widget.layout()
        assert options_layout is not None, "Surface view options must have a layout"
        options_layout.setContentsMargins(5, 5, 5, 5)
        self.options_container = QWidget()
        self.options_container_layout = QVBoxLayout()
        self.options_container.setLayout(self.options_container_layout)
        self.options_container_layout.addWidget(self.options_widget)
        self.options_container_layout.addStretch()

        self.addWidget(self.options_container)
