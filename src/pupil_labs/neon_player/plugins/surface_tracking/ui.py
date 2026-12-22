import contextlib
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from PySide6.QtCore import (
    QPointF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QIcon,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPixmap,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from qt_property_widgets.expander import Expander
from qt_property_widgets.utilities import asset_path as qpw_asset_path
from qt_property_widgets.widgets import PropertyForm

from pupil_labs import neon_player
from pupil_labs.neon_player import Plugin
from pupil_labs.neon_player.overlays import Overlay
from pupil_labs.neon_player.ui.overlays import (
    OverlayControls,
    OverlayView,
)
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


class SurfaceViewSettings(Expander):
    """Unindented view-options disclosure with checked meaning expanded."""

    def __init__(
        self, *, title: str, content_widget: QWidget, expanded: bool = False
    ) -> None:
        super().__init__(title=title, content_widget=content_widget, expanded=expanded)
        self.expander_button.setIconSize(QSize(12, 12))
        self.controls_layout.setContentsMargins(0, 0, 0, 0)
        self.controls_layout.setSpacing(4)
        content_widget.setContentsMargins(0, 0, 0, 0)
        content_layout = content_widget.layout()
        if content_layout is not None:
            margins = content_layout.contentsMargins()
            content_layout.setContentsMargins(0, margins.top(), 0, margins.bottom())
        layout = self.layout()
        assert layout is not None
        layout.setContentsMargins(0, 0, 0, 0)
        self.expanded = expanded

    @property
    def expanded(self) -> bool:
        return self.expander_button.isChecked()

    @expanded.setter
    def expanded(self, value: bool) -> None:
        self.expander_button.setChecked(value)
        icon_name = "arrow-down.svg" if value else "arrow-right.svg"
        self.expander_button.setIcon(QIcon(str(qpw_asset_path(icon_name))))
        if self.content_widget is not None:
            self.content_widget.setVisible(value)
        self.setProperty("expanded", value)
        self.expanded_changed.emit(value)

    def on_expand_toggled(self) -> None:
        self.expanded = self.expander_button.isChecked()


class SurfaceOverlayControls(OverlayControls):
    """One display selector with collapsible content settings for a surface."""

    def __init__(self, overlay: Overlay) -> None:
        self._surface: TrackedSurface | None = None
        self.view_options: PropertyForm | None = None
        self.view_settings: SurfaceViewSettings | None = None
        super().__init__(overlay)
        self.destroyed.connect(self._disconnect_surface)

    def _disconnect_surface(self) -> None:
        if self._surface is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._surface.changed.disconnect(self._sync_view_options)
            self._surface = None

    def on_bind(self, instance: "TrackedSurface") -> None:
        self._disconnect_surface()
        super().on_bind(instance)
        self._surface = instance
        instance.changed.connect(self._sync_view_options)

    def _setup_form(self) -> None:
        expanded = self.view_settings.expanded if self.view_settings else False
        super()._setup_form()
        self.primary_prop_layout.setContentsMargins(0, 4, 0, 0)
        self.view_options = None
        self.view_settings = None
        if self._surface is not None:
            self.view_options = PropertyForm(self._surface.preview_options)
            self.view_settings = SurfaceViewSettings(
                title="View settings",
                content_widget=self.view_options,
                expanded=expanded,
            )
            self.primary_prop_layout.addWidget(self.view_settings)

    def _sync_view_options(self) -> None:
        if self._surface is not None and self.view_options is not None:
            options = self._surface.preview_options
            if self.view_options.value is not options:
                self.view_options.value = options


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


class SurfaceViewWidget(OverlayView):
    def __init__(
        self,
        surface: "TrackedSurface",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            surface.overlay, lambda: neon_player.instance().current_ts, parent
        )
        self.surface = surface
        self._watched_signals: list[tuple[object, object]] = []
        self._watch(self.surface.changed, self.refit_rect)
        self._watch(self.surface.surface_location_changed, self.update)
        self._watch(neon_player.instance().position_changed, self.update)
        for name in ("GazeDataPlugin", "ExternalCameraPlugin"):
            plugin = Plugin.get_instance_by_name(name)
            if plugin is not None:
                self._watch(plugin.changed, self.update)

        self.tracker_plugin = surface.tracker_plugin

    def _watch(self, signal: object, slot: object) -> None:
        signal.connect(slot)  # type: ignore[attr-defined]
        self._watched_signals.append((signal, slot))

    def dispose(self) -> None:
        if self._disposed:
            return
        super().dispose()
        for signal, slot in self._watched_signals:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)  # type: ignore[attr-defined]
        self._watched_signals.clear()

    def refit_rect(self) -> None:
        if not self._disposed:
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._disposed:
            return
        painter = QPainter(self)
        painter.fillRect(
            self.rect(),
            Qt.GlobalColor.gray
            if self.surface.location is None
            else Qt.GlobalColor.black,
        )
        painter.end()
        super().paintEvent(event)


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
        self.options_expander = SurfaceViewSettings(
            title="View settings", content_widget=self.options_widget, expanded=True
        )
        self.options_container_layout.addWidget(self.options_expander)
        self.options_container_layout.addStretch()

        self.addWidget(self.options_container)
        self.surface = surface
        self._disposed = False
        surface.changed.connect(self._sync_options)

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        self.view_widget.dispose()
        with contextlib.suppress(RuntimeError, TypeError):
            self.surface.changed.disconnect(self._sync_options)

    def _sync_options(self) -> None:
        if (
            not self._disposed
            and self.options_widget.value is not self.surface.preview_options
        ):
            self.options_widget.value = self.surface.preview_options
