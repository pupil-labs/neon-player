import json
import logging
import pickle
import shutil
import typing as T
import uuid
from dataclasses import dataclass
from itertools import starmap
from pathlib import Path

import av
import cv2
import numpy as np
import numpy.typing as npt
import pandas as pd
import pupil_apriltags
import pupil_labs.video as plv
from numpy.dtypes import StringDType
from pupil_labs.camera import Camera, perspective_transform
from pupil_labs.marker_mapper import utils
from pupil_labs.marker_mapper.surface import Surface, normalized_corners
from pupil_labs.neon_recording import NeonRecording
from pupil_labs.neon_recording.timeseries.gaze import GazeArray
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QColorConstants,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QVBoxLayout,
    QWidget,
)
from qt_property_widgets.utilities import action_params, property_params

from pupil_labs import neon_player
from pupil_labs.neon_player import Plugin, ProgressUpdate, action
from pupil_labs.neon_player.plugins.video_exporter import VideoExporter
from pupil_labs.neon_player.settings import RecordingSettings
from pupil_labs.neon_player.ui import ListPropertyAppenderAction
from pupil_labs.neon_player.utilities import (
    SlotDebouncer,
    ndarray_from_qimage,
    qimage_from_frame,
)

from .tracked_surface import SurfaceDisplayMode, TrackedSurface
from .ui import MarkerEditWidget, SurfaceTimelineTooltip, marker_visibility_tooltip

logger = logging.getLogger(__name__)


type SurfaceData = dict[str, T.Any]
type SurfaceLocation = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]


@dataclass
class DetectedMarker:
    tag_id: int
    corners: npt.NDArray[np.float64]


class SurfaceImportDialog(QDialog):
    def __init__(
        self,
        surfaces_to_import: list[SurfaceData],
        existing_surfaces: list[TrackedSurface],
        import_callback: T.Callable[[SurfaceData], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.surfaces_to_import = surfaces_to_import
        self.existing_surfaces = existing_surfaces
        self.import_callback = import_callback
        self.importable_surfaces: list[SurfaceData] = []

        self.setWindowTitle("Import Surface Definitions")
        self.setMinimumWidth(600)
        self.setMinimumHeight(300)

        layout = QVBoxLayout()
        self.setLayout(layout)

        self.surface_grid = QGridLayout()
        layout.addLayout(self.surface_grid)
        self._populate_surface_grid()

        spacer = QSpacerItem(
            20, 40, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding
        )
        layout.addItem(spacer)

        close_button = QPushButton("Close")
        close_button.clicked.connect(self.reject)
        layout.addWidget(close_button)

    def _populate_surface_grid(self) -> None:
        self.surface_grid.addWidget(QLabel("<b>Name</b>"), 0, 0)
        self.surface_grid.addWidget(QLabel("<b>Status</b>"), 0, 1)

        existing_names = {s.name for s in self.existing_surfaces}
        existing_uids = {s.uid for s in self.existing_surfaces}

        for row, surface_data in enumerate(self.surfaces_to_import):
            if surface_data["name"] in existing_names:
                status = "❌ Surface name already exists"
                can_import = False
            elif surface_data["uid"] in existing_uids:
                status = "❌ Surface ID already exists"
                can_import = False
            else:
                status = "✅ Can be imported"
                can_import = True
                self.importable_surfaces.append(surface_data)

            name_label = QLabel(surface_data["name"])
            self.surface_grid.addWidget(name_label, row + 1, 0)

            status_label = QLabel(status)
            if can_import:
                status_label.setStyleSheet("color: #00AA00;")
            else:
                status_label.setStyleSheet("color: #AA0000;")
            self.surface_grid.addWidget(status_label, row + 1, 1)

            import_button = QPushButton("Import")
            import_button.setEnabled(can_import)
            import_button.clicked.connect(
                lambda _, s=surface_data, b=import_button: self.on_import(s, b)
            )
            self.surface_grid.addWidget(import_button, row + 1, 2)

    def on_import(self, surface_data: SurfaceData, button: QPushButton) -> None:
        self.import_callback(surface_data)
        button.setText("Imported")
        button.setEnabled(False)


class SurfaceTrackingPlugin(Plugin):
    label = "Surface Tracking"

    def __init__(self) -> None:
        super().__init__()
        self.marker_cache_file = Path("")
        self.surface_cache_file = Path("")

        self._draw_marker_ids = False
        self._draw_names = True
        self._export_overlays = False

        self.scene_size: tuple[int, int] = (0, 0)
        self.markers_by_frame: list[list[DetectedMarker]] = []
        self.surface_locations: dict[str, list[SurfaceLocation | None]] = {}

        self._surfaces: list[TrackedSurface] = []

        self.marker_edit_widgets: dict[int, MarkerEditWidget] = {}
        self.header_action = ListPropertyAppenderAction("surfaces", "+ Add surface")

    def on_disabled(self) -> None:
        self.get_timeline().remove_timeline_plot("Marker visibility")
        for surface in self.surfaces:
            self.get_timeline().remove_timeline_plot(f"Surface: {surface.name}")
            self.get_timeline().remove_timeline_plot(f"Surface Gaze: {surface.name}")

        for marker_widget in self.marker_edit_widgets.values():
            marker_widget.hide()

        for surface in self._surfaces:
            surface.marker_edit_changed.disconnect()
            surface.locations_invalidated.disconnect()
            surface.cleanup_widgets()
            surface.close_preview()

        self._surfaces.clear()
        self.scene_size = (0, 0)
        self.marker_cache_file = Path("")
        self.surface_cache_file = Path("")

    def _update_displays(self) -> None:
        frame_idx = self.get_scene_idx_for_time()
        if frame_idx >= len(self.markers_by_frame):
            return

        if self.is_time_gray():
            for marker_widget in self.marker_edit_widgets.values():
                marker_widget.hide()

            for surface in self._surfaces:
                surface.location = None
                if surface.edit:
                    for handle_widget in surface.handle_widgets.values():
                        handle_widget.hide()

            return

        # if we're editing a surface's markers
        if any(s.edit for s in self._surfaces):
            self._update_editing_markers()

    def _update_editing_markers(self) -> None:
        frame_idx = self.get_scene_idx_for_time()
        markers = []
        if 0 <= frame_idx < len(self.markers_by_frame):
            markers = self.markers_by_frame[frame_idx]
        present_markers = {m.tag_id: m for m in markers}
        vrw = self.app.main_window.video_widget
        edit_surface = next((s for s in self._surfaces if s.edit), None)
        if edit_surface is not None and edit_surface.location is None:
            for marker_widget in self.marker_edit_widgets.values():
                marker_widget.hide()

            for handle_widget in edit_surface.handle_widgets.values():
                handle_widget.hide()

            return

        for marker_uid, marker_widget in self.marker_edit_widgets.items():
            if marker_uid not in present_markers:
                marker_widget.hide()
            else:
                marker_widget.show()
                marker = present_markers[marker_uid]
                distorted_center = np.mean(marker.corners, axis=0)

                vrw.set_child_scaled_center(
                    marker_widget, distorted_center[0], distorted_center[1]
                )

    def on_recording_loaded(self, recording: NeonRecording) -> None:
        calibration = recording.calibration
        if calibration is None:
            raise RuntimeError("Surface tracking requires camera calibration")

        width, height = recording.scene.width, recording.scene.height
        if width is None or height is None:
            raise RuntimeError(
                "Surface tracking requires scene width and height to be known"
            )
        self.scene_size = (width, height)

        self.camera = Camera(
            width,
            height,
            calibration.scene_camera_matrix,
            calibration.scene_distortion_coefficients,
        )

        self.marker_cache_file = self.require_cache_path() / "markers.npy"
        self.surface_cache_file = self.require_cache_path() / "surfaces.npy"
        self.attempt_marker_cache_load()
        for surface in self.surfaces:
            surface.sync_preview()

    def attempt_marker_cache_load(self) -> None:
        if self.marker_cache_file.exists():
            self._load_marker_cache()
            return

        if self.app.headless:
            if self.marker_cache_file.exists():
                self._load_marker_cache()

        else:
            self.marker_detection_job = self.job_manager.run_background_action(
                "Detect Markers", "SurfaceTrackingPlugin.bg_detect_markers"
            )
            self.marker_detection_job.finished.connect(self._load_marker_cache)

    def render(self, painter: QPainter, time_in_recording: int) -> None:  # noqa: C901
        recording = self.require_recording()
        self._update_displays()
        if not self._export_overlays:
            exporter = Plugin.get_instance_by_name("VideoExporter")
            if isinstance(exporter, VideoExporter) and exporter.is_exporting:
                return

        frame_idx = self.get_scene_idx_for_time(time_in_recording)
        if frame_idx < 0:
            return

        scene_frame = recording.scene.sample([time_in_recording])[0]
        if abs(time_in_recording - scene_frame.time) / 1e9 > 1 / 30:
            return

        # Render markers
        font = painter.font()
        font.setBold(True)
        font.setPointSize(24)
        painter.setFont(font)
        if frame_idx < len(self.markers_by_frame):
            for marker in self.markers_by_frame[frame_idx]:
                self._distort_and_draw_marker(painter, marker.corners, marker.tag_id)

        for surface in self.surfaces:
            # Refresh the edit handles after seeking or returning from a gray frame;
            # cancel editing if playback was resumed.
            if surface.edit and (
                frame_idx != surface.edit_frame_idx or surface.location is None
            ):
                if self.app.is_playing:
                    surface.edit = False
                else:
                    surface.edit_frame_idx = frame_idx
                    self._update_editing_markers()

            # NOTE: while the surface is being edited, its location is updated
            # separately only for the currently shown frame to make the interaction
            # more responsive (see TrackedSurface.update_current_location)
            if not surface.edit:
                if surface.uid not in self.surface_locations:
                    surface.location = None
                    continue

                locations = self.surface_locations[surface.uid]
                surface.location = locations[frame_idx]

            if surface.location is None:
                continue

            if surface.tracker_surface is None:
                continue

            show_heatmap = surface.show_heatmap and surface.heatmap_alpha > 0.0
            if show_heatmap and surface._heatmap is not None and not surface.edit:
                export_window = self.app.get_export_window()
                if export_window[0] <= time_in_recording <= export_window[1]:
                    scalar = np.array(
                        [
                            [1 / surface._heatmap.shape[1], 0.0, 0.0],
                            [0.0, 1 / surface._heatmap.shape[0], 0.0],
                            [0.0, 0.0, 1.0],
                        ],
                        dtype=np.float64,
                    )

                    heatmap_to_scene = surface.location[1] @ scalar

                    rgb_heatmap = cv2.applyColorMap(
                        surface._heatmap, surface.heatmap_color.value
                    )
                    rgb_heatmap = cv2.cvtColor(rgb_heatmap, cv2.COLOR_BGR2RGB)
                    undistorted_heatmap = cv2.warpPerspective(
                        rgb_heatmap,
                        heatmap_to_scene,
                        self.scene_size,
                    )
                    undistorted_mask = cv2.warpPerspective(
                        255
                        * np.ones(
                            (surface._heatmap.shape[0], surface._heatmap.shape[1]),
                            dtype="uint8",
                        ),
                        heatmap_to_scene,
                        self.scene_size,
                    )

                    # @TODO: use optimal matrix to have less edge truncation
                    distorted_heatmap = self.camera.distort_image(undistorted_heatmap)
                    distorted_mask = self.camera.distort_image(undistorted_mask)
                    distorted_heatmap_rgba = np.dstack(
                        (
                            distorted_heatmap,
                            distorted_mask,
                        )
                    )

                    painter.setOpacity(surface.heatmap_alpha)
                    painter.drawImage(0, 0, qimage_from_frame(distorted_heatmap_rgba))
                    painter.setOpacity(1.0)

            anchors = None
            if surface.edit and surface.handle_widgets:
                try:
                    vrw = self.app.main_window.video_widget
                    widget_points = [
                        vrw.scaled_children_positions[w]
                        for w in surface.handle_widgets.values()
                    ]
                    anchors = np.array([[p[0], p[1]] for p in widget_points])
                    anchors = self.camera.undistort_points(anchors)
                except KeyError:
                    pass

            if anchors is None:
                anchors = perspective_transform(
                    normalized_corners(),  # type: ignore[no-untyped-call]
                    surface.location[1],
                )

            points = self._distort_and_trace_surface(painter, anchors)

            if self._draw_names:
                old_pen = painter.pen()
                old_brush = painter.brush()

                painter.setBrush(QColor("#000"))
                pen = QPen(QColor("white"))
                pen.setWidthF(5.0)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)

                path = QPainterPath()
                painter.setPen(pen)
                center = np.mean(points[0:-1], axis=0)
                text_rect = painter.fontMetrics().boundingRect(surface.name)
                path.addText(
                    int(center[0] - text_rect.width() / 2),
                    int(center[1] + text_rect.height() / 2) - 8,
                    painter.font(),
                    surface.name,
                )

                painter.drawPath(path)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawPath(path)

                painter.setPen(old_pen)
                painter.setBrush(old_brush)

    def render_pips_for_export(self, painter: QPainter, timestamp: int) -> None:
        """Draw active PiPs in scene pixels without creating any widgets."""
        recording = self.require_recording()
        width, height = recording.scene.width, recording.scene.height
        if not width or not height or self.is_time_gray(timestamp):
            return
        frame_idx = self.get_scene_idx_for_time(timestamp)
        for surface in self.surfaces:
            if surface.display_mode is not SurfaceDisplayMode.PIP:
                continue
            locations = self.surface_locations.get(surface.uid, [])
            if frame_idx < 0 or frame_idx >= len(locations):
                continue
            location = locations[frame_idx]
            if location is None:
                continue
            x, y, pip_width, pip_height = surface.pip_geometry
            surface.render_pip(
                painter,
                QRectF(x * width, y * height, pip_width * width, pip_height * height),
                timestamp,
                location=location,
            )

    def _distort_and_trace_surface(
        self,
        painter: QPainter,
        anchors: npt.NDArray[np.float64],
        resolution: int = 10,
    ) -> npt.NDArray[np.float64]:
        points = insert_interpolated_points(anchors, resolution)
        points = self.camera.distort_points(points)

        pen = painter.pen()
        pen.setWidth(5)
        pen.setColor("#039be5")
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)

        qpoints = list(starmap(QPointF, points))
        for seg_idx in [1, 2, 3, 0]:
            if seg_idx == 0:
                pen.setColor("#ff0000")
                painter.setPen(pen)

            start_idx = seg_idx * (resolution + 1)
            end_idx = start_idx + resolution + 2

            painter.drawPolyline(qpoints[start_idx:end_idx])

        return points

    def _distort_and_draw_marker(
        self,
        painter: QPainter,
        points: npt.NDArray[np.float64],
        marker_id: int,
        resolution: int = 10,
    ) -> None:
        marker_id_str = str(marker_id)

        if resolution > 0:
            points = self.camera.undistort_points(points)
            points = insert_interpolated_points(points, resolution)
            points = self.camera.distort_points(points)

        color = QColor("#00ff00")

        pen = painter.pen()
        pen.setWidth(5)
        pen.setColor(color)
        painter.setPen(pen)

        color.setAlpha(200)
        painter.setBrush(color)
        painter.drawPolygon(list(starmap(QPointF, points)))

        if self._draw_marker_ids:
            old_pen = painter.pen()

            painter.setBrush("#000")
            pen = QPen(QColor("#fff"))
            pen.setWidthF(5.0)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)

            text_rect = painter.fontMetrics().boundingRect(marker_id_str)
            center = np.mean(points[0:-1], axis=0)

            path = QPainterPath()
            text_rect = painter.fontMetrics().boundingRect(marker_id_str)
            path.addText(
                int(center[0] - text_rect.width() / 2),
                int(center[1] + text_rect.height() / 2) - 8,
                painter.font(),
                marker_id_str,
            )
            painter.drawPath(path)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPath(path)

            painter.setPen(old_pen)

    def _add_legend_timeline_row(
        self,
        row_name: str,
        data: list[tuple[int, int, T.SupportsFloat]]
        | list[tuple[int, int]]
        | npt.NDArray[np.integer[T.Any] | np.floating[T.Any]],
        *,
        color: str = "white",
    ) -> None:
        tooltip = SurfaceTimelineTooltip()
        self.get_timeline().add_timeline_broken_bar(
            row_name,
            data,
            tooltip=tooltip,
            color=color,
        )

    def _load_marker_cache(self) -> None:
        recording = self.require_recording()
        self.markers_by_frame = np.load(self.marker_cache_file, allow_pickle=True)
        self.trigger_scene_update()
        for frame_markers in self.markers_by_frame:
            for marker in frame_markers:
                if marker.tag_id not in self.marker_edit_widgets:
                    widget = MarkerEditWidget(str(marker.tag_id))
                    widget.setParent(self.app.main_window.video_widget)
                    widget.hide()
                    self.marker_edit_widgets[marker.tag_id] = widget

        # Marker visibility plot
        start_times, stop_times, marker_counts = get_marker_visibility_intervals(
            self.markers_by_frame, recording.scene.time
        )
        max_marker_count = max(marker_counts) if marker_counts else 0

        self.get_timeline().add_timeline_broken_bar(
            "Marker visibility",
            [
                (start, stop, n)
                for start, stop, n in zip(
                    start_times, stop_times, marker_counts, strict=False
                )
                if n > 0
            ],
            color="viridis",
            color_limits=(0, max_marker_count),
            tooltip=marker_visibility_tooltip,
        )

    def _load_surface_locations_cache(self, surface_uid: str) -> None:
        surface = self.get_surface(surface_uid)
        surf_path = self.require_cache_path() / f"{surface_uid}_surface.pkl"
        if surf_path.exists():
            with surf_path.open("rb") as f:
                surface.tracker_surface = pickle.load(f)  # noqa: S301

        locations_path = self.require_cache_path() / f"{surface_uid}_locations.npy"
        if locations_path.exists():
            data = np.load(locations_path, allow_pickle=True)
            self.surface_locations[surface_uid] = [
                None
                if location is None
                else (
                    np.array(location[0], dtype=np.float64),
                    np.array(location[1], dtype=np.float64),
                )
                for location in data
            ]

            if surface.preview_options.render_size == (0, 0):
                defining_location = self.surface_locations[surface_uid][
                    surface.defining_frame_index
                ]
                assert defining_location is not None, (
                    "Defining surface location is required to set preview size"
                )
                surface2image = defining_location[1]

                # set surface size
                image = utils.crop_image(  # type: ignore[no-untyped-call]
                    np.zeros((1, 1, 3), np.uint8),
                    surface2image,
                    width=500,
                    height=None,
                )

                w, h = image.shape[1], image.shape[0]
                if w % 2 != 0:
                    w -= 1
                if h % 2 != 0:
                    h -= 1

                surface.preview_options.render_size = (w, h)
                # emit a change signal to trigger a save
                # delayed because it is otherwise ignored during load time
                QTimer.singleShot(10, self.changed.emit)

            self.add_visibility_timeline(surface)

            # refresh
            self.trigger_scene_update()

            self.attempt_load_surface_heatmap(surface_uid)

    def add_visibility_timeline(self, surface: TrackedSurface) -> None:
        surf_viz_path = (
            self.require_cache_path() / f"{surface.uid}_surface_visibility.pkl"
        )
        if not surf_viz_path.exists():
            return

        with surf_viz_path.open("rb") as f:
            visibilities = pickle.load(f)  # noqa: S301

        self.get_timeline().remove_timeline_plot(f"Surface: {surface.name}")
        self._add_legend_timeline_row(
            f"Surface: {surface.name}",
            visibilities,
            color="#3273FF",
        )

    def add_surface_gaze_timeline(self, surface: TrackedSurface) -> None:
        gaze_upon_file = self.require_cache_path() / f"{surface.uid}_gazes.pkl"
        if not gaze_upon_file.exists():
            return

        self.get_timeline().remove_timeline_plot(f"Surface Gaze: {surface.name}")
        with open(gaze_upon_file, "rb") as f:
            self._add_legend_timeline_row(
                f"Surface Gaze: {surface.name}",
                pickle.load(f),  # noqa: S301
                color="#73F7FF",
            )

    def attempt_load_surface_heatmap(self, surface_uid: str) -> None:
        cache_file = self.require_cache_path() / f"{surface_uid}_heatmap.png"
        if cache_file.exists():
            self._load_surface_heatmap(surface_uid)
            return

        if self.app.headless:
            if cache_file.exists():
                self._load_surface_heatmap(surface_uid)

        else:
            surface = self.get_surface(surface_uid)
            # prevent heatmap job from starting up if other jobs are pending
            if len(surface.jobs) > 0:
                return

            heatmap_job = self.job_manager.run_background_action(
                f"Build Surface Heatmap [{surface.name}]",
                "SurfaceTrackingPlugin.bg_build_heatmap",
                surface_uid,
            )
            surface.add_bg_job(heatmap_job)
            heatmap_job.finished.connect(
                lambda: self._load_surface_heatmap(surface_uid)
            )

    def bg_build_heatmap(
        self, surface_uid: str
    ) -> T.Generator[ProgressUpdate, None, None]:
        recording = self.require_recording()
        surface = self.get_surface(surface_uid)

        start_time, stop_time = self.app.get_export_window()
        start_mask = recording.scene.time >= start_time
        stop_mask = recording.scene.time <= stop_time
        scene_frames = recording.scene[start_mask & stop_mask]

        mapped_gazes = np.empty((0, 2), dtype=np.float32)
        gaze_ons = np.zeros([len(recording.scene)], dtype=np.uint8)

        for idx, frame in enumerate(scene_frames):
            location = self.surface_locations[surface_uid][frame.index]
            if location is None:
                continue

            surface.location = location

            start_time = frame.time
            if frame.index < len(recording.scene) - 1:
                stop_time = recording.scene[frame.index + 1].time
            else:
                stop_time = start_time + 1e9 / 30

            start_mask = recording.gaze.time >= start_time
            stop_mask = recording.gaze.time <= stop_time

            gazes = recording.gaze[start_mask & stop_mask]
            if len(gazes) > 0:
                frame_gazes = surface.apply_offset_and_map_gazes(gazes)
                assert frame_gazes is not None, (
                    "Gaze plugin is required to build a heatmap"
                )
                mapped_gazes = np.append(mapped_gazes, frame_gazes, axis=0)

                valid_rows = np.all((frame_gazes >= 0) & (frame_gazes <= 1), axis=1)
                gaze_ons[idx] = np.any(valid_rows)

            yield ProgressUpdate((1 + idx) / len(scene_frames))

        lower_pass = np.all(mapped_gazes >= 0.0, axis=1)
        upper_pass = np.all(mapped_gazes <= 1.0, axis=1)
        surface_gazes = mapped_gazes[lower_pass & upper_pass]

        val = 3 * (1 - surface._heatmap_smoothness)
        blur_factor = max((1 - val), 0)
        res_exponent = max(val, 0.35)
        resolution = int(10**res_exponent)

        w, h = surface.preview_options.render_size
        aspect_ratio = w / h

        grid = (
            int(resolution),
            max(1, int(resolution * aspect_ratio)),
        )

        xvals, yvals = surface_gazes[:, 0], surface_gazes[:, 1]

        hist, *_ = np.histogram2d(
            yvals, xvals, bins=grid, range=[[0, 1.0], [0, 1.0]], density=False
        )
        filter_h = 19 + blur_factor * 15
        filter_w = filter_h * aspect_ratio
        filter_h = int(filter_h) // 2 * 2 + 1
        filter_w = int(filter_w) // 2 * 2 + 1

        hist = cv2.GaussianBlur(hist, (filter_h, filter_w), 0)
        hist_max = hist.max()
        hist *= (255.0 / hist_max) if hist_max else 0.0
        hist = hist.astype(np.uint8)

        cache_file = self.require_cache_path() / f"{surface.uid}_heatmap.png"
        cv2.imwrite(str(cache_file), hist)

        # gaze on cache for timeline
        gaze_ons = np.concatenate([[0], gaze_ons])
        gaze_diff = np.diff(gaze_ons)
        start_times = recording.scene.time[gaze_diff == 1].tolist()
        stop_times = recording.scene.time[gaze_diff == -1].tolist()
        if len(stop_times) < len(start_times):
            stop_times.append(recording.scene[-1].time)

        gaze_upon_cache_data = list(zip(start_times, stop_times, strict=False))
        gaze_upon_file = self.require_cache_path() / f"{surface.uid}_gazes.pkl"
        with open(gaze_upon_file, "wb") as f:
            pickle.dump(gaze_upon_cache_data, f)

    def _load_surface_heatmap(self, surface_uid: str) -> None:
        surface = self.get_surface(surface_uid)
        cache_file = self.require_cache_path() / f"{surface_uid}_heatmap.png"
        surface._heatmap = cv2.imread(str(cache_file))
        self.trigger_scene_update()
        self.add_surface_gaze_timeline(surface)

    def recalculate_heatmap(self, surface_uid: str) -> None:
        cache_file = self.require_cache_path() / f"{surface_uid}_heatmap.png"
        if cache_file.exists():
            cache_file.unlink()

        self.get_surface(surface_uid)._heatmap = None
        self.trigger_scene_update()

        self.attempt_load_surface_heatmap(surface_uid)

    @property
    def draw_marker_ids(self) -> bool:
        return self._draw_marker_ids

    @draw_marker_ids.setter
    def draw_marker_ids(self, value: bool) -> None:
        self._draw_marker_ids = value

    @property
    def draw_names(self) -> bool:
        return self._draw_names

    @draw_names.setter
    def draw_names(self, value: bool) -> None:
        self._draw_names = value

    @property
    def export_overlays(self) -> bool:
        return self._export_overlays

    @export_overlays.setter
    def export_overlays(self, value: bool) -> None:
        self._export_overlays = value

    @property
    @property_params(
        prevent_add=True,
        item_params={"label_field": "name"},
        primary=True,
    )
    def surfaces(self) -> list["TrackedSurface"]:
        return self._surfaces

    @surfaces.setter
    def surfaces(self, value: list["TrackedSurface"]) -> None:  # noqa: C901
        frame_idx = self.get_scene_idx_for_time()
        new_surfaces = [surface for surface in value if surface not in self._surfaces]
        removed_surfaces = [
            surface for surface in self._surfaces if surface not in value
        ]

        fresh_surfaces = [s for s in new_surfaces if s.uid == ""]
        if len(fresh_surfaces) > 0:
            frame_detect_done = frame_idx < len(self.markers_by_frame)
            if not frame_detect_done or len(self.markers_by_frame[frame_idx]) < 1:
                QMessageBox.warning(
                    self.app.main_window,
                    "No markers detected",
                    "Markers must be detected on the current frame to add a surface.",
                )
                for surface in new_surfaces:
                    value.remove(surface)

                new_surfaces = []

        self._surfaces = value

        for surface in new_surfaces:
            if surface.uid == "":
                surface.uid = str(uuid.uuid4())

            surface_counter = 1
            while surface.name == "":
                candidate_name = f"Surface {surface_counter}"
                if candidate_name not in [s.name for s in self._surfaces]:
                    surface.name = candidate_name
                surface_counter += 1

            surface.changed.connect(self.changed.emit)
            SlotDebouncer.debounce(
                surface.heatmap_invalidated,
                surface.recalculate_heatmap,
            )
            surface.marker_edit_changed.connect(
                lambda s=surface: self.on_marker_edit_changed(s)
            )
            surface.locations_invalidated.connect(
                lambda s=surface: self.on_locations_invalidated(s)
            )

            locations_path = self.require_cache_path() / f"{surface.uid}_locations.npy"
            if locations_path.exists():
                self._load_surface_locations_cache(surface.uid)

            elif not self.app.headless:
                surface.defining_frame_index = int(frame_idx)
                self._start_bg_surface_locator(surface)

            surface.sync_preview()

        for surface in removed_surfaces:
            if surface.edit:
                for marker_widget in self.marker_edit_widgets.values():
                    marker_widget.hide()

            surface.marker_edit_changed.disconnect()
            surface.locations_invalidated.disconnect()

            surface.cleanup_widgets()
            surface.close_preview()

            surface_files = [
                "surface.pkl",
                "locations.npy",
                "heatmap.png",
                "surface_visibility.pkl",
                "gazes.pkl",
            ]
            for surface_file in surface_files:
                file_path = self.require_cache_path() / f"{surface.uid}_{surface_file}"
                if file_path.exists():
                    file_path.unlink()

            self.get_timeline().remove_timeline_plot(f"Surface: {surface.name}")
            self.get_timeline().remove_timeline_plot(f"Surface Gaze: {surface.name}")

        self.changed.emit()

    def on_marker_edit_changed(self, surface: "TrackedSurface") -> None:
        if surface.edit:
            for other_surface in self.surfaces:
                if other_surface != surface and other_surface.edit:
                    other_surface.edit = False

            for w in self.marker_edit_widgets.values():
                w.set_surface(surface)

        else:
            for w in self.marker_edit_widgets.values():
                w.hide()

    def on_locations_invalidated(self, surface: "TrackedSurface") -> None:
        locations_path = self.require_cache_path() / f"{surface.uid}_locations.npy"
        if locations_path.exists():
            locations_path.unlink()

        surf_path = self.require_cache_path() / f"{surface.uid}_surface.pkl"
        with surf_path.open("wb") as f:
            pickle.dump(surface.tracker_surface, f)

        self.surface_locations.pop(surface.uid, None)
        surface._heatmap = None
        surface.preview_options.render_size = (0, 0)
        self.trigger_scene_update()

        self._start_bg_surface_locator(surface)

    def _start_bg_surface_locator(self, surface: "TrackedSurface") -> None:
        job = self.job_manager.run_background_action(
            f"Detect Surface Locations [{surface.name}]",
            "SurfaceTrackingPlugin.bg_detect_surface_locations",
            surface.uid,
        )
        surface.add_bg_job(job)
        job.finished.connect(lambda: self._load_surface_locations_cache(surface.uid))

    def get_surface(self, uid: str) -> TrackedSurface:
        for s in self._surfaces:
            if s.uid == uid:
                return s

        raise ValueError(f"No surface with ID `{uid}` exists")

    def bg_detect_markers(self) -> T.Generator[ProgressUpdate, None, None]:
        recording = self.require_recording()
        logger.info("Detecting markers...")
        detector = pupil_apriltags.Detector(
            families="tag36h11", nthreads=2, quad_decimate=2.0, decode_sharpening=1.0
        )

        markers_by_frame = []
        for frame_idx, frame in enumerate(recording.scene):
            # @TODO: apply brightness/contrast adjustments
            detected_markers = detector.detect(frame.gray)

            # Keep only fields that are used downstream to save memory
            detected_markers = [
                DetectedMarker(d.tag_id, d.corners.astype(np.float64))
                for d in detected_markers
            ]
            markers_by_frame.append(detected_markers)

            yield ProgressUpdate((frame_idx + 1) / len(recording.scene))

        self.marker_cache_file.parent.mkdir(parents=True, exist_ok=True)
        with self.marker_cache_file.open("wb") as f:
            np.save(f, np.array(markers_by_frame, dtype=object))

    def bg_detect_surface_locations(
        self,
        uid: str,
    ) -> T.Generator[ProgressUpdate, None, None]:
        recording = self.require_recording()
        starting_frame_idx = self.get_surface(uid).defining_frame_index

        if starting_frame_idx >= len(self.markers_by_frame):
            logger.error("Marker detection not yet complete")
            return

        markers = self.markers_by_frame[starting_frame_idx]

        # load surface from disk
        surf_path = self.require_cache_path() / f"{uid}_surface.pkl"
        if surf_path.exists():
            with surf_path.open("rb") as f:
                tracker_surf = pickle.load(f)  # noqa: S301

        else:
            markers = self.markers_by_frame[starting_frame_idx]
            tracker_surf = Surface.from_apriltag_detections(uid, markers, self.camera)

        locations = []
        for frame_idx, markers in enumerate(self.markers_by_frame):
            location = tracker_surf.localize(markers, self.camera)
            locations.append(location)

            yield ProgressUpdate((frame_idx + 1) / len(self.markers_by_frame))

        locations_path = self.require_cache_path() / f"{uid}_locations.npy"
        locations_path.parent.mkdir(parents=True, exist_ok=True)
        with locations_path.open("wb") as f:
            np.save(f, np.array(locations, dtype=object))

        surf_path = self.require_cache_path() / f"{uid}_surface.pkl"
        with surf_path.open("wb") as f:
            pickle.dump(tracker_surf, f)

        visibility = np.array([1 if val else 0 for val in locations])
        visibility = np.concatenate([[0], visibility])
        viz_diff = np.diff(visibility)
        start_times = recording.scene.time[viz_diff == 1].tolist()
        stop_times = recording.scene.time[viz_diff == -1].tolist()
        if len(stop_times) < len(start_times):
            stop_times.append(recording.scene[-1].time)

        visibilities = list(zip(start_times, stop_times, strict=False))
        surf_viz_path = self.require_cache_path() / f"{uid}_surface_visibility.pkl"
        with surf_viz_path.open("wb") as f:
            pickle.dump(visibilities, f)

    def bg_export_surface_video(
        self, destination: Path, uid: str
    ) -> T.Generator[ProgressUpdate, None, None]:
        recording = self.require_recording()
        surface = self.get_surface(uid)

        start_time, stop_time = self.app.get_export_window()
        start_mask = recording.scene.time >= start_time
        stop_mask = recording.scene.time <= stop_time
        scene_frames = recording.scene[start_mask & stop_mask]

        with plv.Writer(destination / f"{surface.name}_surface_view.mp4") as writer:
            for output_idx, scene_frame in enumerate(scene_frames):
                if scene_frame.index < len(self.surface_locations[uid]):
                    rel_ts = (scene_frame.time - start_time) / 1e9
                    frame = QImage(
                        *surface.preview_options.render_size,
                        QImage.Format.Format_BGR888,
                    )
                    painter = QPainter(frame)
                    surface.location = self.surface_locations[uid][scene_frame.index]
                    painter.fillRect(
                        0, 0, frame.width(), frame.height(), QColorConstants.Gray
                    )
                    surface.render(painter, scene_frame.time)

                    painter.end()

                    frame_pixels = ndarray_from_qimage(frame)
                    av_frame = av.VideoFrame.from_ndarray(frame_pixels, format="bgr24")

                    plv_frame = plv.VideoFrame(
                        av_frame=av_frame, index=output_idx, time=rel_ts, source=""
                    )
                    writer.write_frame(plv_frame)

                yield ProgressUpdate((output_idx + 1) / len(scene_frames))

    @action
    @action_params(
        compact=True, icon=QIcon(str(neon_player.asset_path("duplicate.svg")))
    )
    def import_surface_definitions(self, source: Path = Path()) -> None:
        # get surface definitions from json
        json_path = source / ".neon_player" / "settings.json"
        other_recording = RecordingSettings.from_dict(json.load(json_path.open("r")))
        surface_settings = other_recording.plugin_states.get(
            "SurfaceTrackingPlugin", {}
        )
        surfaces = surface_settings.get("surfaces", [])
        if len(surfaces) == 0:
            QMessageBox.information(
                None,
                "Import Surface Definitions",
                "No surface definitions found in the selected recording.",
            )
            return

        # Show import dialog
        dialog = SurfaceImportDialog(
            surfaces,
            self.surfaces,
            lambda surface_data: self._import_surface(surface_data, source),
        )
        dialog.exec()

    def _import_surface(self, surface_data: SurfaceData, source_path: Path) -> None:
        recording = self.require_recording()
        logger.info(
            f"Importing {surface_data['name']} ({surface_data['uid']}) "
            f"from {source_path}"
        )
        src_def_file = (
            source_path
            / ".neon_player"
            / "cache"
            / "SurfaceTrackingPlugin"
            / f"{surface_data['uid']}_surface.pkl"
        )
        if not src_def_file.exists():
            logger.error(f"Surface definition file {src_def_file} not found")
            return

        new_def_file = (
            recording._rec_dir
            / ".neon_player"
            / "cache"
            / "SurfaceTrackingPlugin"
            / src_def_file.name
        )
        shutil.copy(src_def_file, str(new_def_file))

        surfaces = self._surfaces.copy()
        surface = TrackedSurface.from_dict(surface_data)
        surfaces.append(surface)
        self.surfaces = surfaces

    @action
    @action_params(compact=True, icon=QIcon(str(neon_player.asset_path("export.svg"))))
    def export(self, destination: Path = Path()) -> None:
        for surface in self._surfaces:
            if surface.uid not in self.surface_locations:
                jobs_running = ""
                if len(surface.jobs) > 0:
                    jobs_running = (
                        " Please wait for the background job(s) to complete "
                        "and try again."
                    )
                logger.warning(
                    f"Surface locations are not available for surface "
                    f"`{surface.name}`, "
                    f"skipping it in the export.{jobs_running}"
                )
                continue

            self.job_manager.run_background_action(
                f"{surface.name} Gazes Export",
                "SurfaceTrackingPlugin.bg_export_surface_gazes",
                surface.uid,
                destination,
            )

            self.job_manager.run_background_action(
                f"{surface.name} Fixations Export",
                "SurfaceTrackingPlugin.bg_export_surface_fixations",
                surface.uid,
                destination,
            )

            self.job_manager.run_background_action(
                f"{surface.name} Positions Export",
                "SurfaceTrackingPlugin.bg_export_surface_positions",
                surface.uid,
                destination,
            )

    def _get_gazes_in_export_window(self) -> GazeArray:
        recording = self.require_recording()
        start_time, stop_time = self.app.get_export_window()
        start_mask = recording.gaze.time >= start_time
        stop_mask = recording.gaze.time <= stop_time

        gazes = T.cast(GazeArray, recording.gaze[start_mask & stop_mask])
        return gazes

    def bg_export_surface_gazes(
        self, surface_uid: str, destination: Path
    ) -> T.Generator[ProgressUpdate, None, None]:
        gazes_in_window = self._get_gazes_in_export_window()
        surface = self.get_surface(surface_uid)
        surface.export_gazes(gazes_in_window, destination)
        yield ProgressUpdate(1.0)

    def bg_export_surface_fixations(
        self, surface_uid: str, destination: Path
    ) -> T.Generator[ProgressUpdate, None, None]:
        try:
            gazes_in_window = self._get_gazes_in_export_window()
            surface = self.get_surface(surface_uid)
            surface.export_fixations(gazes_in_window, destination)
            yield ProgressUpdate(1.0)
        except Exception:
            logger.exception(
                "Failed to export surface fixations. Is fixation plugin enabled?"
            )

    def bg_export_surface_positions(
        self, surface_uid: str, destination: Path
    ) -> T.Generator[ProgressUpdate, None, None]:
        recording = self.require_recording()
        surface = self.get_surface(surface_uid)
        export_window = self.app.get_export_window()
        positions = _prepare_surface_positions_export(
            recording,
            export_window,
            self.markers_by_frame,
            self.surface_locations[surface_uid],
            self.camera,
        )
        positions.to_csv(
            destination / f"surface_positions_{surface.name}.csv", index=False
        )
        yield ProgressUpdate(1.0)


def _prepare_surface_positions_export(
    recording: NeonRecording,
    export_window: tuple[int, int],
    markers_by_frame: list[list[DetectedMarker]],
    surface_locations: list[SurfaceLocation | None],
    camera: Camera,
) -> pd.DataFrame:
    start_time, stop_time = export_window
    export_mask = np.logical_and(
        recording.scene.time >= start_time, recording.scene.time <= stop_time
    )
    export_indices = np.flatnonzero(export_mask)
    num_indices = len(export_indices)

    scene_size = (recording.scene.width, recording.scene.height)
    if scene_size[0] is None or scene_size[1] is None:
        raise ValueError("Surface positions require scene dimensions")
    timestamps = np.zeros(num_indices, dtype=np.int64)
    detected_markers = np.empty(num_indices, dtype=StringDType())
    corner_coords = np.zeros(
        (num_indices, normalized_corners().size),  # type: ignore[no-untyped-call]
        dtype=np.float64,
    )
    for row_index, frame_index in enumerate(export_indices):
        frame_markers = markers_by_frame[frame_index]
        if not frame_markers:
            continue

        location = surface_locations[frame_index]
        if not location:
            continue

        timestamps[row_index] = recording.scene.time[frame_index]

        marker_ids = ";".join([str(m.tag_id) for m in frame_markers])
        detected_markers[row_index] = marker_ids

        anchors = _get_position_for_export(
            location, camera, (scene_size[0], scene_size[1])
        )
        corner_coords[row_index, :] = anchors.flatten()

    positions = {
        "recording id": recording.info["recording_id"],
        "timestamp [ns]": timestamps,
        "detected marker IDs": detected_markers,
    }

    # NOTE: the order of names below should always match the output of
    # `normalized_corners().flatten()`
    corner_names = ["tl x", "tl y", "tr x", "tr y", "br x", "br y", "bl x", "bl y"]
    for name, coords in zip(corner_names, corner_coords.T, strict=True):
        positions[f"{name} [px]"] = coords

    positions_df = pd.DataFrame(positions)
    positions_df = positions_df[positions_df["timestamp [ns]"] > 0]
    return positions_df


def _get_position_for_export(
    location: SurfaceLocation, camera: Camera, scene_size: tuple[int, int]
) -> npt.NDArray[np.float64]:
    corners = perspective_transform(
        normalized_corners(),  # type: ignore[no-untyped-call]
        location[1],
    )
    corners = camera.distort_points(corners)

    max_value = np.tile(np.atleast_2d(scene_size), (len(corners), 1))
    out_of_bounds = np.logical_or(corners < 0, corners >= max_value)
    corner_out_of_bounds = out_of_bounds.any(axis=1)
    corners[corner_out_of_bounds, :] = np.nan

    return corners


def insert_interpolated_points(
    points: npt.ArrayLike, n_between: int = 10
) -> npt.NDArray[np.float64]:
    point_array = np.asarray(points, dtype=np.float64)
    point_array = np.concatenate((point_array, point_array[0:1]), axis=0)

    n_pts, dim = point_array.shape
    if n_pts < 2:
        return point_array.copy()

    t = np.linspace(0, 1, n_between + 2)[:, None]

    out_len = n_pts + (n_pts - 1) * n_between
    out = np.empty((out_len, dim), dtype=np.float64)

    idx = 0
    for i in range(n_pts - 1):
        p0, p1 = point_array[i], point_array[i + 1]
        segment = (1 - t) * p0 + t * p1
        out[idx : idx + n_between + 1] = segment[:-1]
        idx += n_between + 1

    # Append the final original point
    out[-1] = point_array[-1]

    return out


def get_marker_visibility_intervals(
    markers_by_frame: list[list[DetectedMarker]],
    frame_times: np.ndarray,
) -> tuple[list[int], list[int], list[float]]:
    """
    Start and stop indices of scene video intervals, which have a constant number of
    detected markers.
    """
    marker_count_by_frame = np.array([len(v) for v in markers_by_frame], dtype=np.int32)
    change_indices = np.where(np.diff(marker_count_by_frame) != 0)[0] + 1

    start_indices = np.concatenate(([0], change_indices))
    start_times = frame_times[start_indices].tolist()

    # NOTE: scene frames do not have stop times, so the final interval is set
    # to set ~33 ms after the last frame (assuming 30 fps). Subtracting 1 ns from
    # all other stop times to make bars non-overlapping
    stop_times = frame_times[change_indices] - 1
    stop_times = np.concatenate((stop_times, [frame_times[-1] + 1_000_000_000 // 30]))

    marker_counts = marker_count_by_frame[start_indices].astype(float).tolist()

    return start_times, stop_times.tolist(), marker_counts
