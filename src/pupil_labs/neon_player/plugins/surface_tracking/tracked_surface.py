import contextlib
import logging
import math
import typing as T
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import numpy.typing as npt
import pandas as pd
from pupil_labs.camera import perspective_transform
from pupil_labs.marker_mapper import utils
from pupil_labs.marker_mapper.surface import Surface, normalized_corners
from pupil_labs.neon_recording.timeseries.gaze import GazeArray
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QDockWidget, QFileDialog
from qt_property_widgets.utilities import (
    PersistentPropertiesMixin,
    action_params,
    property_params,
)

from pupil_labs import neon_player
from pupil_labs.neon_player import Plugin, action
from pupil_labs.neon_player.job_manager import BackgroundJob
from pupil_labs.neon_player.plugins.fixations import FixationsPlugin
from pupil_labs.neon_player.plugins.gaze import (
    CircleViz,
    GazeDataPlugin,
    GazeVisualization,
    apply_offset,
)
from pupil_labs.neon_player.plugins.surface_tracking import surface_tracking
from pupil_labs.neon_player.utilities import qimage_from_frame

from .ui import SurfaceHandle, SurfacePipWidget, SurfaceViewWidget, SurfaceViewWindow

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from pupil_labs.neon_player.plugins.surface_tracking.surface_tracking import (
        SurfaceLocation,
        SurfaceTrackingPlugin,
    )


class SurfaceDisplayMode(Enum):
    OFF = "Off"
    WINDOW = "Separate window"
    PIP = "Picture-in-Picture"
    DOCKED = "Docked"


class ColorMap(Enum):
    Autumn = cv2.COLORMAP_AUTUMN
    Bone = cv2.COLORMAP_BONE
    Jet = cv2.COLORMAP_JET
    Winter = cv2.COLORMAP_WINTER
    Rainbow = cv2.COLORMAP_RAINBOW
    Ocean = cv2.COLORMAP_OCEAN
    Summer = cv2.COLORMAP_SUMMER
    Spring = cv2.COLORMAP_SPRING
    Cool = cv2.COLORMAP_COOL
    Hsv = cv2.COLORMAP_HSV
    Pink = cv2.COLORMAP_PINK
    Hot = cv2.COLORMAP_HOT
    Parula = cv2.COLORMAP_PARULA
    Magma = cv2.COLORMAP_MAGMA
    Inferno = cv2.COLORMAP_INFERNO
    Plasma = cv2.COLORMAP_PLASMA
    Viridis = cv2.COLORMAP_VIRIDIS
    Cividis = cv2.COLORMAP_CIVIDIS
    Twilight = cv2.COLORMAP_TWILIGHT
    Twilight_Shifted = cv2.COLORMAP_TWILIGHT_SHIFTED
    Turbo = cv2.COLORMAP_TURBO
    Deepgreen = cv2.COLORMAP_DEEPGREEN


class SurfaceViewDisplayOptions(PersistentPropertiesMixin, QObject):
    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._tracked_surface: TrackedSurface | None = None
        self._visualizations: list[GazeVisualization] = [
            CircleViz(),
        ]
        self._render_size = (0, 0)

    @property
    @property_params(widget=None)
    def render_size(self) -> tuple[int, int]:
        return self._render_size

    @render_size.setter
    def render_size(self, value: tuple[int, int]) -> None:
        if len(value) != 2:
            raise ValueError("Expected render size to have exactly 2 values")

        self._render_size = value
        self.changed.emit()

    @property
    @property_params(
        use_subclass_selector=True,
        add_button_text="Add visualization",
        item_params={"label_field": "label"},
        primary=True,
    )
    def visualizations(self) -> list["GazeVisualization"]:
        return self._visualizations

    @visualizations.setter
    def visualizations(self, value: list["GazeVisualization"]) -> None:
        self._visualizations = value

        for viz in self._visualizations:
            viz.changed.connect(self.changed.emit)

    @action
    @action_params(compact=True, icon=QIcon(str(neon_player.asset_path("export.svg"))))
    def export_video(self, destination: Path = Path()) -> BackgroundJob | None:
        surface = self._tracked_surface
        if not surface:
            logger.warning("Tracked surface is required to export video")
            return None

        tracker_plugin = surface.tracker_plugin
        self.export_job = tracker_plugin.job_manager.run_background_action(
            f"{surface.name} Surface Video Export",
            "SurfaceTrackingPlugin.bg_export_surface_video",
            destination,
            surface.uid,
        )

        return self.export_job

    @action
    @action_params(compact=True, icon=QIcon(str(neon_player.asset_path("export.svg"))))
    def export_current_frame(self) -> None:
        file_path_str, _ = QFileDialog.getSaveFileName(
            None, "Export surface frame", "", "PNG Images (*.png)"
        )
        if not file_path_str:
            return

        if not file_path_str.endswith(".png"):
            file_path_str += ".png"

        image = self._frame_image()
        if image:
            image.save(file_path_str)

    @action
    @action_params(
        compact=True, icon=QIcon(str(neon_player.asset_path("duplicate.svg")))
    )
    def copy_frame_to_clipboard(self) -> None:
        clipboard = neon_player.instance().clipboard()
        image = self._frame_image()
        if image:
            clipboard.setPixmap(QPixmap.fromImage(image))

    def _frame_image(self) -> QImage | None:
        surface = self._tracked_surface
        if not surface:
            logger.warning("Tracked surface is required to render a frame")
            return None

        frame = QImage(QSize(*self.render_size), QImage.Format.Format_RGB32)
        painter = QPainter(frame)
        surface.render(painter)
        painter.end()

        return frame


class TrackedSurface(PersistentPropertiesMixin, QObject):
    changed = Signal()
    locations_invalidated = Signal()
    surface_location_changed = Signal()
    view_requested = Signal(object)
    marker_edit_changed = Signal()
    heatmap_invalidated = Signal()

    label = "Surface"

    def __init__(self) -> None:
        super().__init__()
        self._uid = ""
        self._name = ""
        self._can_edit = False
        self._display_mode = SurfaceDisplayMode.OFF
        self._pip_transparency = 0
        self._pip_geometry = (0.65, 0.65, 1 / 3, 1 / 3)
        self._preview_options = SurfaceViewDisplayOptions()
        self._preview_options._tracked_surface = self
        self._preview_options.changed.connect(self.changed.emit)
        self._show_heatmap = False
        self._heatmap_smoothness = 0.35
        self._heatmap_alpha = 0.75
        self._heatmap: npt.NDArray[np.uint8] | None = None
        self._heatmap_color = ColorMap.Jet
        self._defining_frame_index = -1

        self.tracker_surface: Surface | None = None
        self._edit_frame_idx = -1

        self._location: SurfaceLocation | None = None

        self.preview_window: SurfaceViewWindow | None = None
        self.preview_dock: QDockWidget | None = None
        self.pip_widget: SurfacePipWidget | None = None
        self.handle_widgets: dict[tuple[int, int], SurfaceHandle] = {}
        self.corner_positions: dict[tuple[int, int], npt.NDArray[np.float64]] = {}
        self.jobs: list[BackgroundJob] = []

        app = neon_player.instance(required=False)
        if app is None:
            return

        app.export_window_changed.connect(self.heatmap_invalidated.emit)
        self.locations_invalidated.connect(self.heatmap_invalidated.emit)
        gaze_plugin = Plugin.get_instance_by_name("GazeDataPlugin")
        if isinstance(gaze_plugin, GazeDataPlugin):
            gaze_plugin.offset_changed.connect(self.heatmap_invalidated.emit)

    def add_bg_job(self, job: BackgroundJob) -> None:
        for j in self.jobs:
            j.cancel()

        self.jobs.append(job)
        job.finished.connect(lambda: self._remove_job(job))
        job.canceled.connect(lambda: self._remove_job(job))

    def _remove_job(self, job: BackgroundJob) -> None:
        with contextlib.suppress(ValueError):
            self.jobs.remove(job)

    def __del__(self) -> None:
        self.cleanup_widgets()

    def to_dict(
        self,
        include_class_name: bool = False,
        condition: T.Callable[[dict[str, T.Any]], bool] | None = None,
        recursive: bool = False,
    ) -> dict[str, T.Any]:
        state = super().to_dict(
            include_class_name=include_class_name,
            condition=condition,
            recursive=recursive,
        )
        state["edit"] = False
        return state

    @classmethod
    def from_dict(
        cls: type["TrackedSurface"], state: dict[str, T.Any]
    ) -> "TrackedSurface":
        item = super().from_dict(state)
        if not isinstance(item, cls):
            raise TypeError("Expected a tracked surface")
        item._preview_options._tracked_surface = item
        return item

    def cleanup_widgets(self) -> None:
        for hw in self.handle_widgets.values():
            hw.setParent(None)
            hw.deleteLater()

        self.handle_widgets = {}

    def add_marker(self, marker_uid: str) -> None:
        frame_idx = self.tracker_plugin.get_scene_idx_for_time()
        markers = self.tracker_plugin.markers_by_frame[frame_idx]
        marker = next((m for m in markers if str(m.tag_id) == marker_uid), None)

        tracker_surface = self.tracker_surface
        location = self.location
        assert tracker_surface is not None, (
            "Tracker surface is required to add a marker"
        )
        assert location is not None, "Surface location is required to add a marker"
        assert marker is not None, "Marker must exist in the current frame"
        tracker_surface.add_marker(marker, self.tracker_plugin.camera, location[0])
        self.update_current_location()
        self.locations_invalidated.emit()

    def remove_marker(self, marker_uid: str) -> None:
        assert self.tracker_surface is not None, (
            "Tracker surface is required to remove a marker"
        )
        self.tracker_surface.remove_marker(int(marker_uid))
        self.update_current_location()
        self.locations_invalidated.emit()

    @property
    @property_params(widget=None)
    def defining_frame_index(self) -> int:
        return self._defining_frame_index

    @defining_frame_index.setter
    def defining_frame_index(self, value: int) -> None:
        self._defining_frame_index = value

    @property
    @property_params(dont_encode=True, widget=None)
    def location(self) -> "SurfaceLocation | None":
        return self._location

    @location.setter
    def location(self, value: "SurfaceLocation | None") -> None:
        if self._location is not None and value is not None:
            i2sA, s2iA = self._location
            i2sB, s2iB = value
            if np.all(i2sA == i2sB) and np.all(s2iA == s2iB):
                return

        self._location = value
        self.surface_location_changed.emit()
        self.update_handle_positions()

    def update_handle_positions(self) -> None:
        if self._location is None:
            for w in self.handle_widgets.values():
                w.hide()
            return

        for w in self.handle_widgets.values():
            w.show()

        camera = self.tracker_plugin.camera

        undistorted_corners = perspective_transform(
            normalized_corners(),  # type: ignore[no-untyped-call]
            self._location[1],
        )
        distorted_corners = camera.distort_points(undistorted_corners)

        for w, undistorted_corner, distorted_corner, corner_id in zip(
            self.handle_widgets.values(),
            undistorted_corners,
            distorted_corners,
            normalized_corners(),  # type: ignore[no-untyped-call]
            strict=False,
        ):
            self.corner_positions[tuple(corner_id)] = undistorted_corner
            w.set_scene_pos(distorted_corner)

    def recalculate_heatmap(self) -> None:
        self.tracker_plugin.recalculate_heatmap(self.uid)

    @property
    def name(self) -> str:
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        # NOTE: This setter should work even if the plugin is not yet registered in
        # the app to create the surface while initializing the plugin from settings.
        if self.has_tracker_plugin:
            other_surfaces = [
                s
                for s in self.tracker_plugin.surfaces
                if s.uid != self.uid and s.name == name
            ]
            if len(other_surfaces) > 0:
                logger.error(f"There is already a surface named {name}")
                return

            timeline = self.tracker_plugin.get_timeline()
            timeline.remove_timeline_plot(f"Surface: {self._name}")
            timeline.remove_timeline_plot(f"Surface Gaze: {self._name}")

        self._name = name
        for view in (self.preview_window, self.preview_dock):
            if view is not None:
                view.setWindowTitle(f"Surface: {name}")

        if self.has_tracker_plugin:
            tracker_plugin = self.tracker_plugin
            tracker_plugin.add_visibility_timeline(self)
            tracker_plugin.add_surface_gaze_timeline(self)

    def on_corner_changed(self, corner_id: tuple[int, int], pos: QPointF) -> None:
        camera = self.tracker_plugin.camera

        corners = [tuple(v) for v in normalized_corners().tolist()]  # type: ignore[no-untyped-call]
        point = np.array([pos.x(), pos.y()])
        undistorted_corner = camera.undistort_points(point)
        self.corner_positions[corner_id] = undistorted_corner.flatten()
        tracker_surface = self.tracker_surface
        location = self.location
        assert tracker_surface is not None, (
            "Tracker surface is required to move a corner"
        )
        assert location is not None, "Surface location is required to move a corner"
        tracker_surface.move_corner(
            corners.index(corner_id), (pos.x(), pos.y()), location[0], camera
        )
        self.update_current_location()
        self.locations_invalidated.emit()

    def update_current_location(self, *, redraw: bool = True) -> None:
        if not self.tracker_surface:
            return

        markers = self.tracker_plugin.markers_by_frame
        visible_markers = (
            markers[self.edit_frame_idx]
            if 0 <= self.edit_frame_idx < len(markers)
            else []
        )
        camera = self.tracker_plugin.camera

        self.location = self.tracker_surface.localize(visible_markers, camera)
        if redraw:
            self.tracker_plugin.trigger_scene_update()

    @property
    @property_params(dont_encode=True)
    def edit(self) -> bool:
        return self._can_edit

    @edit.setter
    def edit(self, value: bool) -> None:
        if self._can_edit == value:
            return

        self._can_edit = value
        self.marker_edit_changed.emit()

        if not value:
            self.cleanup_widgets()
            return

        app = neon_player.instance()
        if app.is_playing:
            app.set_playback_state(False)
        self.edit_frame_idx = self.tracker_plugin.get_scene_idx_for_time()
        vrw = app.main_window.video_widget

        corners = normalized_corners()  # type: ignore[no-untyped-call]
        self.handle_widgets = {}
        for corner in corners.tolist():
            corner_tup = tuple(corner)
            self.handle_widgets[corner_tup] = SurfaceHandle(self, corner_tup)

        for corner_id, w in self.handle_widgets.items():
            w.setFixedSize(20, 20)
            w.setParent(vrw)
            w.position_changed.connect(
                lambda pos, corner=corner_id: self.on_corner_changed(corner, pos)
            )

        self.update_handle_positions()

    @property
    @property_params(dont_encode=True, widget=None)
    def edit_frame_idx(self) -> int:
        return self._edit_frame_idx

    @edit_frame_idx.setter
    def edit_frame_idx(self, value: int) -> None:
        self._edit_frame_idx = value
        # Frame changes are handled while painting; another repaint is unnecessary.
        self.update_current_location(redraw=False)

    @property
    def show_heatmap(self) -> bool:
        return self._show_heatmap

    @show_heatmap.setter
    def show_heatmap(self, value: bool) -> None:
        self._show_heatmap = value

    @property
    @property_params(min=0, max=1)
    def heatmap_smoothness(self) -> float:
        return self._heatmap_smoothness

    @heatmap_smoothness.setter
    def heatmap_smoothness(self, value: float) -> None:
        self._heatmap_smoothness = value
        self.heatmap_invalidated.emit()

    @property
    @property_params(min=0, max=1)
    def heatmap_alpha(self) -> float:
        return self._heatmap_alpha

    @heatmap_alpha.setter
    def heatmap_alpha(self, value: float) -> None:
        self._heatmap_alpha = value

    @property
    def heatmap_color(self) -> ColorMap:
        return self._heatmap_color

    @heatmap_color.setter
    def heatmap_color(self, value: ColorMap) -> None:
        self._heatmap_color = value

    @property
    @property_params(widget=None)
    def uid(self) -> str:
        return self._uid

    @uid.setter
    def uid(self, value: str) -> None:
        self._uid = value

    @property
    @property_params(widget=None, dont_encode=True)
    def tracker_plugin(self) -> "SurfaceTrackingPlugin":
        plugin = Plugin.get_instance_by_name("SurfaceTrackingPlugin")
        if not isinstance(plugin, surface_tracking.SurfaceTrackingPlugin):
            raise RuntimeError("Surface tracking plugin must be available")  # noqa: TRY004
        return plugin

    @property
    @property_params(widget=None, dont_encode=True)
    def has_tracker_plugin(self) -> bool:
        try:
            _plugin = self.tracker_plugin
            return True
        except RuntimeError:
            return False

    @property
    @property_params(label="Display")
    def display_mode(self) -> SurfaceDisplayMode:
        return self._display_mode

    @display_mode.setter
    def display_mode(self, value: SurfaceDisplayMode) -> None:
        value = SurfaceDisplayMode(value)
        if self._display_mode == value:
            return
        self._display_mode = value
        self.sync_preview()
        self.changed.emit()

    def _pip_controls_visible(self) -> bool:
        return self.display_mode is SurfaceDisplayMode.PIP

    @property
    @property_params(
        label="PiP transparency (%)",
        min=0,
        max=100,
        step=5,
        visibility_source="_pip_controls_visible",
        visibility_changed_signal="changed",  # type: ignore[arg-type] # qt-property-widgets expects a signal name.
    )
    def pip_transparency(self) -> int:
        return self._pip_transparency

    @pip_transparency.setter
    def pip_transparency(self, value: int) -> None:
        self._pip_transparency = max(0, min(100, int(value)))
        self.changed.emit()

    @property
    @property_params(widget=None)
    def pip_geometry(self) -> tuple[float, float, float, float]:
        """PiP x, y, width and height as fractions of the scene image."""
        return self._pip_geometry

    @pip_geometry.setter
    def pip_geometry(self, value: tuple[float, float, float, float]) -> None:
        if len(value) != 4 or not all(math.isfinite(v) for v in value):
            raise ValueError("PiP geometry must contain four finite values")
        x, y, width, height = value
        if width <= 0 or height <= 0:
            raise ValueError("PiP width and height must be positive")
        width, height = min(float(width), 1.0), min(float(height), 1.0)
        self._pip_geometry = (
            max(0.0, min(float(x), 1 - width)),
            max(0.0, min(float(y), 1 - height)),
            width,
            height,
        )
        if self.pip_widget is not None and not self._setting_state:
            self.pip_widget.restore_geometry()
        self.changed.emit()

    def _inline_preview_options(self) -> bool:
        return self.display_mode in (SurfaceDisplayMode.PIP, SurfaceDisplayMode.DOCKED)

    @property
    @property_params(
        label="View settings",
        visibility_source="_inline_preview_options",
        visibility_changed_signal="changed",  # type: ignore[arg-type] # qt-property-widgets expects a signal name.
    )
    def preview_options(self) -> SurfaceViewDisplayOptions:
        return self._preview_options

    @preview_options.setter
    def preview_options(self, value: SurfaceViewDisplayOptions) -> None:
        if value is self._preview_options:
            return
        self._preview_options.changed.disconnect(self.changed.emit)
        self._preview_options = value
        value._tracked_surface = self
        value.changed.connect(self.changed.emit)

    def close_preview(self) -> None:
        views = (self.preview_window, self.preview_dock, self.pip_widget)
        self.preview_window = None
        self.preview_dock = None
        self.pip_widget = None
        for view in views:
            if view is not None:
                view.close()
                view.deleteLater()

    def sync_preview(self) -> None:
        self.close_preview()
        app = neon_player.instance(required=False)
        if (
            app is None
            or app.headless
            or getattr(self, "_setting_state", False)
            or app.recording is None
            or not self.has_tracker_plugin
            or self.display_mode is SurfaceDisplayMode.OFF
        ):
            return

        if self.display_mode is SurfaceDisplayMode.WINDOW:
            self.preview_window = SurfaceViewWindow(self)
            self.preview_window.setWindowTitle(f"Surface: {self.name}")
            self.preview_window.installEventFilter(self)
            self.preview_window.resize(800, 400)
            self.preview_window.show()
        elif self.display_mode is SurfaceDisplayMode.DOCKED:
            self.preview_dock = QDockWidget(f"Surface: {self.name}", app.main_window)
            self.preview_dock.setObjectName(f"SurfacePreview-{self.uid}")
            self.preview_dock.setWidget(SurfaceViewWidget(self))
            self.preview_dock.installEventFilter(self)
            app.main_window.addDockWidget(
                Qt.DockWidgetArea.RightDockWidgetArea, self.preview_dock
            )
            self.preview_dock.show()
            app.main_window.resizeDocks(
                [self.preview_dock], [320], Qt.Orientation.Horizontal
            )
            app.main_window.resizeDocks(
                [self.preview_dock], [240], Qt.Orientation.Vertical
            )
        else:
            self.pip_widget = SurfacePipWidget(self, app.main_window.video_widget)
            self.pip_widget.show()
            self.pip_widget.raise_()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Close and (
            watched is self.preview_window or watched is self.preview_dock
        ):
            self.display_mode = SurfaceDisplayMode.OFF
        return super().eventFilter(watched, event)

    def map_points_by_time(
        self, points: npt.ArrayLike, timestamps: npt.ArrayLike
    ) -> npt.NDArray[np.float64]:
        mapped_points = []
        surface_locations = self.tracker_plugin.surface_locations[self.uid]

        points = np.array(points)
        timestamps = np.array(timestamps)

        for point, timestamp in zip(points, timestamps, strict=True):
            scene_idx = self.tracker_plugin.get_scene_idx_for_time(timestamp)
            if 0 <= scene_idx < len(surface_locations):
                location = surface_locations[scene_idx]
                if location is not None:
                    mapped_point = perspective_transform(
                        point.reshape(1, 2), location[0]
                    )[0]
                    mapped_points.append(mapped_point)
                    continue

            mapped_points.append((np.nan, np.nan))

        return np.array(mapped_points)

    def image_points_to_surface(
        self, points: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        if len(points) == 0:
            return np.array([]).reshape(-1, 2)

        location = self.location
        if location is None:
            raise RuntimeError("Surface has no current location")

        return perspective_transform(points, location[0])

    def apply_offset_and_map_gazes(
        self, gazes: GazeArray
    ) -> npt.NDArray[np.float64] | None:
        gaze_plugin = Plugin.get_instance_by_name("GazeDataPlugin")
        if not isinstance(gaze_plugin, GazeDataPlugin):
            logger.warning(
                "Surface fixations export requires gaze and fixations plugins."
            )
            return None

        offset_gazes = apply_offset(
            self.tracker_plugin.require_recording(),
            gazes.point,
            gaze_plugin.offset,
        )

        return self.map_points_by_time(offset_gazes, gazes.time)

    def export_gazes(self, gazes: GazeArray, destination: Path = Path()) -> None:
        mapped_gazes = self.apply_offset_and_map_gazes(gazes)
        if mapped_gazes is None:
            logger.critical("Mapped gazes are required to export surface gazes")
            return

        lower_pass = np.all(mapped_gazes >= 0, axis=1)
        upper_pass = np.all(mapped_gazes <= 1.0, axis=1)
        gazes_on_surface = lower_pass & upper_pass

        recording = self.tracker_plugin.require_recording()
        gaze_data = pd.DataFrame(
            {
                "recording id": recording.info["recording_id"],
                "timestamp [ns]": gazes.time,
                "gaze detected on surface": gazes_on_surface,
                "gaze position on surface x [normalized]": mapped_gazes[:, 0],
                "gaze position on surface y [normalized]": mapped_gazes[:, 1],
            }
        )

        gaze_data = gaze_data.dropna(
            subset=[
                "gaze position on surface x [normalized]",
                "gaze position on surface y [normalized]",
            ]
        )

        gaze_data.to_csv(
            destination / f"gaze_positions_on_surface_{self.name}.csv", index=False
        )

        if self._heatmap is None:
            logger.warning("Heatmap is not available for export")
            return

        cv2.imwrite(
            str(destination / f"{self.name}_heatmap.png"),
            cv2.applyColorMap(self._heatmap, self.heatmap_color.value),
        )

    def export_fixations(self, gazes: GazeArray, destination: Path = Path()) -> None:
        fixations_plugin = Plugin.get_instance_by_name("FixationsPlugin")
        if not isinstance(fixations_plugin, FixationsPlugin):
            logger.warning(
                "Surface fixations export requires gaze and fixations plugins."
            )
            return

        fixation_data = fixations_plugin.get_export_fixations()
        fixation_data = self._append_mapped_fixation_data(gazes, fixation_data)

        # drop unused columns
        fixation_data = fixation_data.drop(
            columns=[
                "fixation x [px]",
                "fixation y [px]",
                "azimuth [deg]",
                "elevation [deg]",
            ]
        )

        fixation_data.to_csv(
            destination / f"fixations_on_surface_{self.name}.csv", index=False
        )

    def _append_mapped_fixation_data(
        self, gazes: GazeArray, fixation_data: pd.DataFrame
    ) -> pd.DataFrame:
        fixation_data["fixation detected on surface"] = False

        fixations_on_surfs = []
        mapped_fixation_points = np.full((len(fixation_data), 2), np.nan)
        for idx, (_, fixation) in enumerate(fixation_data.iterrows()):
            start_mask = gazes.time >= fixation["start timestamp [ns]"]
            end_mask = gazes.time <= fixation["end timestamp [ns]"]
            fixation_gazes = gazes[start_mask & end_mask]

            if not fixation_gazes.size:
                fixations_on_surfs.append(False)
                continue

            mapped_gazes = self.apply_offset_and_map_gazes(fixation_gazes)
            assert mapped_gazes is not None, (
                "Mapped gazes are required to map fixation data"
            )

            lower_pass = np.all(mapped_gazes >= 0, axis=1)
            upper_pass = np.all(mapped_gazes <= 1.0, axis=1)
            gazes_on_surface = lower_pass & upper_pass

            # Fixation is detected on surface if at least one gaze sample within
            # the fixation is mapped within the surface boundaries
            fixations_on_surfs.append(bool(np.any(gazes_on_surface)))

            # Mapped fixation position is derived as the average of all mapped gaze
            # samples within the fixation
            if not np.all(np.isnan(mapped_gazes)):
                mapped_fixation_points[idx, :] = np.nanmean(mapped_gazes, axis=0)

        fixation_data["fixation detected on surface"] = fixations_on_surfs
        fixation_data["fixation x [normalized]"] = mapped_fixation_points[:, 0]
        fixation_data["fixation y [normalized]"] = mapped_fixation_points[:, 1]

        return fixation_data

    def render(self, painter: QPainter, time_in_recording: int = -1) -> None:
        if self.location is None:
            return

        if time_in_recording == -1:
            time_in_recording = neon_player.instance().current_ts

        app = neon_player.instance()
        recording = app.recording
        assert recording is not None, (
            "Recording must be loaded before rendering a surface"
        )

        scene_idx = self.tracker_plugin.get_scene_idx_for_time(time_in_recording)
        scene_frame = recording.scene[scene_idx]
        camera = self.tracker_plugin.camera
        undistorted_image = camera.undistort_image(scene_frame.bgr)
        surface_image = utils.crop_image(  # type: ignore[no-untyped-call]
            undistorted_image,
            self.location[1],
            width=self.preview_options.render_size[0],
            height=None,
        )

        surface_image = surface_image[
            : self.preview_options.render_size[1], : self.preview_options.render_size[0]
        ]
        painter.drawImage(0, 0, qimage_from_frame(surface_image))

        gaze_plugin = Plugin.get_instance_by_name("GazeDataPlugin")
        if not isinstance(gaze_plugin, GazeDataPlugin):
            logger.warning(
                "Gaze data plugin is required to render gaze on the surface view"
            )
            return

        scene_gazes = gaze_plugin.get_gazes_for_scene(scene_idx).point
        gazes = (
            camera.undistort_points(scene_gazes)
            if len(scene_gazes) > 0
            else scene_gazes
        )

        mapped_gazes = self.image_points_to_surface(gazes)
        mapped_gazes[:, 0] *= self.preview_options.render_size[0]
        mapped_gazes[:, 1] *= self.preview_options.render_size[1]

        offset_gazes = None

        aggregations = {}
        offset_aggregations = {}
        for viz in self.preview_options.visualizations:
            if viz.use_offset:
                if offset_gazes is None:
                    offset_gazes = gazes + np.array(
                        [
                            gaze_plugin.offset_x * scene_frame.width,
                            gaze_plugin.offset_y * scene_frame.height,
                        ]
                    )
                    mapped_offset_gazes = self.image_points_to_surface(offset_gazes)
                    mapped_offset_gazes[:, 0] *= self.preview_options.render_size[0]
                    mapped_offset_gazes[:, 1] *= self.preview_options.render_size[1]

                if viz._aggregation not in offset_aggregations:
                    offset_aggregations[viz._aggregation] = viz._aggregation.apply(
                        mapped_offset_gazes
                    )

            elif viz._aggregation not in aggregations:
                aggregations[viz._aggregation] = viz._aggregation.apply(mapped_gazes)

            aggregation_dict = offset_aggregations if viz.use_offset else aggregations
            viz.render(painter, aggregation_dict[viz._aggregation])

    def render_pip(
        self,
        painter: QPainter,
        rect: QRectF,
        timestamp: int,
        location: "SurfaceLocation | None" = None,
    ) -> None:
        """Compose a transparent PiP layer for either a widget or a scene export."""
        width, height = self.preview_options.render_size
        if (
            width <= 0
            or height <= 0
            or self.pip_transparency == 100
            or (location is None and self.location is None)
        ):
            return
        device = painter.device()
        assert device is not None, "PiP rendering requires an active painter"
        ratio = device.devicePixelRatioF()
        layer = QImage(
            rect.size().toSize() * ratio, QImage.Format.Format_ARGB32_Premultiplied
        )
        if layer.isNull():
            return
        layer.setDevicePixelRatio(ratio)
        layer.fill(Qt.GlobalColor.transparent)
        layer_painter = QPainter(layer)
        # Export timestamps can differ from the GUI playhead. Avoid emitting UI
        # signals or leaving a temporary export location in the live preview.
        previous_location = self._location
        if location is not None:
            self._location = location
        try:
            layer_painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            scale = min(rect.width() / width, rect.height() / height)
            layer_painter.translate(
                (rect.width() - width * scale) / 2,
                (rect.height() - height * scale) / 2,
            )
            layer_painter.scale(scale, scale)
            self.render(layer_painter, timestamp)
        finally:
            layer_painter.end()
            self._location = previous_location
        painter.save()
        try:
            painter.setOpacity(painter.opacity() * (1 - self.pip_transparency / 100))
            painter.drawImage(rect, layer)
        finally:
            painter.restore()

    @action
    @action_params(
        compact=True,
        icon=QIcon.fromTheme("window-new"),
    )
    def view_surface(self) -> None:
        if self.display_mode is SurfaceDisplayMode.OFF:
            self.display_mode = SurfaceDisplayMode.WINDOW
        else:
            view = self.preview_window or self.preview_dock or self.pip_widget
            if view is not None:
                view.show()
                view.raise_()
            else:
                self.sync_preview()

    @action
    @action_params(
        compact=True,
        icon=QIcon.fromTheme("object-rotate-right"),
    )
    def rotate(self) -> None:
        assert self.tracker_surface is not None, (
            "Tracker surface is required to rotate a surface"
        )
        self.tracker_surface.rotate()  # type: ignore[no-untyped-call]
        if self.edit:
            self.update_current_location()
        self.locations_invalidated.emit()
