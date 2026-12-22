import enum
import logging
import typing as T
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from pupil_labs.neon_recording import NeonRecording
from pupil_labs.neon_recording.sample import match_ts
from pupil_labs.neon_recording.timeseries import GazeTimeseries, WornTimeseries
from pupil_labs.neon_recording.timeseries.gaze import GazeArray
from PySide6.QtCore import QObject, QPointF, Signal
from PySide6.QtGui import QColor, QIcon, QPainter
from qt_property_widgets.utilities import (
    PersistentPropertiesMixin,
    action_params,
    property_params,
)

from pupil_labs import neon_player
from pupil_labs.neon_player import action
from pupil_labs.neon_player.ui import ListPropertyAppenderAction
from pupil_labs.neon_player.ui.timeline_dock_tooltips import default_broken_bar_tooltip
from pupil_labs.neon_player.utilities import (
    cart_to_spherical,
    find_ranged_index,
    get_scene_intrinsics,
    match_time_indices,
    unproject_points,
)

logger = logging.getLogger(__name__)

BLINK_GAZE_COLOR = "#B3B2B8"
BLINK_GAZE_ALPHA = 128


def default_blink_color() -> QColor:
    color = QColor(BLINK_GAZE_COLOR)
    color.setAlpha(BLINK_GAZE_ALPHA)
    return color


def blinks_plugin_enabled() -> bool:
    app = neon_player.instance(required=False)
    return app is not None and "BlinksPlugin" in app.plugins_by_class


class Aggregation(enum.Enum):
    Raw = "Raw"
    Mean = "Mean"
    Median = "Median"
    First = "First"
    Last = "Last"

    def apply(self, samples: np.ndarray) -> np.ndarray:
        if self is Aggregation.Raw or len(samples) == 0:
            v = samples

        elif self is Aggregation.Mean:
            v = samples.mean(axis=0)

        elif self is Aggregation.Median:
            v = np.median(samples, axis=0)

        elif self is Aggregation.First:
            v = samples[0]

        elif self is Aggregation.Last:
            v = samples[-1]

        if len(samples.shape) > 1:
            return v.reshape(-1, samples.shape[-1])

        else:
            return v.reshape(-1)


def _is_sorted(timestamps: npt.NDArray[np.int64]) -> bool:
    return bool(np.all(timestamps[1:] >= timestamps[:-1]))


class GazeDataPlugin(neon_player.Plugin):
    label = "Gaze Data"
    offset_changed = Signal()

    def __init__(self) -> None:
        super().__init__()

        self.render_layer = 10
        self._offset_x = 0.0
        self._offset_y = 0.0
        self.worn_data: WornTimeseries | None = None
        self._worn_times_sorted = False
        self._gaze_times_sorted = False

        self._visualizations: list[GazeVisualization] = [
            CircleViz(),
        ]

        self.header_action = ListPropertyAppenderAction("visualizations", "+ Add viz")

    def on_recording_loaded(self, recording: NeonRecording) -> None:
        for viz in self._visualizations:
            viz.on_recording_loaded(recording)

        # Binary search needs sorted timestamps, which multi-part recordings
        # don't guarantee; per-frame lookups fall back to slower paths otherwise.
        try:
            self._gaze_times_sorted = _is_sorted(recording.gaze.time)
        except NeonRecording.SensorError:
            self._gaze_times_sorted = False

        try:
            self.worn_data = recording.worn
            self._worn_times_sorted = _is_sorted(self.worn_data.time)

            worn_on = self.worn_data.worn // 255
            worn_on = np.concatenate([[0], worn_on])
            state_diff = np.diff(worn_on.astype(int))

            start_times = self.worn_data.time[state_diff == 1].tolist()
            stop_times = self.worn_data.time[state_diff == -1].tolist()

            if len(stop_times) < len(start_times):
                stop_times.append(self.worn_data[-1][0])

            self.get_timeline().add_timeline_broken_bar(
                "Worn",
                list(zip(start_times, stop_times, strict=False)),
                tooltip=default_broken_bar_tooltip(prefix="On"),
            )

        except Exception:  # noqa: BLE001
            self.worn_data = None
            logger.warning(
                "Failed to load worn data. Gaze visualizations will be "
                "rendered assuming the headset is always worn."
            )

    def on_disabled(self) -> None:
        if self.worn_data:
            self.get_timeline().remove_timeline_plot("Worn")
            self.worn_data = None

    def render(self, painter: QPainter, time_in_recording: int) -> None:
        recording = self.recording
        if not recording:
            return

        scene_idx = self.get_scene_idx_for_time(time_in_recording)
        if scene_idx >= len(recording.scene) or scene_idx < 0:
            return

        samples = self.get_gazes_for_scene(scene_idx)
        gazes = samples.point
        offset_gazes = apply_offset(recording, gazes, self.offset)
        worns = self.get_worns(samples, time_in_recording)
        blink_flags = get_blink_flags(recording, samples.time)

        render_gaze_visualizations(
            painter, self._visualizations, gazes, offset_gazes, worns, blink_flags
        )

    def get_gazes_for_scene(self, scene_idx: int = -1) -> GazeArray:
        recording = self.recording
        if not recording:
            raise RuntimeError("Gaze samples require a loaded recording")

        if scene_idx < 0:
            scene_idx = self.get_scene_idx_for_time()

        # Gaze samples from this scene frame's start until the next frame starts
        scene_times = recording.scene.time
        gaze_times = recording.gaze.time
        start_time = scene_times[scene_idx]
        is_last_frame = scene_idx >= len(recording.scene) - 1
        stop_time = None if is_last_frame else scene_times[scene_idx + 1]

        if not self._gaze_times_sorted:
            time_mask = gaze_times >= start_time
            if stop_time is not None:
                time_mask &= gaze_times < stop_time

            # TODO(type-checking): Neon Recording types mask indexing as a record.
            return recording.gaze[time_mask]  # type: ignore[return-value]

        start = np.searchsorted(gaze_times, start_time, side="left")
        stop = (
            len(gaze_times)
            if stop_time is None
            else np.searchsorted(gaze_times, stop_time, side="left")
        )

        # TODO(type-checking): Neon Recording leaves Timeseries.data untyped.
        return recording.gaze.data[start:stop]  # type: ignore[no-any-return]

    def get_worns(
        self, samples: GazeArray, time_in_recording: int
    ) -> npt.NDArray[np.float64 | np.int64]:
        try:
            if self.worn_data is None:
                raise ValueError("No worn data available")

            if not self._worn_times_sorted:
                raise ValueError("Worn timestamps are not sorted")

            worn_indices = match_time_indices(samples.time, self.worn_data.time)
            if np.any(worn_indices < 0):
                raise ValueError("No matching worn data")

            # TODO(type-checking): Neon Recording mistypes its field arrays.
            worns: npt.NDArray[np.float64 | np.int64] = self.worn_data.worn[
                worn_indices
            ]  # type: ignore[assignment]
        except Exception:  # noqa: BLE001
            if self.worn_data is not None and len(samples) > 0:
                logger.debug(
                    f"No matching worn data for {time_in_recording}, assuming "
                    f"that the headset was worn"
                )

            worns = np.array([255])

        return worns

    @action
    @action_params(compact=True, icon=QIcon(str(neon_player.asset_path("export.svg"))))
    def export(self, destination: Path = Path()) -> None:
        recording = self.recording
        if recording is None:
            return

        export_window = self.app.get_export_window()
        gaze = _prepare_gaze_export(
            recording, self.worn_data, export_window, self.offset
        )

        if gaze.empty:
            logger.warning("No gaze data are present in the export window")
            return

        export_file = destination / "gaze.csv"
        gaze.to_csv(export_file, index=False)

        logger.info(f"Exported gaze to {export_file}")

    @property
    @property_params(min=-1, max=1, step=0.01, decimals=3)
    def offset_x(self) -> float:
        return self._offset_x

    @offset_x.setter
    def offset_x(self, value: float) -> None:
        self._offset_x = value
        self.offset_changed.emit()

    @property
    @property_params(min=-1, max=1, step=0.01, decimals=3)
    def offset_y(self) -> float:
        return self._offset_y

    @offset_y.setter
    def offset_y(self, value: float) -> None:
        self._offset_y = value
        self.offset_changed.emit()

    @property
    @property_params(widget=None, dont_encode=True)
    def offset(self) -> tuple[float, float]:
        return (self._offset_x, self._offset_y)

    @property
    @property_params(
        use_subclass_selector=True,
        prevent_add=True,
        item_params={"label_field": "label"},
        primary=True,
    )
    def visualizations(self) -> list["GazeVisualization"]:
        return self._visualizations

    @visualizations.setter
    def visualizations(self, value: list["GazeVisualization"]) -> None:
        recording = self.recording
        self._visualizations = value

        for viz in self._visualizations:
            viz.changed.connect(self.changed.emit)
            if recording is not None:
                viz.on_recording_loaded(recording)


class GazeVisualization(PersistentPropertiesMixin, QObject):
    changed = Signal()
    blink_visibility_changed = Signal()

    _known_types: T.ClassVar[list[type["GazeVisualization"]]] = []

    def __init__(self) -> None:
        super().__init__()
        self._use_offset = True
        self._aggregation = Aggregation.Mean
        self._show_when_worn = True
        self._show_when_not_worn = False

        self.recording: NeonRecording | None = None

        app = neon_player.instance(required=False)
        if app is not None:
            app.plugins_toggled.connect(self.blink_visibility_changed)

    @staticmethod
    def _blinks_plugin_enabled() -> bool:
        return blinks_plugin_enabled()

    def render(
        self,
        painter: QPainter,
        gazes: npt.NDArray[np.float32 | np.float64],
        during_blink: bool = False,
    ) -> None:
        raise NotImplementedError("Subclasses must implement this method")

    def __init_subclass__(cls: type["GazeVisualization"], **kwargs: object) -> None:
        GazeVisualization._known_types.append(cls)

    def on_recording_loaded(self, recording: NeonRecording) -> None:
        self.recording = recording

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

        # NOTE: Gaze visualizations require the class name to be loaded correctly
        state["__class__"] = self.__class__.__name__
        return state

    @property
    def use_offset(self) -> bool:
        return self._use_offset

    @use_offset.setter
    def use_offset(self, value: bool) -> None:
        self._use_offset = value

    @property
    def aggregation(self) -> Aggregation:
        return self._aggregation

    @aggregation.setter
    def aggregation(self, value: Aggregation) -> None:
        self._aggregation = value

    @property
    def show_when_worn(self) -> bool:
        return self._show_when_worn

    @show_when_worn.setter
    def show_when_worn(self, value: bool) -> None:
        self._show_when_worn = value

    @property
    def show_when_not_worn(self) -> bool:
        return self._show_when_not_worn

    @show_when_not_worn.setter
    def show_when_not_worn(self, value: bool) -> None:
        self._show_when_not_worn = value


class CircleViz(GazeVisualization):
    label = "Circle"

    def __init__(self) -> None:
        super().__init__()
        self._color = QColor(255, 0, 0, 128)
        self._blink_color = default_blink_color()
        self._radius = 30
        self._stroke_width = 10
        self._applied_radius: float = self._radius
        self._applied_stroke_width: float = self._stroke_width

    def cap_radius_stroke(self) -> None:
        """
        If stroke width exceeds 2 * radius (i.e., the user tries to fill the whole
        circle), the circle is rendered incorrectly on exported frames. To prevent this
        we cap the stroke width to be at most 2 * radius, and adjust the radius
        accordingly to maintain the overall size of the rendered circle.
        """
        self._applied_radius = self.radius
        self._applied_stroke_width = self.stroke_width

        if self.stroke_width <= 2 * self.radius:
            return

        self._applied_radius = self.radius / 2 + self.stroke_width / 4
        self._applied_stroke_width = 2 * self._applied_radius

    def render(
        self,
        painter: QPainter,
        gazes: npt.NDArray[np.float32 | np.float64],
        during_blink: bool = False,
    ) -> None:
        if not gazes.size:
            return

        render_color = self.blink_color if during_blink else self.color

        pen = painter.pen()
        pen.setWidthF(self._applied_stroke_width)
        pen.setColor(render_color)
        painter.setPen(pen)

        for gaze in gazes:
            center = QPointF(gaze[0], gaze[1])
            painter.drawEllipse(center, self._applied_radius, self._applied_radius)

    @property
    def color(self) -> QColor:
        return self._color

    @color.setter
    def color(self, value: QColor) -> None:
        self._color = value

    @property
    @property_params(
        label="Color during blinks",
        visibility_source="_blinks_plugin_enabled",
        visibility_changed_signal="blink_visibility_changed",  # type: ignore[arg-type]
    )
    def blink_color(self) -> QColor:
        return self._blink_color

    @blink_color.setter
    def blink_color(self, value: QColor) -> None:
        self._blink_color = value

    @property
    @property_params(min=1, max=999)
    def radius(self) -> int:
        return self._radius

    @radius.setter
    def radius(self, value: int) -> None:
        self._radius = value
        self.cap_radius_stroke()

    @property
    @property_params(min=1, max=999)
    def stroke_width(self) -> int:
        return self._stroke_width

    @stroke_width.setter
    def stroke_width(self, value: int) -> None:
        self._stroke_width = value
        self.cap_radius_stroke()


class CrosshairViz(GazeVisualization):
    label = "Crosshair"

    def __init__(self) -> None:
        super().__init__()
        self._color = QColor(0, 255, 0, 128)
        self._blink_color = default_blink_color()
        self._size = 40
        self._gap_size = 20
        self._stroke_width = 5
        self._draw_dot = True

    def render(
        self,
        painter: QPainter,
        gazes: npt.NDArray[np.float32 | np.float64],
        during_blink: bool = False,
    ) -> None:
        if not gazes.size:
            return

        render_color = self.blink_color if during_blink else self.color

        brush = painter.brush()
        pen = painter.pen()
        pen.setColor("#00000000")
        painter.setPen(pen)
        painter.setBrush(render_color)

        if self._draw_dot:
            for gaze in gazes:
                center = QPointF(gaze[0], gaze[1])

                painter.drawEllipse(
                    center, self._stroke_width / 2, self._stroke_width / 2
                )

        pen.setWidth(self._stroke_width)
        pen.setColor(render_color)
        painter.setPen(pen)

        for gaze in gazes:
            center = QPointF(gaze[0], gaze[1])

            # Draw horizontal lines
            painter.drawLine(
                QPointF(center.x() - self._gap_size, center.y()),
                QPointF(center.x() - self._gap_size - self._size, center.y()),
            )
            painter.drawLine(
                QPointF(center.x() + self._gap_size + self._size, center.y()),
                QPointF(center.x() + self._gap_size, center.y()),
            )

            # Draw vertical lines
            painter.drawLine(
                QPointF(center.x(), center.y() - self._gap_size),
                QPointF(center.x(), center.y() - self._gap_size - self._size),
            )

            painter.drawLine(
                QPointF(center.x(), center.y() + self._gap_size),
                QPointF(center.x(), center.y() + self._gap_size + self._size),
            )

        painter.setBrush(brush)

    @property
    def color(self) -> QColor:
        return self._color

    @color.setter
    def color(self, value: QColor) -> None:
        self._color = value

    @property
    @property_params(
        label="Color during blinks",
        visibility_source="_blinks_plugin_enabled",
        visibility_changed_signal="blink_visibility_changed",  # type: ignore[arg-type]
    )
    def blink_color(self) -> QColor:
        return self._blink_color

    @blink_color.setter
    def blink_color(self, value: QColor) -> None:
        self._blink_color = value

    @property
    @property_params(min=0, max=1920)
    def size(self) -> int:
        return self._size

    @size.setter
    def size(self, value: int) -> None:
        self._size = value

    @property
    @property_params(min=0, max=1920)
    def gap_size(self) -> int:
        return self._gap_size

    @gap_size.setter
    def gap_size(self, value: int) -> None:
        self._gap_size = value

    @property
    @property_params(min=1, max=100)
    def stroke_width(self) -> int:
        return self._stroke_width

    @stroke_width.setter
    def stroke_width(self, value: int) -> None:
        self._stroke_width = value

    @property
    def draw_dot(self) -> bool:
        return self._draw_dot

    @draw_dot.setter
    def draw_dot(self, value: bool) -> None:
        self._draw_dot = value


def get_blink_flags(
    recording: NeonRecording, timestamps: npt.NDArray[np.int64]
) -> npt.NDArray[np.bool_] | None:
    if len(timestamps) == 0 or not blinks_plugin_enabled():
        return None

    try:
        blinks = recording.blinks
        if len(blinks) == 0:
            return None
        return find_ranged_index(timestamps, blinks.start_time, blinks.stop_time) >= 0

    except Exception:
        logger.debug("Failed to match blinks for gaze rendering", exc_info=True)
        return None


def render_gaze_visualizations(
    painter: QPainter,
    visualizations: list[GazeVisualization],
    gazes: npt.NDArray[np.float32 | np.float64],
    offset_gazes: npt.NDArray[np.float32 | np.float64],
    worns: npt.NDArray[np.float64 | np.int64],
    blink_flags: npt.NDArray[np.bool_] | None,
) -> None:
    """
    Renders gaze visualizations on the provided painter, taking into account
    the gaze offset, worn/not worn state, and blinks.

    Coordinate systems of gaze points and the painter should match. Surface crop
    view uses this function as well.
    """

    aggregations: dict[Aggregation, npt.NDArray[np.float32 | np.float64]] = {}
    offset_aggregations: dict[Aggregation, npt.NDArray[np.float32 | np.float64]] = {}
    worn_aggregations: dict[Aggregation, npt.NDArray[np.float64 | np.int64]] = {}
    blink_aggregations: dict[Aggregation, npt.NDArray[np.bool_]] = {}

    for viz in visualizations:
        aggregation = viz.aggregation
        if aggregation not in aggregations:
            aggregations[aggregation] = aggregation.apply(gazes)
            offset_aggregations[aggregation] = aggregation.apply(offset_gazes)
            worn_aggregations[aggregation] = aggregation.apply(worns)
            if blink_flags is not None:
                # A frame counts as blinking only if most of its samples do.
                blink_aggregations[aggregation] = aggregation.apply(blink_flags) > 0.5

        aggregation_dict = offset_aggregations if viz.use_offset else aggregations
        if len(aggregation_dict[aggregation]) == 0:
            continue

        renderable_mask = np.array([False] * len(aggregation_dict[aggregation]))
        if viz.show_when_worn:
            mask = worn_aggregations[aggregation] >= 128
            renderable_mask = renderable_mask | mask

        if viz.show_when_not_worn:
            mask = worn_aggregations[aggregation] < 128
            renderable_mask = renderable_mask | mask

        blinking = (
            blink_aggregations[aggregation][renderable_mask]
            if aggregation in blink_aggregations
            else None
        )

        render_gazes = aggregation_dict[aggregation][renderable_mask]
        if blinking is None:
            viz.render(painter, render_gazes)
            continue

        viz.render(painter, render_gazes[blinking], during_blink=True)
        viz.render(painter, render_gazes[~blinking])


def apply_offset(
    recording: NeonRecording,
    gazes: npt.NDArray[np.float32 | np.float64],
    offset: tuple[float, float],
) -> npt.NDArray[np.float64]:
    width = recording.scene.width
    height = recording.scene.height
    if width is None or height is None:
        return gazes.astype(np.float64)

    offset_x, offset_y = offset
    offset_pixels = np.array([offset_x * width, offset_y * height]).astype(np.float64)
    return gazes.astype(np.float64) + offset_pixels


def _prepare_gaze_export(
    recording: NeonRecording,
    worn_data: WornTimeseries | None,
    export_window: tuple[int, int],
    gaze_offset: tuple[float, float],
) -> pd.DataFrame:
    start_time, stop_time = export_window
    start_mask = recording.gaze.time >= start_time
    stop_mask = recording.gaze.time <= stop_time

    export_gazes = recording.gaze[start_mask & stop_mask]
    if not len(export_gazes):
        return pd.DataFrame()

    # TODO(type-checking): Neon Recording mistypes numerical field arrays.
    export_gaze_points = apply_offset(recording, export_gazes.point, gaze_offset)  # type: ignore[arg-type]

    scene_camera_matrix, scene_distortion_coefficients = get_scene_intrinsics(recording)
    spherical_coords = cart_to_spherical(
        unproject_points(
            export_gaze_points,
            scene_camera_matrix,
            scene_distortion_coefficients,
        )
    )

    gaze = pd.DataFrame(
        {
            "recording id": recording.info["recording_id"],
            "timestamp [ns]": export_gazes.time,
            "gaze x [px]": export_gaze_points[:, 0],
            "gaze y [px]": export_gaze_points[:, 1],
            "azimuth [deg]": spherical_coords[2],
            "elevation [deg]": spherical_coords[1],
        }
    )
    if worn_data:
        # TODO(type-checking): Neon Recording mistypes masked array selection.
        gaze["worn"] = _prepare_worn_export(export_gazes, worn_data)  # type: ignore[arg-type]
    else:
        logger.warning("No worn data to export")

    try:
        # TODO(type-checking): Neon Recording mistypes indexed timestamps.
        matched_fixation_ids = (
            find_ranged_index(
                export_gazes.time,  # type: ignore[arg-type]
                recording.fixations.start_time,
                recording.fixations.stop_time,
            )
            + 1
        )
        gaze["fixation id"] = matched_fixation_ids
        gaze["fixation id"] = gaze["fixation id"].replace(0, None)
    except Exception:
        logger.warning("Failed to match fixations", exc_info=True)

    try:
        # TODO(type-checking): Neon Recording mistypes indexed timestamps.
        matched_blink_ids = (
            find_ranged_index(
                export_gazes.time,  # type: ignore[arg-type]
                recording.blinks.start_time,
                recording.blinks.stop_time,
            )
            + 1
        )
        gaze["blink id"] = matched_blink_ids
        gaze["blink id"] = gaze["blink id"].replace(0, None)
    except Exception:
        logger.warning("Failed to match blinks", exc_info=True)

    return gaze


def _prepare_worn_export(
    gazes: GazeTimeseries, worn: WornTimeseries
) -> npt.NDArray[np.float64]:
    # TODO(type-checking): Neon Recording mistypes its timestamp arrays.
    gaze_in_worn_idx = match_ts(gazes.time, worn.time)  # type: ignore[arg-type]
    matched = gazes.time == worn.time[gaze_in_worn_idx]
    matched_indices = gaze_in_worn_idx[matched]
    export_worn = np.full_like(gazes.time, np.nan, dtype=np.float64)
    export_worn[matched] = worn.worn[matched_indices] / 255.0
    return export_worn
