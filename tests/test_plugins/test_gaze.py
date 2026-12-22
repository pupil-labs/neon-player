from collections.abc import Callable
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
import pytest
from pupil_labs.neon_recording import NeonRecording
from PySide6.QtGui import QColor, QImage, QPainter
from qt_property_widgets.widgets import PropertyForm

from pupil_labs.neon_player.plugins.blinks import BlinksPlugin
from pupil_labs.neon_player.plugins.gaze import (
    BLINK_GAZE_COLOR,
    Aggregation,
    CircleViz,
    CrosshairViz,
    GazeDataPlugin,
    _prepare_gaze_export,
    apply_offset,
    get_blink_flags,
    render_gaze_visualizations,
)
from tests.mocks import (
    MockBlinks,
    mock_gaze_timeseries,
    mock_scene_timeseries,
    mock_worn_timeseries,
)

if TYPE_CHECKING:
    from tests.conftest import MockNeonPlayerApp


def test_circle_viz_parameter_capping_not_required() -> None:
    viz = CircleViz()
    viz.radius = 30
    viz.stroke_width = 10  # < 2 * radius
    assert viz._applied_radius == viz.radius
    assert viz._applied_stroke_width == viz.stroke_width


def test_circle_viz_parameter_capping_required() -> None:
    viz = CircleViz()
    viz.radius = 30
    viz.stroke_width = 80  # > 2 * radius
    assert viz._applied_radius == 35
    assert viz._applied_stroke_width == 70


def test_gaze_plugin_to_dict_viz_have_class_names(
    qapp: "MockNeonPlayerApp",
    mock_neon_recording: Callable[..., NeonRecording],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qapp, "recording", mock_neon_recording())

    plugin = GazeDataPlugin()
    plugin.visualizations = [CircleViz(), CrosshairViz()]
    state = plugin.to_dict(recursive=True)

    assert state["visualizations"][0]["__class__"] == "CircleViz"
    assert state["visualizations"][1]["__class__"] == "CrosshairViz"


@pytest.mark.parametrize(
    ("offset", "expected_gaze"),
    [
        ((0.0, 0.0), (300.0, 400.0)),
        ((0.01, 0.0), (316.0, 400.0)),
        ((0.0, 0.01), (300.0, 412.0)),
        ((0.01, 0.01), (316.0, 412.0)),
    ],
)
def test_apply_offset(
    offset: tuple[float, float],
    expected_gaze: tuple[float, float],
    mock_neon_recording: Callable[..., NeonRecording],
) -> None:
    timestamps = np.array([1, 2, 3])
    gaze_x = np.array([300, 300, 300], dtype=np.float64)
    gaze_y = np.array([400, 400, 400], dtype=np.float64)
    gaze = mock_gaze_timeseries(timestamps, gaze_x, gaze_y)
    recording = mock_neon_recording(
        scene=mock_scene_timeseries([1, 2, 3]),
    )
    corrected_gazes = apply_offset(recording, gaze.point, offset)

    # NOTE: assuming 1600x1200 resolution of the scene video
    expected_x, expected_y = expected_gaze
    assert np.allclose(corrected_gazes[:, 0], expected_x), (
        "Offset correction for gaze x-coordinate is not applied correctly"
    )
    assert np.allclose(corrected_gazes[:, 1], expected_y), (
        "Offset correction for gaze x-coordinate is not applied correctly"
    )


def test_prepare_gaze_export_respects_export_window(
    mock_neon_recording: Callable[..., NeonRecording],
) -> None:
    timestamps = np.array([1, 2, 3])
    gaze_x = np.array([300, 300, 300], dtype=np.float64)
    gaze_y = np.array([400, 400, 400], dtype=np.float64)
    recording = mock_neon_recording(
        gaze=mock_gaze_timeseries(timestamps, gaze_x, gaze_y),
        scene=mock_scene_timeseries(timestamps),
        info={"recording_id": "mock"},
    )
    export_window = (5, 7)  # contains no gaze timestamps
    gaze_offset = (0.0, 0.0)

    gaze_df = _prepare_gaze_export(recording, None, export_window, gaze_offset)
    assert gaze_df.empty


def test_prepare_gaze_export_applies_gaze_offset(
    mock_neon_recording: Callable[..., NeonRecording],
) -> None:
    timestamps = np.array([1, 2, 3])
    gaze_x = np.array([300, 300, 300], dtype=np.float64)
    gaze_y = np.array([400, 400, 400], dtype=np.float64)
    recording = mock_neon_recording(
        gaze=mock_gaze_timeseries(timestamps, gaze_x, gaze_y),
        scene=mock_scene_timeseries(timestamps),
        info={"recording_id": "mock"},
    )

    gaze_offset = (0.01, 0.01)
    gaze_df = _prepare_gaze_export(recording, None, (0, 4), gaze_offset)

    # NOTE: assuming 1600x1200 resolution of the scene video
    assert np.allclose(gaze_df["gaze x [px]"].values, 316.0)
    assert np.allclose(gaze_df["gaze y [px]"].values, 412.0)


def test_prepare_export_data_no_worn_data(
    mock_neon_recording: Callable[..., NeonRecording],
) -> None:
    timestamps = np.arange(5)
    mock_gaze = mock_gaze_timeseries(
        time=timestamps, point_x=np.arange(5), point_y=np.arange(5)
    )
    mock_scene = mock_scene_timeseries(timestamps)
    recording = mock_neon_recording(gaze=mock_gaze, scene=mock_scene)
    gaze = _prepare_gaze_export(recording, None, (0.5, 3.5), (0.0, 0.0))
    assert len(gaze) == 3
    assert "worn" not in gaze.columns


def test_prepare_export_data_with_worn_data(
    mock_neon_recording: Callable[..., NeonRecording],
) -> None:
    # Simulate the case of mismatch between gaze and worn length
    timestamps = np.arange(5)
    mock_gaze = mock_gaze_timeseries(
        timestamps, point_x=np.arange(5), point_y=np.arange(5)
    )
    mock_worn = mock_worn_timeseries(timestamps[:-1], worn=[255, 255, 0, 255])
    mock_scene = mock_scene_timeseries(timestamps)

    recording = mock_neon_recording(gaze=mock_gaze, worn=mock_worn, scene=mock_scene)
    gaze = _prepare_gaze_export(recording, recording.worn, (0.5, 4.5), (0.0, 0.0))
    assert len(gaze) == 4

    assert np.allclose(gaze["worn"].values, np.array([1, 0, 1, np.nan]), equal_nan=True)


def test_apply_offset_empty_points(
    mock_neon_recording: Callable[..., NeonRecording],
) -> None:
    recording = mock_neon_recording(scene=mock_scene_timeseries([1]))
    points = np.empty((0, 2), dtype=np.float32)
    result = apply_offset(recording, points, (0.1, 0.2))
    assert result.shape == (0, 2)


@pytest.mark.parametrize(
    "gaze_times",
    [
        pytest.param([0, 1, 2, 3, 4, 5, 6, 7], id="sorted"),
        pytest.param([4, 5, 6, 7, 0, 1, 2, 3], id="unsorted-multi-part"),
    ],
)
def test_get_gazes_for_scene_selects_samples_until_next_frame(
    qapp: "MockNeonPlayerApp",
    mock_neon_recording: Callable[..., NeonRecording],
    monkeypatch: pytest.MonkeyPatch,
    gaze_times: list[int],
) -> None:
    gaze = mock_gaze_timeseries(gaze_times, point_x=gaze_times, point_y=gaze_times)
    recording = mock_neon_recording(gaze=gaze, scene=mock_scene_timeseries([1, 4, 6]))
    monkeypatch.setattr(qapp, "recording", recording)
    plugin = GazeDataPlugin()
    plugin.on_recording_loaded(recording)

    assert plugin.get_gazes_for_scene(0).time.tolist() == [1, 2, 3]
    assert plugin.get_gazes_for_scene(1).time.tolist() == [4, 5]
    assert plugin.get_gazes_for_scene(2).time.tolist() == [6, 7]


@pytest.mark.parametrize(
    ("worn_times", "expected_point_count"),
    [
        pytest.param([0, 2, 4], 0, id="sorted-not-worn"),
        pytest.param([4, 0, 2], 1, id="unsorted-assumes-worn"),
    ],
)
def test_render_filters_gazes_by_worn_state(
    qapp: "MockNeonPlayerApp",
    mock_neon_recording: Callable[..., NeonRecording],
    monkeypatch: pytest.MonkeyPatch,
    worn_times: list[int],
    expected_point_count: int,
) -> None:
    times = [0, 1, 2]
    gaze = mock_gaze_timeseries(times, point_x=times, point_y=times)
    worn = mock_worn_timeseries(np.array(worn_times), worn=np.zeros(3))
    recording = mock_neon_recording(
        gaze=gaze, worn=worn, scene=mock_scene_timeseries([0])
    )
    monkeypatch.setattr(qapp, "recording", recording)
    plugin = GazeDataPlugin()
    monkeypatch.setattr(plugin, "get_timeline", Mock())
    plugin.on_recording_loaded(recording)
    viz_render = Mock()
    monkeypatch.setattr(plugin.visualizations[0], "render", viz_render)

    image = QImage(10, 10, QImage.Format.Format_RGB32)
    painter = QPainter(image)
    try:
        plugin.render(painter, 1)
    finally:
        painter.end()

    # The default visualization averages the gaze samples and hides them
    # while the headset is not worn
    assert len(viz_render.call_args.args[1]) == expected_point_count


def test_circle_viz_keeps_fractional_pen_width() -> None:
    viz = CircleViz()
    viz.radius = 31
    viz.stroke_width = 81
    image = QImage(100, 100, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    viz.render(painter, np.array([[50.0, 50.0]]))
    assert painter.pen().widthF() == 71.5
    painter.end()


@pytest.mark.parametrize("aggregation", list(Aggregation))
def test_aggregation_empty_points(aggregation: Aggregation) -> None:
    result = aggregation.apply(np.empty((0, 2), dtype=np.float32))
    assert result.shape == (0, 2)


@pytest.mark.parametrize(
    ("aggregation", "expected"),
    [
        (Aggregation.Raw, [[1.0, 2.0], [3.0, 4.0]]),
        (Aggregation.Mean, [[2.0, 3.0]]),
        (Aggregation.Median, [[2.0, 3.0]]),
        (Aggregation.First, [[1.0, 2.0]]),
        (Aggregation.Last, [[3.0, 4.0]]),
    ],
)
def test_aggregation_points(
    aggregation: Aggregation, expected: list[list[float]]
) -> None:
    result = aggregation.apply(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    np.testing.assert_array_equal(result, expected)


class _MockScene:
    width = 1600
    height = 1200

    def __init__(self, times: list[int]) -> None:
        self.time = np.array(times, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.time)

    def __getitem__(self, idx: int) -> SimpleNamespace:
        return SimpleNamespace(time=int(self.time[idx]))


def _render_gaze_image(
    plugin: GazeDataPlugin, timestamp: int, size: tuple[int, int] = (120, 120)
) -> QImage:
    image = QImage(size[0], size[1], QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    try:
        plugin.render(painter, timestamp)
    finally:
        painter.end()
    return image


@pytest.mark.parametrize("viz_class", [CircleViz, CrosshairViz])
def test_gaze_viz_uses_blink_color_only_when_blinks_plugin_enabled(
    viz_class: type[CircleViz] | type[CrosshairViz],
    qapp: "MockNeonPlayerApp",
    mock_neon_recording: Callable[..., NeonRecording],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording = mock_neon_recording(
        gaze=mock_gaze_timeseries(
            [10, 110, 210],
            [50.0, 50.0, 50.0],
            [50.0, 50.0, 50.0],
        ),
        blinks=MockBlinks([100], [180]),
    )
    monkeypatch.setattr(
        type(recording), "scene", property(lambda _self: _MockScene([0, 100, 200]))
    )
    monkeypatch.setattr(qapp, "recording", recording)

    viz = viz_class()
    original_color = QColor(255, 0, 0, 255)
    viz.color = original_color
    if isinstance(viz, CircleViz):
        viz.radius = 20
        viz.stroke_width = 10
        sample_point = (70, 50)
    else:
        viz.size = 20
        viz.gap_size = 5
        viz.stroke_width = 6
        sample_point = (50, 50)

    plugin = GazeDataPlugin()
    plugin.visualizations = [viz]

    # Disabled BlinksPlugin -> normal color even during blink interval.
    qapp.plugins_by_class.pop("BlinksPlugin", None)
    disabled_img = _render_gaze_image(plugin, 100)
    assert disabled_img.pixelColor(*sample_point) == original_color

    # Enabled BlinksPlugin -> default #B3B2B8 (alpha 128) during blink,
    # custom blink_color when configured, normal color outside blink.
    monkeypatch.setitem(qapp.plugins_by_class, "BlinksPlugin", BlinksPlugin())
    blink_img = _render_gaze_image(plugin, 100)
    blink_px = blink_img.pixelColor(*sample_point)
    expected_default = QColor(BLINK_GAZE_COLOR)
    assert abs(blink_px.red() - expected_default.red()) <= 1
    assert abs(blink_px.green() - expected_default.green()) <= 1
    assert abs(blink_px.blue() - expected_default.blue()) <= 1
    assert blink_px.alpha() == 128
    assert viz.color == original_color

    custom_blink = QColor(0, 128, 255, 255)
    viz.blink_color = custom_blink
    custom_img = _render_gaze_image(plugin, 100)
    assert custom_img.pixelColor(*sample_point) == custom_blink
    assert viz.color == original_color

    non_blink_img = _render_gaze_image(plugin, 0)
    assert non_blink_img.pixelColor(*sample_point) == original_color


def test_gaze_raw_aggregation_splits_blinking_and_non_blinking_samples(
    qapp: "MockNeonPlayerApp",
    mock_neon_recording: Callable[..., NeonRecording],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording = mock_neon_recording(
        gaze=mock_gaze_timeseries([10, 60], [30.0, 90.0], [50.0, 50.0]),
        blinks=MockBlinks([50], [90]),
    )
    monkeypatch.setattr(
        type(recording), "scene", property(lambda _self: _MockScene([0, 100]))
    )
    monkeypatch.setattr(qapp, "recording", recording)
    monkeypatch.setitem(qapp.plugins_by_class, "BlinksPlugin", BlinksPlugin())

    viz = CircleViz()
    viz.aggregation = Aggregation.Raw
    viz.color = QColor(255, 0, 0, 200)
    viz.radius = 10
    viz.stroke_width = 20
    plugin = GazeDataPlugin()
    plugin.visualizations = [viz]

    image = _render_gaze_image(plugin, 0, size=(140, 100))
    non_blink_px = image.pixelColor(30, 50)
    blink_px = image.pixelColor(90, 50)
    assert non_blink_px.red() == 255
    assert non_blink_px.green() == 0
    expected_blink = QColor(BLINK_GAZE_COLOR)
    assert abs(blink_px.red() - expected_blink.red()) <= 1
    assert abs(blink_px.green() - expected_blink.green()) <= 1
    assert abs(blink_px.blue() - expected_blink.blue()) <= 1
    assert blink_px.alpha() == 128
    assert viz.color == QColor(255, 0, 0, 200)


@pytest.mark.parametrize("viz_class", [CircleViz, CrosshairViz])
def test_blink_color_widget_visible_only_when_blinks_plugin_enabled(
    viz_class: type[CircleViz] | type[CrosshairViz],
    qapp: "MockNeonPlayerApp",
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qapp.plugins_by_class.pop("BlinksPlugin", None)
    viz = viz_class()
    form = PropertyForm(viz)
    widget = form.property_widgets["blink_color"]
    label = form._widget_labels[widget]

    assert widget.isHidden()
    assert label.isHidden()

    monkeypatch.setitem(qapp.plugins_by_class, "BlinksPlugin", BlinksPlugin())
    qapp.plugins_toggled.emit()
    assert not widget.isHidden()
    assert not label.isHidden()

    monkeypatch.delitem(qapp.plugins_by_class, "BlinksPlugin")
    qapp.plugins_toggled.emit()
    assert widget.isHidden()
    assert label.isHidden()


def test_get_blink_flags_includes_blink_start_and_excludes_blink_stop(
    qapp: "MockNeonPlayerApp",
    mock_neon_recording: Callable[..., NeonRecording],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording = mock_neon_recording(blinks=MockBlinks([100], [200]))
    monkeypatch.setitem(qapp.plugins_by_class, "BlinksPlugin", BlinksPlugin())

    flags = get_blink_flags(recording, np.array([99, 100, 199, 200], dtype=np.int64))

    assert flags is not None
    assert flags.tolist() == [False, True, True, False]


def test_get_blink_flags_none_when_blinks_plugin_disabled(
    qapp: "MockNeonPlayerApp",
    mock_neon_recording: Callable[..., NeonRecording],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording = mock_neon_recording(blinks=MockBlinks([100], [200]))
    monkeypatch.delitem(qapp.plugins_by_class, "BlinksPlugin", raising=False)

    assert get_blink_flags(recording, np.array([150], dtype=np.int64)) is None


@pytest.mark.parametrize("aggregation", [Aggregation.Mean, Aggregation.Median])
@pytest.mark.parametrize(
    ("blink_flags", "expected_during_blink"),
    [
        ([True, False], False),
        ([True, True, False], True),
    ],
)
def test_render_gaze_visualizations_requires_blink_majority(
    aggregation: Aggregation,
    blink_flags: list[bool],
    expected_during_blink: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    viz = CircleViz()
    viz.aggregation = aggregation
    calls: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        viz,
        "render",
        lambda _painter, gazes, during_blink=False: calls.append(
            (len(gazes), during_blink)
        ),
    )
    gazes = np.full((len(blink_flags), 2), 50.0)

    render_gaze_visualizations(
        QPainter(),
        [viz],
        gazes,
        gazes,
        np.full(len(blink_flags), 255.0),
        np.array(blink_flags),
    )

    assert (1, expected_during_blink) in calls
    assert (1, not expected_during_blink) not in calls
