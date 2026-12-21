import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from pupil_labs.neon_recording import NeonRecording
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter
from PySide6.QtWidgets import QComboBox, QDockWidget, QMainWindow, QWidget
from pytestqt.qtbot import QtBot
from qt_property_widgets.utilities import ComplexEncoder
from qt_property_widgets.widgets import PropertyForm

from pupil_labs.neon_player.overlays import OverlayFrame
from pupil_labs.neon_player.plugins.gaze import GazeDataPlugin
from pupil_labs.neon_player.plugins.surface_tracking import SurfaceTrackingPlugin
from pupil_labs.neon_player.plugins.surface_tracking.tracked_surface import (
    SurfaceDisplayMode,
    SurfaceViewDisplayOptions,
    TrackedSurface,
)
from pupil_labs.neon_player.plugins.surface_tracking.ui import (
    SurfaceOverlayControls,
    SurfaceViewWidget,
    SurfaceViewWindow,
)
from pupil_labs.neon_player.plugins.video_exporter import VideoExporter
from pupil_labs.neon_player.ui.overlays import OverlayPipWidget
from tests.conftest import MockNeonPlayerApp
from tests.mocks import mock_scene_timeseries


class PreviewMainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.video_widget = QWidget()
        self.setCentralWidget(self.video_widget)
        self.resize(960, 720)


@pytest.fixture
def surface_preview(
    qtbot: QtBot,
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
    mock_neon_recording: Callable[..., NeonRecording],
    tmp_path: Path,
) -> Iterator[tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow]]:
    window = PreviewMainWindow()
    qtbot.addWidget(window)
    window.show()
    recording = mock_neon_recording(
        scene=mock_scene_timeseries([0, 2_000_000_000]),
        calibration=SimpleNamespace(
            scene_camera_matrix=np.eye(3), scene_distortion_coefficients=np.zeros(5)
        ),
    )
    monkeypatch.setattr(qapp, "recording", recording)
    monkeypatch.setattr(qapp, "current_ts", 0, raising=False)
    monkeypatch.setattr(qapp, "main_window", window, raising=False)
    monkeypatch.setattr(qapp, "args", SimpleNamespace(job=None))
    plugin = SurfaceTrackingPlugin()
    monkeypatch.setattr(qapp, "plugins", [plugin])
    monkeypatch.setattr(plugin, "render", MagicMock())
    monkeypatch.setattr(
        qapp,
        "plugins_by_class",
        {"SurfaceTrackingPlugin": plugin, "GazeDataPlugin": GazeDataPlugin()},
    )
    monkeypatch.setattr(plugin, "require_cache_path", lambda: tmp_path)
    monkeypatch.setattr(plugin, "_start_bg_surface_locator", MagicMock())
    monkeypatch.setattr(plugin, "get_timeline", MagicMock())
    monkeypatch.setattr(plugin, "is_time_gray", lambda _ts=-1: False)
    surface = TrackedSurface()
    surface.uid = "desk"
    surface.name = "Desk"
    surface.preview_options.render_size = (400, 200)
    plugin.surfaces = [surface]
    yield plugin, surface, window
    surface.close_preview()


def test_surface_view_modes_switch_without_duplicate_previews(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    qtbot: QtBot,
) -> None:
    _, surface, window = surface_preview
    assert surface.display_mode is SurfaceDisplayMode.OFF
    surface.view_surface()
    preview = surface.preview_window
    assert isinstance(preview, SurfaceViewWindow)
    assert preview.isVisible()
    assert preview.options_widget.value is surface.preview_options
    surface.view_surface()
    assert surface.preview_window is preview

    surface.display_mode = SurfaceDisplayMode.DOCKED
    assert surface.preview_window is None
    assert not preview.isVisible()
    dock = surface.preview_dock
    assert isinstance(dock, QDockWidget)
    assert isinstance(dock.widget(), SurfaceViewWidget)
    assert dock.windowTitle() == "Surface: Desk"
    assert dock.isVisible()
    assert window.dockWidgetArea(dock) == Qt.DockWidgetArea.RightDockWidgetArea
    dock.setFloating(True)
    assert dock.isFloating()

    surface.display_mode = SurfaceDisplayMode.PIP
    assert surface.preview_dock is None
    assert not dock.isVisible()
    pip = surface.pip_widget
    assert isinstance(pip, OverlayPipWidget)
    assert pip.parentWidget() is window.video_widget
    assert pip.isVisible()
    assert not pip.isWindow()

    surface.display_mode = SurfaceDisplayMode.OFF
    assert surface.pip_widget is None
    assert not pip.isVisible()
    qtbot.waitUntil(lambda: not window.findChildren(QDockWidget))


def test_surface_has_one_display_selector_and_collapsible_view_settings(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    qtbot: QtBot,
) -> None:
    _, surface, _ = surface_preview
    form = PropertyForm(surface)
    qtbot.addWidget(form)
    controls = form.property_widgets["overlay"]
    assert isinstance(controls, SurfaceOverlayControls)
    assert not {"display_mode", "pip_transparency", "preview_options"} & set(
        form.property_widgets
    )
    assert "view_surface" not in form._action_widgets
    qtbot.wait(1)  # PropertyForm replaces its initial widgets using deleteLater.
    selectors = [
        combo
        for combo in form.findChildren(QComboBox)
        if any(
            isinstance(combo.itemData(i), SurfaceDisplayMode)
            for i in range(combo.count())
        )
    ]
    assert len(selectors) == 1
    assert [selectors[0].itemData(i) for i in range(selectors[0].count())] == list(
        SurfaceDisplayMode
    )
    view_settings = controls.view_settings
    view_options = controls.view_options
    assert view_settings is not None
    assert view_options is not None
    assert view_options.value is surface.preview_options
    assert not view_settings.expanded
    assert view_options.isHidden()
    view_settings.expander_button.click()
    assert view_settings.expanded
    assert not view_options.isHidden()
    assert view_options.contentsMargins().left() == 0
    assert view_options.layout().contentsMargins().left() == 0
    assert view_settings.layout().contentsMargins().left() == 0
    assert "visualizations" in view_options.property_widgets
    assert "export_video" in view_options._action_widgets
    assert "export_current_frame" in view_options._action_widgets
    assert "copy_frame_to_clipboard" in view_options._action_widgets
    for mode in SurfaceDisplayMode:
        controls.property_widgets["mode"].value = mode
        assert surface.display_mode is mode
        assert view_settings.expanded
    assert "expanded" not in surface.to_dict(recursive=True)["preview_options"]


def test_view_settings_replacement_updates_inline_and_window_forms(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    qtbot: QtBot,
) -> None:
    _, surface, _ = surface_preview
    form = PropertyForm(surface)
    qtbot.addWidget(form)
    controls = form.property_widgets["overlay"]
    assert isinstance(controls, SurfaceOverlayControls)
    assert controls.view_settings is not None
    controls.view_settings.expanded = True
    surface.display_mode = SurfaceDisplayMode.WINDOW
    window = surface.preview_window
    assert window is not None
    assert window.options_expander.expanded
    replacement = SurfaceViewDisplayOptions()
    replacement.render_size = (800, 400)
    surface.preview_options = replacement
    assert controls.view_options is not None
    assert controls.view_options.value is replacement
    assert window.options_widget.value is replacement
    assert controls.view_settings.expanded
    window.options_expander.expander_button.click()
    assert window.options_widget.isHidden()
    assert controls.view_settings.expanded
    controls.value = surface.overlay
    assert controls.view_settings is not None
    assert controls.view_settings.expanded
    assert surface.preview_window is window


@pytest.mark.parametrize("mode", [SurfaceDisplayMode.WINDOW, SurfaceDisplayMode.DOCKED])
def test_closing_surface_preview_sets_display_off(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    mode: SurfaceDisplayMode,
    qtbot: QtBot,
) -> None:
    _, surface, _ = surface_preview
    form = PropertyForm(surface)
    qtbot.addWidget(form)
    selector = form.property_widgets["overlay"].property_widgets["mode"]
    surface.display_mode = mode
    assert selector.value is mode
    view = surface.preview_window or surface.preview_dock
    assert view is not None
    view.close()
    assert surface.display_mode is SurfaceDisplayMode.OFF
    assert selector.value is SurfaceDisplayMode.OFF
    surface.view_surface()
    assert surface.preview_window.isVisible()


@pytest.mark.parametrize("mode", list(SurfaceDisplayMode))
def test_surface_display_mode_round_trip_without_opening_headless_views(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
    mode: SurfaceDisplayMode,
) -> None:
    _, surface, _ = surface_preview
    surface.display_mode = mode
    surface.pip_transparency = 35
    surface.pip_geometry = (0.1, 0.2, 0.3, 0.4)
    encoded = json.dumps(surface.to_dict(recursive=True), cls=ComplexEncoder)
    monkeypatch.setattr(qapp, "args", SimpleNamespace(job=["test"]))
    restored = TrackedSurface.from_dict(json.loads(encoded))
    assert restored.display_mode is mode
    assert restored.pip_transparency == 35
    assert restored.pip_geometry == (0.1, 0.2, 0.3, 0.4)
    assert restored.preview_window is None
    assert restored.preview_dock is None
    assert restored.pip_widget is None
    assert restored.preview_options.render_size == (400, 200)
    assert restored.preview_options._tracked_surface is restored
    changes = []
    restored.changed.connect(lambda: changes.append(True))
    restored.preview_options.render_size = (600, 300)
    assert changes


@pytest.mark.usefixtures("qapp")
def test_legacy_surface_settings_keep_preview_closed() -> None:
    surface = TrackedSurface.from_dict({"name": "Legacy", "uid": "legacy"})
    assert surface.display_mode is SurfaceDisplayMode.OFF
    assert surface.pip_transparency == 0
    assert surface.pip_geometry == (0.65, 0.65, 1 / 3, 1 / 3)
    assert surface.preview_window is None


@pytest.mark.usefixtures("qapp")
def test_legacy_pip_settings_migrate_to_shared_model() -> None:
    surface = TrackedSurface.from_dict(
        {
            "display_mode": "Picture-in-Picture",
            "pip_transparency": 35,
            "pip_geometry": [0.1, 0.2, 0.3, 0.4],
        }
    )
    assert surface.overlay.mode is SurfaceDisplayMode.PIP
    assert surface.overlay.opacity == 0.65
    assert surface.overlay.geometry == (0.1, 0.2, 0.3, 0.4)
    assert surface.pip_widget is None


def test_shared_surface_opacity_is_not_quantized_by_legacy_percent_alias(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
) -> None:
    _, surface, _ = surface_preview
    surface.overlay.opacity = 0.123456789
    surface.display_mode = SurfaceDisplayMode.PIP
    surface.sync_preview()
    assert surface.overlay.opacity == 0.123456789
    state = json.loads(json.dumps(surface.to_dict(recursive=True), cls=ComplexEncoder))
    assert "pip_transparency" not in state
    restored = TrackedSurface.from_dict(state)
    assert restored.overlay.opacity == 0.123456789


@pytest.mark.parametrize("mode", [SurfaceDisplayMode.PIP, SurfaceDisplayMode.DOCKED])
def test_saved_embedded_mode_reopens_when_recording_loads(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
    mode: SurfaceDisplayMode,
) -> None:
    plugin, surface, _ = surface_preview
    surface.__setstate__({"display_mode": mode})
    monkeypatch.setattr(plugin, "attempt_marker_cache_load", MagicMock())
    plugin.on_recording_loaded(qapp.recording)
    view = (
        surface.preview_dock
        if mode is SurfaceDisplayMode.DOCKED
        else surface.pip_widget
    )
    assert view is not None
    assert view.isVisible()


@pytest.mark.parametrize("remove", [False, True])
@pytest.mark.parametrize(
    "mode",
    [SurfaceDisplayMode.WINDOW, SurfaceDisplayMode.PIP, SurfaceDisplayMode.DOCKED],
)
def test_surface_previews_close_on_removal_or_plugin_disable(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    remove: bool,
    mode: SurfaceDisplayMode,
) -> None:
    plugin, surface, _ = surface_preview
    surface.display_mode = mode
    view = surface.preview_window or surface.preview_dock or surface.pip_widget
    if remove:
        plugin.surfaces = []
    else:
        plugin.on_disabled()
    assert not view.isVisible()
    assert surface.preview_window is None
    assert surface.preview_dock is None
    assert surface.pip_widget is None
    # Cleanup must not overwrite the saved mode during recording unload.
    assert surface.display_mode is mode


def test_pip_drag_and_parent_resize_keep_preview_visible(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, surface, window = surface_preview
    image = QImage(100, 100, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.red)
    monkeypatch.setattr(
        surface.overlay,
        "_source",
        lambda _ts: OverlayFrame.from_image(image),
    )
    surface.display_mode = SurfaceDisplayMode.PIP
    pip = surface.pip_widget
    old_position = pip.pos()
    qtbot.mousePress(pip, Qt.MouseButton.LeftButton, pos=QPoint(20, 20))
    move = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(0, 0),
        QPointF(pip.mapToGlobal(QPoint(0, 0))),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    pip.mouseMoveEvent(move)
    qtbot.mouseRelease(pip, Qt.MouseButton.LeftButton)
    assert pip.pos() == old_position - QPoint(20, 20)
    window.resize(320, 240)
    qtbot.waitUntil(lambda: window.video_widget.rect().contains(pip.geometry()))
    assert pip.grip.geometry().bottomRight() == pip.rect().bottomRight()


def test_pip_resize_grip_does_not_resize_the_player(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    qtbot: QtBot,
    qapp: MockNeonPlayerApp,
) -> None:
    _, surface, window = surface_preview
    surface.display_mode = SurfaceDisplayMode.PIP
    pip = surface.pip_widget
    pip.move(20, 20)
    qapp.setActiveWindow(window)
    size = pip.size()
    player_size = window.size()
    grip = pip.grip
    start = grip.rect().center()
    qtbot.mousePress(grip, Qt.MouseButton.LeftButton, pos=start)
    move = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(start + QPoint(40, 20)),
        QPointF(grip.mapToGlobal(start) + QPoint(40, 20)),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    qapp.sendEvent(grip, move)
    qtbot.mouseRelease(grip, Qt.MouseButton.LeftButton)
    assert pip.width() > size.width()
    assert pip.height() > size.height()
    assert window.size() == player_size


@pytest.mark.parametrize("mode", [SurfaceDisplayMode.PIP, SurfaceDisplayMode.DOCKED])
def test_view_surface_reuses_existing_embedded_preview(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    mode: SurfaceDisplayMode,
) -> None:
    _, surface, _ = surface_preview
    surface.display_mode = mode
    view = (
        surface.preview_dock
        if mode is SurfaceDisplayMode.DOCKED
        else surface.pip_widget
    )
    if mode is SurfaceDisplayMode.DOCKED:
        view.setFloating(True)
    view.move(20, 20)
    view.resize(240, 160)
    size = view.size()
    position = view.pos()
    surface.view_surface()
    current = (
        surface.preview_dock
        if mode is SurfaceDisplayMode.DOCKED
        else surface.pip_widget
    )
    assert current is view
    assert view.size() == size
    assert view.pos() == position
    if mode is SurfaceDisplayMode.DOCKED:
        assert view.isFloating()


def test_paused_external_source_change_updates_docked_preview(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
    qtbot: QtBot,
) -> None:
    _, surface, _ = surface_preview
    source = GazeDataPlugin()
    monkeypatch.setitem(qapp.plugins_by_class, "ExternalCameraPlugin", source)
    surface._location = (np.eye(3), np.eye(3))
    render = MagicMock()
    monkeypatch.setattr(surface, "render", render)
    surface.display_mode = SurfaceDisplayMode.DOCKED
    qtbot.waitUntil(lambda: render.called)
    render.reset_mock()
    source.changed.emit()
    qtbot.waitUntil(lambda: render.called)


@pytest.mark.parametrize("transparency", [0, 50, 100])
def test_pip_transparency_fades_content_without_padded_host(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    monkeypatch: pytest.MonkeyPatch,
    qtbot: QtBot,
    transparency: int,
) -> None:
    _, surface, window = surface_preview
    window.video_widget.setStyleSheet("background: blue;")
    surface.pip_transparency = 25
    surface._location = (np.eye(3), np.eye(3))

    def render(painter: QPainter, _timestamp: int) -> None:
        painter.fillRect(0, 0, 400, 200, Qt.GlobalColor.red)
        painter.fillRect(100, 50, 200, 100, Qt.GlobalColor.green)

    render_mock = MagicMock(side_effect=render)
    monkeypatch.setattr(surface, "render", render_mock)
    surface.display_mode = SurfaceDisplayMode.PIP
    view = surface.pip_widget
    view.resize(300, 300)
    view.move(10, 10)
    qtbot.waitUntil(lambda: render_mock.called)
    render_mock.reset_mock()
    surface.pip_transparency = transparency
    if transparency < 100:
        qtbot.waitUntil(lambda: render_mock.called)
    image = view.grab().toImage()
    if transparency == 100:
        render_mock.assert_not_called()
    ratio = view.devicePixelRatioF()
    assert view.width() == 2 * view.height()
    edge = image.pixelColor(round(view.width() / 2 * ratio), 0)
    assert abs(edge.alpha() - 255 * (1 - transparency / 100)) <= 2
    center_point = view.rect().center()
    content = image.pixelColor(center_point * ratio)
    assert abs(content.alpha() - 255 * (1 - transparency / 100)) <= 2
    if transparency < 100:
        assert content.green() == 255  # Overlapping draws fade as a single layer.
        assert content.red() == 0
    scene = window.video_widget.grab().toImage()
    center = view.mapToParent(center_point) * ratio
    margin = view.mapToParent(QPoint(-2, center_point.y())) * ratio
    assert scene.pixelColor(margin) == QColor("blue")
    composite = scene.pixelColor(center)
    assert abs(composite.green() - 255 * (1 - transparency / 100)) <= 2
    assert abs(composite.blue() - 255 * transparency / 100) <= 2


@pytest.mark.parametrize("unavailable", ["location", "gray_time", "size"])
def test_unavailable_pip_surface_does_not_cover_scene(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    monkeypatch: pytest.MonkeyPatch,
    unavailable: str,
) -> None:
    plugin, surface, _ = surface_preview
    surface._location = (np.eye(3), np.eye(3))
    if unavailable == "location":
        surface._location = None
    elif unavailable == "gray_time":
        monkeypatch.setattr(plugin, "is_time_gray", lambda _ts=-1: True)
    else:
        surface.preview_options.render_size = (0, 0)
    surface.display_mode = SurfaceDisplayMode.PIP
    view = surface.pip_widget
    image = view.grab().toImage()
    assert image.pixelColor(image.rect().center()).alpha() == 0


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(("value", "expected"), [(-10, 0), (125, 100)])
def test_pip_transparency_is_bounded(value: int, expected: int) -> None:
    surface = TrackedSurface()
    surface.pip_transparency = value
    assert surface.pip_transparency == expected


def test_pip_geometry_restores_after_reopening_and_mode_switches(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
) -> None:
    plugin, surface, window = surface_preview
    surface.display_mode = SurfaceDisplayMode.PIP
    surface.pip_widget.resize(240, 180)
    surface.pip_widget.move(96, 144)
    saved = surface.pip_geometry
    scene_size = window.video_widget.size()
    assert saved == pytest.approx(
        (
            96 / scene_size.width(),
            144 / scene_size.height(),
            240 / scene_size.width(),
            180 / scene_size.height(),
        )
    )
    surface.display_mode = SurfaceDisplayMode.OFF
    surface.display_mode = SurfaceDisplayMode.PIP
    assert surface.pip_geometry == pytest.approx(saved)
    assert surface.pip_widget.geometry().getRect() == (96, 144, 240, 180)
    encoded = json.dumps(surface.to_dict(recursive=True), cls=ComplexEncoder)
    restored = TrackedSurface.from_dict(json.loads(encoded))
    assert restored.pip_widget is None
    plugin.surfaces = [restored]
    try:
        assert restored.pip_geometry == pytest.approx(saved)
        assert restored.pip_widget.geometry().getRect() == (96, 144, 240, 180)
    finally:
        restored.close_preview()


def test_pip_geometry_scales_with_viewport_without_overwriting_saved_layout(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    qtbot: QtBot,
) -> None:
    _, surface, window = surface_preview
    surface.pip_geometry = (0.1, 0.2, 0.25, 0.25)
    surface.display_mode = SurfaceDisplayMode.PIP
    window.resize(1280, 960)
    qtbot.waitUntil(lambda: surface.pip_widget.width() == 320)
    assert surface.pip_widget.geometry().getRect() == (128, 192, 320, 240)
    window.resize(160, 120)
    qtbot.waitUntil(lambda: surface.pip_widget.width() == 40)
    assert surface.pip_widget.geometry().getRect() == (16, 24, 40, 30)
    window.resize(1280, 960)
    qtbot.waitUntil(lambda: surface.pip_widget.width() == 320)
    assert surface.pip_geometry == pytest.approx((0.1, 0.2, 0.25, 0.25))


@pytest.mark.parametrize("size", [(641, 481), (960, 656)])
def test_showing_pip_does_not_save_rounded_geometry(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    qtbot: QtBot,
    size: tuple[int, int],
) -> None:
    _, surface, window = surface_preview
    window.resize(*size)
    saved = (0.1, 0.2, 0.25, 0.25)
    surface.pip_geometry = saved
    for _ in range(2):
        surface.display_mode = SurfaceDisplayMode.PIP
        qtbot.wait(10)
        assert surface.pip_geometry == saved
        surface.display_mode = SurfaceDisplayMode.OFF


def test_saved_geometry_changes_update_open_pip(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
) -> None:
    _, surface, window = surface_preview
    surface.display_mode = SurfaceDisplayMode.PIP
    view = surface.pip_widget
    surface.pip_geometry = (0.1, 0.2, 0.25, 0.25)
    assert surface.pip_widget is view
    scene_size = window.video_widget.size()
    assert view.geometry().getRect() == (
        round(0.1 * scene_size.width()),
        round(0.2 * scene_size.height()),
        round(0.25 * scene_size.width()),
        round(0.25 * scene_size.height()),
    )


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    "geometry",
    [(0.0, 0.0, 0.0, 0.5), (0.0, 0.0, 0.5, -1.0), (float("nan"), 0.0, 0.5, 0.5)],
)
def test_invalid_pip_geometry_is_rejected(geometry: tuple[float, ...]) -> None:
    surface = TrackedSurface()
    with pytest.raises(ValueError, match="Overlay"):
        surface.pip_geometry = geometry


@pytest.mark.parametrize("transparency", [0, 50, 100])
def test_headless_scene_export_composes_pip_with_saved_geometry_and_export_location(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
    transparency: int,
) -> None:
    plugin, surface, _ = surface_preview
    monkeypatch.setattr(qapp, "args", SimpleNamespace(job=["VideoExporter.export"]))
    surface.display_mode = SurfaceDisplayMode.PIP
    surface.pip_geometry = (0.25, 0.25, 0.5, 0.5)
    surface.pip_transparency = transparency
    export_location = (np.eye(3), np.eye(3))
    previous_location = (np.eye(3) * 2, np.eye(3) * 2)
    surface._location = previous_location
    plugin.surface_locations = {surface.uid: [None, export_location]}
    monkeypatch.setattr(plugin, "is_time_gray", lambda _ts: False)
    monkeypatch.setattr(plugin, "get_scene_idx_for_time", lambda _ts: 1)
    image = QImage(1600, 1200, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.black)

    def scene(painter: QPainter, _timestamp: int) -> None:
        painter.fillRect(image.rect(), Qt.GlobalColor.blue)

    def render(painter: QPainter, timestamp: int) -> None:
        assert timestamp == 2_000_000_000
        assert surface.location is export_location
        painter.fillRect(0, 0, 400, 200, Qt.GlobalColor.red)

    render_mock = MagicMock(side_effect=render)
    # Keep the real generic scene-overlay pipeline under test. Only replace
    # scene content, rather than bypassing render_to (which now owns all PiPs).
    monkeypatch.setattr(plugin, "render", scene)
    monkeypatch.setattr(surface, "render", render_mock)
    painter = QPainter(image)
    try:
        VideoExporter().render_for_export(painter, 2_000_000_000)
        assert painter.opacity() == 1
    finally:
        painter.end()
    assert surface.location is previous_location
    assert qapp.current_ts == 0
    assert surface.pip_widget is None
    assert image.pixelColor(800, 320) == QColor("blue")  # Clear letterboxing.
    assert image.pixelColor(399, 600) == QColor("blue")
    assert image.pixelColor(1200, 600) == QColor("blue")
    center = image.pixelColor(800, 600)
    assert abs(center.red() - 255 * (1 - transparency / 100)) <= 2
    assert abs(center.blue() - 255 * transparency / 100) <= 2
    if transparency == 100:
        render_mock.assert_not_called()
    else:
        render_mock.assert_called_once()


@pytest.mark.parametrize(
    "mode",
    [SurfaceDisplayMode.OFF, SurfaceDisplayMode.WINDOW, SurfaceDisplayMode.DOCKED],
)
def test_scene_export_skips_non_pip_modes(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    monkeypatch: pytest.MonkeyPatch,
    mode: SurfaceDisplayMode,
) -> None:
    plugin, surface, _ = surface_preview
    surface.display_mode = mode
    monkeypatch.setattr(plugin, "is_time_gray", lambda _ts: False)
    monkeypatch.setattr(plugin, "get_scene_idx_for_time", lambda _ts: 0)
    plugin.surface_locations = {surface.uid: [(np.eye(3), np.eye(3))]}
    render = MagicMock()
    monkeypatch.setattr(surface, "render", render)
    image = QImage(1600, 1200, QImage.Format.Format_RGB32)
    painter = QPainter(image)
    try:
        plugin.app.render_to(painter, 0)
    finally:
        painter.end()
    render.assert_not_called()


@pytest.mark.parametrize(
    "unavailable", ["gray", "missing_cache", "missing_location", "invalid_frame"]
)
def test_scene_export_skips_unavailable_surface_data(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    monkeypatch: pytest.MonkeyPatch,
    unavailable: str,
) -> None:
    plugin, surface, _ = surface_preview
    surface.display_mode = SurfaceDisplayMode.PIP
    monkeypatch.setattr(plugin, "is_time_gray", lambda _ts: unavailable == "gray")
    monkeypatch.setattr(
        plugin,
        "get_scene_idx_for_time",
        lambda _ts: -1 if unavailable == "invalid_frame" else 0,
    )
    if unavailable != "missing_cache":
        plugin.surface_locations = {
            surface.uid: [
                None if unavailable == "missing_location" else (np.eye(3), np.eye(3))
            ]
        }
    render = MagicMock()
    monkeypatch.setattr(surface, "render", render)
    image = QImage(1600, 1200, QImage.Format.Format_RGB32)
    painter = QPainter(image)
    try:
        plugin.app.render_to(painter, 0)
    finally:
        painter.end()
    render.assert_not_called()


def test_pip_export_restores_location_and_painter_on_render_error(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, surface, _ = surface_preview
    previous_location = surface.location
    image = QImage(100, 100, QImage.Format.Format_RGB32)
    monkeypatch.setattr(
        surface, "render", MagicMock(side_effect=RuntimeError("render failed"))
    )
    painter = QPainter(image)
    painter.setOpacity(0.75)
    try:
        with pytest.raises(RuntimeError, match="render failed"):
            surface.render_pip(
                painter, QRectF(0, 0, 100, 100), 0, (np.eye(3), np.eye(3))
            )
        assert painter.opacity() == 0.75
        assert painter.isActive()
        assert surface.location is previous_location
    finally:
        painter.end()


def test_surface_preview_rendering_preserves_aspect_and_updates_on_position(
    surface_preview: tuple[SurfaceTrackingPlugin, TrackedSurface, PreviewMainWindow],
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
    qtbot: QtBot,
) -> None:
    _, surface, _ = surface_preview
    surface.pip_transparency = 75
    view = SurfaceViewWidget(surface)
    qtbot.addWidget(view)
    view.resize(300, 300)
    surface._location = (np.eye(3), np.eye(3))

    def render(painter: QPainter, _timestamp: int) -> None:
        painter.fillRect(0, 0, 400, 200, Qt.GlobalColor.red)

    monkeypatch.setattr(surface, "render", MagicMock(side_effect=render))
    view.show()
    image = view.grab().toImage()
    # Shared opacity applies in dock/window hosts too, over their black backing.
    assert abs(image.pixelColor(150, 150).red() - round(255 * 0.25)) <= 2
    assert image.pixelColor(150, 0) == QColor("black")
    surface.render.reset_mock()
    qapp.position_changed.emit(1_000_000_000)
    qtbot.waitUntil(lambda: surface.render.called)
    surface.location = None
    image = view.grab().toImage()
    assert image.pixelColor(150, 150) == QColor(Qt.GlobalColor.gray)
