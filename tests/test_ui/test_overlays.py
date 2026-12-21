from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QKeySequence, QMouseEvent, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QLineEdit,
    QMainWindow,
    QVBoxLayout,
    QWidget,
)
from pytestqt.qtbot import QtBot
from qt_property_widgets.widgets import PropertyForm

from pupil_labs.neon_player.overlays import (
    Overlay,
    OverlayFrame,
    OverlayMode,
    render_overlays,
)
from pupil_labs.neon_player.plugins.eye_overlay import EyeOverlayPlugin
from pupil_labs.neon_player.plugins.surface_tracking.tracked_surface import (
    TrackedSurface,
)
from pupil_labs.neon_player.ui.overlays import (
    OVERLAY_TOGGLE_SHORTCUTS,
    OverlayControls,
    OverlayPipWidget,
    OverlayPresenter,
    scene_rect,
)
from tests.conftest import MockNeonPlayerApp


@pytest.mark.parametrize("owner_class", [EyeOverlayPlugin, TrackedSurface])
def test_shared_controls_use_three_inline_toggle_buttons(
    owner_class: type[EyeOverlayPlugin] | type[TrackedSurface], qtbot: QtBot
) -> None:
    owner = owner_class()
    parent_form = PropertyForm(owner)
    controls = parent_form.property_widgets["overlay"]
    assert isinstance(controls, OverlayControls)
    assert controls not in parent_form._widget_labels
    qtbot.addWidget(parent_form)
    parent_form.resize(340, 400)
    parent_form.show()
    qtbot.wait(10)
    assert controls.geometry().x() == 0
    buttons = controls.interaction_buttons
    assert [button.accessibleName() for button in buttons.values()] == [
        "Draggable",
        "Resizable",
        "Aspect",
    ]
    for name, button in buttons.items():
        assert button.defaultAction() is controls.interaction_actions[name]
        assert not button.icon().isNull()
        assert not button.icon().pixmap(14, 14).isNull()
        assert button.accessibleName() in button.toolTip()
        assert button.toolButtonStyle() is Qt.ToolButtonStyle.ToolButtonIconOnly
        assert button.size() == QSize(28, 22)
    parents = {button.parentWidget() for button in buttons.values()}
    assert len(parents) == 1
    row = next(iter(parents))
    assert row is not None
    assert len({button.geometry().y() for button in buttons.values()}) == 1
    ordered = list(buttons.values())
    assert abs((ordered[-1].geometry().right() + 1) - row.width()) <= 1
    assert set(controls.property_widgets) == {
        "mode",
        "opacity",
        "corner_radius",
    }
    for name, button in buttons.items():
        assert button.isCheckable()
        original = getattr(owner.overlay, name)
        assert button.isChecked() is original
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        assert getattr(owner.overlay, name) is not original
        setattr(owner.overlay, name, original)
        assert button.isChecked() is original


def test_action_states_are_visible_and_synchronized(qtbot: QtBot) -> None:
    item = Overlay()
    controls = OverlayControls(item)
    qtbot.addWidget(controls)
    controls.show()
    qtbot.wait(10)
    action = controls.interaction_actions["draggable"]
    button = controls.interaction_buttons["draggable"]
    changes: list[bool] = []
    item.changed.connect(lambda: changes.append(item.draggable))
    assert action.isChecked()
    assert "On" in button.toolTip()
    enabled_image = button.grab().toImage()
    ratio = enabled_image.devicePixelRatio()
    enabled_color = enabled_image.pixelColor(round(4 * ratio), round(4 * ratio))
    action.trigger()
    assert not item.draggable
    assert not button.isChecked()
    assert "Off" in button.toolTip()
    disabled_image = button.grab().toImage()
    disabled_color = disabled_image.pixelColor(round(4 * ratio), round(4 * ratio))
    assert enabled_color == QColor("#6d7be0")
    assert disabled_color == QColor("#111111")
    assert changes == [False]
    item.draggable = True
    assert action.isChecked()
    assert button.isChecked()
    assert changes == [False, True]


def test_disabled_action_disables_its_tool_button(qtbot: QtBot) -> None:
    item = Overlay()
    controls = OverlayControls(item)
    qtbot.addWidget(controls)
    action = controls.interaction_actions["draggable"]
    button = controls.interaction_buttons["draggable"]
    action.setEnabled(False)
    assert not button.isEnabled()
    button.click()
    assert item.draggable
    action.setEnabled(True)
    assert button.isEnabled()
    button.click()
    assert not item.draggable


def test_rebuilt_controls_ignore_obsolete_actions_for_same_model(qtbot: QtBot) -> None:
    item = Overlay()
    controls = OverlayControls(item)
    qtbot.addWidget(controls)
    obsolete = controls.interaction_actions["draggable"]
    controls.value = item
    obsolete.trigger()
    assert item.draggable
    assert controls.interaction_actions["draggable"].isChecked()


def test_rotation_is_hidden_but_persistent(qtbot: QtBot) -> None:
    item = Overlay()
    item.rotation = 37
    controls = OverlayControls(item)
    qtbot.addWidget(controls)
    assert "rotation" not in controls.property_widgets
    assert "scale" not in controls.property_widgets
    assert item.to_dict(recursive=True)["rotation"] == 37


def test_controls_rebind_and_ignore_previous_model_changes(qtbot: QtBot) -> None:
    previous, current = Overlay(), Overlay()
    previous.draggable = False
    controls = OverlayControls(previous)
    previous_button = controls.interaction_buttons["draggable"]
    qtbot.addWidget(controls)
    controls.value = current
    current.draggable = False
    previous.draggable = True
    previous_button.click()
    assert not current.draggable
    assert not controls.interaction_buttons["draggable"].isChecked()
    controls.interaction_buttons["resizable"].click()
    assert not current.resizable
    assert previous.resizable
    state = current.to_dict(recursive=True)
    assert not state["draggable"]
    assert not state["resizable"]
    assert "interaction_buttons" not in state


@pytest.fixture
def presentation(qtbot: QtBot) -> tuple[Overlay, OverlayPresenter, QMainWindow]:
    window = QMainWindow()
    scene = QWidget()
    window.setCentralWidget(scene)
    window.resize(641, 481)
    qtbot.addWidget(window)
    window.show()
    item = Overlay()
    image = QImage(100, 50, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor("red"))
    item.set_source(lambda _ts: OverlayFrame.from_image(image))
    presenter = OverlayPresenter(item, window, scene, lambda: 0)
    return item, presenter, window


@pytest.mark.parametrize("name", list(OVERLAY_TOGGLE_SHORTCUTS))
def test_pip_toggle_shortcuts_are_scoped_and_can_unlock(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
    qtbot: QtBot,
    name: str,
) -> None:
    item, host, window = presentation
    item.mode = OverlayMode.PIP
    view = host.pip
    window.activateWindow()
    view.setFocus()
    qtbot.waitUntil(view.hasFocus)
    action = view.interaction_actions[name]
    assert action.shortcutContext() is Qt.ShortcutContext.WidgetWithChildrenShortcut
    assert not action.autoRepeat()
    original = getattr(item, name)
    qtbot.keySequence(view, QKeySequence(OVERLAY_TOGGLE_SHORTCUTS[name]))
    assert getattr(item, name) is not original
    assert action.isChecked() is not original
    qtbot.keySequence(view, QKeySequence(OVERLAY_TOGGLE_SHORTCUTS[name]))
    assert getattr(item, name) is original
    # A click must focus a locked PiP so its keyboard unlock remains reachable.
    item.draggable = False
    item.resizable = False
    qtbot.mouseClick(view, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
    assert view.hasFocus()
    qtbot.keySequence(view, QKeySequence(OVERLAY_TOGGLE_SHORTCUTS["draggable"]))
    assert item.draggable
    host.dispose()
    before = getattr(item, name)
    action.trigger()
    assert getattr(item, name) is before


def test_only_focused_pip_responds_to_toggle_shortcut(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow], qtbot: QtBot
) -> None:
    first, first_host, window = presentation
    second = Overlay()
    second_host = OverlayPresenter(second, window, window.centralWidget(), lambda: 0)
    first.mode = second.mode = OverlayMode.PIP
    window.activateWindow()
    first_host.pip.setFocus()
    qtbot.waitUntil(first_host.pip.hasFocus)
    qtbot.keySequence(first_host.pip, QKeySequence("Alt+M"))
    assert not first.draggable
    assert second.draggable
    second_host.pip.setFocus()
    qtbot.waitUntil(second_host.pip.hasFocus)
    qtbot.keySequence(second_host.pip, QKeySequence("Alt+M"))
    assert not first.draggable
    assert not second.draggable
    first_host.dispose()
    second_host.dispose()


def test_toggle_shortcuts_do_not_run_while_editing(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow], qtbot: QtBot
) -> None:
    item, host, window = presentation
    item.mode = OverlayMode.PIP
    editor = QLineEdit(window.centralWidget())
    editor.show()
    window.activateWindow()
    editor.setFocus()
    qtbot.waitUntil(editor.hasFocus)
    for key in OVERLAY_TOGGLE_SHORTCUTS.values():
        qtbot.keySequence(editor, QKeySequence(key))
    assert item.draggable
    assert item.resizable
    assert item.aspect_locked
    host.dispose()


def test_icon_row_shortcuts_are_scoped_away_from_other_fields(qtbot: QtBot) -> None:
    window = QWidget()
    qtbot.addWidget(window)
    layout = QVBoxLayout(window)
    first, second = Overlay(), Overlay()
    controls = OverlayControls(first)
    other = OverlayControls(second)
    layout.addWidget(controls)
    layout.addWidget(other)
    window.show()
    window.activateWindow()
    button = controls.interaction_buttons["draggable"]
    button.setFocus()
    qtbot.waitUntil(button.hasFocus)
    qtbot.keySequence(button, QKeySequence("Alt+M"))
    assert not first.draggable
    assert second.draggable
    native = QKeySequence("Alt+M").toString(QKeySequence.NativeText)
    assert native in button.toolTip()
    spin = controls.property_widgets["opacity"].findChild(QDoubleSpinBox)
    assert spin is not None
    spin.setFocus()
    qtbot.waitUntil(spin.hasFocus)
    qtbot.keySequence(spin, QKeySequence("Alt+M"))
    assert not first.draggable
    assert second.draggable
    other.interaction_buttons["draggable"].setFocus()
    qtbot.waitUntil(other.interaction_buttons["draggable"].hasFocus)
    qtbot.keySequence(other.interaction_buttons["draggable"], QKeySequence("Alt+M"))
    assert not first.draggable
    assert not second.draggable


def test_pip_hugs_content_without_rewriting_saved_layout(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow], qtbot: QtBot
) -> None:
    item, host, window = presentation
    saved = (0.1, 0.2, 0.3, 0.5)
    item.geometry = saved
    item.mode = OverlayMode.PIP
    view = host.pip
    assert view is not None
    for width, height in ((641, 481), (1000, 800), (641, 481)):
        window.resize(width, height)
        qtbot.wait(10)
        assert item.geometry == saved
        assert abs(view.width() - 2 * view.height()) <= 1
        image = view.grab().toImage()
        ratio = image.devicePixelRatio()
        for x, y in ((2, view.height() // 2), (view.width() // 2, 2)):
            assert image.pixelColor(round(x * ratio), round(y * ratio)) == QColor("red")
        assert view.grip.geometry().bottomRight() == view.rect().bottomRight()
    host.dispose()


def test_pip_reflows_on_source_invalidation_without_persistent_changes(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
) -> None:
    item, host, _ = presentation
    item.mode = OverlayMode.PIP
    saved = item.geometry
    changed = Mock()
    item.changed.connect(changed)
    image = QImage(50, 100, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.red)
    item.set_source(lambda _ts: OverlayFrame.from_image(image))
    assert abs(host.pip.height() - 2 * host.pip.width()) <= 1
    assert item.geometry == saved
    changed.assert_not_called()
    host.dispose()


def test_repaint_resolves_current_content_even_without_model_invalidation(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow], qtbot: QtBot
) -> None:
    item, host, _ = presentation
    image = QImage(100, 50, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.red)
    frame = OverlayFrame.from_image(image)
    item.set_source(lambda _ts: frame)
    item.mode = OverlayMode.PIP
    view = host.pip
    image = QImage(50, 100, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.green)
    frame = OverlayFrame.from_image(image)
    view.update()
    qtbot.wait(10)
    assert abs(view.height() - 2 * view.width()) <= 1
    captured = view.grab().toImage()
    point = captured.rect().center()
    assert captured.pixelColor(point) == QColor(Qt.GlobalColor.green)
    host.dispose()


def test_disposed_pip_stops_resolving_frames_before_deferred_deletion(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
) -> None:
    item, host, _ = presentation
    item.mode = OverlayMode.PIP
    host.dispose()
    source = Mock(return_value=None)
    item.set_source(source)
    item.rotation = 15
    source.assert_not_called()


def test_dragged_content_can_reach_scene_edge(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
) -> None:
    item, host, _ = presentation
    item.geometry = (0.1, 0.2, 0.3, 0.5)
    item.mode = OverlayMode.PIP
    host.pip.move(0, 0)
    assert item.geometry[:2] == pytest.approx((0, 0), abs=1 / 481)
    assert host.pip.pos() == QPoint(0, 0)
    host.dispose()


def test_modes_reuse_views_and_close_updates_model(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
) -> None:
    item, host, _ = presentation
    for mode in (OverlayMode.PIP, OverlayMode.WINDOW, OverlayMode.DOCKED):
        item.mode = mode
        view = host.pip or host.window or host.dock
        assert view is not None
        assert view.isVisible()
        host.sync()
        assert (host.pip or host.window or host.dock) is view
        if mode is OverlayMode.DOCKED:
            host.dock.setFloating(True)
            item.corner_radius = 0.1
            assert host.dock.isFloating()
        if mode is not OverlayMode.PIP:
            view.close()
            assert item.mode is OverlayMode.OFF
            assert host.window is None
            assert host.dock is None
    host.dispose()


def test_pip_move_cursor_avoids_cocoa_bitmap_conversion(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
    qapp: QApplication,
    qtbot: QtBot,
) -> None:
    item, host, _ = presentation
    for mode in (OverlayMode.PIP, OverlayMode.DOCKED, OverlayMode.PIP):
        item.mode = mode
        qtbot.wait(10)
        if host.pip is None:
            continue
        for draggable in (True, False, True):
            item.draggable = draggable
            cursor = host.pip.cursor()
            assert cursor.shape() is (
                Qt.CursorShape.OpenHandCursor
                if draggable
                else Qt.CursorShape.ArrowCursor
            )
            # Apply the real platform cursor, even when the mouse is elsewhere.
            qapp.setOverrideCursor(cursor)
            try:
                qapp.processEvents()
            finally:
                qapp.restoreOverrideCursor()
    host.dispose()


def test_disposal_does_not_reopen_on_later_model_changes(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
    qtbot: QtBot,
) -> None:
    item, host, _ = presentation
    item.mode = OverlayMode.PIP
    view = host.pip
    host.dispose()
    item.rotation = 15
    item.geometry = (0.1, 0.2, 0.3, 0.4)
    assert host.pip is None
    assert not view.isVisible()
    qtbot.wait(10)


def test_geometry_stays_exact_across_show_and_mode_changes(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
    qtbot: QtBot,
) -> None:
    item, host, window = presentation
    saved = (0.1, 0.2, 0.25, 0.25)
    item.geometry = saved
    for mode in (OverlayMode.PIP, OverlayMode.DOCKED, OverlayMode.PIP):
        item.mode = mode
        qtbot.wait(10)
        assert item.geometry == saved
    window.resize(320, 240)
    qtbot.wait(10)
    assert item.geometry == saved
    host.dispose()


def test_locks_prevent_ui_drag_and_hide_grip(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
    qtbot: QtBot,
) -> None:
    item, host, _ = presentation
    item.mode = OverlayMode.PIP
    item.draggable = False
    item.resizable = False
    view = host.pip
    assert view.grip.isHidden()
    position = view.pos()
    qtbot.mousePress(view, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
    event = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(30, 30),
        QPointF(),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    view.mouseMoveEvent(event)
    qtbot.mouseRelease(view, Qt.MouseButton.LeftButton)
    assert view.pos() == position
    host.dispose()


def test_shift_drag_rotates_without_changing_saved_layout(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
    qtbot: QtBot,
) -> None:
    item, host, _ = presentation
    item.mode = OverlayMode.PIP
    view = host.pip
    saved = item.geometry
    qtbot.mousePress(
        view,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ShiftModifier,
        QPoint(10, 10),
    )
    event = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(70, 10),
        QPointF(),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ShiftModifier,
    )
    view.mouseMoveEvent(event)
    qtbot.mouseRelease(view, Qt.MouseButton.LeftButton)
    assert item.rotation != 0
    assert item.geometry == saved
    assert view.width() > 0
    assert view.height() > 0
    host.dispose()


def test_scene_geometry_excludes_letterboxing(qtbot: QtBot) -> None:
    widget = QWidget()
    qtbot.addWidget(widget)
    widget.source_size = QSize(1600, 1200)
    widget.resize(1000, 500)
    assert scene_rect(widget).getRect() == (166, 0, 667, 500)
    item = Overlay()
    item.geometry = (0.1, 0.2, 0.25, 0.25)
    pip = OverlayPipWidget(item, lambda: 0, widget)
    assert pip.geometry().getRect() == (233, 100, 167, 125)


def test_eye_legacy_settings_migrate_and_new_layout_survives_reload(
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qapp, "args", SimpleNamespace(job=["test"]))
    recording = SimpleNamespace(
        scene=SimpleNamespace(width=1600, height=1200),
        eye=SimpleNamespace(width=192, height=192),
    )
    eye = EyeOverlayPlugin.from_dict(
        {
            "offset_x": 0.1,
            "offset_y": 0.2,
            "scale": 2.0,
            "opacity": 0.4,
            "border_width": 8,
            "border_color": [0, 255, 0, 255],
        }
    )
    eye.on_recording_loaded(recording)
    assert eye.overlay.geometry == pytest.approx((0.1, 0.2, 0.24, 0.32))
    assert eye.overlay.opacity == 0.4
    assert eye.border_width == 8
    assert eye.border_color == QColor(0, 255, 0)
    assert "border_width" not in eye.overlay.to_dict()
    assert "border_color" not in eye.overlay.to_dict()
    assert eye.overlay.aspect_locked
    assert eye.get_overlays() == [eye.overlay]
    eye.overlay.geometry = (0.2, 0.3, 0.4, 0.5)
    eye.overlay.rotation = 25
    restored = EyeOverlayPlugin.from_dict(eye.to_dict(recursive=True))
    restored.on_recording_loaded(recording)
    assert restored.overlay.geometry == (0.2, 0.3, 0.4, 0.5)
    assert restored.overlay.rotation == 25
    assert restored._presenter is None


def test_mouse_stacking_matches_shared_model_and_plugin_layers(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
    qtbot: QtBot,
) -> None:
    lower, lower_host, window = presentation
    upper = Overlay()
    upper.set_source(lower._source)
    upper.geometry = lower.geometry
    upper_host = OverlayPresenter(
        upper,
        window,
        window.centralWidget(),
        lambda: 0,
        layer=9,
    )
    lower.mode = upper.mode = OverlayMode.PIP
    assert (
        window.centralWidget().childAt(lower_host.pip.geometry().center())
        is upper_host.pip
    )
    qtbot.mouseClick(lower_host.pip, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
    assert lower.z_index > upper.z_index
    assert (
        window.centralWidget().childAt(lower_host.pip.geometry().center())
        is lower_host.pip
    )
    lower_host.dispose()
    upper_host.dispose()


def test_pip_grip_resize_anchors_top_left_and_respects_aspect_lock(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
    qtbot: QtBot,
) -> None:
    item, host, _window = presentation
    item.geometry = (0.1, 0.2, 0.3, 0.3)
    item.aspect_locked = True
    item.mode = OverlayMode.PIP
    pip = host.pip
    assert pip is not None
    qtbot.wait(10)
    origin = pip.geometry().topLeft()
    old_width, old_height = pip.width(), pip.height()
    # Horizontal-only grip drag with aspect_locked=True scales both axes, no drift.
    pip.resize(old_width + 40, old_height)
    qtbot.wait(10)
    assert abs(pip.geometry().x() - origin.x()) <= 1
    assert abs(pip.geometry().y() - origin.y()) <= 1
    assert pip.width() > old_width
    assert pip.height() > old_height

    # Unlocking aspect ratio allows independent width/height resizing and rendering.
    item.aspect_locked = False
    qtbot.wait(10)
    unlocked_w, unlocked_h = pip.width(), pip.height()
    pip.resize(unlocked_w + 50, unlocked_h)
    qtbot.wait(10)
    assert abs(pip.width() - (unlocked_w + 50)) <= 1
    assert abs(pip.height() - unlocked_h) <= 1


def test_invisible_pip_hides_grip_and_ignores_mouse(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
    qtbot: QtBot,
) -> None:
    item, host, _window = presentation
    item.set_source(lambda _ts: None)
    item.mode = OverlayMode.PIP
    pip = host.pip
    assert pip is not None
    qtbot.wait(10)
    assert not pip.grip.isVisible()
    assert pip.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)


def test_eye_overlay_disable_disconnects_position_signal(
    qapp: MockNeonPlayerApp,
) -> None:
    eye = EyeOverlayPlugin()
    invalidated = Mock()
    eye.overlay.invalidated.connect(invalidated)
    qapp.position_changed.emit(100)
    assert invalidated.call_count == 1
    eye.on_disabled()
    qapp.position_changed.emit(200)
    assert invalidated.call_count == 1


@pytest.mark.parametrize("resizable", [False, True])
def test_rotated_hit_mask_does_not_capture_empty_bounding_box_corners(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
    resizable: bool,
) -> None:
    item, host, _ = presentation
    item.geometry = (0.25, 0.25, 0.5, 0.5)
    item.resizable = resizable
    item.rotation = 45
    item.mode = OverlayMode.PIP
    mask = host.pip.mask()
    assert not mask.contains(QPoint(1, 1))
    assert mask.contains(host.pip.rect().center())
    assert mask.contains(host.pip.grip.geometry().center()) is resizable
    host.dispose()


def test_eye_content_samples_requested_time_not_playhead(
    qapp: MockNeonPlayerApp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = Mock(
        return_value=[
            SimpleNamespace(
                time=1_000_000_000,
                gray=np.full((64, 64), 200, dtype=np.uint8),
            )
        ]
    )
    monkeypatch.setattr(
        qapp, "recording", SimpleNamespace(eye=SimpleNamespace(sample=sample))
    )
    monkeypatch.setattr(qapp, "current_ts", 99_000_000_000, raising=False)
    eye = EyeOverlayPlugin()
    frame = eye._frame_at(1_000_000_000)
    assert frame is not None
    assert frame.size.width() == 64
    sample.assert_called_once_with([1_000_000_000])
    assert eye._frame_at(2_000_000_000) is None
    assert qapp.current_ts == 99_000_000_000
    assert eye._presenter is None
    invalidated = Mock()
    eye.overlay.invalidated.connect(invalidated)
    qapp.position_changed.emit(0)
    invalidated.assert_called_once()


@pytest.mark.parametrize("angle", [0, 37, 90])
def test_live_pip_and_export_share_transformed_annotation_pixels(
    presentation: tuple[Overlay, OverlayPresenter, QMainWindow],
    angle: int,
) -> None:
    item, host, window = presentation
    item.geometry = (0.25, 0.25, 0.5, 0.5)
    item.opacity = 0.5
    item.rotation = angle
    item.corner_radius = 0.25
    item.add_drawing(
        lambda painter, _ts: painter.fillRect(10, 10, 20, 20, QColor("green"))
    )
    item.mode = OverlayMode.PIP
    view = host.pip
    live = view.grab().toImage()
    ratio = live.devicePixelRatio()
    scene = window.centralWidget()
    exported = QImage(
        round(scene.width() * ratio),
        round(scene.height() * ratio),
        QImage.Format.Format_ARGB32_Premultiplied,
    )
    exported.setDevicePixelRatio(ratio)
    exported.fill(Qt.GlobalColor.transparent)
    painter = QPainter(exported)
    try:
        render_overlays(painter, [item], QRectF(scene.rect()), 0)
    finally:
        painter.end()
    rect = item.rect(QRectF(scene.rect()))
    scale = min(rect.width() / 100, rect.height() / 50)
    # Sample inside the off-center green annotation after fit and rotation.
    content_point = QPointF(
        (rect.width() - 100 * scale) / 2 + 20 * scale,
        (rect.height() - 50 * scale) / 2 + 20 * scale,
    )
    point = item.transform(rect).map(content_point).toPoint()
    actual = live.pixelColor(
        round((point.x() - view.x()) * ratio), round((point.y() - view.y()) * ratio)
    )
    expected = exported.pixelColor(round(point.x() * ratio), round(point.y() * ratio))
    assert expected.alpha() > 0
    for a, b in zip(actual.getRgb(), expected.getRgb(), strict=True):
        assert abs(a - b) <= 2
    host.dispose()
