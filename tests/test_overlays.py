import json
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QPointF, QRectF, QSizeF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QTransform
from qt_property_widgets.utilities import ComplexEncoder

from pupil_labs.neon_player.overlays import (
    Overlay,
    OverlayFrame,
    OverlayMode,
    render_overlays,
)


def solid_frame(color: str, width: int = 100, height: int = 50) -> OverlayFrame:
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor(color))
    return OverlayFrame.from_image(image)


def paint_item(overlay: Overlay, ratio: int = 1) -> QImage:
    image = QImage(200 * ratio, 200 * ratio, QImage.Format.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(ratio)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        overlay.render(painter, QRectF(50, 75, 100, 50), 123)
    finally:
        painter.end()
    return image


@pytest.mark.usefixtures("qapp")
def test_overlay_state_roundtrip_excludes_runtime_content_and_drawings() -> None:
    item = Overlay()
    item.geometry = (0.1, 0.2, 0.3, 0.4)
    item.mode = OverlayMode.DOCKED
    item.rotation = 37
    item.corner_radius = 0.2
    item.opacity = 0.35
    item.draggable = False
    item.resizable = False
    item.aspect_locked = True
    item.z_index = 7
    item.set_source(lambda _ts: solid_frame("red"))
    drawing = Mock()
    item.add_drawing(drawing)
    state = json.loads(json.dumps(item.to_dict(recursive=True), cls=ComplexEncoder))
    restored = Overlay.from_dict(state)
    assert restored.to_dict(recursive=True) == item.to_dict(recursive=True)
    assert paint_item(restored).pixelColor(100, 100).alpha() == 0
    drawing.assert_not_called()


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("ratio", [1, 2])
def test_legacy_border_settings_are_ignored_and_not_rendered(ratio: int) -> None:
    item = Overlay.from_dict(
        {"border_width": 0.1, "border_color": [0, 255, 0, 255], "opacity": 1.0}
    )
    item.set_source(lambda _ts: solid_frame("red"))
    state = item.to_dict(recursive=True)
    assert "border_width" not in state
    assert "border_color" not in state
    image = paint_item(item, ratio)
    assert image.pixelColor(50 * ratio, 75 * ratio) == QColor("red")
    assert image.pixelColor(49 * ratio, 75 * ratio).alpha() == 0


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    "value", [(0, 0, 0, 1), (0, 0, 1, -1), (float("nan"), 0, 1, 1)]
)
def test_invalid_overlay_geometry(value: tuple[float, ...]) -> None:
    item = Overlay()
    with pytest.raises(ValueError, match=r"positive|finite"):
        item.geometry = value


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("name", ["rotation", "opacity", "corner_radius"])
def test_nonfinite_appearance_is_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="finite"):
        setattr(Overlay(), name, float("inf"))


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("opacity", [0, 0.25, 0.5, 1])
def test_content_and_annotations_fade_as_one_layer(ratio: int, opacity: float) -> None:
    item = Overlay()
    item.set_source(lambda _ts: solid_frame("red"))
    item.opacity = opacity
    seen = []

    def drawing(painter: QPainter, timestamp: int) -> None:
        seen.append(timestamp)
        painter.fillRect(25, 10, 50, 30, Qt.GlobalColor.green)

    item.add_drawing(drawing)
    image = paint_item(item, ratio)
    center = image.pixelColor(100 * ratio, 100 * ratio)
    # Qt raster composition quantizes opacity using integer multipliers.
    assert abs(center.alpha() - 255 * opacity) <= 2
    assert image.pixelColor(0, 0).alpha() == 0
    if opacity:
        assert center.green() == 255
        assert center.red() == 0
        assert seen == [123]
    else:
        assert seen == []


@pytest.mark.usefixtures("qapp")
def test_corner_radius_clips_content_and_annotations() -> None:
    item = Overlay()
    item.corner_radius = 0.5
    item.set_source(lambda _ts: solid_frame("red"))
    item.add_drawing(
        lambda painter, _ts: painter.fillRect(0, 0, 100, 50, QColor("blue"))
    )
    image = paint_item(item)
    assert image.pixelColor(50, 75).alpha() == 0
    assert image.pixelColor(100, 100) == QColor("blue")


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("angle", [90, -90, 37])
def test_rotation_applies_to_image_and_annotation_coordinates(angle: int) -> None:
    item = Overlay()
    item.rotation = angle
    item.set_source(lambda _ts: solid_frame("red"))
    item.add_drawing(
        lambda painter, _ts: painter.fillRect(0, 0, 20, 20, QColor("green"))
    )
    image = paint_item(item)
    point = item.transform(QRectF(50, 75, 100, 50)).map(QPointF(10, 10)).toPoint()
    assert image.pixelColor(point) == QColor("green")
    assert image.pixelColor(100, 100) == QColor("red")


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("raises", [False, True])
def test_render_preserves_complete_painter_state(raises: bool) -> None:
    item = Overlay()

    def source(painter: QPainter, _timestamp: int) -> None:
        painter.rotate(19)
        painter.setOpacity(0.1)
        if raises:
            raise RuntimeError("paint failed")

    item.set_source(lambda _ts: OverlayFrame(QSizeF(100, 50), source))
    image = QImage(200, 200, QImage.Format.Format_ARGB32_Premultiplied)
    painter = QPainter(image)
    painter.setTransform(QTransform.fromTranslate(2, 3))
    painter.setClipRect(QRectF(1, 2, 170, 160))
    painter.setOpacity(0.75)
    transform, clipping = painter.transform(), painter.clipPath()
    try:
        if raises:
            with pytest.raises(RuntimeError, match="paint failed"):
                item.render(painter, QRectF(10, 20, 100, 50), 0)
        else:
            item.render(painter, QRectF(10, 20, 100, 50), 0)
        assert painter.transform() == transform
        assert painter.clipPath() == clipping
        assert painter.opacity() == 0.75
        assert painter.isActive()
    finally:
        painter.end()


@pytest.mark.usefixtures("qapp")
def test_scene_compositor_filters_modes_and_preserves_layer_order() -> None:
    items = []
    for mode, color in [
        (OverlayMode.PIP, "red"),
        (OverlayMode.PIP, "green"),
        (OverlayMode.DOCKED, "blue"),
    ]:
        item = Overlay()
        item.mode = mode
        item.geometry = (0, 0, 1, 1)
        frame = solid_frame(color)
        item.set_source(lambda _ts, frame=frame: frame)
        items.append(item)
    image = QImage(200, 100, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        render_overlays(painter, items, QRectF(20, 10, 160, 80), 0)
    finally:
        painter.end()
    assert image.pixelColor(100, 50) == QColor("green")
    assert image.pixelColor(0, 0).alpha() == 0


@pytest.mark.usefixtures("qapp")
def test_drawing_registration_is_idempotent_and_invalidates() -> None:
    item = Overlay()
    changed = Mock()
    item.invalidated.connect(changed)
    drawing = Mock()
    item.add_drawing(drawing)
    item.add_drawing(drawing)
    item.remove_drawing(drawing)
    item.remove_drawing(drawing)
    assert changed.call_count == 2


@pytest.mark.usefixtures("qapp")
def test_image_adapter_uses_pixel_coordinates_even_with_retina_image() -> None:
    item = Overlay()
    image = QImage(100, 50, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor("red"))
    image.setDevicePixelRatio(2)
    item.set_source(lambda _ts: OverlayFrame.from_image(image))
    result = paint_item(item)
    assert result.pixelColor(140, 115) == QColor("red")


@pytest.mark.usefixtures("qapp")
def test_explicit_z_order_takes_precedence_over_provider_order() -> None:
    first, second = Overlay(), Overlay()
    for item, color in [(first, "red"), (second, "blue")]:
        item.mode = OverlayMode.PIP
        item.geometry = (0, 0, 1, 1)
        frame = solid_frame(color)
        item.set_source(lambda _ts, frame=frame: frame)
    first.z_index = 1
    image = QImage(100, 50, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        render_overlays(painter, [first, second], QRectF(0, 0, 100, 50), 0)
    finally:
        painter.end()
    assert image.pixelColor(50, 25) == QColor("red")
