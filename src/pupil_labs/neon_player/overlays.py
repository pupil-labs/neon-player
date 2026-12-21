"""Reusable, serializable overlays and widget-independent composition.

Content and drawings use natural content coordinates. Geometry is normalized to
scene-image coordinates, not to the letterboxed viewer. Runtime callbacks are
never serialized; owners reattach them after restoring settings.
"""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum

from PySide6.QtCore import QObject, QPointF, QRectF, QSizeF, Qt, Signal
from PySide6.QtGui import QImage, QPainter, QPainterPath, QTransform
from qt_property_widgets.utilities import PersistentPropertiesMixin, property_params

Drawing = Callable[[QPainter, int], None]


class OverlayMode(Enum):
    OFF = "Off"
    WINDOW = "Separate window"
    PIP = "Picture-in-Picture"
    DOCKED = "Docked"


@dataclass(frozen=True)
class OverlayFrame:
    """Content resolved at one timestamp; retain sampled data in ``paint``.

    ``paint`` receives a painter in ``size`` coordinates. It must not depend on
    the last GUI paint or change the playhead. Return None from the frame factory
    when content is unavailable. Drawing callbacks are runtime-only.
    """

    size: QSizeF
    paint: Drawing

    @classmethod
    def from_image(cls, image: QImage) -> "OverlayFrame":
        """Retain an image and paint it in image-pixel coordinates."""
        return cls(
            QSizeF(image.width(), image.height()),
            lambda painter, _timestamp: painter.drawImage(
                QRectF(0, 0, image.width(), image.height()), image
            ),
        )


def _finite(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Overlay values must be finite")
    return value


class Overlay(PersistentPropertiesMixin, QObject):
    """One overlay, independent of its owning plugin and GUI presentation.

    Call ``set_source`` after construction/deserialization. ``add_drawing`` adds
    timestamped annotations on top of the source, clipped and faded together.
    Radius is a fraction of the fitted content's shorter edge (0..0.5).
    """

    changed = Signal()
    invalidated = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._mode = OverlayMode.OFF
        self._geometry = (0.65, 0.65, 1 / 3, 1 / 3)
        self._opacity = 1.0
        self._rotation = 0.0
        self._corner_radius = 0.0
        self._draggable = True
        self._resizable = True
        self._aspect_locked = True
        self._z_index = 0
        self._source: Callable[[int], OverlayFrame | None] = lambda _ts: None
        self._drawings: list[Drawing] = []

    def set_source(self, source: Callable[[int], OverlayFrame | None]) -> None:
        self._source = source
        self.invalidate()

    def frame_at(self, timestamp: int) -> OverlayFrame | None:
        """Resolve content at a requested time without changing persistent state."""
        return self._source(timestamp)

    def content_rect(
        self,
        rect: QRectF,
        frame: OverlayFrame | None,
        *,
        preserve_aspect: bool | None = None,
    ) -> QRectF:
        """Fit content into a layout rectangle, aspect-fitting when locked."""
        if (
            frame is None
            or frame.size.isEmpty()
            or not all(
                math.isfinite(v) for v in (frame.size.width(), frame.size.height())
            )
        ):
            return QRectF(rect)
        if preserve_aspect is None:
            preserve_aspect = self._aspect_locked
        if not preserve_aspect:
            return QRectF(rect)
        scale = min(
            rect.width() / frame.size.width(), rect.height() / frame.size.height()
        )
        fitted = QRectF(QPointF(), frame.size * scale)
        fitted.moveCenter(rect.center())
        return fitted

    def invalidate(self) -> None:
        """Request a repaint without changing persistent settings."""
        self.invalidated.emit()

    def add_drawing(self, drawing: Drawing) -> None:
        if drawing not in self._drawings:
            self._drawings.append(drawing)
            self.invalidate()

    def remove_drawing(self, drawing: Drawing) -> None:
        if drawing in self._drawings:
            self._drawings.remove(drawing)
            self.invalidate()

    @property
    @property_params(label="Display")
    def mode(self) -> OverlayMode:
        return self._mode

    @mode.setter
    def mode(self, value: OverlayMode) -> None:
        self._mode = OverlayMode(value)
        self.changed.emit()

    @property
    @property_params(widget=None)
    def geometry(self) -> tuple[float, float, float, float]:
        return self._geometry

    @geometry.setter
    def geometry(self, value: tuple[float, float, float, float]) -> None:
        if len(value) != 4:
            raise ValueError("Overlay geometry requires x, y, width and height")
        x, y, width, height = (_finite(v) for v in value)
        if width <= 0 or height <= 0:
            raise ValueError("Overlay width and height must be positive")
        width, height = min(1.0, width), min(1.0, height)
        self._geometry = (
            max(0.0, min(1 - width, x)),
            max(0.0, min(1 - height, y)),
            width,
            height,
        )
        self.changed.emit()

    @property
    @property_params(min=0, max=1, step=0.05)
    def opacity(self) -> float:
        return self._opacity

    @opacity.setter
    def opacity(self, value: float) -> None:
        self._opacity = max(0.0, min(1.0, _finite(value)))
        self.changed.emit()

    @property
    @property_params(widget=None)
    def rotation(self) -> float:
        return self._rotation

    @rotation.setter
    def rotation(self, value: float) -> None:
        self._rotation = (_finite(value) + 180) % 360 - 180
        self.changed.emit()

    @property
    @property_params(label="Corner radius", min=0, max=0.5, step=0.025)
    def corner_radius(self) -> float:
        return self._corner_radius

    @corner_radius.setter
    def corner_radius(self, value: float) -> None:
        self._corner_radius = max(0.0, min(0.5, _finite(value)))
        self.changed.emit()

    @property
    @property_params(widget=None)
    def draggable(self) -> bool:
        return self._draggable

    @draggable.setter
    def draggable(self, value: bool) -> None:
        self._draggable = bool(value)
        self.changed.emit()

    @property
    @property_params(widget=None)
    def resizable(self) -> bool:
        return self._resizable

    @resizable.setter
    def resizable(self, value: bool) -> None:
        self._resizable = bool(value)
        self.changed.emit()

    @property
    @property_params(widget=None)
    def aspect_locked(self) -> bool:
        return self._aspect_locked

    @aspect_locked.setter
    def aspect_locked(self, value: bool) -> None:
        self._aspect_locked = bool(value)
        self.changed.emit()

    @property
    @property_params(widget=None)
    def z_index(self) -> int:
        return self._z_index

    @z_index.setter
    def z_index(self, value: int) -> None:
        self._z_index = int(value)
        self.changed.emit()

    def rect(self, scene: QRectF) -> QRectF:
        x, y, width, height = self.geometry
        return QRectF(
            scene.x() + x * scene.width(),
            scene.y() + y * scene.height(),
            width * scene.width(),
            height * scene.height(),
        )

    def transform(self, rect: QRectF) -> QTransform:
        transform = QTransform()
        transform.translate(rect.center().x(), rect.center().y())
        transform.rotate(self.rotation)
        transform.translate(-rect.width() / 2, -rect.height() / 2)
        return transform

    def bounds(self, rect: QRectF) -> QRectF:
        return self.transform(rect).mapRect(QRectF(QPointF(), rect.size()))

    def render(
        self,
        painter: QPainter,
        rect: QRectF,
        timestamp: int,
        *,
        frame: OverlayFrame | None = None,
        preserve_aspect: bool | None = None,
    ) -> None:
        """Paint content and annotations as one rounded, rotated, alpha layer.

        ``rect`` is the unrotated layout rectangle in painter coordinates. The
        caller's complete painter state is preserved, including on exceptions.
        Selection handles are deliberately not part of this compositor.
        """
        if rect.isEmpty() or self.opacity == 0:
            return
        frame = frame if frame is not None else self.frame_at(timestamp)
        if frame is None or frame.size.isEmpty():
            return
        if not all(math.isfinite(v) for v in (frame.size.width(), frame.size.height())):
            return
        device = painter.device()
        assert device is not None
        ratio = device.devicePixelRatioF()
        layer = QImage(
            max(1, math.ceil(rect.width() * ratio)),
            max(1, math.ceil(rect.height() * ratio)),
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        if layer.isNull():
            return
        layer.setDevicePixelRatio(ratio)
        layer.fill(Qt.GlobalColor.transparent)
        content = QPainter(layer)
        try:
            self._paint_content(
                content, rect.size(), frame, timestamp, preserve_aspect=preserve_aspect
            )
        finally:
            content.end()
        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.setTransform(self.transform(rect), True)
            painter.setOpacity(painter.opacity() * self.opacity)
            painter.drawImage(QPointF(0, 0), layer)
        finally:
            painter.restore()

    def _paint_content(
        self,
        painter: QPainter,
        size: QSizeF,
        frame: OverlayFrame,
        timestamp: int,
        *,
        preserve_aspect: bool | None = None,
    ) -> None:
        fitted = self.content_rect(
            QRectF(QPointF(), size), frame, preserve_aspect=preserve_aspect
        )
        scale_x = fitted.width() / frame.size.width()
        scale_y = fitted.height() / frame.size.height()
        edge = min(fitted.width(), fitted.height())
        path = QPainterPath()
        path.addRoundedRect(
            fitted, edge * self.corner_radius, edge * self.corner_radius
        )
        painter.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        painter.save()
        try:
            painter.setClipPath(path)
            painter.translate(fitted.topLeft())
            painter.scale(scale_x, scale_y)
            for drawing in (frame.paint, *self._drawings):
                painter.save()
                try:
                    drawing(painter, timestamp)
                finally:
                    painter.restore()
        finally:
            painter.restore()


def render_overlays(
    painter: QPainter, overlays: Iterable[Overlay], scene: QRectF, timestamp: int
) -> None:
    """Paint PiPs by z-index, preserving supplied layer order for ties."""
    painter.save()
    try:
        painter.setClipRect(scene, Qt.ClipOperation.IntersectClip)
        for overlay in sorted(overlays, key=lambda item: item.z_index):
            if overlay.mode is OverlayMode.PIP:
                overlay.render(painter, overlay.rect(scene), timestamp)
    finally:
        painter.restore()
