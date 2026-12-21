"""GUI hosts for the widget-independent overlay compositor."""

import contextlib
import math
from collections.abc import Callable
from typing import cast

from PySide6.QtCore import (
    QEvent,
    QObject,
    QPointF,
    QRect,
    QRectF,
    QSize,
    QSizeF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QIcon,
    QKeySequence,
    QMouseEvent,
    QMoveEvent,
    QPainter,
    QPaintEvent,
    QPixmap,
    QPolygonF,
    QRegion,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSizeGrip,
    QSizePolicy,
    QToolButton,
    QWidget,
)
from qt_property_widgets.widgets import PropertyForm, PropertyWidget

from pupil_labs import neon_player
from pupil_labs.neon_player import asset_path
from pupil_labs.neon_player.overlays import Overlay, OverlayFrame, OverlayMode

OVERLAY_TOGGLE_SHORTCUTS: dict[str, str] = {
    "draggable": "Alt+M",
    "resizable": "Alt+R",
    "aspect_locked": "Alt+A",
}

_INTERACTION_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "draggable",
        "Draggable",
        "overlay-move.svg",
        "Allow dragging the overlay to move it",
    ),
    (
        "resizable",
        "Resizable",
        "overlay-resize.svg",
        "Allow resizing the overlay with its grip",
    ),
    (
        "aspect_locked",
        "Aspect",
        "overlay-aspect.svg",
        "Keep the aspect ratio when resizing",
    ),
)


def overlay_shortcuts() -> dict[str, list[QKeySequence]]:
    """Describe focused toggle keys and the existing modified mouse gesture."""
    return {
        "Toggle moving": [QKeySequence(OVERLAY_TOGGLE_SHORTCUTS["draggable"])],
        "Toggle resizing": [QKeySequence(OVERLAY_TOGGLE_SHORTCUTS["resizable"])],
        "Toggle aspect lock": [QKeySequence(OVERLAY_TOGGLE_SHORTCUTS["aspect_locked"])],
        "Rotate PiP (hold while dragging, when resizable)": [
            QKeySequence(Qt.Key.Key_Shift)
        ],
    }


def _tint_pixmap(pixmap: QPixmap, color: str) -> QPixmap:
    tinted = QPixmap(pixmap.size())
    tinted.setDevicePixelRatio(pixmap.devicePixelRatio())
    tinted.fill(Qt.GlobalColor.transparent)
    painter = QPainter(tinted)
    try:
        painter.drawPixmap(0, 0, pixmap)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(tinted.rect(), QColor(color))
    finally:
        painter.end()
    return tinted


def _interaction_icon(icon_name: str) -> QIcon:
    base = QIcon(str(asset_path(icon_name)))
    icon = QIcon()
    for size in (14, 28):
        pixmap = base.pixmap(size, size)
        if not pixmap.isNull():
            icon.addPixmap(
                _tint_pixmap(pixmap, "#a09fa6"), QIcon.Mode.Normal, QIcon.State.Off
            )
            icon.addPixmap(
                _tint_pixmap(pixmap, "#ffffff"), QIcon.Mode.Normal, QIcon.State.On
            )
            icon.addPixmap(
                _tint_pixmap(pixmap, "#666666"), QIcon.Mode.Disabled, QIcon.State.Off
            )
            icon.addPixmap(
                _tint_pixmap(pixmap, "#888888"), QIcon.Mode.Disabled, QIcon.State.On
            )
    return icon if not icon.isNull() else base


def _add_toggle_actions(
    host: QWidget,
    overlay: Overlay,
    on_toggle: Callable[[str, bool, QAction], None],
    *,
    with_icons: bool = False,
) -> dict[str, QAction]:
    actions: dict[str, QAction] = {}
    for name, label, icon_name, tooltip in _INTERACTION_SPECS:
        action = (
            QAction(_interaction_icon(icon_name), label, host)
            if with_icons
            else QAction(label, host)
        )
        action.setCheckable(True)
        action.setChecked(getattr(overlay, name))
        action.setStatusTip(tooltip)
        action.setShortcut(QKeySequence(OVERLAY_TOGGLE_SHORTCUTS[name]))
        action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        action.setAutoRepeat(False)
        action.toggled.connect(
            lambda checked, key=name, act=action: on_toggle(key, checked, act)
        )
        host.addAction(action)
        actions[name] = action
    return actions


class OverlayControls(PropertyForm):
    """Shared overlay settings with compact move, resize and aspect toggles."""

    def __init__(self, overlay: Overlay) -> None:
        self.interaction_buttons: dict[str, QToolButton] = {}
        self.interaction_actions: dict[str, QAction] = {}
        self._interaction_overlay: Overlay | None = None
        super().__init__(overlay)
        self.destroyed.connect(self._disconnect_overlay)

    @classmethod
    def from_type(cls, value_class: type) -> "OverlayControls":
        return cls(value_class())

    @classmethod
    def from_property_impl(cls, _prop: property) -> "OverlayControls":
        return cls(Overlay())

    def _disconnect_overlay(self) -> None:
        if self._interaction_overlay is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._interaction_overlay.changed.disconnect(self._sync_buttons)
            self._interaction_overlay = None

    @property
    def value(self) -> Overlay:
        assert isinstance(self._value, Overlay)
        return self._value

    @value.setter
    def value(self, value: object) -> None:
        if not isinstance(value, Overlay):
            raise TypeError("Overlay controls require an Overlay")
        self._disconnect_overlay()
        setter = cast(property, PropertyForm.value).fset
        assert setter is not None
        setter(self, value)
        self._interaction_overlay = value
        value.changed.connect(self._sync_buttons)

    def _setup_form(self) -> None:
        super()._setup_form()
        self.primary_prop_layout.setContentsMargins(0, 0, 0, 0)
        self.interaction_buttons = {}
        self.interaction_actions = {}
        row = QWidget()
        row.setStyleSheet("""
            QToolButton[overlayInteraction="true"] {
                border: 1px solid #555;
                border-radius: 5px;
                background: #111;
            }
            QToolButton[overlayInteraction="true"]:hover {
                border-color: #a09fa6;
                background: #1d2122;
            }
            QToolButton[overlayInteraction="true"]:checked {
                background: #6d7be0;
                border-color: #555;
            }
            QToolButton[overlayInteraction="true"]:checked:hover {
                border-color: #a09fa6;
            }
            QToolButton[overlayInteraction="true"]:focus {
                border: 1px solid #fff;
            }
            QToolButton[overlayInteraction="true"]:disabled {
                background: #202424;
                border-color: #333;
            }
        """)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addStretch(1)
        overlay = self.value

        def on_toggle(key: str, checked: bool, act: QAction) -> None:
            self._set_interaction(overlay, key, checked, act)

        self.interaction_actions = _add_toggle_actions(
            row,
            overlay,
            on_toggle,
            with_icons=True,
        )
        for name, label, _icon, _tooltip in _INTERACTION_SPECS:
            button = QToolButton()
            button.setProperty("overlayInteraction", True)
            button.setObjectName(name)
            button.setDefaultAction(self.interaction_actions[name])
            button.setAccessibleName(label)
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setIconSize(QSize(14, 14))
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            button.setFixedSize(28, 22)
            layout.addWidget(button)
            self.interaction_buttons[name] = button
        label_widget = QLabel("Interaction")
        label_widget.setContentsMargins(0, 3, 0, 0)
        form_row = self.form_layout.rowCount()
        self.form_layout.addWidget(
            label_widget,
            form_row,
            0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
        )
        self.form_layout.addWidget(row, form_row, 1)
        self._sync_buttons()

    def _set_interaction(
        self, overlay: Overlay, name: str, checked: bool, action: QAction
    ) -> None:
        if (
            overlay is not self.value
            or self.interaction_actions.get(name) is not action
            or getattr(overlay, name) == checked
        ):
            return
        setattr(overlay, name, checked)
        self.property_changed.emit(name, checked)

    def _sync_buttons(self) -> None:
        for name, action in self.interaction_actions.items():
            checked = getattr(self.value, name)
            action.setChecked(checked)
            state = "On" if checked else "Off"
            key = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            action.setToolTip(
                f"{action.text()}: {state} ({key}) — {action.statusTip()}"
            )


PropertyWidget.set_default_type_widget(Overlay, OverlayControls)


def scene_rect(widget: QWidget) -> QRect:
    """Return the fitted scene image rectangle, excluding viewer letterboxing."""
    size = getattr(widget, "source_size", None)
    if not isinstance(size, QSize) or size.isEmpty():
        return widget.rect()
    scale = min(widget.width() / size.width(), widget.height() / size.height())
    return QRect(
        int((widget.width() - size.width() * scale) / 2),
        int((widget.height() - size.height() * scale) / 2),
        round(size.width() * scale),
        round(size.height() * scale),
    )


class OverlayView(QWidget):
    """Paint an overlay's content into a dock/window, without scene interaction."""

    def __init__(
        self,
        overlay: Overlay,
        timestamp: Callable[[], int],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.overlay = overlay
        self.timestamp = timestamp
        self._disposed = False
        self.setMinimumSize(80, 60)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        overlay.changed.connect(self.update)
        overlay.invalidated.connect(self.update)

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        for signal in (self.overlay.changed, self.overlay.invalidated):
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(self.update)

    def paintEvent(self, _event: QPaintEvent) -> None:
        if self._disposed:
            return
        timestamp = self.timestamp()
        frame = self.overlay.frame_at(timestamp)
        if frame is None:
            return
        painter = QPainter(self)
        try:
            # Fit the rotated aspect-fitted box as a whole inside the view.
            viewport = QRectF(self.rect())
            fitted = self.overlay.content_rect(viewport, frame, preserve_aspect=True)
            bounds = self.overlay.bounds(fitted)
            if not bounds.isEmpty():
                scale = min(
                    viewport.width() / bounds.width(),
                    viewport.height() / bounds.height(),
                )
                size = fitted.size() * scale
                rect = QRectF(QPointF(), size)
                rect.moveCenter(viewport.center())
            else:
                rect = fitted
            self.overlay.render(
                painter, rect, timestamp, frame=frame, preserve_aspect=True
            )
        finally:
            painter.end()


class OverlayPipWidget(OverlayView):
    """Shared movable/resizable PiP. Shift-drag rotates about the item center.

    The native child-widget stack arbitrates overlapping items and captures a
    pressed item until release. Content is rendered independently of controls.
    Integer move/resize events caused by restoration are not persisted again.
    """

    brought_to_front = Signal()

    def __init__(
        self, overlay: Overlay, timestamp: Callable[[], int], parent: QWidget
    ) -> None:
        super().__init__(overlay, timestamp, parent)
        self._restoring_geometry = True
        self._geometry_refresh_pending = False
        self._restored_geometry = QRect()
        self._layout_rect = QRectF()
        self._content_rect = QRectF()
        self._frame: OverlayFrame | None = None
        self._drag_offset: QPointF | None = None
        self._rotation_start: tuple[float, float] | None = None
        self.setWindowFlags(Qt.WindowType.SubWindow)
        self.setStyleSheet("background: transparent;")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip(
            "Click PiP to focus its shortcuts. Shift-drag to rotate "
            "when resizing is enabled. See ? for overlay shortcuts."
        )
        self.interaction_actions = _add_toggle_actions(
            self,
            overlay,
            lambda key, checked, _act: self._set_interaction(key, checked),
        )
        self.grip = QSizeGrip(self)
        self.grip.setFixedSize(16, 16)
        self.grip.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.grip.setFocusProxy(self)
        parent.installEventFilter(self)
        overlay.changed.connect(self.restore_geometry)
        overlay.invalidated.connect(self.restore_geometry)
        self._restoring_geometry = False
        self.restore_geometry()

    def dispose(self) -> None:
        """Stop resolving frames immediately, before deferred QWidget deletion."""
        if self._disposed:
            return
        super().dispose()
        for action in self.interaction_actions.values():
            action.setEnabled(False)
        for signal in (self.overlay.changed, self.overlay.invalidated):
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(self.restore_geometry)
        parent = self.parentWidget()
        if parent is not None:
            parent.removeEventFilter(self)
        self._frame = None

    def _set_interaction(self, name: str, checked: bool) -> None:
        if not self._disposed and getattr(self.overlay, name) != checked:
            setattr(self.overlay, name, checked)

    def _scene_rect(self) -> QRect:
        parent = self.parentWidget()
        return scene_rect(parent) if parent is not None else QRect()

    def _refresh_geometry(self) -> None:
        self._geometry_refresh_pending = False
        self.restore_geometry()

    def restore_geometry(self) -> None:
        if self._disposed:
            return
        for name, action in self.interaction_actions.items():
            action.setChecked(getattr(self.overlay, name))
        scene = self._scene_rect()
        if scene.isEmpty() or self._restoring_geometry:
            return
        self._restoring_geometry = True
        try:
            self._frame = self.overlay.frame_at(self.timestamp())
            self._layout_rect = self.overlay.rect(QRectF(scene))
            self._content_rect = self.overlay.content_rect(
                self._layout_rect, self._frame
            )
            bounds = self.overlay.bounds(self._content_rect).toAlignedRect()
            if not self.overlay.rotation:
                rect = self._content_rect
                bounds = QRect(
                    round(rect.x()),
                    round(rect.y()),
                    max(1, round(rect.width())),
                    max(1, round(rect.height())),
                )
            self.setMinimumSize(min(80, bounds.width()), min(60, bounds.height()))
            self.setGeometry(bounds)
            self._keep_in_bounds()
            self._restored_geometry = self.geometry()
            has_frame = self._frame is not None
            self.setAttribute(
                Qt.WidgetAttribute.WA_TransparentForMouseEvents, not has_frame
            )
            self.grip.setVisible(self.overlay.resizable and has_frame)
            self._update_mask()
            # Cocoa implements SizeAllCursor by converting a bitmap to a
            # CGImage, which can crash inside Qt's color-space conversion.
            # OpenHandCursor is a native NSCursor and avoids that path.
            self.setCursor(
                Qt.CursorShape.OpenHandCursor
                if self.overlay.draggable
                else Qt.CursorShape.ArrowCursor
            )
        finally:
            self._restoring_geometry = False
        self.update()

    def _update_mask(self) -> None:
        if not self.overlay.rotation:
            self.clearMask()
            return
        polygon = self.overlay.transform(self._content_rect).map(
            QPolygonF(QRectF(QPointF(), self._content_rect.size()))
        )
        polygon.translate(-self.x(), -self.y())
        region = QRegion(polygon.toPolygon())
        if self.overlay.resizable and self._frame is not None:
            region |= QRegion(self.grip.geometry())
        self.setMask(region)

    def _save_geometry(self) -> None:
        scene = self._scene_rect()
        if (
            self._restoring_geometry
            or scene.isEmpty()
            or self.geometry() == self._restored_geometry
        ):
            return
        rect = QRectF(self.geometry())
        previous = self._restored_geometry
        if previous.isEmpty():
            return
        # A real drag/resize edits the visible image box, not its old padding.
        # Restoration itself never rewrites the exact persisted layout.
        if rect.size() == QSizeF(previous.size()):
            delta = rect.topLeft() - QPointF(previous.topLeft())
            target = self._content_rect.translated(delta)
        else:
            scale_x = rect.width() / previous.width()
            scale_y = rect.height() / previous.height()
            if self.overlay.rotation or self.overlay.aspect_locked:
                scale = scale_x if abs(scale_x - 1.0) >= abs(scale_y - 1.0) else scale_y
                scale_x = scale_y = scale
            size = QSizeF(
                self._content_rect.width() * scale_x,
                self._content_rect.height() * scale_y,
            )
            if not self.overlay.rotation:
                target = QRectF(self._content_rect.topLeft(), size)
            else:
                # Keep the rotated bounding box's top-left corner anchored.
                candidate = QRectF(QPointF(), size)
                candidate.moveCenter(self._content_rect.center())
                bounds_delta = (
                    QPointF(previous.topLeft())
                    - self.overlay.bounds(candidate).topLeft()
                )
                target = candidate.translated(bounds_delta)
        self.overlay.geometry = (
            (target.x() - scene.x()) / scene.width(),
            (target.y() - scene.y()) / scene.height(),
            target.width() / scene.width(),
            target.height() / scene.height(),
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
                max(scene.x(), min(self.x(), scene.right() + 1 - self.width())),
                max(scene.y(), min(self.y(), scene.bottom() + 1 - self.height())),
            )
        finally:
            self._restoring_geometry = restoring

    def paintEvent(self, _event: QPaintEvent) -> None:
        if self._disposed:
            return
        timestamp = self.timestamp()
        frame = self.overlay.frame_at(timestamp)
        previous_size = self._frame.size if self._frame is not None else None
        size = frame.size if frame is not None else None
        self._frame = frame
        if size != previous_size and not self._geometry_refresh_pending:
            self._geometry_refresh_pending = True
            QTimer.singleShot(0, self._refresh_geometry)
        if frame is None:
            return
        painter = QPainter(self)
        try:
            rect = self._layout_rect.translated(-self.x(), -self.y())
            self.overlay.render(painter, rect, timestamp, frame=frame)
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
        self._update_mask()
        if not self._restoring_geometry:
            self._keep_in_bounds()
            self._save_geometry()

    def moveEvent(self, event: QMoveEvent) -> None:
        super().moveEvent(event)
        if not self._restoring_geometry:
            self._keep_in_bounds()
            self._save_geometry()

    def _angle(self, event: QMouseEvent) -> float:
        point = QPointF(self.pos()) + event.position() - self._layout_rect.center()
        return math.degrees(math.atan2(point.y(), point.x()))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._frame is None:
            event.ignore()
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if (
            event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            and self.overlay.resizable
        ):
            self._rotation_start = (self._angle(event), self.overlay.rotation)
        elif self.overlay.draggable:
            self._drag_offset = event.position()
        else:
            event.ignore()
            return
        self.raise_()
        self.brought_to_front.emit()
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not event.buttons() & Qt.MouseButton.LeftButton:
            return
        if self._rotation_start is not None:
            angle, rotation = self._rotation_start
            self.overlay.rotation = rotation + self._angle(event) - angle
        elif self._drag_offset is not None:
            self.move(self.pos() + (event.position() - self._drag_offset).toPoint())
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_offset = None
        self._rotation_start = None
        event.accept()


class OverlayPresenter(QObject):
    """Own exactly one PiP/dock/window for an Overlay; never needed in exports.

    Factories let plugins retain content-specific side panels while sharing mode
    switching, dock sizing, close synchronization and cleanup. Calling sync for
    an unchanged mode reuses the existing view and its floating/window geometry.
    """

    def __init__(
        self,
        overlay: Overlay,
        main_window: QMainWindow,
        scene_widget: QWidget,
        timestamp: Callable[[], int],
        *,
        title: str = "Overlay",
        object_name: str = "OverlayPreview",
        layer: int = 0,
        view_factory: Callable[[], QWidget] | None = None,
        window_factory: Callable[[], QWidget] | None = None,
    ) -> None:
        super().__init__(main_window)
        self.overlay = overlay
        self.main_window = main_window
        self.scene_widget = scene_widget
        self.timestamp = timestamp
        self.title = title
        self.object_name = object_name
        self.layer = layer
        self.view_factory = view_factory or (lambda: OverlayView(overlay, timestamp))
        self.window_factory = window_factory or self.view_factory
        self.window: QWidget | None = None
        self.dock: QDockWidget | None = None
        self.pip: OverlayPipWidget | None = None
        self._mode: OverlayMode | None = None
        self._closing = False
        self._disposed = False
        overlay.changed.connect(self.sync)

    def set_title(self, title: str) -> None:
        self.title = title
        for view in (self.window, self.dock):
            if view is not None:
                view.setWindowTitle(title)

    def _peers(self) -> list["OverlayPresenter"]:
        return [
            host
            for host in self.main_window.findChildren(OverlayPresenter)
            if host.scene_widget is self.scene_widget and host.pip is not None
        ]

    @staticmethod
    def _plugin_order_map() -> dict[int, tuple[int, int]]:
        app = neon_player.instance(required=False)
        if app is None:
            return {}
        order: dict[int, tuple[int, int]] = {}
        for plugin_index, plugin in enumerate(app.plugins):
            for item_index, item in enumerate(plugin.get_overlays()):
                order[id(item)] = (plugin_index, item_index)
        return order

    def _restack(self) -> None:
        order_map = self._plugin_order_map()
        for host in sorted(
            self._peers(),
            key=lambda h: (
                h.overlay.z_index,
                h.layer,
                order_map.get(id(h.overlay), (0, 0)),
            ),
        ):
            assert host.pip is not None
            host.pip.raise_()

    def _bring_to_front(self) -> None:
        if self.pip is None:
            return
        others = [host for host in self._peers() if host is not self]
        if not others:
            return
        top = max(host.overlay.z_index for host in others)
        if self.overlay.z_index <= top:
            self.overlay.z_index = top + 1

    def dispose(self) -> None:
        """Permanently detach the presenter when its owner is disabled/removed."""
        if not self._disposed:
            self._disposed = True
            with contextlib.suppress(RuntimeError, TypeError):
                self.overlay.changed.disconnect(self.sync)
            self.close()
            self.deleteLater()

    def close(self) -> None:
        self._closing = True
        try:
            views = (self.window, self.dock, self.pip)
            self.window = self.dock = self.pip = None
            self._mode = None
            for view in views:
                if view is not None:
                    if isinstance(view, QDockWidget):
                        inner = view.widget()
                        if inner is not None and hasattr(inner, "dispose"):
                            inner.dispose()
                    if hasattr(view, "dispose"):
                        view.dispose()
                    view.close()
                    view.deleteLater()
        finally:
            self._closing = False

    def sync(self) -> None:
        if self._disposed:
            return
        mode = self.overlay.mode
        if mode is self._mode:
            self._restack()
            return
        self.close()
        self._mode = mode
        if mode is OverlayMode.OFF:
            return
        if mode is OverlayMode.PIP:
            self.pip = OverlayPipWidget(self.overlay, self.timestamp, self.scene_widget)
            self.pip.brought_to_front.connect(self._bring_to_front)
            view: QWidget = self.pip
        elif mode is OverlayMode.DOCKED:
            self.dock = QDockWidget(self.title, self.main_window)
            self.dock.setObjectName(self.object_name)
            self.dock.setWidget(self.view_factory())
            self.main_window.addDockWidget(
                Qt.DockWidgetArea.RightDockWidgetArea, self.dock
            )
            view = self.dock
        else:
            self.window = self.window_factory()
            self.window.setWindowTitle(self.title)
            self.window.resize(800, 400)
            view = self.window
        view.installEventFilter(self)
        view.show()
        self._restack()
        if self.dock is not None:
            self.main_window.resizeDocks([self.dock], [320], Qt.Orientation.Horizontal)
            self.main_window.resizeDocks([self.dock], [240], Qt.Orientation.Vertical)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            not self._closing
            and event.type() == QEvent.Type.Close
            and watched in (self.window, self.dock)
        ):
            self.overlay.mode = OverlayMode.OFF
        return super().eventFilter(watched, event)
