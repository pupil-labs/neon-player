import contextlib

from pupil_labs.neon_recording import NeonRecording
from PySide6.QtGui import QColor
from qt_property_widgets.utilities import property_params

from pupil_labs import neon_player
from pupil_labs.neon_player.overlays import Overlay, OverlayFrame, OverlayMode
from pupil_labs.neon_player.ui.overlays import OverlayPresenter
from pupil_labs.neon_player.utilities import qimage_from_frame


class EyeOverlayPlugin(neon_player.Plugin):
    label = "Eye Overlay"

    def __init__(self) -> None:
        super().__init__()
        self.render_layer = 9
        self._offset_x = 0.02
        self._offset_y = 0.02
        self._scale = 1.0
        self._border_width = 3
        self._border_color = QColor("#aaaaaa")
        self.scene_width = self.scene_height = 0
        self.eye_width = self.eye_height = 0
        self._restored_overlay = False
        self._presenter: OverlayPresenter | None = None
        self._overlay = Overlay()
        self._overlay.mode = OverlayMode.PIP
        self._overlay.aspect_locked = True
        self._bind_overlay()

    def _bind_overlay(self) -> None:
        self._overlay.set_source(self._frame_at)
        self._overlay.changed.connect(self.changed.emit)
        self.app.position_changed.connect(self._overlay.invalidate)

    def _unbind_overlay(self) -> None:
        for signal, slot in (
            (self.app.position_changed, self._overlay.invalidate),
            (self._overlay.changed, self.changed.emit),
        ):
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)

    @property
    @property_params(primary=True)
    def overlay(self) -> Overlay:
        return self._overlay

    @overlay.setter
    def overlay(self, value: Overlay) -> None:
        if value is self._overlay:
            return
        self._unbind_overlay()
        if self._presenter is not None:
            self._presenter.dispose()
            self._presenter = None
        self._overlay = value
        self._restored_overlay = True
        self._bind_overlay()

    def _frame_at(self, timestamp: int) -> OverlayFrame | None:
        recording = self.recording
        if recording is None:
            return None
        frame = recording.eye.sample([timestamp])[0]
        if abs(timestamp - frame.time) > 1e9 / 30:
            return None
        image = qimage_from_frame(frame.gray)
        return OverlayFrame.from_image(image)

    def get_overlays(self) -> list[Overlay]:
        return [self.overlay]

    def on_recording_loaded(self, recording: NeonRecording) -> None:
        scene, eye = recording.scene, recording.eye
        if not scene.width or not scene.height or not eye.width or not eye.height:
            raise RuntimeError(
                "Scene and eye video dimensions are required for overlays"
            )
        self.scene_width, self.scene_height = scene.width, scene.height
        self.eye_width, self.eye_height = eye.width, eye.height
        if not self._restored_overlay and self._scale > 0:
            self.overlay.geometry = (
                self._offset_x,
                self._offset_y,
                self._scale * eye.width / scene.width,
                self._scale * eye.height / scene.height,
            )
            self._restored_overlay = True
        if not self.app.headless:
            if self._presenter is not None:
                self._presenter.dispose()
            self._presenter = OverlayPresenter(
                self.overlay,
                self.app.main_window,
                self.app.main_window.video_widget,
                lambda: self.app.current_ts,
                title="Eye Overlay",
                object_name="EyeOverlayPreview",
                layer=self.render_layer,
            )
            self._presenter.sync()

    def on_disabled(self) -> None:
        self._unbind_overlay()
        if self._presenter is not None:
            self._presenter.dispose()
            self._presenter = None
        self.scene_width = self.scene_height = 0
        self.eye_width = self.eye_height = 0

    # Legacy property names remain readable for existing recordings/plugins.
    # New settings serialize only the canonical shared overlay.
    @property
    @property_params(widget=None, dont_encode=True)
    def offset_x(self) -> float:
        return self.overlay.geometry[0] if self.scene_width else self._offset_x

    @offset_x.setter
    def offset_x(self, value: float) -> None:
        self._offset_x = value
        if self.scene_width:
            _, y, width, height = self.overlay.geometry
            self.overlay.geometry = (value, y, width, height)

    @property
    @property_params(widget=None, dont_encode=True)
    def offset_y(self) -> float:
        return self.overlay.geometry[1] if self.scene_height else self._offset_y

    @offset_y.setter
    def offset_y(self, value: float) -> None:
        self._offset_y = value
        if self.scene_height:
            x, _, width, height = self.overlay.geometry
            self.overlay.geometry = (x, value, width, height)

    @property
    @property_params(widget=None, dont_encode=True)
    def scale(self) -> float:
        if self.eye_width:
            return self.overlay.geometry[2] * self.scene_width / self.eye_width
        return self._scale

    @scale.setter
    def scale(self, value: float) -> None:
        self._scale = value
        if self.eye_width and self.scene_width and self.scene_height:
            x, y, _, _ = self.overlay.geometry
            self.overlay.geometry = (
                x,
                y,
                value * self.eye_width / self.scene_width,
                value * self.eye_height / self.scene_height,
            )

    @property
    @property_params(widget=None, dont_encode=True)
    def opacity(self) -> float:
        return self.overlay.opacity

    @opacity.setter
    def opacity(self, value: float) -> None:
        self.overlay.opacity = value

    @property
    @property_params(widget=None, dont_encode=True)
    def border_width(self) -> int:
        return self._border_width

    @border_width.setter
    def border_width(self, value: int) -> None:
        # Accept legacy settings without restoring the removed frame border.
        self._border_width = value

    @property
    @property_params(widget=None, dont_encode=True)
    def border_color(self) -> QColor:
        return QColor(self._border_color)

    @border_color.setter
    def border_color(self, value: QColor) -> None:
        self._border_color = QColor(value)
