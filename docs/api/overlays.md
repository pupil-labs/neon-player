# Reusable overlays

An [`Overlay`][pupil_labs.neon_player.overlays.Overlay] represents **one item**, not
one plugin. A plugin can own any number of items. Eye Overlay and Surface Tracking
share the same model, compositor, and presentation hosts.

- **Presentations:** off, scene picture-in-picture, docked (including floating
  docks), or a separate window. Closing a dock or window sets the mode to off.
- **Interaction:** drag to move, use the bottom-right grip to resize, and
  **Shift-drag** to rotate (when resizing is enabled). Movement, resizing, and
  aspect locking can be toggled from the compact **Interaction** icons or with
  **Alt/Option+M**, **Alt/Option+R**, and **Alt/Option+A** while a PiP or its
  buttons are focused. Clicking a PiP brings it forward in both live views and
  subsequent scene exports.
- **Appearance:** opacity, rotation, and rounded corners are shared across
  presentations. Live PiPs hug their fitted content when aspect-locked.

## State and coordinates

`geometry` is `(x, y, width, height)` in **normalized scene-image coordinates**,
excluding viewer letterboxing. Rotation is in degrees about the item center;
`opacity` is in `0..1`; `corner_radius` is in `0..0.5` (relative to the shorter
edge). `z_index` controls stacking; ties preserve plugin `render_layer` and
registration order in `get_overlays()`.

Serialize overlay properties through the normal plugin settings mechanism and
**reattach `set_source` / `add_drawing` callbacks** whenever a restored model
replaces the original.

## Timestamped content and annotations

- `set_source(factory)`: `factory(timestamp_ns)` returns an
  [`OverlayFrame`][pupil_labs.neon_player.overlays.OverlayFrame] or `None`.
  Resolve the requested timestamp without relying on the GUI playhead or a
  visible widget.
- `add_drawing(callback)`: paints annotations on top of the source in natural
  content-pixel coordinates, rounded, rotated, and faded as one layer in both
  live previews and standard scene exports.
- `invalidate()`: requests a repaint when content changes while paused.

## Plugin integration

```python
from qt_property_widgets.utilities import property_params

from pupil_labs.neon_player import Plugin
from pupil_labs.neon_player.overlays import Overlay, OverlayFrame, OverlayMode
from pupil_labs.neon_player.ui.overlays import OverlayPresenter
from pupil_labs.neon_player.utilities import qimage_from_frame


class ThumbnailPlugin(Plugin):
    def __init__(self):
        super().__init__()
        self._presenter = None
        self._overlay = Overlay()
        self._overlay.mode = OverlayMode.PIP
        self._overlay.set_source(self._frame_at)

    @property
    @property_params(primary=True)
    def overlay(self) -> Overlay:
        return self._overlay

    @overlay.setter
    def overlay(self, restored: Overlay):
        self.on_disabled()
        self._overlay = restored
        self._overlay.set_source(self._frame_at)

    def _frame_at(self, timestamp):
        if self.recording is None:
            return None
        frame = self.recording.scene.sample([timestamp])[0]
        return OverlayFrame.from_image(qimage_from_frame(frame.bgr))

    def get_overlays(self) -> list[Overlay]:
        return [self.overlay]

    def on_recording_loaded(self, recording):
        if not self.headless:
            self._presenter = OverlayPresenter(
                self.overlay,
                self.app.main_window,
                self.app.main_window.video_widget,
                lambda: self.app.current_ts,
                title="Thumbnail",
                object_name="ThumbnailPreview",
                layer=self.render_layer,
            )
            self._presenter.sync()

    def on_disabled(self):
        if self._presenter is not None:
            self._presenter.dispose()
            self._presenter = None
```

Register items through `Plugin.get_overlays()` rather than painting PiPs inside
`Plugin.render()`. Standard scene video, frame, and clipboard exports include
active PiPs automatically without interaction grips.

::: pupil_labs.neon_player.overlays.Overlay
    options:
        inherited_members: false

::: pupil_labs.neon_player.overlays.OverlayFrame
    options:
        inherited_members: false

::: pupil_labs.neon_player.ui.overlays.OverlayPresenter
    options:
        inherited_members: false
