from PySide6.QtCore import SIGNAL

from pupil_labs.neon_player.plugins.surface_tracking import SurfaceTrackingPlugin
from pupil_labs.neon_player.plugins.surface_tracking.tracked_surface import (
    TrackedSurface,
)
from pupil_labs.neon_player.plugins.surface_tracking.ui import SurfaceViewWidget
from tests.conftest import MockNeonPlayerApp


def test_surface_view_listens_to_plugins_toggled(
    editable_surface: tuple[SurfaceTrackingPlugin, TrackedSurface],
    qapp: MockNeonPlayerApp,
) -> None:
    _, surface = editable_surface
    plugins_toggled = SIGNAL("plugins_toggled()")
    receivers_before = qapp.receivers(plugins_toggled)

    widget = SurfaceViewWidget(surface)

    assert qapp.receivers(plugins_toggled) == receivers_before + 1
    widget.deleteLater()
