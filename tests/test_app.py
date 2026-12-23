import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pupil_labs.neon_recording import NeonRecording
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from qt_property_widgets.utilities import create_action_object

from pupil_labs import neon_player
from pupil_labs.neon_player import Plugin, action
from pupil_labs.neon_player import app as app_module
from pupil_labs.neon_player.app import NeonPlayerApp
from pupil_labs.neon_player.job_manager import JobManager
from pupil_labs.neon_player.plugins.blinks import BlinksPlugin
from pupil_labs.neon_player.settings import GeneralSettings, RecordingSettings
from tests.mocks import mock_scene_timeseries


@pytest.mark.parametrize("plugin_name", [None, "example.py"])
def test_install_dependencies__interactive(
    monkeypatch: pytest.MonkeyPatch, plugin_name: str | None
) -> None:
    app = SimpleNamespace(headless=False, main_window=Mock())
    dialog = Mock()
    monkeypatch.setattr(app_module, "DependencyInstallationDialog", dialog)

    NeonPlayerApp._install_dependencies(app, ["example==2.0"], plugin_name)

    dialog.assert_called_once()
    dependencies, title, message = dialog.call_args.args
    assert dependencies == ["example==2.0"]
    if plugin_name is None:
        assert title == "Neon Player - Dependency Compatibility"
        assert "compatibility with the current version of Neon Player" in message
    else:
        assert title == "Neon Player - Plugin Requirements"
        assert "<b>example.py</b> plugin file requires" in message
        assert "1 package(s)" in message
    dialog.return_value.exec.assert_called_once_with()


def test_install_dependencies__headless(monkeypatch: pytest.MonkeyPatch) -> None:
    app = SimpleNamespace(headless=True, job_manager=Mock())
    installer = Mock()
    dialog = Mock()
    monkeypatch.setattr(app_module, "install_dependencies", installer)
    monkeypatch.setattr(app_module, "DependencyInstallationDialog", dialog)

    NeonPlayerApp._install_dependencies(app, ["example==2.0"])

    installer.assert_called_once_with(["example==2.0"])
    app.job_manager.run_in_foreground.assert_called_once_with(installer.return_value)
    dialog.assert_not_called()


@pytest.mark.parametrize("headless", [False, True])
def test_install_dependencies__empty(
    monkeypatch: pytest.MonkeyPatch, headless: bool
) -> None:
    app = SimpleNamespace(headless=headless, job_manager=Mock())
    installer = Mock()
    dialog = Mock()
    monkeypatch.setattr(app_module, "install_dependencies", installer)
    monkeypatch.setattr(app_module, "DependencyInstallationDialog", dialog)

    NeonPlayerApp._install_dependencies(app, [])

    installer.assert_not_called()
    dialog.assert_not_called()
    app.job_manager.run_in_foreground.assert_not_called()


def test_optional_application_before_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(NeonPlayerApp, "instance", staticmethod(lambda: None))
    assert neon_player.instance(required=False) is None
    with pytest.raises(RuntimeError, match="not initialized"):
        Plugin.get_instance_by_name("missing")
    with pytest.raises(RuntimeError, match="not initialized"):
        neon_player.instance()
    plugin = Plugin()
    with pytest.raises(RuntimeError, match="not initialized"):
        _ = plugin.recording
    with pytest.raises(RuntimeError, match="not initialized"):
        _ = plugin.headless


def test_optional_application_rejects_other_qt_application(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(NeonPlayerApp, "instance", staticmethod(object))
    with pytest.raises(RuntimeError, match="not initialized"):
        neon_player.instance()


def test_initialized_application_and_plugin_lookup(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert neon_player.instance() is qapp
    plugin = Plugin()
    monkeypatch.setattr(qapp, "plugins_by_class", {"Plugin": plugin})
    assert Plugin.get_instance_by_name("Plugin") is plugin
    assert Plugin.get_instance_by_name("missing") is None


def test_action_binding_and_property_framework_introspection() -> None:
    class Actions:
        @action
        def scale(self, value: int = 3) -> int:
            return value * 2

    instance = Actions()
    assert instance.scale(4) == 8
    action_object = create_action_object(Actions._actions["scale"], instance)
    assert action_object.args == {"value": 3}
    assert action_object() == 6
    action_object.__setstate__({"value": "5"})
    assert action_object() == 10


def test_no_recording_controls(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qapp, "recording", None)
    monkeypatch.setattr(qapp, "recording_settings", None)
    monkeypatch.setattr(qapp, "playback_speed", 1.0, raising=False)
    plugin = Plugin()
    assert plugin.recording is None
    assert plugin.headless == qapp.headless
    assert plugin.get_cache_path() is None
    assert plugin.load_cached_json("missing.json") is None
    plugin.save_cached_json("unused.json", {})
    with pytest.raises(RuntimeError, match="loaded recording"):
        plugin.require_recording()
    with pytest.raises(AssertionError, match="Recording must be loaded"):
        qapp._reset_start_anchor()
    assert qapp.get_scene_idx_for_time(123) == -1
    with pytest.raises(
        RuntimeError, match="Recording and recording settings must be loaded"
    ):
        qapp.get_export_window()
    with pytest.raises(
        RuntimeError, match="Recording and recording settings must be loaded"
    ):
        qapp.set_export_window((123, 456))
    with pytest.raises(RuntimeError, match="Not starting background job"):
        JobManager().run_background_action("test", "Plugin.export")


def test_get_scene_idx_for_time(
    qapp: QApplication,
    mock_neon_recording: Callable[..., NeonRecording],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording = mock_neon_recording(scene=mock_scene_timeseries([10, 20, 30]))
    monkeypatch.setattr(qapp, "recording", recording)

    assert qapp.get_scene_idx_for_time(5) == -1
    assert qapp.get_scene_idx_for_time(25) == 1
    assert qapp.get_scene_idx_for_time(26, "forward") == 2
    assert qapp.get_scene_idx_for_time(26, "nearest") == 2
    assert qapp.get_scene_idx_for_time(26, "nearest", tolerance=3) == -1


def test_unload_clears_recording_settings(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = Mock()
    monkeypatch.setattr(qapp, "recording", recording)
    monkeypatch.setattr(qapp, "recording_settings", RecordingSettings())
    monkeypatch.setattr(qapp, "plugins_by_class", {})
    monkeypatch.setattr(qapp, "save_settings", Mock())
    monkeypatch.setattr(qapp, "set_playback_state", Mock())
    monkeypatch.setattr(
        qapp, "main_window", SimpleNamespace(timeline=Mock()), raising=False
    )
    qapp.unload()
    recording.close.assert_called_once()
    assert qapp.recording is None
    assert qapp.recording_settings is None
    with pytest.raises(
        RuntimeError, match="Recording and recording settings must be loaded"
    ):
        qapp.get_export_window()


def test_quit_without_recording_saves_pending_global_settings(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path))
    monkeypatch.setattr(qapp, "recording", None)
    monkeypatch.setattr(qapp, "recording_settings", None)
    monkeypatch.setattr(qapp, "plugins_by_class", {})
    monkeypatch.setattr(qapp, "_initializing", False, raising=False)
    monkeypatch.setattr(qapp, "set_playback_state", Mock())
    monkeypatch.setattr(
        qapp, "main_window", SimpleNamespace(timeline=Mock()), raising=False
    )
    settings = GeneralSettings()
    monkeypatch.setattr(qapp, "settings", settings)
    settings.show_fps = not settings.show_fps

    qapp.on_quit()

    settings_path = tmp_path / "Pupil Labs" / "Neon Player" / "settings.json"
    assert json.loads(settings_path.read_text())["show_fps"] == settings.show_fps


@pytest.mark.parametrize("window", [(123, 456), (123, 123)])
def test_app_set_export_window_preserves_timestamps(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, window: tuple[int, int]
) -> None:
    settings = RecordingSettings()
    monkeypatch.setattr(qapp, "recording", Mock())
    monkeypatch.setattr(qapp, "recording_settings", settings)
    timeline = Mock()
    monkeypatch.setattr(
        qapp, "main_window", SimpleNamespace(timeline=timeline), raising=False
    )
    qapp.set_export_window(window)
    assert qapp.recording_settings.export_window == window
    assert qapp.get_export_window() == window
    timeline.set_export_window.assert_called_once_with(window)


def test_app_set_export_window_invalid(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = (123, 456)
    settings = RecordingSettings()
    settings.export_window = window
    monkeypatch.setattr(qapp, "recording", Mock())
    monkeypatch.setattr(qapp, "recording_settings", settings)

    with pytest.raises(ValueError, match="cannot follow"):
        qapp.set_export_window((456, 123))
    assert qapp.get_export_window() == window


def test_load_switch_and_delayed_callbacks_after_unload(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recordings = [
        Mock(start_time=100, stop_time=200),
        Mock(start_time=300, stop_time=400),
    ]
    settings = [RecordingSettings(), RecordingSettings()]
    settings[0].export_window = (100, 200)
    settings[1].export_window = (300, 400)
    loader = Mock(side_effect=recordings)
    monkeypatch.setattr(app_module.nr, "load", loader)
    monkeypatch.setattr(
        app_module, "load_recording_settings", Mock(side_effect=settings)
    )
    monkeypatch.setattr(app_module.os, "chdir", Mock())
    schedule = Mock()
    monkeypatch.setattr(QTimer, "singleShot", schedule)
    monkeypatch.setattr(qapp, "save_settings", Mock())
    monkeypatch.setattr(qapp, "set_playback_state", Mock())
    monkeypatch.setattr(qapp, "seek_to", Mock())
    monkeypatch.setattr(qapp, "recording_history", Mock(), raising=False)
    general = GeneralSettings()
    general.skip_gray_frames_on_load = False
    monkeypatch.setattr(qapp, "settings", general)
    monkeypatch.setattr(qapp, "recording", None)
    monkeypatch.setattr(qapp, "recording_settings", None)
    monkeypatch.setattr(qapp, "plugins_by_class", {})
    monkeypatch.setattr(qapp, "loading_recording", False, raising=False)
    monkeypatch.setattr(qapp, "_initializing", False, raising=False)
    monkeypatch.setattr(qapp, "playback_start_anchor", 0, raising=False)
    monkeypatch.setattr(qapp, "main_window", Mock(), raising=False)
    qapp.load(tmp_path)
    assert qapp.recording is recordings[0]
    assert qapp.get_export_window() == (100, 200)
    qapp.load(tmp_path)
    recordings[0].close.assert_called_once()
    assert qapp.recording is recordings[1]
    assert qapp.get_export_window() == (300, 400)
    qapp.unload()
    recordings[1].close.assert_called_once()
    for scheduled in schedule.call_args_list:
        scheduled.args[1]()
    with pytest.raises(AssertionError, match="Recording must be loaded"):
        qapp.on_recording_load_complete()
    with pytest.raises(AssertionError, match="Recording settings must be loaded"):
        qapp.toggle_plugins_by_settings()
    assert qapp.recording_settings is None


def test_background_job_runs_after_recording_loaded(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = Mock()
    monkeypatch.setattr(qapp, "recording", recording)
    monkeypatch.setattr(qapp, "recording_settings", RecordingSettings())
    monkeypatch.setattr(qapp, "loading_recording", True, raising=False)
    monkeypatch.setattr(qapp, "_initializing", True, raising=False)
    monkeypatch.setattr(qapp, "main_window", Mock(), raising=False)
    monkeypatch.setattr(qapp, "args", SimpleNamespace(job=["FaceDetection.bg_detect"]))
    seen = []

    def run_jobs(_jobs: list[str]) -> None:
        seen.append(qapp.loading_recording)
        qapp.recording = None

    monkeypatch.setattr(qapp, "run_jobs", run_jobs)
    qapp._initialize_recording(recording)
    assert seen == [False]


def test_global_cache_without_recording(
    tmp_path: Path, qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path))
    monkeypatch.setattr(qapp, "recording", None)

    class ExamplePlugin(Plugin):
        pass

    path = ExamplePlugin().get_global_cache_path()
    assert path == tmp_path / "Pupil Labs" / "Neon Player" / "cache" / "ExamplePlugin"
    assert not path.exists()


def test_toggle_plugin_emits_plugins_toggled_after_plugins_change(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(qapp, NeonPlayerApp)
    monkeypatch.setattr(qapp, "recording", None)
    monkeypatch.setattr(qapp, "recording_settings", None)
    monkeypatch.setattr(qapp, "plugins_by_class", {})
    monkeypatch.setattr(qapp, "main_window", Mock(), raising=False)
    seen: list[bool] = []
    qapp.plugins_toggled.connect(
        lambda: seen.append("BlinksPlugin" in qapp.plugins_by_class)
    )

    qapp.toggle_plugin(BlinksPlugin, True)
    qapp.toggle_plugin(BlinksPlugin, False)

    assert seen == [True, False]
