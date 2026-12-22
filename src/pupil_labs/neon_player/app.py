import argparse
import importlib.util
import json
import logging
import os
import sys
import time
import typing as T
import warnings
from pathlib import Path

import numpy as np
from pandas.errors import ChainedAssignmentError  # type: ignore[attr-defined]
from pupil_labs.neon_recording.sample import match_ts
from PySide6.QtCore import QRectF, QTimer, Signal
from PySide6.QtGui import QAction, QIcon, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QMenu,
    QSystemTrayIcon,
)
from qt_property_widgets.utilities import ComplexEncoder, create_action_object

from pupil_labs import neon_player
from pupil_labs import neon_recording as nr
from pupil_labs.neon_player import Plugin, is_frozen
from pupil_labs.neon_player.history import RecordingHistory
from pupil_labs.neon_player.ipc_logger import IPCLogger
from pupil_labs.neon_player.job_manager import JobManager
from pupil_labs.neon_player.managers.update import UpdateManager, app_version
from pupil_labs.neon_player.plugin_management import (
    check_dependencies_for_plugin,
    check_dependency_constraints,
    install_dependencies,
    install_path_extension_hook,
)
from pupil_labs.neon_player.plugins import (
    audio,  # noqa: F401
    blinks,  # noqa: F401
    events,  # noqa: F401
    export_all,  # noqa: F401
    eye_overlay,  # noqa: F401
    eyestate,  # noqa: F401
    fixations,  # noqa: F401
    gaze,  # noqa: F401
    imu,  # noqa: F401
    scene_renderer,  # noqa: F401
    surface_tracking,  # noqa: F401
    video_exporter,  # noqa: F401
    xdf,  # noqa: F401
)
from pupil_labs.neon_player.settings import (
    GeneralSettings,
    RecordingSettings,
    load_recording_settings,
)
from pupil_labs.neon_player.ui.main_window import MainWindow
from pupil_labs.neon_player.ui.plugin_installation_dialog import (
    DependencyInstallationDialog,
)
from pupil_labs.neon_player.utilities import SlotDebouncer, clone_menu

if sys.platform == "darwin":
    from AppKit import NSApplication, NSApplicationActivationPolicyAccessory

logger = logging.getLogger(__name__)


class NeonPlayerApp(QApplication):
    """Main Neon Player application."""

    export_window_changed: Signal = Signal()
    """Emitted when the export window changes.

    Use `get_export_window()` to retrieve the start and end timestamps
    of the export window in nanoseconds."""

    playback_state_changed: Signal = Signal(bool)
    """Emitted when the playback state changes.

    Signal parameter is ``True`` if the app is currently playing
    back a recording, and ``False`` otherwise."""

    position_changed: Signal = Signal(object)
    """Emitted when the current timestamp changes.

    Signal parameter contains the current timestamp in nanoseconds."""

    seeked: Signal = Signal(object)
    """Emitted after a seek to a timestamp.

    Signal parameter contains the current timestamp in nanoseconds."""

    speed_changed: Signal = Signal(float)
    """Emitted when playback speed changes.

    Signal parameter contains the current playback speed as a multiplier."""

    recording_loaded: Signal = Signal(object)
    """Emitted after a Neon recording is opened.

    Signal parameter contains the newly opened Neon recording."""

    recording_unloaded: Signal = Signal()
    """Emitted after the currently opened recording is closed."""

    def __init__(self, argv: list[str]) -> None:
        self._initializing = True
        super().__init__(argv)

        self.setApplicationName("Neon Player")
        self.setApplicationVersion(str(app_version()))
        self.setWindowIcon(QIcon(str(neon_player.asset_path("neon-player.svg"))))
        self.setStyle("Fusion")

        self.tray_icon = QSystemTrayIcon()
        self.tray_icon.setIcon(self.windowIcon())
        self.tray_icon.setToolTip("Neon Player")

        self.plugins_by_class: dict[str, Plugin] = {}
        self.plugins: list[Plugin] = []
        self.recording: nr.NeonRecording | None = None
        """Currently opened Neon recording, if any."""
        self.playback_start_anchor: int = 0
        self.current_ts = 0
        """Current timestamp in nanoseconds."""
        self.playback_speed_options: list[float] = [
            -4.0,
            -2.0,
            -1.0,
            -0.5,
            -0.25,
            -0.125,
            0.125,
            0.25,
            0.5,
            1.0,
            2.0,
            4.0,
        ]
        self.playback_speed: float = 1.0
        """Playback speed as a multiplier; negative values play backward."""

        self.settings = GeneralSettings()
        self.loading_recording = False
        self.recording_settings: RecordingSettings | None = None
        self.recording_history = RecordingHistory()

        self.refresh_timer = QTimer(self)
        self.refresh_timer.setInterval(int(1000 / 30))
        self.refresh_timer.timeout.connect(self.poll)

        self.job_manager = JobManager()

        parser = argparse.ArgumentParser()
        parser.add_argument("recording", nargs="?", default=None, help="")
        parser.add_argument("--progress-ipc-name", type=str, default=None)
        parser.add_argument(
            "--job",
            nargs="+",
            default=None,
        )

        self.args = parser.parse_args()

        self.progress_ipc_name = self.args.progress_ipc_name

        self.main_window = MainWindow()

        self.ipc_logger = IPCLogger()
        logger.info(
            f"{self.applicationName()} v{self.applicationVersion()} starting up"
        )
        self._setup_frozen()

        if self.args.job and self.args.job[0] == "install_packages":
            packages = self.args.job[1:]
            self.job_manager.work_job(install_dependencies(packages))
            QTimer.singleShot(0, self.quit)
            return

        # Iterate through all modules within plugins and register them
        plugin_search_path = Path.home() / "Pupil Labs" / "Neon Player" / "plugins"
        if plugin_search_path.exists():
            self.find_plugins(plugin_search_path)

        try:
            self.settings = self.load_global_settings()
        except FileNotFoundError:
            logger.warning("Settings file not found")
        except Exception:
            logger.exception("Failed to load settings")

        try:
            self.recording_history = RecordingHistory.from_dict(
                self.load_recording_history()
            )
        except FileNotFoundError:
            logger.warning("Recording history file not found")
        except Exception:
            logger.exception("Failed to load recording history")
        self.recording_history.changed.connect(self.save_history)

        if not self.headless:
            self.update_manager = UpdateManager(parent=self)
            self._initialize_updates()

        if self.args.job and self.args.recording:
            self.load(Path(self.args.recording))
        elif self.args.recording:
            QTimer.singleShot(1, lambda: self.load(Path(self.args.recording)))
        else:
            self._initializing = False
            os.chdir(Path.home())

        self.aboutToQuit.connect(self.on_quit)

    def _initialize_updates(self) -> None:
        self.update_manager.update_available.connect(
            self.main_window.on_update_available
        )
        self.update_manager.notes_available.connect(self.main_window.show_release_notes)
        self.update_manager.load_release_notes()

        if not self.settings.check_for_updates:
            return

        self.update_manager.check_unread_release_notes(
            self.settings.last_read_release_notes_version
        )
        QTimer.singleShot(0, self.update_manager.check_for_updates)

    def run_jobs(self, job: list[str]) -> None:
        plugin_name, action_name = job[0].split(".")
        job_args = job[1:]

        for plugin in self.plugins:
            if plugin.__class__.__name__ == plugin_name:
                # use an action object to provide type conversion for arguments
                if action_name not in plugin._action_objects:
                    action_obj = create_action_object(
                        getattr(plugin, action_name), plugin
                    )
                else:
                    action_obj = plugin._action_objects[action_name]

                keys = list(action_obj.args.keys())
                if len(keys) > 0 and keys[0] == "self":
                    keys = keys[1:]

                args = dict(zip(keys, job_args, strict=False))
                action_obj.__setstate__(args)
                self.job_manager.work_job(action_obj())  # type: ignore[arg-type, func-returns-value]  # ActionObject omits the wrapped return value.

                break
        else:
            logger.error(f"Could not find plugin action method: {job[0]}")

        self.quit()

    def load_global_settings(self) -> GeneralSettings:
        settings_path = Path.home() / "Pupil Labs" / "Neon Player" / "settings.json"
        logger.info(f"Loading settings from {settings_path}")
        data: object = json.loads(settings_path.read_text())
        if not isinstance(data, dict) or not all(isinstance(k, str) for k in data):
            raise ValueError("Global settings must be a JSON object")
        settings: object = GeneralSettings.from_dict(data)
        if not isinstance(settings, GeneralSettings):
            raise TypeError("Unexpected global settings class")
        return settings

    def load_recording_history(self) -> dict[str, dict[str, str]]:
        history_path = Path.home() / "Pupil Labs" / "Neon Player" / "history.json"
        logger.info(f"Loading recording history from {history_path}")
        data: object = json.loads(history_path.read_text())
        if not isinstance(data, dict):
            raise TypeError("Recording history must be a JSON object")
        history: dict[str, dict[str, str]] = {}
        for path, metadata in data.items():
            if not isinstance(path, str) or not isinstance(metadata, dict):
                raise TypeError("Invalid recording history entry")
            entry: dict[str, str] = {}
            for key, value in metadata.items():
                if not isinstance(key, str) or not isinstance(value, str):
                    raise TypeError("Invalid recording metadata")
                entry[key] = value
            history[path] = entry
        return history

    def save_settings(self, force: bool = False) -> None:
        if self._initializing and not force:
            return

        try:
            settings_path = Path.home() / "Pupil Labs" / "Neon Player" / "settings.json"
            settings_path.parent.mkdir(parents=True, exist_ok=True)
            data = self.settings.to_dict()
            with settings_path.open("w") as f:
                json.dump(data, f, cls=ComplexEncoder)

            recording = self.recording
            recording_settings = self.recording_settings
            if recording is not None and recording_settings is not None:
                recording_settings_path = (
                    recording._rec_dir / ".neon_player" / "settings.json"
                )
                recording_settings_path.parent.mkdir(parents=True, exist_ok=True)
                data = recording_settings.to_dict()
                with recording_settings_path.open("w") as f:
                    json.dump(data, f, cls=ComplexEncoder)

            logger.info("Settings saved")
        except Exception:
            logger.exception("Failed to save settings")
            raise

    def save_history(self) -> None:
        try:
            history_path = Path.home() / "Pupil Labs" / "Neon Player" / "history.json"
            history_path.parent.mkdir(parents=True, exist_ok=True)
            data = self.recording_history.recent_recordings
            with history_path.open("w") as f:
                json.dump(data, f, cls=ComplexEncoder)

            logger.info("History saved")
        except Exception:
            logger.exception("Failed to save history")

    def _install_dependencies(
        self, dependencies: list[str], plugin_name: str | None = None
    ) -> None:
        if not dependencies:
            return

        if self.headless:
            installation_job = install_dependencies(dependencies)
            self.job_manager.run_in_foreground(installation_job)
            return

        if plugin_name:
            title = "Neon Player - Plugin Requirements"
            base_message = (
                f"The <b>{plugin_name}</b> plugin file requires the following "
                f"{len(dependencies)} package(s) to be installed."
            )
        else:
            title = "Neon Player - Dependency Compatibility"
            base_message = (
                "Plugin dependencies listed below need to be updated to ensure "
                "their compatibility with the current version of Neon Player."
            )

        dialog = DependencyInstallationDialog(
            dependencies, title, base_message, parent=self.main_window
        )
        dialog.exec()

    def find_plugins(self, path: Path) -> None:
        sys.path.append(str(path))
        site_packages_path = str(path / "site-packages")
        sys.path.append(site_packages_path)

        # NOTE: Nuitka strips submodules of NP dependencies when compiling the
        # standalone app, which leads to errors when plugins rely on the missing
        # submodules. To counteract that, we extend submodule search locations
        # to include the site-packages folder, allowing missing submodules to be
        # loaded from source code. To ensure compatibility between site-packages
        # and compiled modules, exact constraints are generated during build,
        # validated below, and used when installing plugin dependencies.
        if is_frozen():
            outdated_dependencies = check_dependency_constraints(site_packages_path)
            self._install_dependencies(outdated_dependencies)
            install_path_extension_hook(site_packages_path)

        logger.info(f"Searching for plugins in {path}")
        for d in path.iterdir():
            if d.is_file() and d.suffix != ".py":
                continue

            if d.name in ["__pycache__", "site-packages"]:
                continue

            try:
                if d.is_dir():
                    spec = importlib.util.spec_from_file_location(
                        d.stem, d / "__init__.py"
                    )
                else:
                    spec = importlib.util.spec_from_file_location(d.stem, d)

                if spec is None:
                    continue

                missing_dependencies = check_dependencies_for_plugin(d)
                self._install_dependencies(missing_dependencies, d.name)

                logger.info(f"Importing plugin module {d}")

                module = importlib.util.module_from_spec(spec)
                sys.modules[d.stem] = module
                if spec.loader:
                    spec.loader.exec_module(module)

            except Exception:
                logger.exception(f"Failed to import plugin module {d}")

    def toggle_plugin(
        self,
        kls: type[Plugin] | str,
        enabled: bool,
        state: dict[str, T.Any] | None = None,
    ) -> None:
        if isinstance(kls, str):
            try:
                kls = Plugin.get_class_by_name(kls)
            except ValueError:
                if enabled:
                    logger.warning(f"Couldn't enable plugin class: {kls}")
                return

        currently_enabled = kls.__name__ in self.plugins_by_class

        if enabled and not currently_enabled:
            logger.info(f"Enabling plugin: {kls.__name__}")
            try:
                if state is None:
                    settings = self.recording_settings
                    state = (
                        settings.plugin_states.get(kls.__name__, {})
                        if settings is not None
                        else {}
                    )

                loaded_plugin: object = kls.from_dict(state)
                if not isinstance(loaded_plugin, Plugin):
                    raise TypeError("Unexpected plugin class")
                plugin = loaded_plugin

                self.plugins_by_class[kls.__name__] = plugin
                self.main_window.settings_panel.add_plugin_settings(plugin)

                plugin.changed.connect(self.main_window.video_widget.update)
                SlotDebouncer.debounce(plugin.changed, self.save_settings)

                if self.recording:
                    plugin.on_recording_loaded(self.recording)
            except Exception:
                logger.exception(f"Failed to enable plugin {kls}")
                return

        elif not enabled and currently_enabled:
            plugin = self.plugins_by_class[kls.__name__]

            plugin.on_disabled()
            plugin.deleteLater()
            del self.plugins_by_class[kls.__name__]
            self.main_window.settings_panel.remove_plugin_settings(kls.__name__)

            logger.info(f"Disabled plugin: {kls.__name__}")

        self.plugins = list(self.plugins_by_class.values())
        self.plugins.sort(key=lambda p: p.render_layer)

        self.main_window.video_widget.update()

    def run(self) -> int:
        if not self.headless:
            self.main_window.show()
            self.tray_icon.show()
            menu = self.main_window.get_menu("File", auto_create=False)
            if not isinstance(menu, QMenu):
                raise RuntimeError("File menu is unavailable")
            context_menu = clone_menu(menu)
            self.tray_icon.setContextMenu(context_menu)

        else:
            if sys.platform == "darwin":
                # hide dock icon for background jobs
                NSApplication.sharedApplication().setActivationPolicy_(
                    NSApplicationActivationPolicyAccessory
                )

        return self.exec()

    def show_notification(
        self,
        title: str,
        message: str,
        icon: QSystemTrayIcon.MessageIcon
        | QIcon = QSystemTrayIcon.MessageIcon.Information,
        duration: int = 10000,
    ) -> None:
        """Show a system notification.

        Args:
            title: Short notification heading.
            message: Notification text.
            icon: Icon to show with the notification.
            duration: How long to show it, in milliseconds.
        """
        self.tray_icon.showMessage(title, message, icon, duration)

    @property
    def headless(self) -> bool:
        """Report whether the application is running a background or command-line
        job.
        """
        return self.args.job is not None

    def on_quit(self) -> None:
        self.unload()
        if not self.headless:
            self.update_manager.close()

    def unload(self) -> None:
        self.set_playback_state(False)
        self.save_settings(force=True)
        class_names = list(self.plugins_by_class.keys())

        timeline = self.main_window.timeline
        timeline.disable_plot_sorting()
        for plugin_class_name in class_names:
            self.toggle_plugin(plugin_class_name, False)
        timeline.enable_plot_sorting()

        if self.recording is not None:
            self.recording.close()
        self.recording = None
        self.recording_settings = None
        self.recording_unloaded.emit()

    def load(self, path: Path) -> None:
        """Load a recording from the given path."""
        self.loading_recording = True
        self._initializing = True
        self.unload()
        logger.info(f"Opening recording at path: {path}")
        self.recording = nr.load(path)
        self.recording_history.add_recording(path, self.recording)

        os.chdir(path)
        self.playback_start_anchor = 0

        self.main_window.on_recording_loaded(self.recording)

        settings_path = path / ".neon_player" / "settings.json"
        self.recording_settings = load_recording_settings(settings_path, self.recording)
        self.recording_settings.export_window_changed.connect(
            self.export_window_changed.emit
        )
        logger.info("Recording settings loaded")

        if self.settings.skip_gray_frames_on_load:
            self.seek_to(self.recording.scene[0].time)
        else:
            self.seek_to(self.recording.start_time)

        recording = self.recording
        QTimer.singleShot(0, lambda: self._initialize_recording(recording))
        self.recording_settings.plugins_changed.connect(self.toggle_plugins_by_settings)
        SlotDebouncer.debounce(self.settings.changed, self.save_settings)
        SlotDebouncer.debounce(self.recording_settings.changed, self.save_settings)

    def _initialize_recording(self, recording: nr.NeonRecording) -> None:
        if self.recording is not recording:
            return
        self.toggle_plugins_by_settings()
        self.on_recording_load_complete()
        if self.args.job:
            logger.info("Running jobs")
            self.run_jobs(self.args.job)

    def on_recording_load_complete(self) -> None:
        recording = self.recording
        assert recording is not None, (
            "Recording must be loaded before completing recording load"
        )
        self.loading_recording = False
        self.recording_loaded.emit(recording)
        logger.info(f"Loaded `{recording._rec_dir}`")

    def toggle_plugins_by_settings(self) -> None:
        settings = self.recording_settings
        assert settings is not None, (
            "Recording settings must be loaded before toggling plugins"
        )
        timeline = self.main_window.timeline
        timeline.disable_plot_sorting()

        for cls_name, enabled in settings.enabled_plugins.items():
            state = settings.plugin_states.get(cls_name, {})
            self.toggle_plugin(cls_name, enabled, state)

        timeline.enable_plot_sorting()
        self._initializing = False

    def get_action(self, action_path: str) -> QAction:
        return self.main_window.get_action(action_path)

    def toggle_play(self) -> None:
        if self.recording is None:
            return

        if self.current_ts >= self.recording.stop_time:
            self.current_ts = self.recording.start_time

        if self.refresh_timer.isActive():
            self.refresh_timer.stop()

        else:
            self._reset_start_anchor()
            self.refresh_timer.start()

        self.playback_state_changed.emit(self.refresh_timer.isActive())

    def set_playback_speed(self, speed: float) -> None:
        """Set the playback rate; negative values play the recording backward.

        Args:
            speed: The desired playback speed."""
        self.playback_speed = speed
        self._reset_start_anchor()
        self.speed_changed.emit(speed)

    def switch_playback_speed(self, by: int) -> None:
        current_idx = self.playback_speed_options.index(self.playback_speed)
        new_idx = current_idx + by
        if new_idx < 0 or new_idx >= len(self.playback_speed_options):
            return

        new_speed = self.playback_speed_options[new_idx]
        self.set_playback_speed(new_speed)

    def _reset_start_anchor(self) -> None:
        recording = self.recording
        assert recording is not None, (
            "Recording must be loaded before resetting the start anchor"
        )
        if self.playback_speed == 0:
            return

        now = time.time_ns()
        elapsed_time = round(
            (self.current_ts - recording.start_time) / self.playback_speed
        )
        self.playback_start_anchor = now - elapsed_time

    def set_playback_state(self, playing: bool) -> None:
        """Start or pause playback.

        Args:
            playing: Whether the app should be playing back the recording.
        """
        if self.is_playing != playing:
            self.toggle_play()

    def poll(self) -> None:
        if self.recording is None:
            return

        if self.playback_speed == 0:
            return

        now = time.time_ns()
        elapsed_time = (now - self.playback_start_anchor) * self.playback_speed
        target_ts = int(elapsed_time + self.recording.start_time)

        if self.recording.start_time <= target_ts <= self.recording.stop_time:
            self.current_ts = target_ts
            self.main_window.set_time_in_recording(self.current_ts)

        else:
            self.current_ts = min(
                max(target_ts, self.recording.start_time), self.recording.stop_time
            )
            self.main_window.set_time_in_recording(self.current_ts)

            self.refresh_timer.stop()
            self.playback_state_changed.emit(self.refresh_timer.isActive())

        self.position_changed.emit(self.current_ts)

    def seek_to(self, ts: int) -> None:
        """Move the playhead to a timestamp.

        Args:
            ts: Timestamp in nanoseconds. The provided value is clamped to the
                boundaries (start/stop time) of the opened recording.
        """
        if self.recording is None:
            return

        restart_playback = self.is_playing
        if restart_playback:
            self.set_playback_state(False)

        ts = min(max(int(ts), self.recording.start_time), self.recording.stop_time)

        now = time.time_ns()
        self.current_ts = ts
        self.playback_start_anchor = now - (ts - self.recording.start_time)
        self.main_window.set_time_in_recording(ts)

        self.position_changed.emit(self.current_ts)
        self.seeked.emit(self.current_ts)

        if restart_playback:
            QTimer.singleShot(5, lambda: self.set_playback_state(True))

    def seek_by(self, ns: int) -> None:
        self.seek_to(self.current_ts + ns)

    def seek_by_frame(self, frame_delta: int) -> None:
        if self.recording is None:
            return

        scene_idx = self.get_scene_idx_for_time()
        scene_idx = max(0, min(scene_idx + frame_delta, len(self.recording.scene) - 1))
        self.seek_to(self.recording.scene[scene_idx].time)

    def get_scene_idx_for_time(
        self,
        t: int = -1,
        method: T.Literal["nearest", "backward", "forward"] = "backward",
        tolerance: int | None = None,
    ) -> int:
        recording = self.recording
        if recording is None:
            return -1

        if t < 0:
            t = self.current_ts

        scene_idx = match_ts([t], recording.scene.time, method, tolerance)[0]  # type: ignore[arg-type]  # Neon Recording mistypes its timestamp arrays.
        return -1 if np.isnan(scene_idx) else int(scene_idx)

    def render_to(
        self, painter: QPainter, ts: int | None = None, *, include_overlays: bool = True
    ) -> None:
        if ts is None:
            ts = self.current_ts

        brush = painter.brush()
        pen = painter.pen()
        font = painter.font()
        painter.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )

        for plugin in self.plugins:
            plugin.render(painter, ts)
            painter.setBrush(brush)
            painter.setPen(pen)
            painter.setFont(font)
            painter.setOpacity(1.0)

        if include_overlays and self.recording is not None:
            from pupil_labs.neon_player.overlays import render_overlays  # noqa: PLC0415

            render_overlays(
                painter,
                (item for plugin in self.plugins for item in plugin.get_overlays()),
                QRectF(
                    0,
                    0,
                    self.recording.scene.width or 0,
                    self.recording.scene.height or 0,
                ),
                ts,
            )

    def export_all(self, export_path: Path) -> None:
        timestamp_str = time.strftime("%Y-%m-%d_%H-%M-%S")
        export_path /= f"{timestamp_str}_export"
        export_path.mkdir(parents=True, exist_ok=True)

        for plugin in self.plugins:
            if hasattr(plugin, "export"):
                try:
                    plugin.export(Path(export_path))
                except Exception:
                    logger.exception(f"Exception while exporting plugin {plugin}")

    @property
    def is_playing(self) -> bool:
        """Report whether playback is currently running."""
        return self.refresh_timer.isActive()

    def get_export_window(self) -> tuple[int, int]:
        """Get the start and end timestamps of the current export window.

        Returns:
            The ``(start, end)`` timestamp pair (in nanoseconds).
        """
        settings = self.recording_settings
        if self.recording is None or settings is None:
            raise RuntimeError(
                "Recording and recording settings must be loaded before "
                "getting the export window"
            )

        return settings.export_window

    def set_export_window(self, export_window: tuple[int, int]) -> None:
        """Set the export window.

        Args:
            export_window: ``(start, end)`` timestamps in nanoseconds.

        Raises:
            ValueError: If the value is not a two-item tuple.
        """
        settings = self.recording_settings
        if self.recording is None or settings is None:
            raise RuntimeError(
                "Recording and recording settings must be loaded before "
                "setting the export window"
            )

        if not isinstance(export_window, tuple) or len(export_window) != 2:
            raise ValueError(
                "Export window must be a tuple with two integer timestamps (start, end)"
            )

        if export_window[0] > export_window[1]:
            raise ValueError("Export window start cannot follow its end")

        settings.export_window = export_window
        self.main_window.timeline.set_export_window(export_window)

    def update_read_release_notes(self) -> None:
        self.settings.last_read_release_notes_version = self.applicationVersion()

    def _setup_frozen(self) -> None:
        if not is_frozen():
            return

        # NOTE: this is temporary fix for spurious ChainedAssignmentError warnings
        # that appear only in the standalone app generated by Nuitka 2.7.16. When
        # running from source, built-in plugins don't produce such warnings. Newer
        # versions of Nuitka (>4.0) might fix this issue, but the app generated using
        # Nuitka 4.3 segfaults on MacOS, requiring further investigation.
        logger.debug("Disabling pandas.ChainedAssignmentError warnings")
        warnings.simplefilter("ignore", ChainedAssignmentError)
