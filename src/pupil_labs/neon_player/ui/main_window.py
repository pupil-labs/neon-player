import logging
import typing
import webbrowser
from collections.abc import Mapping
from pathlib import Path

from pupil_labs.neon_recording import NeonRecording
from PySide6.QtCore import (
    QEvent,
    QKeyCombination,
    QPoint,
    Qt,
    QTimer,
    QUrl,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QIcon,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPalette,
    QPixmap,
    QShortcut,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDockWidget,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMenuBar,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedLayout,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qt_property_widgets.expander import ExpanderList
from qt_property_widgets.widgets import PropertyForm

from pupil_labs import neon_player
from pupil_labs.neon_player import Plugin, asset_path
from pupil_labs.neon_player.ui import QtShortcutType
from pupil_labs.neon_player.ui.console import LOG_COLORS, ConsoleWindow
from pupil_labs.neon_player.ui.release_notes import ReleaseNotesDialog
from pupil_labs.neon_player.ui.settings_panel import SettingsPanel
from pupil_labs.neon_player.ui.shortcuts import ShortcutsDialog, menu_shortcuts
from pupil_labs.neon_player.ui.splash import SplashWidget
from pupil_labs.neon_player.ui.timeline_dock import TimeLineDock
from pupil_labs.neon_player.ui.update_notification import UpdatePill
from pupil_labs.neon_player.ui.video_render_widget import VideoRenderWidget
from pupil_labs.neon_player.utilities import MainThreadLogHandler, SlotDebouncer

logger = logging.getLogger(__name__)


class HoverRowTable(QTableWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)

    def update_hovered_row(self, cursor_position: QPoint) -> None:
        idx = self.indexAt(cursor_position)
        if idx.isValid():
            self.setCurrentCell(idx.row(), 0)
            self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self.update_hovered_row(event.pos())
        super().mouseMoveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        self.update_hovered_row(event.position().toPoint())
        super().wheelEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        if not self.hasFocus():
            self.clearSelection()
            self.setCurrentCell(-1, -1)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        super().leaveEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self.currentRow() >= 0:
                self.cellActivated.emit(self.currentRow(), self.currentColumn())
            return
        vim_keys: dict[int, Qt.Key] = {
            Qt.Key.Key_J: Qt.Key.Key_Down,
            Qt.Key.Key_K: Qt.Key.Key_Up,
        }
        if event.key() in vim_keys and not event.modifiers():
            event = QKeyEvent(event.type(), vim_keys[event.key()], event.modifiers())
        super().keyPressEvent(event)


class RecentWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("RecentWidget")
        self.setStyleSheet("""
            #content { background: #000000; }
            #RecordingSearch {
                font-size: 15pt;
                color: #ededef;
                background: #111315;
                border: 1px solid #393b42;
                border-radius: 8px;
                padding: 12px 16px;
                min-height: 26px;
            }
            #RecordingSearch:focus { border-color: #6d7be0; }
            QTableWidget { font-size: 12pt; }
            QTableWidget::item:selected { background: #23263b; }
            QHeaderView::section { font-size: 11pt; }
        """)

        self.back_button = QPushButton(" Back")
        self.back_button.setObjectName("BackButton")
        self.back_button.setIcon(QIcon(str(asset_path("arrow_back.svg"))))
        self.back_button.setCursor(Qt.CursorShape.PointingHandCursor)

        title_layout = QHBoxLayout()
        title_icon = QLabel()
        title_icon.setPixmap(QPixmap(asset_path("recent.svg")))
        title_layout.addWidget(title_icon)
        title_layout.addWidget(QLabel("<h2>Recently Opened</h2>"))
        title_layout.addStretch()

        self.empty_history_label = QLabel(
            "Recently opened recordings will appear here."
        )
        self.empty_history_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.empty_history_label.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding
        )
        self.empty_history_label.setVisible(False)

        self.table = HoverRowTable(self)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(
            [
                "Recording name",
                "Wearer",
                "Last opened",
                "Recorded",
                "Path",
            ]
        )
        self.table.cellClicked.connect(self.on_table_cell_clicked)
        self.table.cellActivated.connect(self.on_table_cell_clicked)

        self.search_input = QLineEdit(self)
        self.search_input.setObjectName("RecordingSearch")
        self.search_input.setAccessibleName("Search recent recordings")
        self.search_input.setPlaceholderText("Search recording name, wearer or path…")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self.filter_recordings)
        self.search_input.returnPressed.connect(self.table.setFocus)
        search_shortcut = QShortcut("/", self.table)
        search_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        search_shortcut.activated.connect(self.search_input.setFocus)
        search_shortcut.activated.connect(self.search_input.selectAll)
        clear_search = QShortcut("Escape", self)
        clear_search.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        clear_search.activated.connect(self.search_input.clear)
        clear_search.activated.connect(self.table.setFocus)

        self.result_label = QLabel()
        search_details = QHBoxLayout()
        search_details.addWidget(self.result_label)
        search_details.addStretch()
        search_details.addWidget(
            QLabel("/  Search    ↓/j  Down    ↑/k  Up    Enter  Select    Esc  Clear")
        )

        horiz_header = self.table.horizontalHeader()
        horiz_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        horiz_header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        horiz_header.setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        horiz_header.setCursor(Qt.CursorShape.PointingHandCursor)

        vert_header = self.table.verticalHeader()
        vert_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        vert_header.setVisible(False)

        self.container = QWidget(self)
        self.container.setObjectName("content")

        layout = QVBoxLayout(self.container)
        layout.setContentsMargins(50, 50, 50, 50)
        layout.addWidget(self.back_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addLayout(title_layout)
        layout.addWidget(self.search_input)
        layout.addLayout(search_details)
        layout.addSpacing(16)
        layout.addWidget(self.empty_history_label)
        layout.addWidget(self.table)

        self.grid_layout = QGridLayout(self)
        self.grid_layout.setContentsMargins(0, 0, 0, 0)
        self.grid_layout.addWidget(self.container, 0, 0, 1, 1)
        self.setLayout(self.grid_layout)

        app = neon_player.instance()
        app.recording_history.changed.connect(self.update_recent_recordings)

    def update_recent_recordings(self) -> None:
        app = neon_player.instance()
        recent = app.recording_history.recent_recordings.items()

        self.table.setSortingEnabled(False)
        self.table.clearContents()
        self.table.setRowCount(len(recent))

        if not recent:
            self.filter_recordings()
            return

        for row, (path, info) in enumerate(recent):
            item_name = QTableWidgetItem(info["name"])
            item_name.setData(Qt.ItemDataRole.UserRole, path)
            item_name.setForeground(QColor("#6d7be0"))
            font = item_name.font()
            font.setBold(True)
            item_name.setFont(font)

            item_wearer = QTableWidgetItem(info.get("wearer", "-"))
            item_wearer.setForeground(QColor("#ededef"))

            item_last_opened = QTableWidgetItem(info["last_opened"])
            item_last_opened.setForeground(QColor("#ededef"))

            item_recorded = QTableWidgetItem(info.get("recorded", "-"))
            item_recorded.setForeground(QColor("#ededef"))

            item_path = QTableWidgetItem(path)
            item_path.setForeground(QColor("#929199"))
            item_path.setToolTip(path)

            self.table.setItem(row, 0, item_name)
            self.table.setItem(row, 1, item_wearer)
            self.table.setItem(row, 2, item_last_opened)
            self.table.setItem(row, 3, item_recorded)
            self.table.setItem(row, 4, item_path)

        self.table.setSortingEnabled(True)
        self.table.sortByColumn(2, Qt.SortOrder.DescendingOrder)
        self.filter_recordings()

    def filter_recordings(self) -> None:
        query = self.search_input.text().strip().casefold()
        for row in range(self.table.rowCount()):
            matches = any(
                query in item.text().casefold()
                for column in (0, 1, 4)
                if (item := self.table.item(row, column)) is not None
            )
            self.table.setRowHidden(row, not matches)
        visible_rows = [
            row
            for row in range(self.table.rowCount())
            if not self.table.isRowHidden(row)
        ]
        self.table.setCurrentCell(visible_rows[0] if visible_rows else -1, 0)
        total = self.table.rowCount()
        self.result_label.setText(
            f"{len(visible_rows)} of {total} recordings"
            if query
            else f"{total} recordings"
        )
        self.empty_history_label.setText(
            "No matching recordings.\nTry a different search, or press Esc to clear."
            if total
            else "Recently opened recordings will appear here."
        )
        self.empty_history_label.setVisible(not visible_rows)
        self.table.setVisible(bool(visible_rows))

    def on_table_cell_clicked(self, row: int, _column: int) -> None:
        item = self.table.item(row, 0)
        assert item is not None, "Clicked recent-recording row must contain an item"
        path_str = item.data(Qt.ItemDataRole.UserRole)
        if not path_str:
            return

        neon_player.instance().load(Path(path_str))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        app = neon_player.instance()
        self.setWindowTitle(f"{app.applicationName()} - v{app.applicationVersion()}")
        self.setAcceptDrops(True)
        self.resize(1600, 1000)

        app.setPalette(QPalette(QColor("#1c2021")))

        app.setStyleSheet("""
            QWidget {
                font-family: arial;
                font-size: 11pt;
                color: #a09fa6;
            }

            QMenuBar, QMenu {
                color: #ccc;
                background: #1c2021;
            }

            QTableWidget, QHeaderView {
                background: transparent;
                border: none;
            }

            QTableWidget::item {
                border-bottom: 1px solid #292d2d;
                padding: 20px;
                padding-left: 0px;
            }

            QTableWidget::item:selected {
                background: #292d2d;
            }

            QHeaderView::section {
                background-color: transparent;
                border: none;
                color: #a09fa6;
                font-size: 10pt;
                font-weight: normal;
            }

            QHeaderView::section:hover {
                background-color: #292d2d;
            }

            QMenuBar::item:selected,
            QMenu::item:selected {
                color: #fff;
                background: #292d2d;
            }

            QPushButton {
                color: #d0cfd6;
            }

            #BackButton, #RecentButton {
                background: transparent;
                border: none;
                color: #a09fa6;
                padding: 5px;
            }

            #BackButton:hover, #RecentButton:hover, QPushButton:hover {
                background: #292d2d;
            }

            Expander {
                border-top: 1px solid #292d2d;
                border-bottom: 1px solid #292d2d;
                padding-top: 10px;
                padding-bottom: 10px;
            }

            PluginManagerWidget>QLabel {
                padding-top: 15px;
                padding-bottom: 15px;
            }

            ExpanderList {
                border: 2px solid #ff0000;
            }

            Expander Expander {
                border: none;
                padding-top: 5px;
                padding-bottom: 5px;
            }

            SettingsPanel QLabel#ExpanderName {
                color: #fff;
                font-size: 12pt;
                font-weight: bold;
            }

            Expander Expander QLabel#ExpanderName {
                font-size: 11pt;
                font-weight: normal;
            }

            QToolButton#HeaderAction {
                background-color: #2e2f33;
                padding: 3px;
                border: none;
                border-radius: 4px;
                color: #9e9da1;
            }

            QToolButton#PluginManagerHeaderAction {
                background-color: #6d7be0;
                padding: 3px;
                border: none;
                border-radius: 4px;
                color: #fff;
            }

            ConsoleWindow>QTextEdit {
                font-family: 'Menlo', 'Monico', 'Consolas', 'Lucida Console',
                    'monospace', 'Courier New', 'Courier';
            }

            TimestampLabel {
                font-weight: bold;
                font-size: 16pt;
                color: #fff;
            }

            BoolWidget>QToolButton {
                width: 22px;
                height: 20px;
                border-radius: 5px;
                border: 1px solid #555;
                background-color: #111;
                color: #fff;
            }

            BoolWidget>QToolButton:checked {
                background: #6d7be0;
                border: 1px solid #555;
            }

            QDockWidget::title {
                background-color: #0f1314;
                padding: 5px;
            }

            TextWidget>QLineEdit {
                height: 24px;
                border-radius: 5px;
                border: 1px solid #555;
                background-color: #111;
            }

            QStatusBar {
                border-top: 1px solid #333;
            }

            QStatusBar > QPushButton {
                text-align: left;
                padding: 5px 10px;
                font-size: 10pt;
            }

            #DeleteButton {
                border: none;
            }
        """)

        self.splash_widget = SplashWidget()
        self.splash_widget.browse_button.clicked.connect(self.on_open_action)
        self.splash_widget.recent_button.clicked.connect(self.on_show_recent_action)

        self.video_widget = VideoRenderWidget()

        self.recent_widget = RecentWidget()
        self.recent_widget.back_button.clicked.connect(self.on_show_splash_action)

        self.greeting_switcher = QStackedLayout()
        central_widget = QWidget(self)
        central_widget.setLayout(self.greeting_switcher)
        self.greeting_switcher.addWidget(self.splash_widget)
        self.greeting_switcher.addWidget(self.video_widget)
        self.greeting_switcher.addWidget(self.recent_widget)
        self.setCentralWidget(central_widget)

        app.recording_loaded.connect(self.on_recording_opened)
        app.recording_unloaded.connect(self.on_recording_closed)

        self.status_label = QPushButton()
        self.status_label.setFlat(True)
        self.status_label.setCursor(Qt.CursorShape.PointingHandCursor)
        self.job_progress_bar = QProgressBar()
        self.job_progress_bar.hide()
        self.job_progress_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.update_pill = UpdatePill(self)
        self.update_pill.dismissed.connect(self.on_update_dismissed)
        self.update_pill.hide()

        self.statusBar().addWidget(self.status_label, stretch=5)
        self.statusBar().addWidget(self.job_progress_bar, stretch=1)
        self.statusBar().addPermanentWidget(self.update_pill)
        app.job_manager.updated.connect(self.update_job_status)

        self.log_status_handler = StatusBarLogHandler(self.status_label)
        logging.getLogger().addHandler(self.log_status_handler)

        self.console_window = ConsoleWindow()
        self.settings_panel = SettingsPanel()
        self.settings_dock = self.add_dock(
            self.settings_panel, "", Qt.DockWidgetArea.RightDockWidgetArea
        )

        self.timeline = TimeLineDock()
        self.timeline_dock = self.add_dock(
            self.timeline, "", Qt.DockWidgetArea.BottomDockWidgetArea
        )

        self.register_action(
            "&Help/&Online documentation", on_triggered=self.on_documentation_action
        )
        self.register_action("&Help/&About", on_triggered=self.on_about_action)
        self.register_action(
            "&Help/&Keyboard shortcuts", on_triggered=self.show_shortcuts
        )
        self.shortcuts_key = QShortcut(self)
        self.shortcuts_key.setKeys([QKeySequence("?"), QKeySequence("Shift+?")])
        self.shortcuts_key.setAutoRepeat(False)
        self.shortcuts_key.activated.connect(self.show_shortcuts)
        app.focusChanged.connect(self.update_shortcuts_key)
        self.update_shortcuts_key()
        self.register_action(
            "&Help/&Show release notes", None, self.on_release_notes_action
        )
        self.register_action(
            "&Help/&Check for updates", None, self.on_check_updates_action
        )

        self.register_action("&File/&Open recording", "Ctrl+o", self.on_open_action)
        self.register_action("&File/&Close recording", "Ctrl+w", app.unload)
        self.register_action("&File/&Global Settings", None, self.show_global_settings)
        self.register_action("&File/&Quit", "Ctrl+q", self.on_quit_action)

        self.register_action("&Tools/&Console", "Ctrl+Alt+c", self.console_window.show)
        self.register_action("&Tools/&Reset docks", None, self.reset_docks)
        self.register_action(
            "&Tools/&Browse recording folder", None, self.on_show_recording_folder
        )
        self.register_action(
            "&Tools/Browse recording &settings and cache folder",
            None,
            self.on_show_recording_cache,
        )

        self.playback_actions = [
            self.register_action(
                "&Playback/&Play\\Pause", "Space", self.on_play_action
            ),
            self.register_action(
                "&Playback/Skip forward 5s",
                Qt.Key.Key_Right,
                lambda: app.seek_by(5_000_000_000),
            ),
            self.register_action(
                "&Playback/Skip backwards 5s",
                Qt.Key.Key_Left,
                lambda: app.seek_by(-5_000_000_000),
            ),
            self.register_action(
                "&Playback/Next scene frame",
                QKeyCombination(Qt.KeyboardModifier.ShiftModifier, Qt.Key.Key_Right),
                lambda: app.seek_by_frame(1),
            ),
            self.register_action(
                "&Playback/Previous scene frame",
                QKeyCombination(Qt.KeyboardModifier.ShiftModifier, Qt.Key.Key_Left),
                lambda: app.seek_by_frame(-1),
            ),
            self.register_action(
                "&Playback/Increase playback speed",
                QKeyCombination(Qt.KeyboardModifier.ShiftModifier, Qt.Key.Key_Period),
                lambda: app.switch_playback_speed(by=1),
            ),
            self.register_action(
                "&Playback/Decrease playback speed",
                QKeyCombination(Qt.KeyboardModifier.ShiftModifier, Qt.Key.Key_Comma),
                lambda: app.switch_playback_speed(by=-1),
            ),
        ]

        self.register_action("&Timeline/&Reset view", None, self.timeline.reset_view)

        self.setCorner(
            Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)

        self.on_recording_closed()
        self.status_label.clicked.connect(self.console_window.show)

    def update_shortcuts_key(self) -> None:
        focus = neon_player.instance().focusWidget()
        self.shortcuts_key.setEnabled(
            focus is None
            or isinstance(focus, QAbstractItemView)
            or not focus.testAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled)
        )

    def show_shortcuts(self) -> None:
        groups = menu_shortcuts(self.menuBar())
        groups.setdefault("Help", {})["Keyboard shortcuts (outside text fields)"] = [
            QKeySequence("?")
        ]
        groups.setdefault("Welcome", {}).update(
            {"Recent recordings": [QKeySequence("R")]}
        )
        groups.setdefault("Recent recordings", {}).update(
            {
                "Move selection up": [QKeySequence(Qt.Key.Key_Up), QKeySequence("K")],
                "Move selection down": [
                    QKeySequence(Qt.Key.Key_Down),
                    QKeySequence("J"),
                ],
                "Open selected recording": [
                    QKeySequence(Qt.Key.Key_Return),
                    QKeySequence(Qt.Key.Key_Enter),
                ],
                "Search (table focused)": [QKeySequence(Qt.Key.Key_Slash)],
                "Clear search / focus table": [QKeySequence(Qt.Key.Key_Escape)],
            }
        )
        plugin_entries: set[tuple[str, str]] = set()
        for plugin in neon_player.instance().plugins_by_class.values():
            try:
                # Accept single-string declarations from existing external plugins.
                shortcuts: Mapping[str, list[QKeySequence] | str] = (
                    plugin.get_shortcuts()
                )
                if shortcuts:
                    group = plugin.get_label()
                    groups.setdefault(group, {}).update(
                        {
                            description: [QKeySequence(keys)]
                            if isinstance(keys, str)
                            else keys
                            for description, keys in shortcuts.items()
                        }
                    )
                    if not type(plugin).__module__.startswith(
                        "pupil_labs.neon_player.plugins."
                    ):
                        plugin_entries.update(
                            (group, description) for description in shortcuts
                        )
            except Exception:
                logger.exception("Could not read shortcuts for %s", plugin.get_label())
        ShortcutsDialog(groups, self, plugin_entries=plugin_entries).open()

    def reset_docks(self) -> None:
        docks_and_areas = {
            self.timeline_dock: Qt.DockWidgetArea.BottomDockWidgetArea,
            self.settings_dock: Qt.DockWidgetArea.RightDockWidgetArea,
        }

        for dock, area in docks_and_areas.items():
            self.addDockWidget(area, dock)
            dock.setFloating(False)
            dock.show()

    def on_update_available(self, tag_name: str, release_url: str) -> None:
        self.update_pill.show_update(tag_name, release_url)
        self.statusBar().show()

    def on_update_dismissed(self) -> None:
        app = neon_player.instance()
        app.settings.last_displayed_update_version = self.update_pill.version_tag

    def on_recording_opened(self) -> None:
        for action in self.playback_actions:
            action.setEnabled(True)
        self.recent_widget.search_input.clear()
        self.greeting_switcher.setCurrentIndex(1)
        self.timeline_dock.show()
        self.settings_dock.show()
        self.menuBar().show()
        self.statusBar().show()
        QTimer.singleShot(1, self.timeline.reset_view)

    def on_recording_closed(self) -> None:
        for action in self.playback_actions:
            action.setEnabled(False)
        self.greeting_switcher.setCurrentIndex(0)
        self.timeline_dock.hide()
        self.settings_dock.hide()
        self.menuBar().show()
        if not self.update_pill.isVisible():
            self.statusBar().hide()

    def on_show_recent_action(self) -> None:
        self.recent_widget.search_input.clear()
        self.recent_widget.update_recent_recordings()
        self.greeting_switcher.setCurrentIndex(2)
        if self.recent_widget.table.rowCount():
            self.recent_widget.table.setFocus()

    def on_show_splash_action(self) -> None:
        self.greeting_switcher.setCurrentIndex(0)

    def update_job_status(self) -> None:
        job_manager = neon_player.instance().job_manager

        job_count = len(job_manager.current_jobs)
        if job_count == 0:
            self.job_progress_bar.hide()

        else:
            self.job_progress_bar.show()

            if job_count == 1:
                job = job_manager.current_jobs[0]
                if job.progress > 0:
                    self.job_progress_bar.setRange(0, 100)
                    self.job_progress_bar.setValue(int(100 * job.progress))
                    self.job_progress_bar.setFormat(f"{job.name} - %p%")
                else:
                    self.job_progress_bar.setRange(0, 0)

            else:
                self.job_progress_bar.setRange(0, 0)

        self.job_progress_bar.setTextVisible(True)

    def on_open_action(self) -> None:
        app = neon_player.instance()
        was_playing = app.is_playing
        app.set_playback_state(False)

        path = QFileDialog.getExistingDirectory(self, "Open Recording")
        if path:
            neon_player.instance().load(Path(path))
        else:
            app.set_playback_state(was_playing)

    def on_close_action(self) -> None:
        neon_player.instance().unload()

    def show_global_settings(self) -> None:
        dialog = GlobalSettingsDialog(self)
        dialog.resize(500, 600)
        dialog.exec()

    def on_quit_action(self) -> None:
        self.close()

    def on_show_recording_folder(self) -> None:
        app = neon_player.instance()
        recording = app.recording
        if recording is None:
            return

        url = QUrl.fromLocalFile(str(recording._rec_dir))
        QDesktopServices.openUrl(url)

    def on_show_recording_cache(self) -> None:
        app = neon_player.instance()
        recording = app.recording
        if recording is None:
            return

        url = QUrl.fromLocalFile(str(recording._rec_dir / ".neon_player"))
        QDesktopServices.openUrl(url)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        return self.splash_widget.dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        return self.splash_widget.dropEvent(event)

    def on_play_action(self) -> None:
        neon_player.instance().toggle_play()

    def on_documentation_action(self) -> None:
        webbrowser.open("https://docs.pupil-labs.com/neon/neon-player/")

    def on_check_updates_action(self) -> None:
        webbrowser.open("https://github.com/pupil-labs/neon-player/releases/")

    def on_release_notes_action(self) -> None:
        self.show_release_notes()

    def show_release_notes(self, notes: str | None = None) -> None:
        app = neon_player.instance()
        if notes is None:
            notes = app.update_manager.get_release_notes()

        dialog = ReleaseNotesDialog(self)
        dialog.set_markdown(notes)
        dialog.finished.connect(app.update_read_release_notes)
        dialog.open()

    def on_about_action(self) -> None:
        app = neon_player.instance()

        QMessageBox.about(
            self,
            f"About {app.applicationName()}",
            (
                f"{app.applicationName()}\nv{app.applicationVersion()}\n\n"
                "A Neon recording analysis application by Pupil Labs."
            ),
        )

    @typing.overload
    def get_menu(
        self, menu_path: str, auto_create: typing.Literal[True] = True
    ) -> QMenu | QMenuBar: ...

    @typing.overload
    def get_menu(
        self, menu_path: str, auto_create: bool
    ) -> QMenu | QMenuBar | None: ...

    def get_menu(
        self, menu_path: str, auto_create: bool = True
    ) -> QMenu | QMenuBar | None:
        menu: QMenu | QMenuBar = self.menuBar()
        parts = menu_path.split("/")
        for depth, part in enumerate(parts):
            for action in menu.actions():
                text_matches = action.text().replace("&", "") == part.replace("&", "")
                submenu = action.menu()
                if isinstance(submenu, QMenu) and text_matches:
                    menu = submenu
                    break
            else:
                if not auto_create:
                    return None

                new_menu = QMenu(part, menu)

                if depth == 0 and len(menu.actions()) > 0:
                    menu.insertMenu(menu.actions()[-1], new_menu)
                else:
                    menu.addMenu(new_menu)

                menu = new_menu

        return menu

    def remove_menu_if_empty(self, menu_path: str) -> None:
        menu = self.get_menu(menu_path, auto_create=False)
        if menu is None or len(menu.actions()) > 0:
            return

        parent_menu_path, _, action_name = menu_path.rpartition("/")
        parent_menu = self.get_menu(parent_menu_path, auto_create=False)
        if parent_menu is None:
            return

        for action in parent_menu.actions():
            if action.text().replace("&", "") == action_name.replace("&", ""):
                parent_menu.removeAction(action)
                break

    def get_action(self, action_path: str) -> QAction:
        menu_path, action_name = action_path.rsplit("/", 1)
        menu = self.get_menu(menu_path)

        for action in menu.actions():
            if action.text().replace("&", "") == action_name.replace("&", ""):
                return action

        raise ValueError(f"Action {action_path} not found")

    def sort_action_menu(self, menu_path: str) -> None:
        menu = self.get_menu(menu_path)
        sorted_actions = sorted(menu.actions(), key=lambda a: a.text().lower())
        for action in sorted_actions:
            shortcut = action.shortcut()
            menu.removeAction(action)
            menu.addAction(action)
            action.setShortcut(shortcut)

    def register_action(
        self,
        action_path: str,
        shortcut: QtShortcutType = None,
        on_triggered: typing.Callable[[], object] | None = None,
    ) -> QAction:
        menu_path, action_name = action_path.rsplit("/", 1)

        menu = self.get_menu(menu_path)
        action = menu.addAction(action_name)

        if shortcut is not None:
            action.setShortcut(shortcut)

        if on_triggered is not None:
            action.triggered.connect(on_triggered)

        return action

    def unregister_action(self, action_path: str) -> None:
        menu_path, action_name = action_path.rsplit("/", 1)

        menu = self.get_menu(menu_path)
        for action in menu.actions():
            if action.text().replace("&", "") == action_name.replace("&", ""):
                menu.removeAction(action)
                action.deleteLater()
                break

    def add_dock(
        self,
        widget: QWidget,
        title: str,
        area: Qt.DockWidgetArea = Qt.DockWidgetArea.LeftDockWidgetArea,
    ) -> QDockWidget:
        dock = QDockWidget(title, self)
        dock.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        dock.setWidget(widget)
        dock.setFeatures(
            dock.features() & ~QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        self.addDockWidget(area, dock)

        return dock

    def set_time_in_recording(self, ts: int) -> None:
        self.video_widget.set_time_in_recording(ts)

    def on_recording_loaded(self, recording: NeonRecording) -> None:
        self.video_widget.on_recording_loaded(recording)


class GlobalSettingsDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Neon Player -Global Settings")

        app = neon_player.instance()

        layout = QVBoxLayout(self)
        self.setLayout(layout)

        expander_list = ExpanderList(self)
        scroll_area = QScrollArea()
        scroll_area.setWidget(expander_list)
        scroll_area.setWidgetResizable(True)

        layout.addWidget(QLabel("<h2>Global Settings</h2>"))
        layout.addWidget(scroll_area)

        global_settings_form = PropertyForm(app.settings)
        SlotDebouncer.debounce(
            app.settings.changed, neon_player.instance().save_settings
        )

        expander_list.add_expander("General", global_settings_form)

        for cls in Plugin.known_classes:
            if cls.global_properties is not None:
                plugin_props_form = PropertyForm(cls.global_properties)
                SlotDebouncer.debounce(
                    plugin_props_form.changed,
                    neon_player.instance().save_settings,
                )
                expander_list.add_expander(
                    f"Plugin: {cls.get_label()}", plugin_props_form
                )


class RecordingSettingsDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Neon Player - Recording Settings")
        self.setMinimumSize(400, 400)

        app = neon_player.instance()

        layout = QVBoxLayout(self)
        self.setLayout(layout)

        layout.addWidget(QLabel("<h2>Recording Settings</h2>"))

        recording_settings_form = PropertyForm(app.recording_settings)
        layout.addWidget(recording_settings_form)


class StatusBarLogHandler(MainThreadLogHandler):
    def __init__(self, label: QLabel | QPushButton) -> None:
        super().__init__()
        self.label = label
        label.destroyed.connect(self.close)

    def close(self) -> None:
        logging.getLogger().removeHandler(self)
        super().close()

    def process_record(self, record: logging.LogRecord) -> None:
        if record.levelname == "DEBUG":
            return

        msg = self.format(record)
        msg = msg.split("\n")[0]

        if record.levelname == "ERROR":
            msg = f"❗ {msg}"
        elif record.levelname == "WARNING":
            msg = f"⚠️ {msg}"
        elif msg == "Settings saved":
            msg = f"💾 {msg}"

        color = LOG_COLORS.get(record.levelname, Qt.GlobalColor.white).name
        self.label.setStyleSheet(f"color: {color}")
        self.label.setText(msg)
