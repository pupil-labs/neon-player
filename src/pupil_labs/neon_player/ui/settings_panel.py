from datetime import UTC, datetime

from pupil_labs.neon_recording import NeonRecording
from PySide6.QtCore import QEvent, QObject, QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from qt_property_widgets.expander import Expander, ExpanderList
from qt_property_widgets.widgets import PropertyForm

from pupil_labs import neon_player
from pupil_labs.neon_player import Plugin
from pupil_labs.neon_player.ui import ListPropertyAppenderAction
from pupil_labs.neon_player.ui.plugin_selector import PluginSelectorMenu


class RecordingInfoWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(main_layout)

        main_layout.addWidget(QLabel("<b>Recording ID</b>"))
        self.recording_id_label = QLabel("-")
        main_layout.addWidget(self.recording_id_label)
        main_layout.addSpacing(10)

        main_layout.addWidget(QLabel("<b>Recorded Date</b>"))
        self.recording_date_label = QLabel("-")
        main_layout.addWidget(self.recording_date_label)
        main_layout.addSpacing(10)

        main_layout.addWidget(QLabel("<b>Wearer</b>"))
        self.wearer_label = QLabel("-")
        main_layout.addWidget(self.wearer_label)

        app = neon_player.instance()
        app.recording_loaded.connect(self.on_recording_loaded)
        app.recording_unloaded.connect(self.on_recording_unloaded)

    def on_recording_loaded(self, recording: NeonRecording) -> None:
        self.recording_id_label.setText(recording.info["recording_id"])
        start_time = datetime.fromtimestamp(recording.info["start_time"] / 1e9, tz=UTC)
        start_time_str = start_time.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        self.recording_date_label.setText(start_time_str)
        self.wearer_label.setText(recording.wearer["name"])

    def on_recording_unloaded(self) -> None:
        self.recording_id_label.setText("-")
        self.recording_date_label.setText("-")
        self.wearer_label.setText("-")


class PluginManagerWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        layout = QHBoxLayout()
        self.setLayout(layout)
        layout.setContentsMargins(10, 0, 0, 0)

        self.label = QLabel("Plugins")
        self.label.setObjectName("ExpanderName")
        layout.addWidget(self.label, 1)

        self.button = QToolButton()
        self.button.setText("Add/Remove")
        self.button.setObjectName("PluginManagerHeaderAction")
        layout.addWidget(self.button)
        self.button.clicked.connect(self.show_plugin_selector)
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)

    def show_plugin_selector(self) -> None:
        menu = PluginSelectorMenu(self.button)

        # Right-align the menu's edge with the button's edge
        bottom_right_corner = self.button.mapToGlobal(self.button.rect().bottomRight())
        menu_width_offset = QPoint(menu.sizeHint().width(), 0)
        menu.exec(bottom_right_corner - menu_width_offset)


class SettingsPanel(QScrollArea):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent=parent)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)

        app = neon_player.instance()
        app.recording_loaded.connect(self.on_recording_loaded)
        app.recording_unloaded.connect(self.on_recording_unloaded)

        self.content_widget = QWidget()
        self.content_layout = QVBoxLayout()
        self.content_layout.setContentsMargins(0, 0, 5, 0)
        self.content_widget.setLayout(self.content_layout)
        self.setWidgetResizable(True)

        self.plugin_list_widget = ExpanderList(parent=self)
        self.plugin_list_widget.setContentsMargins(0, 0, 0, 0)
        self.plugin_list_widget.searchbar_visibility = False
        search = self.plugin_list_widget.search_widget
        search.setObjectName("SidebarSearchInput")
        search.setPlaceholderText("Search sidebar plugins...")
        search.setClearButtonEnabled(True)
        search.setStyleSheet("""
            QLineEdit#SidebarSearchInput {
                height: 26px;
                padding: 0 8px;
                border-radius: 5px;
                border: 1px solid #4a5054;
                background-color: #262b2d;
                color: #fff;
            }
            QLineEdit#SidebarSearchInput:focus {
                border-color: #6d7be0;
                background-color: #2b3033;
            }
        """)
        plugin_list_layout = self.plugin_list_widget.layout()
        if isinstance(plugin_list_layout, QVBoxLayout):
            plugin_list_layout.removeWidget(search)
            search_row = QHBoxLayout()
            search_row.setContentsMargins(8, 0, 8, 0)
            search_row.addWidget(search)
            plugin_list_layout.insertLayout(0, search_row)
        search.installEventFilter(self)
        self.setMinimumSize(400, 100)

        self.plugin_class_expanders: dict[str, Expander] = {}

        self.recording_info_widget = RecordingInfoWidget()
        self.content_layout.addWidget(
            Expander(self, "Recording Information", self.recording_info_widget, True)
        )

        self.content_layout.addWidget(self.plugin_list_widget)

        self.setWidget(self.content_widget)
        self.plugins_form: PluginManagerWidget | None = None

    def on_recording_loaded(self, _: NeonRecording) -> None:
        self.plugins_form = PluginManagerWidget()
        self.content_layout.insertWidget(1, self.plugins_form)

    def on_recording_unloaded(self) -> None:
        self.plugin_list_widget.search_widget.clear()
        self.plugin_list_widget.searchbar_visibility = False
        if self.plugins_form is not None:
            self.content_layout.removeWidget(self.plugins_form)
            self.plugins_form.deleteLater()
            self.plugins_form = None

    def focus_search(self) -> None:
        self.plugin_list_widget.searchbar_visibility = True
        search = self.plugin_list_widget.search_widget
        search.setFocus()
        search.selectAll()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            watched is self.plugin_list_widget.search_widget
            and event.type() == QEvent.Type.KeyPress
        ):
            assert isinstance(event, QKeyEvent)
            if event.key() == Qt.Key.Key_Escape:
                if self.plugin_list_widget.search_widget.text():
                    self.plugin_list_widget.search_widget.clear()
                else:
                    self.plugin_list_widget.searchbar_visibility = False
                return True
        return super().eventFilter(watched, event)

    def open_plugin_selector(self) -> None:
        if self.plugins_form is not None:
            self.plugins_form.show_plugin_selector()

    def add_plugin_settings(self, instance: Plugin) -> None:
        app = neon_player.instance()

        cls = instance.__class__
        class_name = cls.__name__

        settings_form = PropertyForm(instance)
        expander = self.plugin_list_widget.add_expander(
            cls.get_label(), settings_form, not app.loading_recording
        )
        if hasattr(instance, "header_action"):
            header_action = instance.header_action

            tb = QToolButton()
            tb.setText(header_action.name)
            tb.setCursor(Qt.CursorShape.PointingHandCursor)
            if isinstance(header_action, ListPropertyAppenderAction):

                def do_add() -> None:
                    widget = settings_form.property_widgets.get(
                        header_action.property_name, None
                    )
                    if widget and hasattr(widget, "on_add_button_clicked"):
                        widget.on_add_button_clicked()

                tb.clicked.connect(lambda _: do_add())

            else:
                tb.clicked.connect(header_action.callback)
            tb.setObjectName("HeaderAction")
            expander.controls_layout.addWidget(tb)

        self.plugin_class_expanders[class_name] = expander

    def remove_plugin_settings(self, class_name: str) -> None:
        expander = self.plugin_class_expanders[class_name]
        self.plugin_list_widget.remove_expander(expander)
        del self.plugin_class_expanders[class_name]
