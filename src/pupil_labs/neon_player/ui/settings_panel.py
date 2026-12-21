from datetime import UTC, datetime

from pupil_labs.neon_recording import NeonRecording
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)
from qt_property_widgets.expander import Expander, ExpanderList
from qt_property_widgets.widgets import PropertyForm, PropertyWidget

from pupil_labs import neon_player
from pupil_labs.neon_player import Plugin
from pupil_labs.neon_player.ui import ListPropertyAppenderAction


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
        self.button.clicked.connect(self.show_dialog)
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)

        self.dialog = None

    MAX_LIST_HEIGHT = 360

    def _create_plugin_menu(self) -> QMenu:
        app = neon_player.instance()
        settings = app.recording_settings
        assert settings is not None, "Recording settings are required to manage plugins"
        form = PropertyWidget.from_property("enabled_plugins", settings)
        assert form is not None, "Enabled plugins must have a property form"
        layout = form.layout()
        assert isinstance(layout, QGridLayout), (
            "Plugin manager form must have a grid layout"
        )
        layout.setContentsMargins(4, 4, 10, 4)
        layout.setSpacing(5)
        form.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)

        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(8, 8, 8, 8)
        container_layout.setSpacing(6)

        search_input = QLineEdit()
        search_input.setObjectName("PluginFilterInput")
        search_input.setPlaceholderText("Filter plugins...")
        search_input.setClearButtonEnabled(True)
        container_layout.addWidget(search_input)

        empty_label = QLabel("No matching plugins")
        empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_label.setVisible(False)

        list_container = QWidget()
        list_layout = QVBoxLayout(list_container)
        list_layout.setContentsMargins(0, 0, 0, 0)
        list_layout.setSpacing(0)
        list_layout.addWidget(form)
        list_layout.addWidget(empty_label)
        list_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setObjectName("PluginSelectorScrollArea")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setWidget(list_container)

        max_height = self.MAX_LIST_HEIGHT
        screen = self.screen()
        if screen is not None:
            max_height = min(max_height, int(screen.availableGeometry().height() * 0.6))
        content_height = form.sizeHint().height() + 4
        scroll.setFixedHeight(min(content_height, max_height))
        scrollbar_width = scroll.verticalScrollBar().sizeHint().width()
        scroll.setMinimumWidth(form.sizeHint().width() + scrollbar_width + 8)
        container_layout.addWidget(scroll)

        def apply_filter(text: str) -> None:
            query = text.strip().lower()
            visible_count = 0
            for row in range(layout.rowCount()):
                label_item = layout.itemAtPosition(row, 0)
                toggle_item = layout.itemAtPosition(row, 1)
                if label_item is None or toggle_item is None:
                    continue
                label_widget = label_item.widget()
                toggle_widget = toggle_item.widget()
                if isinstance(label_widget, QLabel) and toggle_widget is not None:
                    matches = not query or query in label_widget.text().lower()
                    label_widget.setVisible(matches)
                    toggle_widget.setVisible(matches)
                    if matches:
                        visible_count += 1
            empty_label.setVisible(visible_count == 0)
            form.setVisible(visible_count > 0)
            form.adjustSize()
            list_container.adjustSize()

        search_input.textChanged.connect(apply_filter)
        form.value_changed.connect(lambda _v: apply_filter(search_input.text()))

        menu = QMenu(self.button)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        action = QWidgetAction(menu)
        action.setDefaultWidget(container)
        menu.addAction(action)
        menu.aboutToShow.connect(search_input.setFocus)
        return menu

    def show_dialog(self) -> None:
        menu = self._create_plugin_menu()
        # Align the right sides of the menu (i.e., checkboxes) and button
        bottom_right_corner = self.button.mapToGlobal(self.button.rect().bottomRight())
        menu_width_offset = QPoint(menu.sizeHint().width() - 10, 0)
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
        if self.plugins_form is not None:
            self.content_layout.removeWidget(self.plugins_form)
            self.plugins_form.deleteLater()
            self.plugins_form = None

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
