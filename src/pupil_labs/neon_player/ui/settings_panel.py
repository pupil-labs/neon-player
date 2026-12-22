from datetime import UTC, datetime

from pupil_labs.neon_recording import NeonRecording
from PySide6.QtCore import QEvent, QObject, QPoint, QSize, Qt
from PySide6.QtGui import QColor, QKeyEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)
from qt_property_widgets.expander import Expander, ExpanderList
from qt_property_widgets.widgets import PropertyForm

from pupil_labs import neon_player
from pupil_labs.neon_player import Plugin
from pupil_labs.neon_player.settings import plugin_label_lookup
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


_PLUGIN_SELECTOR_QSS = """
    #PluginSelectorContainer {
        background: #1c2021;
    }
    QLineEdit#PluginFilterInput {
        height: 26px;
        border-radius: 5px;
        border: 1px solid #4a5054;
        background-color: #262b2d;
        color: #fff;
        padding: 0 8px;
        font-size: 10.5pt;
    }
    QLineEdit#PluginFilterInput:focus {
        border-color: #6d7be0;
        background-color: #2b3033;
    }
    QListWidget#PluginSelectorList {
        background: transparent;
        border: none;
        outline: none;
    }
    QListWidget#PluginSelectorList::item {
        border-radius: 4px;
        margin: 1px 0;
    }
    QListWidget#PluginSelectorList::item:hover {
        background: #2b3038;
    }
    QListWidget#PluginSelectorList::item:selected {
        background: #31384d;
    }
    QWidget#PluginRow[pluginKind="external"] {
        background: rgba(109, 123, 224, 26);
        border-radius: 4px;
    }
    QWidget#PluginRow[pluginKind="missing"] {
        background: rgba(224, 92, 92, 26);
        border-radius: 4px;
    }
    QListWidget#PluginSelectorList QScrollBar:vertical {
        background: transparent;
        width: 8px;
        margin: 2px 0;
    }
    QListWidget#PluginSelectorList QScrollBar::handle:vertical {
        background: #44494c;
        border-radius: 4px;
        min-height: 24px;
    }
    QListWidget#PluginSelectorList QScrollBar::handle:vertical:hover {
        background: #6d7be0;
    }
    QListWidget#PluginSelectorList QScrollBar::add-line:vertical,
    QListWidget#PluginSelectorList QScrollBar::sub-line:vertical {
        height: 0;
    }
    QToolButton[pluginToggle="true"] {
        width: 22px;
        height: 20px;
        border-radius: 5px;
        border: 1px solid #555;
        background-color: #111;
        color: #fff;
        font-size: 10pt;
        font-weight: bold;
    }
    QToolButton[pluginToggle="true"]:checked {
        background: #6d7be0;
        border: 1px solid #555;
    }
    QLabel#PluginSelectorHint {
        color: #7a7980;
        font-size: 9pt;
    }
    QLabel#PluginSelectorEmpty {
        color: #7a7980;
        padding: 16px 8px;
    }
"""


class _PluginSelectorMenu(QMenu):
    MAX_LIST_HEIGHT = 360
    ROW_HEIGHT = 30
    EXTERNAL_PLUGIN_BG = QColor("#252a38")
    MISSING_PLUGIN_BG = QColor("#332225")

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        app = neon_player.instance()
        settings = app.recording_settings
        assert settings is not None, "Recording settings are required to manage plugins"
        self._settings = settings
        self._row_buttons: dict[str, QToolButton] = {}
        self._row_items: list[tuple[QListWidgetItem, str, str]] = []

        self.setObjectName("PluginSelectorMenu")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        container = QWidget(self)
        container.setObjectName("PluginSelectorContainer")
        container.setStyleSheet(_PLUGIN_SELECTOR_QSS)
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(8, 8, 8, 6)
        container_layout.setSpacing(6)

        self.search_input = QLineEdit(container)
        self.search_input.setObjectName("PluginFilterInput")
        self.search_input.setPlaceholderText("Filter plugins...")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.installEventFilter(self)
        container_layout.addWidget(self.search_input)

        self.list_widget = QListWidget(container)
        self.list_widget.setObjectName("PluginSelectorList")
        self.list_widget.setFrameShape(QFrame.Shape.NoFrame)
        self.list_widget.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.list_widget.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.list_widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.list_widget.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.list_widget.setUniformItemSizes(True)
        self.list_widget.setCursor(Qt.CursorShape.PointingHandCursor)
        self.list_widget.itemClicked.connect(
            lambda item: self._toggle_plugin(str(item.data(Qt.ItemDataRole.UserRole)))
        )

        kinds = self._populate_rows()
        self._size_list(parent)
        container_layout.addWidget(self.list_widget)

        self.empty_label = QLabel("No matching plugins", container)
        self.empty_label.setObjectName("PluginSelectorEmpty")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setVisible(False)
        container_layout.addWidget(self.empty_label)
        container_layout.addLayout(self._build_footer(container, kinds))

        self.search_input.textChanged.connect(self._apply_filter)
        self._select_first_visible()

        action = QWidgetAction(self)
        action.setDefaultWidget(container)
        self.addAction(action)
        self.aboutToShow.connect(self.search_input.setFocus)

    @staticmethod
    def _set_toggle_visual(button: QToolButton, checked: bool) -> None:
        button.setChecked(checked)
        button.setText("✓" if checked else "")

    def _populate_rows(self) -> set[str]:
        enabled_plugins = dict(self._settings.enabled_plugins)
        known_by_name = {cls.__name__: cls for cls in Plugin.known_classes}
        kinds: set[str] = set()
        sorted_keys = sorted(
            enabled_plugins.keys(), key=lambda k: plugin_label_lookup(k).lower()
        )
        for key in sorted_keys:
            label_text = plugin_label_lookup(key)
            cls = known_by_name.get(key)
            if cls is None:
                kind = "missing"
            elif cls.__module__.startswith("pupil_labs.neon_player.plugins."):
                kind = "builtin"
            else:
                kind = "external"
            kinds.add(kind)
            self._add_row(key, label_text, enabled_plugins[key], kind)
        return kinds

    def _add_row(self, key: str, label_text: str, enabled: bool, kind: str) -> None:
        item = QListWidgetItem(self.list_widget)
        item.setData(Qt.ItemDataRole.UserRole, key)
        item.setData(Qt.ItemDataRole.UserRole + 1, kind)
        item.setSizeHint(QSize(0, self.ROW_HEIGHT))
        if kind == "external":
            item.setBackground(self.EXTERNAL_PLUGIN_BG)
        elif kind == "missing":
            item.setBackground(self.MISSING_PLUGIN_BG)

        row_widget = QWidget()
        row_widget.setObjectName("PluginRow")
        row_widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row_widget.setProperty("pluginKind", kind)
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(8, 2, 8, 2)
        row_layout.setSpacing(10)

        name_label = QLabel(label_text)
        name_label.setStyleSheet("background: transparent; color: #d0cfd6;")
        row_layout.addWidget(name_label, 1)

        toggle = QToolButton()
        toggle.setProperty("pluginToggle", True)
        toggle.setCheckable(True)
        toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._set_toggle_visual(toggle, enabled)
        toggle.clicked.connect(lambda _checked=False, k=key: self._toggle_plugin(k))
        row_layout.addWidget(toggle)

        self.list_widget.setItemWidget(item, row_widget)
        self._row_buttons[key] = toggle
        self._row_items.append((item, key, label_text))

    def _size_list(self, anchor: QWidget) -> None:
        max_height = self.MAX_LIST_HEIGHT
        screen = anchor.screen()
        if screen is not None:
            max_height = min(max_height, int(screen.availableGeometry().height() * 0.6))
        content_height = max(
            self.ROW_HEIGHT, len(self._row_items) * (self.ROW_HEIGHT + 2) + 4
        )
        self.list_widget.setFixedHeight(min(content_height, max_height))
        self.list_widget.setMinimumWidth(270)

    def _build_footer(self, container: QWidget, kinds: set[str]) -> QHBoxLayout:
        footer = QHBoxLayout()
        footer.setContentsMargins(2, 2, 2, 0)
        footer.setSpacing(6)
        hint = QLabel("↑↓ Navigate · Enter Toggle · Esc Close", container)
        hint.setObjectName("PluginSelectorHint")
        footer.addWidget(hint, 1)
        for kind, bg, border, label in (
            ("external", self.EXTERNAL_PLUGIN_BG.name(), "#454d66", "External"),
            ("missing", self.MISSING_PLUGIN_BG.name(), "#664545", "Missing"),
        ):
            if kind in kinds:
                swatch = QLabel(container)
                swatch.setFixedSize(10, 10)
                swatch.setStyleSheet(
                    f"background: {bg}; border: 1px solid {border}; border-radius: 2px;"
                )
                kind_label = QLabel(label, container)
                kind_label.setObjectName("PluginSelectorHint")
                footer.addWidget(swatch)
                footer.addWidget(kind_label)
        return footer

    def _toggle_plugin(self, plugin_key: str) -> None:
        current = dict(self._settings.enabled_plugins)
        new_state = not current.get(plugin_key, False)
        current[plugin_key] = new_state
        self._settings.enabled_plugins = current
        button = self._row_buttons.get(plugin_key)
        if button is not None:
            self._set_toggle_visual(button, new_state)

    def _visible_rows(self) -> list[int]:
        return [
            i
            for i in range(self.list_widget.count())
            if not self.list_widget.item(i).isHidden()
        ]

    def _select_first_visible(self) -> None:
        visible = self._visible_rows()
        if visible:
            self.list_widget.setCurrentRow(visible[0])
            self.list_widget.scrollToItem(self.list_widget.item(visible[0]))
        else:
            self.list_widget.setCurrentRow(-1)

    def _move_selection(self, delta: int) -> None:
        visible = self._visible_rows()
        if not visible:
            return
        current = self.list_widget.currentRow()
        if current in visible:
            target = visible[(visible.index(current) + delta) % len(visible)]
        else:
            target = visible[0] if delta >= 0 else visible[-1]
        self.list_widget.setCurrentRow(target)
        self.list_widget.scrollToItem(self.list_widget.item(target))

    def _toggle_selected(self) -> None:
        item = self.list_widget.currentItem()
        if item is not None and not item.isHidden():
            key = item.data(Qt.ItemDataRole.UserRole)
            if isinstance(key, str):
                self._toggle_plugin(key)

    def _apply_filter(self, text: str) -> None:
        query = text.strip().lower()
        visible_count = 0
        for item, key, label_text in self._row_items:
            matches = not query or query in label_text.lower() or query in key.lower()
            item.setHidden(not matches)
            if matches:
                visible_count += 1
        self.empty_label.setVisible(visible_count == 0)
        self.list_widget.setVisible(visible_count > 0)
        self._select_first_visible()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.search_input and event.type() == QEvent.Type.KeyPress:
            assert isinstance(event, QKeyEvent)
            key = event.key()
            if key == Qt.Key.Key_Down:
                self._move_selection(1)
                return True
            if key == Qt.Key.Key_Up:
                self._move_selection(-1)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._toggle_selected()
                return True
            if key == Qt.Key.Key_Escape:
                if self.search_input.text():
                    self.search_input.clear()
                else:
                    self.close()
                return True
        return super().eventFilter(watched, event)


class PluginManagerWidget(QWidget):
    MAX_LIST_HEIGHT = _PluginSelectorMenu.MAX_LIST_HEIGHT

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

    def _create_plugin_menu(self) -> QMenu:
        return _PluginSelectorMenu(self.button)

    def show_dialog(self) -> None:
        menu = self._create_plugin_menu()
        # Align the right sides of the menu and button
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
