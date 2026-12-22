from typing import cast

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)
from qt_property_widgets.widgets import PropertyWidget

from pupil_labs import neon_player
from pupil_labs.neon_player import Plugin

PLUGIN_SELECTOR_QSS = """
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


def plugin_label_lookup(cls_name: str) -> str:
    try:
        cls = Plugin.get_class_by_name(cls_name)
        return cls.get_label()
    except ValueError:
        pass

    return f"{cls_name} (missing?)"


class PluginToggleWidget(PropertyWidget):
    value_changed = Signal(object)

    MAX_LIST_HEIGHT = 360
    ROW_HEIGHT = 30
    EXTERNAL_PLUGIN_BG = QColor("#252a38")
    MISSING_PLUGIN_BG = QColor("#332225")

    @staticmethod
    def from_property_impl(_prop: property) -> "PluginToggleWidget":
        return PluginToggleWidget()

    def __init__(self) -> None:
        super().__init__()
        self._enabled_plugins: dict[str, bool] = {}
        self._row_buttons: dict[str, QToolButton] = {}
        self._row_items: list[tuple[QListWidgetItem, str, str]] = []

        self.setObjectName("PluginSelectorMenu")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        container = QWidget(self)
        container.setObjectName("PluginSelectorContainer")
        container.setStyleSheet(PLUGIN_SELECTOR_QSS)
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(8, 8, 8, 6)
        container_layout.setSpacing(6)
        self.grid_layout.addWidget(container, 0, 0)

        self.search_input = QLineEdit(container)
        self.search_input.setObjectName("PluginFilterInput")
        self.search_input.setPlaceholderText("Filter plugins...")
        self.search_input.setClearButtonEnabled(True)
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

        container_layout.addWidget(self.list_widget)

        self.empty_label = QLabel("No matching plugins", container)
        self.empty_label.setObjectName("PluginSelectorEmpty")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setVisible(False)
        container_layout.addWidget(self.empty_label)

        self.footer = QHBoxLayout()
        self.footer.setContentsMargins(2, 2, 2, 0)
        self.footer.setSpacing(6)
        hint = QLabel("↑↓ Navigate · Enter Toggle · Esc Close")
        hint.setObjectName("PluginSelectorHint")
        self.footer.addWidget(hint, 1)
        container_layout.addLayout(self.footer)

        self.search_input.textChanged.connect(self._apply_filter)
        self._select_first_visible()

    @property
    def value(self) -> dict[str, bool]:
        return self._enabled_plugins

    @value.setter
    def value(self, value: dict[str, bool]) -> None:
        self._enabled_plugins = dict(value)
        kinds = self._populate_rows(value)
        self._update_footer(kinds)

    def focus_search(self) -> None:
        self.search_input.setFocus()

    @staticmethod
    def _set_toggle_visual(button: QToolButton, checked: bool) -> None:
        button.setChecked(checked)
        button.setText("✓" if checked else "")

    def _populate_rows(self, enabled_plugins: dict[str, bool]) -> set[str]:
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

    def adjust_size(self, anchor: QWidget) -> None:
        max_height = self.MAX_LIST_HEIGHT
        screen = anchor.screen()
        if screen is not None:
            max_height = min(max_height, int(screen.availableGeometry().height() * 0.6))
        content_height = max(
            self.ROW_HEIGHT, len(self._row_items) * (self.ROW_HEIGHT + 2) + 4
        )
        self.list_widget.setFixedHeight(min(content_height, max_height))
        self.list_widget.setMinimumWidth(270)

    def _update_footer(self, kinds: set[str]) -> QHBoxLayout:
        for kind, bg, border, label in (
            ("external", self.EXTERNAL_PLUGIN_BG.name(), "#454d66", "External"),
            ("missing", self.MISSING_PLUGIN_BG.name(), "#664545", "Missing"),
        ):
            if kind in kinds:
                swatch = QLabel("")
                swatch.setFixedSize(10, 10)
                swatch.setStyleSheet(
                    f"background: {bg}; border: 1px solid {border}; border-radius: 2px;"
                )
                kind_label = QLabel(label)
                kind_label.setObjectName("PluginSelectorHint")
                self.footer.addWidget(swatch)
                self.footer.addWidget(kind_label)
        return self.footer

    def _toggle_plugin(self, plugin_key: str) -> None:
        new_state = not self._enabled_plugins.get(plugin_key, False)
        self._enabled_plugins[plugin_key] = new_state

        button = self._row_buttons.get(plugin_key)
        if button is not None:
            self._set_toggle_visual(button, new_state)

        self.value_changed.emit(self._enabled_plugins)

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


class PluginToggleMenu(QMenu):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        app = neon_player.instance()
        settings = app.recording_settings
        assert settings is not None, "Recording settings are required to manage plugins"
        self.form = cast(
            PluginToggleWidget,
            PluginToggleWidget.from_property("enabled_plugins", settings),
        )
        assert self.form is not None, "Enabled plugins must have a property form"
        self.form.adjust_size(parent)
        self.form.search_input.installEventFilter(self)
        layout = self.form.layout()
        assert layout is not None, "Plugin manager form must have a layout"
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(5)

        action = QWidgetAction(self)
        action.setDefaultWidget(self.form)
        self.addAction(action)
        self.aboutToShow.connect(self.form.focus_search)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.form.search_input and event.type() == QEvent.Type.KeyPress:
            assert isinstance(event, QKeyEvent)
            key = event.key()
            if key == Qt.Key.Key_Down:
                self.form._move_selection(1)
                return True
            if key == Qt.Key.Key_Up:
                self.form._move_selection(-1)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.form._toggle_selected()
                return True
            if key == Qt.Key.Key_Escape:
                if self.form.search_input.text():
                    self.form.search_input.clear()
                else:
                    self.close()
                return True
        return super().eventFilter(watched, event)
