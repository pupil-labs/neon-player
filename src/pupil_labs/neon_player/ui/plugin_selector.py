from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QKeyEvent, QScreen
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


class PluginKind(Enum):
    BUILTIN = "builtin"
    EXTERNAL = "external"
    MISSING = "missing"

    @staticmethod
    def of(plugin_name: str) -> "PluginKind":
        try:
            cls = Plugin.get_class_by_name(plugin_name)
        except ValueError:
            return PluginKind.MISSING

        if cls.__module__.startswith(f"{Plugin.__module__}."):
            return PluginKind.BUILTIN

        return PluginKind.EXTERNAL


class _KindStyle(NamedTuple):
    tint: str
    border: str
    legend: str


# Kinds without an entry are shown untinted and have no footer legend.
_KIND_STYLES = {
    PluginKind.EXTERNAL: _KindStyle("rgba(109, 123, 224, 26)", "#454d66", "External"),
    PluginKind.MISSING: _KindStyle("rgba(224, 92, 92, 26)", "#664545", "Missing"),
}

_KIND_QSS = "".join(
    f"""
    QWidget#PluginRow[pluginKind="{kind.value}"] {{
        background: {style.tint};
        border-radius: 4px;
    }}
    QLabel#PluginKindSwatch[pluginKind="{kind.value}"] {{
        background: {style.tint};
        border: 1px solid {style.border};
        border-radius: 2px;
    }}"""
    for kind, style in _KIND_STYLES.items()
)

PLUGIN_SELECTOR_QSS = (
    """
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
    + _KIND_QSS
)


def plugin_label_lookup(cls_name: str) -> str:
    try:
        cls = Plugin.get_class_by_name(cls_name)
        return cls.get_label()
    except ValueError:
        pass

    return f"{cls_name} (missing?)"


@dataclass
class _PluginRow:
    key: str
    label: str
    item: QListWidgetItem
    toggle: QToolButton


class PluginSelectorWidget(PropertyWidget):
    """Filterable, keyboard-navigable list of plugins with enable toggles."""

    close_requested = Signal()

    MAX_LIST_HEIGHT = 360
    ROW_HEIGHT = 30

    @staticmethod
    def from_property_impl(_prop: property) -> "PluginSelectorWidget":
        return PluginSelectorWidget()

    def __init__(self) -> None:
        super().__init__()
        self._enabled_plugins: dict[str, bool] = {}
        self._rows: dict[str, _PluginRow] = {}
        self._screen: QScreen | None = None
        self._legend_widgets: list[QWidget] = []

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
        self.list_widget.setMinimumWidth(270)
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

    @property
    def value(self) -> dict[str, bool]:
        return self._enabled_plugins

    @value.setter
    def value(self, value: dict[str, bool]) -> None:
        # Keep a copy: toggling must not mutate the bound property's dict, or
        # the property setter sees no change and never runs.
        self._enabled_plugins = dict(value)
        self.list_widget.clear()
        self._rows.clear()

        kinds: set[PluginKind] = set()
        for key in sorted(value, key=lambda k: plugin_label_lookup(k).lower()):
            kind = PluginKind.of(key)
            kinds.add(kind)
            self._add_row(key, plugin_label_lookup(key), value[key], kind)

        self._update_legend(kinds)
        self._apply_filter(self.search_input.text())
        self._fit_list_height()

    def focus_search(self) -> None:
        self.search_input.setFocus()

    def set_screen(self, screen: QScreen | None) -> None:
        """Cap the list height to a fraction of `screen` from now on."""
        self._screen = screen
        self._fit_list_height()

    def _fit_list_height(self) -> None:
        max_height = self.MAX_LIST_HEIGHT
        if self._screen is not None:
            screen_height = self._screen.availableGeometry().height()
            max_height = min(max_height, int(screen_height * 0.6))
        content_height = max(
            self.ROW_HEIGHT, len(self._rows) * (self.ROW_HEIGHT + 2) + 4
        )
        self.list_widget.setFixedHeight(min(content_height, max_height))

    @staticmethod
    def _set_toggle_visual(button: QToolButton, checked: bool) -> None:
        button.setChecked(checked)
        button.setText("✓" if checked else "")

    def _add_row(
        self, key: str, label_text: str, enabled: bool, kind: PluginKind
    ) -> None:
        item = QListWidgetItem(self.list_widget)
        item.setData(Qt.ItemDataRole.UserRole, key)
        item.setSizeHint(QSize(0, self.ROW_HEIGHT))

        row_widget = QWidget()
        row_widget.setObjectName("PluginRow")
        row_widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row_widget.setProperty("pluginKind", kind.value)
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
        self._rows[key] = _PluginRow(key, label_text, item, toggle)

    def _update_legend(self, kinds: set[PluginKind]) -> None:
        for widget in self._legend_widgets:
            self.footer.removeWidget(widget)
            widget.setParent(None)
        self._legend_widgets.clear()

        for kind, style in _KIND_STYLES.items():
            if kind not in kinds:
                continue
            swatch = QLabel()
            swatch.setObjectName("PluginKindSwatch")
            swatch.setProperty("pluginKind", kind.value)
            swatch.setFixedSize(10, 10)
            kind_label = QLabel(style.legend)
            kind_label.setObjectName("PluginSelectorHint")
            for widget in (swatch, kind_label):
                self.footer.addWidget(widget)
                self._legend_widgets.append(widget)

    def _toggle_plugin(self, plugin_key: str) -> None:
        new_state = not self._enabled_plugins.get(plugin_key, False)
        self._enabled_plugins[plugin_key] = new_state

        row = self._rows.get(plugin_key)
        if row is not None:
            self._set_toggle_visual(row.toggle, new_state)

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
            self._toggle_plugin(str(item.data(Qt.ItemDataRole.UserRole)))

    def _apply_filter(self, text: str) -> None:
        query = text.strip().lower()
        visible_count = 0
        for row in self._rows.values():
            matches = (
                not query or query in row.label.lower() or query in row.key.lower()
            )
            row.item.setHidden(not matches)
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
                    self.close_requested.emit()
                return True
        return super().eventFilter(watched, event)


class PluginSelectorMenu(QMenu):
    """Popup menu hosting a `PluginSelectorWidget` bound to the recording's
    enabled plugins."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("PluginSelectorMenu")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        settings = neon_player.instance().recording_settings
        assert settings is not None, "Recording settings are required to manage plugins"
        selector = PluginSelectorWidget.from_property("enabled_plugins", settings)
        assert isinstance(selector, PluginSelectorWidget)
        self.selector = selector
        self.selector.set_screen(parent.screen())
        self.selector.close_requested.connect(self.close)

        action = QWidgetAction(self)
        action.setDefaultWidget(self.selector)
        self.addAction(action)
        self.aboutToShow.connect(self.selector.focus_search)
