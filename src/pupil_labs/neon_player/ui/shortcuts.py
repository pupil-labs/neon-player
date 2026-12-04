from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShowEvent
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMenu,
    QMenuBar,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


def menu_shortcuts(menu: QMenu | QMenuBar) -> dict[str, dict[str, list[QKeySequence]]]:
    """Read current menu shortcuts, including actions registered by plugins."""
    groups: dict[str, dict[str, list[QKeySequence]]] = {}

    def collect(menu: QMenu | QMenuBar, path: str = "") -> None:
        for action in menu.actions():
            name = action.text().replace("&", "")
            submenu: QMenu | None = QMenu.menuInAction(action)
            if submenu is not None:
                collect(submenu, f"{path} / {name}" if path else name)
            elif action.shortcuts():
                groups.setdefault(path, {})[name] = action.shortcuts()

    collect(menu)
    return groups


class ShortcutsDialog(QDialog):
    def __init__(
        self,
        groups: dict[str, dict[str, list[QKeySequence]]],
        parent: QWidget | None = None,
        *,
        plugin_entries: set[tuple[str, str]] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setStyleSheet("""
            QDialog, QScrollArea, #ShortcutContent { background: #1c2021; }
            QLabel { color: #ededef; }
            QLabel#ShortcutTitle { font-size: 16pt; font-weight: bold; }
            QLabel#ShortcutHeading { font-size: 13pt; font-weight: bold; }
            QLabel#ShortcutKey {
                background: #6d7be0; color: white;
                border-radius: 4px; padding: 3px 7px;
            }
            QLabel#ShortcutKey[plugin="true"] { background: #32766f; }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        title = QLabel("Keyboard Shortcuts")
        title.setObjectName("ShortcutTitle")
        layout.addWidget(title)

        content = QWidget()
        content.setObjectName("ShortcutContent")
        columns_layout = QHBoxLayout(content)
        columns_layout.setContentsMargins(0, 12, 0, 12)
        columns_layout.setSpacing(28)
        columns = [QVBoxLayout() for _ in range(3)]
        for column in columns:
            column.setSpacing(28)
            columns_layout.addLayout(column, 1)
        for group, shortcuts in groups.items():
            section = QGridLayout()
            section.setHorizontalSpacing(14)
            section.setVerticalSpacing(13)
            heading = QLabel(group)
            heading.setTextFormat(Qt.TextFormat.PlainText)
            heading.setObjectName("ShortcutHeading")
            section.addWidget(heading, 0, 0, 1, 2)
            for row, (description, keys) in enumerate(shortcuts.items(), start=1):
                label = QLabel(description)
                label.setTextFormat(Qt.TextFormat.PlainText)
                label.setWordWrap(True)
                badges = QHBoxLayout()
                badges.setSpacing(6)
                for key in keys:
                    badge = QLabel(key.toString(QKeySequence.SequenceFormat.NativeText))
                    badge.setTextFormat(Qt.TextFormat.PlainText)
                    badge.setObjectName("ShortcutKey")
                    badge.setProperty(
                        "plugin", (group, description) in (plugin_entries or ())
                    )
                    badges.addWidget(badge)
                section.addWidget(label, row, 0)
                section.addLayout(badges, row, 1, Qt.AlignmentFlag.AlignRight)
            section.setColumnStretch(0, 1)
            column = min(columns, key=lambda column: column.sizeHint().height())
            column.addLayout(section)
        for column in columns:
            column.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(content)
        layout.addWidget(scroll)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.ensurePolished()
        for badge in content.findChildren(QLabel, "ShortcutKey"):
            badge.setMinimumHeight(badge.sizeHint().height())
        for child_layout in content.findChildren(QLayout):
            child_layout.invalidate()
        layout.invalidate()
        width = 1080
        margins = layout.contentsMargins()
        height = content.heightForWidth(width - margins.left() - margins.right())
        chrome_height = (
            layout.minimumSize().height() - scroll.minimumSizeHint().height()
        )
        max_height = round(parent.height() * 0.9) if parent is not None else 600
        self.resize(width, min(max_height, height + chrome_height))

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        # Screen constraints and native control heights are now applied.
        scroll = self.findChild(QScrollArea)
        assert scroll is not None
        content = scroll.widget()
        assert content is not None
        # Ignore a temporary vertical scrollbar when measuring wrapped content.
        height = content.heightForWidth(scroll.maximumViewportSize().width())
        chrome_height = self.height() - scroll.viewport().height()
        parent = self.parentWidget()
        max_height = round(parent.height() * 0.9) if parent is not None else 600
        self.resize(self.width(), min(max_height, height + chrome_height))
