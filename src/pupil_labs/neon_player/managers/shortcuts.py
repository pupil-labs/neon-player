import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QMenu, QMenuBar

from pupil_labs.neon_player.plugins import Plugin
from pupil_labs.neon_player.ui import QtShortcutType
from pupil_labs.neon_player.ui.overlays import overlay_shortcuts

logger = logging.getLogger(__name__)


class ShortcutEntry(NamedTuple):
    """Alternative key sequences for one action in the shortcut reference."""

    keys: list[QKeySequence]
    builtin: bool = True
    """False for shortcuts declared by plugins outside Neon Player."""


type ShortcutGroups = dict[str, dict[str, ShortcutEntry]]
type ShortcutDeclarations = Mapping[str, QtShortcutType | Sequence[QtShortcutType]]


def menu_shortcuts(menu: QMenu | QMenuBar) -> ShortcutGroups:
    """Read current menu shortcuts, including actions registered by plugins."""
    groups: ShortcutGroups = {}

    def collect(menu: QMenu | QMenuBar, path: str = "") -> None:
        for action in menu.actions():
            name = action.text().replace("&", "")
            submenu: QMenu | None = QMenu.menuInAction(action)
            if submenu is not None:
                collect(submenu, f"{path} / {name}" if path else name)
            elif action.shortcuts():
                groups.setdefault(path, {})[name] = ShortcutEntry(action.shortcuts())

    collect(menu)
    return groups


def update(first: ShortcutGroups, second: ShortcutGroups) -> None:
    for group, shortcuts in second.items():
        first.setdefault(group, {}).update(shortcuts)


def _is_builtin(plugin: Plugin) -> bool:
    return type(plugin).__module__.startswith("pupil_labs.neon_player.plugins.")


def _normalize(
    keys: QtShortcutType | Sequence[QtShortcutType],
) -> list[QKeySequence]:
    # A string is a single shortcut, not a sequence of alternatives.
    if isinstance(keys, str) or not isinstance(keys, Sequence):
        keys = [keys]

    return [QKeySequence(el) for el in keys]


def _registry(
    declarations: Mapping[str, ShortcutDeclarations], builtin: bool = True
) -> ShortcutGroups:
    return {
        group: {
            description: ShortcutEntry(_normalize(keys), builtin)
            for description, keys in shortcuts.items()
        }
        for group, shortcuts in declarations.items()
    }


def collect_plugin_shortcuts(plugin: Plugin) -> ShortcutGroups:
    shortcuts = plugin.get_shortcuts()
    if not shortcuts:
        return {}

    return _registry({plugin.get_label(): shortcuts}, _is_builtin(plugin))


class ShortcutManager:
    def __init__(self, menu_bar: QMenuBar) -> None:
        self.menu_bar = menu_bar
        declarations: dict[str, ShortcutDeclarations] = {
            "Help": {
                "Keyboard shortcuts (outside text fields)": "?",
            },
            "Welcome": {
                "Recent recordings": "R",
            },
            "Overlays (PiP / icons focused)": overlay_shortcuts(),
            "Recent recordings": {
                "Move selection up": [Qt.Key.Key_Up, "K"],
                "Move selection down": [Qt.Key.Key_Down, "J"],
                "Open selected recording": [Qt.Key.Key_Return, Qt.Key.Key_Enter],
                "Search (table focused)": Qt.Key.Key_Slash,
                "Clear search / focus table": Qt.Key.Key_Escape,
            },
        }
        self.builtin_shortcuts = _registry(declarations)

    def collect_shortcuts(
        self,
        plugins: Iterable[Plugin],
    ) -> ShortcutGroups:
        shortcuts = menu_shortcuts(self.menu_bar)
        update(shortcuts, self.builtin_shortcuts)
        for plugin in plugins:
            try:
                update(shortcuts, collect_plugin_shortcuts(plugin))
            except Exception:
                logger.exception("Could not read shortcuts for %s", plugin.get_label())

        return shortcuts
