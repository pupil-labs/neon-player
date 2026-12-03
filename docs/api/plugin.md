!!! info "Plugin API"
    The classes and methods listed below form the public API, which is recommended
    for extending the functionality of Neon Player. Since Neon Player uses PySide6
    under the hood, a plugin can technically reach other application and Qt
    components too. However, those undocumented parts may change without notice and
    are not guaranteed to be compatible with the future releases of Neon Player.

    If the currently available methods are not sufficient for your use case, feel
    free to [open an issue](https://github.com/pupil-labs/neon-player/issues) in
    the GitHub repository.

## Keyboard shortcuts

Open **Help → Keyboard shortcuts**, or press **?** outside a text-entry field,
to see the shortcut reference. Menu shortcuts registered with `register_action`
(or `register_timeline_action`) are included automatically. If an Events shortcut
is configured as `?`, it takes precedence while the timeline has focus; use the
Help menu to open the reference in that case.

For shortcuts handled directly by a plugin (for example via `QShortcut` or a
timeline key handler), override `get_shortcuts`:

```python
def get_shortcuts(self) -> dict[str, str]:
    return {
        "Previous external camera frame": "Shift+H",
        "Next external camera frame": "Shift+L",
    }
```

Return action descriptions mapped to display-ready key labels. Include any focus
requirement in the description, such as `Create event (timeline focused)`.
Declarations are grouped under the plugin's label and read from enabled plugins
each time the window opens, so they can reflect configurable bindings. This method
only documents shortcuts; the plugin remains responsible for handling the keys.

::: pupil_labs.neon_player.Plugin
    options:
        inherited_members: false
        members:
            - app
            - job_manager
            - headless
            - recording
            - render_layer
            - get_timeline
            - global_properties
            - on_recording_loaded
            - on_disabled
            - render
            - trigger_scene_update
            - get_scene_idx_for_time
            - is_time_gray
            - get_global_cache_path
            - get_cache_path
            - load_cached_json
            - save_cached_json
            - add_dynamic_action
            - get_shortcuts
            - register_action
            - unregister_action
            - register_timeline_action
            - unregister_timeline_action
            - register_data_point_action
            - unregister_data_point_action
            - user_confirm
