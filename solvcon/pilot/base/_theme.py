# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


from . import _gui_common
from . import _setting_bridge


class ThemeMenu(_gui_common.PilotFeature):
    """Build the View > Theme menu from Python over the C++ theme manager."""

    def populate_menu(self):
        # The C++ manager owns the palette, the platform backend, and the
        # capability record; this feature only presents the choices.
        mgr = self._mgr
        self._bridges = []

        self._build_group(
            "theme.mode",
            [
                ("system", "Follow system",
                 "Follow the operating system light or dark setting",
                 mgr.theme_can_follow_system),
                ("light", "Light", "Use the light palette",
                 mgr.theme_can_force_variant),
                ("dark", "Dark", "Use the dark palette",
                 mgr.theme_can_force_variant),
            ],
            base_weight=10, key="pilot.theme.mode")

        self._build_group(
            "theme.look",
            [
                ("system", "System colors",
                 "Show the platform's own colors through the native style",
                 mgr.theme_has_native_style),
                ("curated", "Curated colors",
                 "Apply the curated palette for a look that travels between"
                 " machines", True),
            ],
            base_weight=110, key="pilot.theme.look")

    def _build_group(self, group_id, items, *, base_weight, key):
        # The exclusive group lives in the C++ menu model under its id, so a
        # test reaches the actions by that handle.
        group = self._mgr.menu_model.group(group_id)
        weight = base_weight
        for choice, label, tip, enabled in items:
            # A choice the platform cannot honor is shown greyed with a note
            # rather than hidden, so the menu never offers a switch that does
            # nothing.
            full_tip = tip if enabled else \
                tip + " (not available on this platform)"
            action = _gui_common.build_action(
                self._mainWindow, label, full_tip, None,
                id="%s_%s" % (group_id, choice), checkable=True)
            action.setData(choice)
            action.setEnabled(enabled)
            group.addAction(action)
            self._mgr.menu_model.place("View/Theme", action, weight)
            weight += 10
        # A choice is saved like any other setting, the manager follows the
        # registry, and the radios follow a change made anywhere else.
        self._bridges.append(_setting_bridge.bind_setting(group, key))

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
