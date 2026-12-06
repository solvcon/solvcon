# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
Two-way binding between a Qt widget and a declared setting.
"""

import weakref

import shiboken6
from PySide6 import QtCore, QtGui, QtWidgets

from ...core import ToggleRegistry
from . import _gui_common


__all__ = [
    'SettingBridge',
    'bind_setting',
]


class SettingBridge(QtCore.QObject):
    """Bind one widget to one key of the settings registry.

    A widget edit writes ``layer`` (the user layer by default, which the
    registry saves). A registry change, from any thread, reaches the widget on
    the UI thread. When a higher layer holds the key, the widget shows the
    effective value and its tooltip names the layer and source in force, so an
    edit that cannot take effect is visible as such.

    The bridge is parented to its widget, so its subscription lives exactly as
    long as the widget.

    Supported widgets: a checkable ``QAction`` or ``QCheckBox`` for a bool, a
    ``QActionGroup`` (each action's ``data`` is a choice name) or a
    ``QComboBox`` (each item's data is a choice name) for a choice, and a
    ``QSpinBox`` for an int. A value the declaration rejects is reported in
    the transcript and the widget returns to the effective value.
    """

    _changed = QtCore.Signal()

    def __init__(self, widget, key, layer='user', registry=None, save=True):
        super().__init__(widget)
        self._widget = widget
        self._key = key
        self._layer = layer
        self._save = save and layer == 'user'
        self._reg = ToggleRegistry.instance if registry is None else registry
        self._tooltip = self._get_tooltip()
        self._changed.connect(self._refresh, QtCore.Qt.QueuedConnection)
        self._watch = self._reg.on_change(key, self._make_callback())
        widget.destroyed.connect(self._release)
        self._connect()
        self._refresh()

    def _make_callback(self):
        # A QWidget deletes its children before it emits destroyed, so the
        # registry must not keep the bridge alive, and a bridge Qt already
        # deleted drops its subscription at the next change.
        ref = weakref.ref(self)

        def callback(change):
            bridge = ref()
            if bridge is None:
                return
            if not shiboken6.isValid(bridge):
                bridge._release()
                return
            bridge._changed.emit()

        return callback

    def _release(self, *args):
        self._watch = None

    def _get_tooltip(self):
        if isinstance(self._widget, QtGui.QActionGroup):
            return ""
        return self._widget.toolTip()

    def _set_tooltip(self, text):
        if isinstance(self._widget, QtGui.QActionGroup):
            for act in self._widget.actions():
                act.setToolTip(text or act.text())
        else:
            self._widget.setToolTip(text)

    def _connect(self):
        w = self._widget
        if isinstance(w, QtGui.QActionGroup):
            w.triggered.connect(lambda act: self._write(act.data()))
        elif isinstance(w, QtGui.QAction):
            w.toggled.connect(self._write)
        elif isinstance(w, QtWidgets.QCheckBox):
            w.toggled.connect(self._write)
        elif isinstance(w, QtWidgets.QComboBox):
            w.activated.connect(lambda i: self._write(w.itemData(i)))
        elif isinstance(w, QtWidgets.QSpinBox):
            w.valueChanged.connect(self._write)
        else:
            raise TypeError(f"cannot bind a {type(w).__name__} to a setting")

    def _show(self, value):
        w = self._widget
        blocker = QtCore.QSignalBlocker(w)
        if isinstance(w, QtGui.QActionGroup):
            for act in w.actions():
                act.setChecked(act.data() == value)
        elif isinstance(w, (QtGui.QAction, QtWidgets.QCheckBox)):
            w.setChecked(bool(value))
        elif isinstance(w, QtWidgets.QComboBox):
            w.setCurrentIndex(w.findData(value))
        else:
            w.setValue(int(value))
        del blocker

    def _write(self, value):
        if self._watch is None:
            return
        try:
            self._reg.set(self._key, value, layer=self._layer,
                          source='pilot')
        except ValueError as exc:
            # The widget allowed what the declaration does not; put the
            # effective value back and tell the user why.
            _gui_common.write_message(str(exc))
            self._refresh()
            return
        if self._save:
            try:
                self._reg.save_user_file()
            except RuntimeError:
                # A file of a newer format stays read only; the choice lasts
                # the session.
                pass
        # Show the effective value at once: a higher layer may hold the key,
        # in which case no change fires and the widget must snap back.
        self._refresh()

    def _refresh(self):
        if self._watch is None:
            return
        ex = self._reg.explain(self._key)
        self._show(ex['value'])
        layers = ['default', 'user', 'session', 'runtime', 'test']
        if layers.index(ex['layer']) > layers.index(self._layer):
            source = f" ({ex['source']})" if ex['source'] else ""
            self._set_tooltip(
                f"Set by the {ex['layer']} layer{source}; a change here "
                f"takes effect once that layer lets go.")
        else:
            self._set_tooltip(self._tooltip)


def bind_setting(widget, key, layer='user', registry=None, save=True):
    """Bind ``widget`` to ``key`` and return the :class:`SettingBridge`."""
    return SettingBridge(widget, key, layer=layer, registry=registry,
                         save=save)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
