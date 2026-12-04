# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The group of the mesh tool column that says where the mesh comes
from.

Each kind of source has one form, listed once in :data:`KINDS`; the
Source group shows the form of the kind picked."""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QPushButton,
                               QRadioButton, QVBoxLayout, QWidget)

from ...pilot import panel

from . import _examples
from . import _source

__all__ = [
    'ExampleForm',
    'GmshForm',
    'KINDS',
    'SourceGroup',
]


class _Form(object):
    """What every form of a kind of source does.

    A form shows a source of its kind, reads one back, and says what is
    wrong with it.  It asks its owner for a build through
    :attr:`requested`: at once when something is picked if
    :attr:`BUILDS_ON_PICK`, or when Apply is pressed otherwise.
    """

    #: The kind of source, a key of :data:`~._source.SOURCES`.
    KIND = None
    #: What the choice of the Source group reads for the kind.
    LABEL = ""
    #: Whether a pick builds at once, rather than an Apply.
    BUILDS_ON_PICK = True

    def _init_form(self):
        #: Owner-supplied callback fired with ``(source, errors)`` when the
        #: form asks for a build; ``errors`` names the fields whose text no
        #: source can hold.
        self.requested = None

    def show(self, source):
        """Fill the form from a source of its kind."""
        raise NotImplementedError

    def read(self):
        """Return ``(source, errors)``: the source the form holds, and
        what is wrong with fields the source could not take."""
        raise NotImplementedError

    def show_errors(self, errors):
        """Say what is wrong, ``{field: message}``, with ``'build'`` for a
        failed build; an empty mapping clears it."""
        panel.say(self._error, "\n".join(errors.values()))

    def error_text(self):
        """Return what the form says is wrong, or an empty string."""
        return "" if self._error.isHidden() else self._error.text()

    def show_built(self, source):
        """Follow the source of the mesh now shown, of any kind."""
        if self.KIND == source.KIND:
            self.show(source)

    def submit(self):
        """Ask the owner to build what the form holds."""
        if self.requested is not None:
            self.requested(*self.read())


class ExampleForm(_Form, QWidget):
    """The built-in examples, one of which builds when picked."""

    KIND = 'example'
    LABEL = "Example"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_form()
        #: The :class:`~._examples.ExampleList`.
        self.examples = _examples.ExampleList()
        self.examples.picked = lambda _name: self.submit()
        self._error = panel.message("fieldError")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.examples)
        layout.addWidget(self._error)

    def show(self, source):
        self.examples.select(source.name)

    def read(self):
        name = self.examples.current_name()
        return _source.ExampleSource(name=name or _source.EXAMPLES[0][1]), {}


class GmshForm(_Form, QWidget):
    """The path of a Gmsh file, which builds when Browse picks it."""

    KIND = 'gmsh'
    LABEL = "Gmsh file"
    EMPTY = "No file picked"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_form()
        #: Owner-supplied callback called with the path shown when Browse is
        #: pressed; it returns the path picked or an empty string.
        self.pick_file = None
        self._path = ''
        #: The path, elided in the middle to keep the file name.
        self.path = panel.ElidedLabel(mode=Qt.ElideMiddle)
        self.path.setObjectName("caption")
        self.path.set_full_text(self.EMPTY)
        browse = QPushButton("Browse...")
        browse.setObjectName("secondary")
        browse.setToolTip("Pick a Gmsh .msh file")
        browse.clicked.connect(self._on_browse)
        self._error = panel.message("fieldError")
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(row)
        layout.addWidget(self._error)

    def show(self, source):
        self._path = source.path
        self.path.set_full_text(source.path or self.EMPTY)

    def read(self):
        return _source.GmshSource(path=self._path), {}

    def _on_browse(self):
        if self.pick_file is None:
            return
        path = self.pick_file(self._path)
        if path:
            self.show(_source.GmshSource(path=path))
            self.submit()


#: The form of every kind of source, in the order of the choice.
KINDS = (ExampleForm, GmshForm)


class SourceGroup(panel.ColumnGroup):
    """Where the mesh comes from: a choice of the kinds of :data:`KINDS`
    over the form of the kind picked."""

    def __init__(self, parent=None):
        super().__init__("Source", parent)
        #: Owner-supplied callback fired with a kind of source on a pick.
        self.kind_picked = None
        grid = self._body_grid()

        self._choice = QButtonGroup(self)
        row = QHBoxLayout()
        row.setSpacing(10)
        self._radios = {}
        for it, cls in enumerate(KINDS):
            radio = QRadioButton(cls.LABEL)
            self._choice.addButton(radio, it)
            self._radios[cls.KIND] = radio
            row.addWidget(radio)
        row.addStretch(1)
        grid.addLayout(row, 0, 0)
        self._choice.idClicked.connect(self._on_choice)

        #: The forms by kind.
        self.forms = {}
        for it, cls in enumerate(KINDS, 1):
            self.forms[cls.KIND] = form = cls()
            grid.addWidget(form, it, 0)

    def kind(self):
        """Return the kind of source picked."""
        return KINDS[self._choice.checkedId()].KIND

    def form(self):
        """Return the form of the kind picked."""
        return self.forms[self.kind()]

    def show_kind(self, kind):
        """Pick a kind of source and show its form, without the callback.
        """
        with QSignalBlocker(self._choice):
            self._radios[kind].setChecked(True)
        for name, form in self.forms.items():
            form.setVisible(kind == name)
        self.set_summary(self.forms[kind].LABEL)

    def _on_choice(self, index):
        kind = KINDS[index].KIND
        self.show_kind(kind)
        if self.kind_picked is not None:
            self.kind_picked(kind)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
