# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The group of the mesh tool column that says where the mesh comes
from.

Each kind of source has one form, listed once in :data:`KINDS`; the
Source group shows the form of the kind picked."""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QHBoxLayout,
                               QPushButton, QRadioButton, QVBoxLayout,
                               QWidget)

from ...pilot import panel

from . import _examples
from . import _source

__all__ = [
    'ExampleForm',
    'GmshForm',
    'KINDS',
    'RectangleForm',
    'SourceGroup',
]


_RECT = _source.RectangleSource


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


class RectangleForm(_Form, panel.SetupGroup):
    """The rectangle mesher: the extent, the cells along each side, and
    the cell type, built when Apply is pressed or Return is typed.
    """

    KIND = 'rect'
    LABEL = "Rectangle"
    BUILDS_ON_PICK = False
    # The form sits in the Source group, so it keeps no margins of its own.
    MARGINS = (0, 4, 0, 0)
    SETUP = _RECT
    KEYS = _RECT.KEYS
    # The messages and the form say the same words for a field.
    LABELS = {key: (_RECT.TITLES[key].lower(),
                    f"{_RECT.TITLES[key]} of the rectangle")
              for key in _RECT.KEYS}

    def __init__(self, parent=None):
        super().__init__("Rectangle", parent)
        self._init_form()
        # The Source group heads the form.
        self._head.hide()
        self._summary.hide()
        self._built = False
        self.edited = self._show_hint
        self._cells = QComboBox()
        for key, text in _RECT.CELL_TYPES.items():
            self._cells.addItem(text, key)
        self._cells.setToolTip("The cells the rectangle is cut into")
        self._cells.currentIndexChanged.connect(self._on_edit)
        panel.guard_wheel(self._cells)
        self._add_row("cell type", self._cells, self._cells.toolTip())
        self._add_messages()
        apply = QPushButton("Apply")
        apply.setObjectName("primary")
        apply.setToolTip("Build the rectangle (Return)")
        apply.clicked.connect(self.submit)
        self._grid.addWidget(apply, self._row, 1, Qt.AlignRight)
        self._row += 1

    def show(self, source):
        self.show_setup(source)
        with QSignalBlocker(self._cells):
            self._cells.setCurrentIndex(
                self._cells.findData(source.cell_type))
        self._show_hint()

    def read(self):
        values, errors = panel.SetupGroup.read(self)
        values['cell_type'] = self._cells.currentData()
        return (self._applied or _RECT()).replace(**values), errors

    def show_errors(self, errors):
        for key, field in self.fields.items():
            field.set_invalid(key in errors)
        _Form.show_errors(self, errors)

    def show_built(self, source):
        self._built = self.KIND == source.KIND
        super().show_built(source)
        self._show_hint()

    def is_dirty(self):
        if self._applied is None:
            return False
        source, errors = self.read()
        return bool(errors) or source != self._applied

    def _show_hint(self):
        # Apply builds the form when it is edited, or when the mesh shown
        # did not come from it.
        text = ("Edited: Apply builds it." if self.is_dirty() else
                "" if self._built else "Apply builds this rectangle.")
        panel.say(self._hint, text)


#: The form of every kind of source, in the order of the choice.
KINDS = (ExampleForm, RectangleForm, GmshForm)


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
