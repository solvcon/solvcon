# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The control column of the mesh tool."""

from PySide6.QtCore import QEvent
from PySide6.QtGui import QColor

from ... import pilot
from ...pilot import _style, panel

from . import _forms

__all__ = [
    'ControlColumn',
    'SummaryCard',
]


class SummaryCard(panel.ResultsCard):
    """The figures of the mesh shown, over the findings of the checks.

    :meth:`show_results` takes a :class:`~._presenter.Summary`, or None to
    blank the card.
    """

    BLANK = "No mesh"
    #: The warning hue of the console, stepped until it reads on the card.
    WARN = QColor("#b8860b")

    def __init__(self, parent=None):
        super().__init__(parent)
        # The caption rule of the card outranks its tone rules.
        self._note.setObjectName("checks")
        self._tone = "muted"

    def show_results(self, results):
        # The shared card reads tables of computed against exact values,
        # says "No run" when blank, has no warn tone, and lets a long value
        # widen the column, so this card fills its own rows.
        if results is None:
            self._clear()
            panel.say(self._note, self.BLANK)
            self._set_tone("muted")
            return
        if self._shape != self._shape_of(results):
            self._rebuild(results)
            for value in self._rows.values():
                # A long value wraps rather than widen the column.
                value.setWordWrap(True)
        for label, text in results.rows:
            self._rows[label].setText(text)
        text, tone = results.note if results.note else ("", "")
        panel.say(self._note, text)
        self._set_tone(tone or "muted")

    def changeEvent(self, event):
        super().changeEvent(event)
        if QEvent.PaletteChange == event.type():
            self._set_tone(self._tone)

    def _set_tone(self, tone):
        self._tone = tone
        sheet = ""
        if 'warn' == tone:
            ink = _style.AppInk(self)
            color = _style.legible(ink, self.WARN, *ink.grounds())
            sheet = f"color: {color.name()};"
        if sheet != self._note.styleSheet():
            self._note.setStyleSheet(sheet)
        pilot.set_style_property(self._note, "tone", tone)


class ControlColumn(panel.ControlColumn):
    """The control column: the summary card over where the mesh comes
    from and what the view draws."""

    def __init__(self, parent=None):
        self.source = _forms.SourceGroup()
        self.display = _forms.DisplayGroup()
        super().__init__(SummaryCard(), (self.source, self.display),
                         self.source, parent)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
