# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Read a mesh document out into what the widgets of the viewer show."""

import collections

from . import _inspect

__all__ = [
    'Summary',
    'head',
    'summary',
]


#: What the card shows: the ``(label, text)`` rows and the note ``(text,
#: tone)`` under them, or None.
Summary = collections.namedtuple('Summary', ['rows', 'note'])


def _num(value):
    return f"{value:.4g}"


def _clock(seconds):
    return (f"{seconds * 1e3:.1f} ms" if seconds < 1.0
            else f"{seconds:.2f} s")


def summary(document):
    """Return the :class:`Summary` the card shows of a document: its mesh,
    and the findings of the checks, or why the last build failed.

    :param document: The :class:`~._document.MeshDocument`.
    """
    report = document.report
    rows = () if report is None else _rows(document.source, report)
    if document.failure:
        note = (f"Not built: {document.failure}", 'bad')
    elif report is None:
        note = None
    elif report.findings:
        tone, text = report.findings[0]
        more = len(report.findings) - 1
        note = (text + (f"; {more} more" if more else ""), tone)
    else:
        note = ("Checks pass", 'good')
    return Summary(rows=rows, note=note)


def _rows(source, report):
    cells = _inspect.cell_text(report.cells)
    if len(report.cells) != 1:
        cells = f"{report.ncell} ({cells})" if cells else str(report.ncell)
    rows = [("mesh", source.title()),
            ("dim", f"{report.ndim}D"),
            ("cells", cells),
            ("nodes", str(report.nnode)),
            ("faces", str(report.nface))]
    if report.lower:
        # A no-break space keeps each interval on one line of the card.
        rows.append(("box", " x ".join(
            f"[{_num(lo)},\u00a0{_num(hi)}]"
            for lo, hi in zip(report.lower, report.upper))))
    if report.volumes:
        lo, hi = report.volumes
        rows.append(("cell area" if 2 == report.ndim else "cell volume",
                     f"{_num(lo)} to {_num(hi)}"))
    rows.append(("boundaries", str(len(report.boundaries))))
    return tuple(rows)


def head(document):
    """Return ``(name, status)`` of the head over the view: the name of the
    mesh shown, and how its last build went.

    :param document: The :class:`~._document.MeshDocument`.
    """
    name = "No mesh" if document.source is None else document.source.title()
    if document.failure:
        status = "last build failed"
    elif document.built is None:
        status = ""
    else:
        status = f"built in {_clock(document.built.seconds)}"
    return name, status

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
