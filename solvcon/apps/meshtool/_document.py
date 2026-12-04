# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""One mesh and the history of what built it."""

import dataclasses
import time

from . import _inspect
from . import _source

__all__ = [
    'BuildEntry',
    'MeshDocument',
]


@dataclasses.dataclass(frozen=True)
class BuildEntry(object):
    """One attempt to build a source into a document.

    :ivar source: The source tried, of :mod:`._source`.
    :ivar seconds: How long the build took.
    :ivar error: Why the build failed, or an empty string.
    """

    source: object
    seconds: float = 0.0
    error: str = ''


class MeshDocument(object):
    """The mesh the viewer shows, the source it came from, what the checks
    found on it, and every build tried, failed ones too.

    A failed build leaves the mesh, its source, and its report as they
    were.  Every build, failed or not, is told to the :attr:`listeners`,
    so whatever shows the document follows a build from anywhere.
    """

    def __init__(self):
        #: The :class:`~solvcon.core.StaticMesh`, or None before the first
        #: build.
        self.mesh = None
        #: The source of :attr:`mesh`, or None.
        self.source = None
        #: The :class:`~._inspect.MeshReport` of :attr:`mesh`, or None.
        self.report = None
        #: The :class:`BuildEntry` that built :attr:`mesh`, or None.
        self.built = None
        #: Every :class:`BuildEntry`, oldest first.
        self.history = []
        #: Callables called with the :class:`BuildEntry` of every build,
        #: after the document took it.
        self.listeners = []

    def build(self, source):
        """Build a source into the document.

        :param source: A source of :mod:`._source`.
        :return: The :class:`BuildEntry` of the attempt.
        """
        start = time.perf_counter()
        try:
            mh = source.build()
        except (ValueError, RuntimeError, OSError) as error:
            entry = BuildEntry(source, time.perf_counter() - start,
                               str(error))
        else:
            entry = BuildEntry(source, time.perf_counter() - start)
            self.mesh, self.source, self.built = mh, source, entry
            self.report = _inspect.inspect(mh)
        self.history.append(entry)
        for listener in list(self.listeners):
            listener(entry)
        return entry

    @property
    def failure(self):
        """Why the last build failed, or an empty string after one that
        built."""
        return self.history[-1].error if self.history else ''

    def latest(self, kind):
        """Return the source of a kind built last, or its defaults.

        :param kind: A key of :data:`~._source.SOURCES`.
        """
        for entry in reversed(self.history):
            if kind == entry.source.KIND and not entry.error:
                return entry.source
        return _source.SOURCES[kind]()

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
