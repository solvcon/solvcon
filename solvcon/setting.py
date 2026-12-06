# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
Declared settings, the Python face of :class:`solvcon.core.ToggleRegistry`.

A module declares its settings once with :class:`Setting` and registers them
with :func:`declare`. Values then arrive in layers (default, user file,
session, runtime, test), and :func:`explain` tells which layer set a value::

    declare([
        Setting("pilot.theme.mode", Choice("system", "light", "dark"),
                default="system", doc="Color scheme of the pilot.",
                owner="pilot.theme", category="preference"),
    ])
    registry()["pilot.theme.mode"]
"""


import json

from . import core


__all__ = [
    'Bool',
    'Int',
    'Real',
    'String',
    'Choice',
    'Setting',
    'registry',
    'declare',
    'ns',
    'explain',
    'report',
    'run_record',
    'write_run_record',
]


class _Type(object):
    """A value type of a setting, with the validator it carries."""

    name = None

    def fields(self):
        return {'type': self.name}


class Bool(_Type):
    """A true or false value."""

    name = 'bool'


class _Number(_Type):

    def __init__(self, min=None, max=None):
        self.min = min
        self.max = max

    def fields(self):
        return dict(super().fields(), min=self.min, max=self.max)


class Int(_Number):
    """A 64-bit integer, optionally bounded on either side."""

    name = 'int'


class Real(_Number):
    """A finite real number, optionally bounded on either side."""

    name = 'real'


class String(_Type):
    """Free text. A string cannot be live; declare it lookup or latched."""

    name = 'string'


class Choice(_Type):
    """One of a closed list of names, stored as its index.

    :ivar names: The names in index order.
    """

    name = 'choice'

    def __init__(self, *names):
        self.names = tuple(names)

    def fields(self):
        return dict(super().fields(), choices=list(self.names))


class Setting(object):
    """The declaration of one setting.

    :ivar key: Dotted lowercase name; the first segment names the owning
        module.
    :ivar type: One of :class:`Bool`, :class:`Int`, :class:`Real`,
        :class:`String`, or :class:`Choice`.
    :ivar default: The only place the default lives.
    """

    def __init__(self, key, type, default, doc, owner, category='ops',
                 mode=None, layers=None, gui_only=False):
        self.key = key
        self.type = type
        self.default = default
        self._extra = {
            'doc': doc, 'owner': owner, 'category': category,
            'mode': mode or ('lookup' if isinstance(type, String)
                             else 'live'),
            'layers': layers, 'gui_only': gui_only,
        }

    def fields(self):
        """The keywords of :meth:`ToggleRegistry.declare`."""
        out = dict(self.type.fields(), key=self.key, default=self.default)
        out.update({k: v for k, v in self._extra.items() if v is not None})
        return out


def registry():
    """The process-wide registry."""
    return core.ToggleRegistry.instance


def declare(settings, reg=None):
    """Declare each :class:`Setting` in ``settings``."""
    reg = registry() if reg is None else reg
    for setting in settings:
        reg.declare(**setting.fields())


class _Namespace(object):
    """Attribute view of the keys under a prefix.

    The view's own names start with an underscore, so a key can never
    collide with them.
    """

    def __init__(self, reg, prefix):
        object.__setattr__(self, '_reg', reg)
        object.__setattr__(self, '_prefix', prefix)

    def _key(self, name):
        return f"{self._prefix}.{name}" if self._prefix else name

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        key = self._key(name)
        if key in self._reg:
            return self._reg[key]
        return _Namespace(self._reg, key)

    def __setattr__(self, name, value):
        self._reg[self._key(name)] = value

    def __repr__(self):
        return f"<settings namespace {self._prefix!r}>"


def ns(prefix, reg=None):
    """Return an attribute view of the keys under ``prefix``."""
    return _Namespace(registry() if reg is None else reg, prefix)


def explain(key, reg=None):
    """Return a short text that says why ``key`` has its value."""
    reg = registry() if reg is None else reg
    ex = reg.explain(key)
    lines = [f"{key} = {ex['value']!r}  (from the {ex['layer']} layer"
             + (f", {ex['source']}" if ex['source'] else "") + ")"]
    for layer, slot in ex['layers'].items():
        source = f"  {slot['source']}" if slot['source'] else ""
        lines.append(f"  {layer:8s} {slot['value']!r}{source}")
    if ex['restart_pending']:
        lines.append("  a saved change takes effect after restart")
    lines.append(f"  {ex['spec']['doc']} (owner {ex['spec']['owner']})")
    return "\n".join(lines)


def report(reg=None):
    """Every value that differs from its default, with its source."""
    return (registry() if reg is None else reg).report()


def run_record(parameters=None, reg=None):
    """Return the record a run saves next to its output: the problem
    parameters and every non-default setting with its source.

    :param parameters: The :class:`~solvcon.parameter.ParameterSet` of the
        application that runs, whose own record is kept, or a plain mapping.
    """
    reg = registry() if reg is None else reg
    settings = {}
    for key in reg.keys():
        ex = reg.explain(key)
        if ex['layer'] != 'default':
            settings[key] = {'value': ex['value'], 'layer': ex['layer'],
                             'source': ex['source']}
    if hasattr(parameters, 'record'):
        parameters = parameters.record()
    return {'format': 1, 'parameters': dict(parameters or {}),
            'settings': settings}


def write_run_record(path, parameters=None, reg=None):
    """Write :func:`run_record` as JSON to ``path``."""
    with open(path, 'w', encoding='utf-8') as fobj:
        json.dump(run_record(parameters, reg), fobj, indent=2,
                  sort_keys=True)
        fobj.write("\n")


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
