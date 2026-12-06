# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
Declared parameters of an application run.

This module is for applications only.  An application, built in under
:mod:`solvcon.apps` or written outside solvcon, declares the parameters of
the problem it solves here.  The library code of solvcon (the solvers, the
mesh, the pilot) declares none; it reads a set only through the interface of
:class:`ParameterSet`.  See doc/source/application/index.md for what an
application is.

A parameter set is a frozen dataclass whose fields are declared with
:func:`real`, :func:`integer`, and :func:`choice`.  Each declaration carries
the title a form and a message use, the closed range or the choices, and the
group of the form it belongs to.  The :func:`schema` decorator builds the
dataclass and derives the tables the pilot forms read (``FIELDS``,
``TITLES``, ``RANGES``, ``INTEGERS``, ``CHOICES``, ``GROUPS``), so one
declaration feeds the form, the check, and the run record.

Parameters are not settings.  A setting tunes how solvcon behaves and lives
in the settings registry; a parameter poses the problem a run solves and
travels with the run in :meth:`ParameterSet.record`.
"""

import dataclasses
import math
import numbers

__all__ = [
    'ParameterSet',
    'choice',
    'integer',
    'number_text',
    'real',
    'schema',
]

_KEY = 'solvcon.parameter'


def number_text(value):
    """Return ``value`` as short as it reads, ``1e-6`` and not ``1e-06``.

    :param value: The number.
    """
    text = f"{value:g}"
    if 'e' in text:
        mantissa, exponent = text.split('e')
        text = f"{mantissa}e{int(exponent)}"
    return text


def _field(default, title, group, kind, **extra):
    meta = {'title': title, 'group': group, 'kind': kind, **extra}
    return dataclasses.field(default=default, metadata={_KEY: meta})


def real(default, title, lo, hi, group=''):
    """Declare a real parameter in the closed range ``[lo, hi]``.

    :param default: The value of a fresh set.
    :param title: What a form and a message call the parameter.
    :param group: The form group the parameter belongs to.
    """
    return _field(default, title, group, 'real', range=(lo, hi))


def integer(default, title, lo, hi, group=''):
    """Declare a whole-number parameter in the closed range ``[lo, hi]``."""
    return _field(default, title, group, 'integer', range=(lo, hi))


def choice(default, title, choices, group=''):
    """Declare a parameter that takes one of the names in ``choices``."""
    return _field(default, title, group, 'choice', choices=tuple(choices))


def schema(cls):
    """Build the frozen dataclass of a :class:`ParameterSet` subclass and
    derive its tables from the declarations.

    Each group named by a declaration becomes a class attribute in upper
    case, holding its fields in declaration order (``group='numerics'``
    gives ``NUMERICS``).
    """
    cls = dataclasses.dataclass(frozen=True)(cls)
    decls = [(f.name, f.metadata[_KEY]) for f in dataclasses.fields(cls)
             if _KEY in f.metadata]
    cls.FIELDS = tuple(name for name, _ in decls)
    cls.TITLES = {name: meta['title'] for name, meta in decls}
    cls.RANGES = {name: meta['range'] for name, meta in decls
                  if 'range' in meta}
    cls.INTEGERS = tuple(name for name, meta in decls
                         if 'integer' == meta['kind'])
    cls.CHOICES = {name: meta['choices'] for name, meta in decls
                   if 'choices' in meta}
    groups = {}
    for name, meta in decls:
        if meta['group']:
            groups.setdefault(meta['group'], []).append(name)
    cls.GROUPS = {group: tuple(names) for group, names in groups.items()}
    for group, names in cls.GROUPS.items():
        setattr(cls, group.upper(), names)
    return cls


class ParameterSet(object):
    """The base of a declared parameter set; see :func:`schema`.

    Only an application subclasses it, once per problem it poses, as
    ``ShockTubeSetup`` of :mod:`solvcon.apps.shocktube` does.

    A set holds whatever it is given, valid or not, so a form can carry an
    invalid edit.  :meth:`check` names what is wrong, field by field.  A
    subclass adds a rule of one field in :meth:`_check_more` and a rule
    across fields in :meth:`_check_relations`.
    """

    #: The version of the record of the set, raised when a field changes
    #: meaning.
    RECORD_VERSION = 1

    def replace(self, **values):
        """Return a copy with ``values`` in place, unchecked.

        :raise TypeError: For a name that is not in ``FIELDS``.
        """
        return dataclasses.replace(self, **values)

    def values(self):
        """Return ``{field: value}`` in ``FIELDS`` order."""
        return {name: getattr(self, name) for name in self.FIELDS}

    def check(self):
        """Return what is wrong, ``{field: message}`` in ``FIELDS`` order,
        or an empty dict for a valid set."""
        errors = {}
        for name in self.FIELDS:
            message = self._check_field(name) or self._check_more(name)
            if message:
                errors[name] = message
        self._check_relations(errors)
        return {name: errors[name] for name in self.FIELDS
                if name in errors}

    def first_error(self):
        """Return the first message :meth:`check` gives, or ''."""
        return next(iter(self.check().values()), '')

    def _check_field(self, name):
        """Return what is wrong with one field against its declaration."""
        value = getattr(self, name)
        title = self.TITLES[name]
        if name in self.CHOICES:
            names = self.CHOICES[name]
            if value in names:
                return ''
            return f"{title} must be one of {', '.join(names)}; got {value!r}."
        lo, hi = self.RANGES[name]
        span = f"{number_text(lo)} to {number_text(hi)}"
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            return f"{title} must be a number in {span}; got {value!r}."
        if not math.isfinite(value):
            return f"{title} must be a number in {span}; got {value}."
        if name in self.INTEGERS and value != int(value):
            return f"{title} must be a whole number in {span}; got {value:g}."
        if not lo <= value <= hi:
            return f"{title} must lie in {span}; got {number_text(value)}."
        return ''

    def _check_more(self, name):
        """Return what else is wrong with a field that passed its
        declaration, or ''."""
        return ''

    def _check_relations(self, errors):
        """Add to ``errors`` what is wrong across fields."""

    def record(self):
        """Return the set as plain data for the record of a run."""
        values = {}
        for name, value in self.values().items():
            if name in self.INTEGERS:
                value = int(value)
            elif name not in self.CHOICES:
                value = float(value)
            values[name] = value
        return {'schema': type(self).__name__,
                'version': self.RECORD_VERSION, 'values': values}

    @classmethod
    def from_record(cls, record):
        """Rebuild a set from :meth:`record`, unchecked.

        :raise ValueError: For a record of another schema or version, or
            one naming a field the set does not have.
        """
        if (record.get('schema'), record.get('version')) \
                != (cls.__name__, cls.RECORD_VERSION):
            raise ValueError(
                f"the record is of {record.get('schema')} version "
                f"{record.get('version')}, not {cls.__name__} version "
                f"{cls.RECORD_VERSION}")
        values = dict(record.get('values', {}))
        unknown = sorted(values.keys() - set(cls.FIELDS))
        if unknown:
            raise ValueError(f"{cls.__name__} has no field "
                             f"{', '.join(unknown)}")
        return cls(**values)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
