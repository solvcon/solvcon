# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


import json
import unittest

from solvcon import core, parameter, setting
from solvcon.parameter import choice, integer, real


@parameter.schema
class _Setup(parameter.ParameterSet):
    """A setup with one parameter of each kind and one rule of each hook."""

    mach: float = real(3.0, "Mach", 1.1, 20.0, group='problem')
    cells: int = integer(16, "Cells", 2, 256, group='numerics')
    mesh: str = choice('quad', "Mesh", ('quad', 'triangle'),
                       group='numerics')

    def _check_more(self, name):
        if 'cells' == name and self.cells % 2:
            return "Cells must be even."
        return ''

    def _check_relations(self, errors):
        if not errors and self.mach > 10 and self.cells < 32:
            errors['mach'] = "Mach above 10 needs 32 cells."


class SchemaTC(unittest.TestCase):

    def test_tables_come_from_the_declarations(self):
        self.assertEqual(_Setup.FIELDS, ('mach', 'cells', 'mesh'))
        self.assertEqual(_Setup.TITLES['cells'], "Cells")
        self.assertEqual(_Setup.RANGES, {'mach': (1.1, 20.0),
                                         'cells': (2, 256)})
        self.assertEqual(_Setup.INTEGERS, ('cells',))
        self.assertEqual(_Setup.CHOICES, {'mesh': ('quad', 'triangle')})
        self.assertEqual(_Setup.PROBLEM, ('mach',))
        self.assertEqual(_Setup.NUMERICS, ('cells', 'mesh'))
        with self.assertRaises(AttributeError):
            _Setup().mach = 2.0

    def test_check_runs_the_declaration_then_the_hooks(self):
        self.assertEqual(_Setup().check(), {})
        errors = _Setup(mach=float('nan'), cells=3.5, mesh='hex').check()
        self.assertEqual(list(errors), ['mach', 'cells', 'mesh'])
        self.assertEqual(errors['mach'],
                         "Mach must be a number in 1.1 to 20; got nan.")
        self.assertEqual(errors['cells'], "Cells must be a whole number in "
                                          "2 to 256; got 3.5.")
        self.assertEqual(errors['mesh'], "Mesh must be one of quad, "
                                         "triangle; got 'hex'.")
        self.assertEqual(_Setup(cells=17).first_error(), "Cells must be even.")
        self.assertEqual(_Setup(mach=12.0).check(),
                         {'mach': "Mach above 10 needs 32 cells."})
        # A cross-field rule waits for the fields to pass on their own.
        self.assertEqual(list(_Setup(mach=12.0, cells=1).check()), ['cells'])

    def test_record_round_trips(self):
        setup = _Setup(mach=5, cells=64.0)
        record = setup.record()
        self.assertEqual(record, {'schema': '_Setup', 'version': 1,
                                  'values': {'mach': 5.0, 'cells': 64,
                                             'mesh': 'quad'}})
        back = _Setup.from_record(json.loads(json.dumps(record)))
        self.assertEqual(back, _Setup(mach=5.0, cells=64))
        with self.assertRaisesRegex(ValueError, "no field speed"):
            _Setup.from_record({**record, 'values': {'speed': 1}})
        with self.assertRaisesRegex(ValueError, "version 2"):
            _Setup.from_record({**record, 'version': 2})

    def test_run_record_keeps_the_schema(self):
        reg = core.ToggleRegistry()
        record = setting.run_record(_Setup(), reg)
        self.assertEqual(record['parameters']['schema'], '_Setup')
        self.assertEqual(record['settings'], {})

    def test_number_text(self):
        self.assertEqual(parameter.number_text(1e-6), "1e-6")
        self.assertEqual(parameter.number_text(0.125), "0.125")
        self.assertEqual(parameter.number_text(2e+20), "2e20")

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
