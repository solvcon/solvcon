# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""A reflection run read out into the records its widgets draw.

The run marches on a mesh coarse enough to take milliseconds.  The card
compares three zones and toned errors, and a fit that has not formed says
so.  The colors span the pinned range of the analysis.  Both profile series
share their abscissae.  The clock of the run strip runs on the time
increment.  The presenter hands the frames to whatever window and column it
is given, here fakes that record the calls.
"""

import math
import types
import unittest

import numpy as np

from solvcon.apps.obsrefl import Probe, ReflectionSession
from solvcon.apps.obsrefl import _presenter
from solvcon.apps.obsrefl import _setup
from solvcon.apps.obsrefl import _viewmodel
from solvcon.pilot import panel


def _session(chunks=0, **kw):
    kw.setdefault('nx', 8)
    kw.setdefault('ny', 3)
    sess = ReflectionSession(**kw)
    for _ in range(chunks):
        sess.advance()
    return sess


class ResultsTC(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.marched = _session(chunks=4)

    def test_the_card_compares_three_zones_with_toned_errors(self):
        res = _presenter.results(self.marched, 'density')
        self.assertEqual('density', res.field)
        self.assertEqual(['zone 1', 'zone 2', 'zone 3'],
                         [row.label for row in res.zones])
        for row, info in zip(res.zones, self.marched.zone_info('density')):
            with self.subTest(zone=row.label):
                self.assertEqual(panel.format_error(info.error),
                                 row.error.text)
                self.assertEqual(panel.tone_of(info.error),
                                 row.error.tone)
                self.assertEqual(panel.format_number(info.analytic),
                                 row.exact.text)
                self.assertIn(f"{info.count} cells", row.computed.tip)
        # The free stream holds while zone 3 has yet to form.
        self.assertEqual('good', res.zones[0].error.tone)
        self.assertEqual('bad', res.zones[2].error.tone)
        self.assertIsNone(res.note)

    def test_step_0_holds_the_exact_values_against_nothing(self):
        # The zones hold the free stream everywhere at step 0, so an error
        # would only measure how far the flow has to go.
        res = _presenter.results(_session(), 'density')
        self.assertEqual(_presenter.FIT_LABELS,
                         tuple(row.label for row in res.fits))
        for row in res.zones + res.fits:
            with self.subTest(row=row.label):
                self.assertEqual(panel.pending_row(row.label, row.exact),
                                 row)
                self.assertNotEqual('muted', row.exact.tone)
        self.assertEqual((('mass change', "-"), ('CFL', "-")), res.rows)
        self.assertEqual(panel.PENDING_NOTE, res.note)

    def test_a_fit_through_too_few_crossings_reads_not_formed(self):
        sess = _session(chunks=1)
        crossings = sess.fit_incident_angle().npoint
        self.assertLess(crossings, 2)
        res = _presenter.results(sess, 'density')
        for row in res.fits:
            with self.subTest(fit=row.label):
                self.assertEqual(("not formed", 'muted'),
                                 row.computed[:2])
                self.assertIn(f"through {crossings} density",
                              row.computed.tip)
                self.assertEqual('muted', row.error.tone)

    def test_a_formed_fit_reads_against_the_exact_angle(self):
        sess = _session(chunks=40, nx=32, ny=8)
        fit = sess.fit_incident_angle()
        row = _presenter.results(sess, 'density').fits[0]
        self.assertTrue(math.isfinite(fit.degree))
        self.assertEqual(panel.format_number(fit.degree),
                         row.computed.text)
        self.assertEqual(panel.format_number(fit.analytic),
                         row.exact.text)
        self.assertEqual(panel.tone_of(fit.error), row.error.tone)
        self.assertIn(f"{fit.npoint} crossings", row.computed.tip)

    def test_the_run_rows_read_the_mass_change_and_the_cfl(self):
        # The inlets feed the denser zones as they fill, so the mass grows;
        # it is no conservation error.
        records = self.marched.history.records
        change = (records[-1].mass - records[0].mass) / records[0].mass
        rows = dict(_presenter.results(self.marched, 'density').rows)
        self.assertEqual(panel.format_signed(change), rows['mass change'])
        self.assertTrue(rows['mass change'].startswith("+"))
        low, high = records[-1].cfl_min, records[-1].cfl_max
        self.assertEqual(f"{low:.2f} to {high:.2f}", rows['CFL'])

    def test_a_field_without_an_exact_value_has_no_zones(self):
        # The empty zones table says so; a note would say it twice.
        res = _presenter.results(self.marched, 'cfl')
        self.assertEqual('CFL number', res.field)
        self.assertEqual((), res.zones)
        self.assertEqual(2, len(res.fits))
        self.assertIsNone(res.note)

    def test_the_geometry_notes_hold_for_any_field(self):
        # Too short a domain voids the fits, which every field shows.
        sess = _session(chunks=1, mach=20.0, angle=0.5)
        self.assertIn("too short", _presenter.results(sess, 'cfl').note[0])

    def test_an_exact_zero_leaves_the_error_undefined(self):
        # The free stream runs level, so zone 1 has no y velocity to be
        # a percent of.
        row = _presenter.results(self.marched, 'vely').zones[0]
        self.assertEqual(("undefined", 'muted'), row.error[:2])
        self.assertIn("exact value is 0", row.error.tip)

    def test_a_zone_without_cells_reads_so(self):
        # A domain too short for the reflection has no zone 3.
        sess = _session(chunks=1, mach=20.0, angle=0.5)
        self.assertFalse(sess.analysis.has_reflection)
        res = _presenter.results(sess, 'density')
        self.assertEqual(("no cells", 'muted'), res.zones[2].computed[:2])
        self.assertEqual('muted', res.zones[2].error.tone)
        self.assertEqual(("none", 'muted'), res.fits[1].exact[:2])
        self.assertIn("too short", res.note[0])

    def test_a_shock_through_the_top_inlet_voids_the_comparison(self):
        # The default domain holds a 10 deg reflection but not a 15 deg one.
        for angle, note in ((10.0, None), (15.0, 'bad')):
            with self.subTest(angle=angle):
                res = _presenter.results(_session(chunks=1, angle=angle),
                                         'density')
                self.assertEqual(note, res.note and res.note[1])
        self.assertIn("top inlet", res.note[0])


class FieldFrameTC(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.sess = _session(chunks=3)

    def test_the_colors_span_the_pinned_range(self):
        for name in ('density', 'pressure', 'cfl'):
            with self.subTest(name=name):
                frame = _presenter.field_frame(
                    self.sess, _viewmodel.Display(field=name))
                values = self.sess.field.field(name)
                np.testing.assert_array_equal(values, frame.values)
                self.assertEqual(self.sess.analysis.color_range(
                    name, float(values.min()), float(values.max())),
                    (frame.lo, frame.hi))
                self.assertEqual(_viewmodel.FIELD_LABELS[name],
                                 frame.label)

    def test_the_gauge_marks_only_what_the_display_asks_for(self):
        bare = _presenter.field_frame(self.sess, _viewmodel.Display())
        self.assertIsNone(bare.gauge_cells)
        self.assertIsNone(bare.gauge_height)
        frame = _presenter.field_frame(self.sess, _viewmodel.Display(
            mark_cells=True, mark_line=True, cut=0.25))
        height = self.sess.analysis.cut_height(0.25)
        self.assertEqual(height, frame.gauge_height)
        np.testing.assert_array_equal(
            np.nonzero(self.sess.analysis.profile_cells(height))[0],
            frame.gauge_cells)


class ProfileFrameTC(unittest.TestCase):

    def test_both_series_share_the_abscissae_of_the_cut(self):
        sess = _session(chunks=3)
        frame = _presenter.profile_frame(sess, _viewmodel.Display(cut=0.5))
        cut = sess.profile(sess.analysis.cut_height(0.5))
        np.testing.assert_array_equal(cut.x, frame.x)
        np.testing.assert_array_equal(cut.computed, frame.computed)
        np.testing.assert_array_equal(cut.analytic, frame.exact)
        self.assertTrue(np.all(np.diff(frame.x) >= 0))
        other = _presenter.profile_frame(sess, _viewmodel.Display(cut=0.3))
        self.assertEqual(frame.key, other.key)
        cfl = _presenter.profile_frame(sess, _viewmodel.Display(field='cfl'))
        self.assertNotEqual(frame.key, cfl.key)
        self.assertTrue(np.all(np.isfinite(cfl.computed)))
        self.assertTrue(np.all(np.isnan(cfl.exact)))


class ProbeFrameTC(unittest.TestCase):

    def setUp(self):
        self.sess = _session(chunks=2)
        self.target = (5, tuple(self.sess.field.centroid[5]))

    def test_the_line_names_the_cell_and_each_reading(self):
        frame = _presenter.probe_frame(self.sess, _viewmodel.Display(
            field='pressure'), self.target)
        reading = Probe(self.sess.analysis).read(5, self.target[1],
                                                 'pressure')
        x, y = self.target[1]
        self.assertTrue(frame.text.startswith(
            f"cell 5 at ({x:.3f}, {y:.3f})"))
        for word, value in (("point", reading.at_solution_point),
                            ("element", reading.by_element),
                            ("mesh", reading.by_mesh),
                            ("exact", reading.exact)):
            self.assertIn(f"{word} {panel.format_number(value)}",
                          frame.text)
        self.assertEqual(_presenter.PROBE_TIP, frame.tip)

    def test_a_field_without_an_exact_value_leaves_it_out(self):
        frame = _presenter.probe_frame(
            self.sess, _viewmodel.Display(field='cfl'), self.target)
        self.assertIn("mesh", frame.text)
        self.assertNotIn("exact", frame.text)

    def test_nothing_reads_out_without_a_point_or_with_the_probe_off(self):
        self.assertIsNone(_presenter.probe_frame(
            self.sess, _viewmodel.Display(), None))
        self.assertIsNone(_presenter.probe_frame(
            self.sess, _viewmodel.Display(probe=False), self.target))


class StripStateTC(unittest.TestCase):

    def test_the_clock_runs_on_the_time_increment(self):
        sess = _session(chunks=2, time_increment=1e-3, max_steps=50)
        strip = _presenter.strip_state(sess, 'paused', dirty=True,
                                       can_reset=False)
        self.assertEqual(panel.StripState(
            'paused', 10, 50, 10 * 1e-3, 50 * 1e-3, '', True, False), strip)


class _Recorder(object):
    """Record every method called on it, by name with its argument."""

    def __init__(self, calls):
        self._calls = calls

    def __getattr__(self, name):
        return lambda *args: self._calls.append((name,) + args)


class ReflectionPresenterTC(unittest.TestCase):

    def setUp(self):
        self.calls = []
        recorder = _Recorder(self.calls)
        recorder.probe_target = None
        recorder.probe_pinned = False
        self.window = types.SimpleNamespace(figure=recorder)
        self.column = types.SimpleNamespace(card=recorder)

    def test_show_hands_each_widget_its_frame(self):
        sess = _session(chunks=2)
        display = _viewmodel.Display(field='pressure', bar=False, cut=0.25)
        presenter = _presenter.ReflectionPresenter(self.window, self.column)
        presenter.show(sess, display)
        self.assertEqual(['set_bar_visible', 'show_field',
                          'set_profile_visible', 'show_profile',
                          'set_probe_enabled', 'set_pinning', 'show_probe',
                          'show_results'], [call[0] for call in self.calls])
        (bar, field, profiling, profile, probing, pinning, probe,
         res) = (call[1] for call in self.calls)
        self.assertFalse(bar)
        self.assertTrue(profiling)
        self.assertTrue(pinning)
        self.assertEqual(_presenter.field_frame(sess, display).caption,
                         field.caption)
        self.assertEqual(_presenter.profile_frame(sess, display).key,
                         profile.key)
        self.assertEqual(_presenter.results(sess, 'pressure'), res)
        # Nothing is under the cursor, so the probe reads nothing out.
        self.assertTrue(probing)
        self.assertIsNone(probe)

    def test_a_frame_reads_the_probe_out_under_a_still_cursor(self):
        sess = _session(chunks=1)
        presenter = _presenter.ReflectionPresenter(self.window, None)
        target = (3, tuple(sess.field.centroid[3]))
        self.window.figure.probe_target = target
        display = _viewmodel.Display()
        texts = []
        for _ in range(2):
            del self.calls[:]
            presenter.show(sess, display)
            frame = dict(self.calls)['show_probe']
            self.assertEqual(_presenter.probe_frame(sess, display, target),
                             frame)
            texts.append(frame.text)
            sess.advance()
        # The point stays, and the reading follows the march.
        self.assertNotEqual(texts[0], texts[1])
        # The switch stops the probe, whatever the cursor is over.
        del self.calls[:]
        presenter.show_probe(sess, _viewmodel.Display(probe=False))
        self.assertEqual([('set_probe_enabled', False),
                          ('set_pinning', True), ('show_probe', None)],
                         self.calls)

    def test_a_pinned_probe_says_so(self):
        sess = _session(chunks=1)
        target = (3, tuple(sess.field.centroid[3]))
        self.window.figure.probe_target = target
        self.window.figure.probe_pinned = True
        presenter = _presenter.ReflectionPresenter(self.window, None)
        presenter.show_probe(sess, _viewmodel.Display())
        frame = dict(self.calls)['show_probe']
        self.assertTrue(frame.text.startswith("pinned cell 3 at"))

    def test_a_hidden_profile_is_not_read_out(self):
        # The cut is read only for the plot, so a hidden plot costs nothing.
        sess = _session(chunks=1)
        presenter = _presenter.ReflectionPresenter(self.window, None)
        presenter.show(sess, _viewmodel.Display(profile=False))
        names = [call[0] for call in self.calls]
        self.assertIn(('set_profile_visible', False), self.calls)
        self.assertNotIn('show_profile', names)

    def test_blank_clears_each_widget(self):
        presenter = _presenter.ReflectionPresenter(self.window, self.column)
        presenter.blank()
        self.assertEqual([('show_field', None), ('show_profile', None),
                          ('show_probe', None), ('show_results', None)],
                         self.calls)
        del self.calls[:]
        _presenter.ReflectionPresenter(None, self.column).blank()
        self.assertEqual([('show_results', None)], self.calls)
        del self.calls[:]
        _presenter.ReflectionPresenter(self.window, None).blank()
        self.assertEqual(['show_field', 'show_profile', 'show_probe'],
                         [call[0] for call in self.calls])


class SummaryTC(unittest.TestCase):

    def test_a_group_head_marks_edits_that_wait_or_are_wrong(self):
        setup = _setup.ReflectionSetup()
        self.assertEqual("Mach 3, 10 deg, gamma 1.4",
                         _presenter.freestream_summary(setup, False))
        self.assertTrue(_presenter.numerics_summary(setup, True)
                        .endswith("(pending)"))
        # A wrong value outranks a waiting one: Reset cannot apply it.
        self.assertTrue(_presenter.freestream_summary(setup, True, True)
                        .endswith("(invalid)"))

    def test_the_display_head_names_what_shows(self):
        self.assertEqual(
            "pressure, color bar, profile, line, probe, pin, cut 0.25",
            _presenter.display_summary(_viewmodel.Display(
                field='pressure', mark_line=True, cut=0.25)))
        # A pin needs the probe, so it names only with it.
        self.assertEqual(
            "density, probe, pin, cut 0.50",
            _presenter.display_summary(_viewmodel.Display(
                bar=False, profile=False)))
        self.assertEqual(
            "density, cut 0.50",
            _presenter.display_summary(_viewmodel.Display(
                bar=False, profile=False, probe=False)))

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
