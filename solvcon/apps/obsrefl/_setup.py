# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The parameters of a reflection run, and the checks that keep them
valid.
"""

import math

from ... import parameter
from ...parameter import choice, integer, number_text, real
from ._driver import check_reflection_solvable
from ._session import ReflectionSession

__all__ = [
    'ReflectionSetup',
    'max_deflection',
]

#: The deflection angle, in degrees, the bisection of
#: :func:`max_deflection` brackets from above; no gas reflects past it.
_ANGLE_CEILING = 90.0


def _attached(gamma, mach, angle):
    """Return whether both shocks stay attached at ``angle``.

    The shock relations take square roots that go negative where the
    deflection is out of reach, so an arithmetic error reads as detached.
    """
    try:
        return check_reflection_solvable(gamma, mach, angle)
    except (ValueError, ZeroDivisionError):
        return False


def max_deflection(gamma, mach, tol=1e-3):
    """Return the largest deflection angle, in degrees, at which the
    reflection of a ``mach`` stream of ``gamma`` keeps both shocks attached,
    to within ``tol`` below the true bound.

    The reflected shock turns a slower stream than the incident one, so it
    detaches first, and every angle under the bound attaches both; that is
    what lets a bisection find it.
    """
    lo, hi = 0.0, _ANGLE_CEILING
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if _attached(gamma, mach, mid):
            lo = mid
        else:
            hi = mid
    return lo


#: The density and pressure span decades either way.
_STATE = (1e-3, 1e6)


@parameter.schema
class ReflectionSetup(parameter.ParameterSet):
    """Hold the parameters of one reflection run, as the forms edit them:
    the free-stream state the problem is posed with and the numerics it is
    marched with.  They are not data the run computes.

    A setup holds whatever it is given, so a form can carry an invalid
    edit.  :meth:`check` names what is wrong, field by field, with the
    range each field has to lie in, and :meth:`session` builds the
    :class:`~._session.ReflectionSession` of a valid setup only.
    """

    #: Ratio of specific heats.
    gamma: float = real(1.4, "Gamma", 1.01, 3.0, group='free_stream')
    #: Free-stream density.
    density: float = real(1.0, "Density", *_STATE, group='free_stream')
    #: Free-stream pressure.
    pressure: float = real(1.0, "Pressure", *_STATE, group='free_stream')
    #: Free-stream Mach number.
    mach: float = real(3.0, "Mach", 1.1, 20.0, group='free_stream')
    #: Flow deflection across the incident shock, in degrees.
    angle: float = real(10.0, "Deflection angle", 0.5, 45.0,
                        group='free_stream')
    # The mesh stays coarse enough to march at the frame rate, and the time
    # step stays under the domain height.
    #: Mesh intervals along x.
    nx: int = integer(64, "nx", 4, 1024, group='numerics')
    #: Mesh intervals along y.
    ny: int = integer(16, "ny", 2, 256, group='numerics')
    #: The time step of the march.
    time_increment: float = real(2e-3, "Time step", 1e-6, 1.0,
                                 group='numerics')
    #: The mesh flavor.
    cell_type: str = choice('unstructured', "Cell type",
                            ('unstructured', 'quad', 'triangle'),
                            group='numerics')

    def _check_relations(self, errors):
        # The bound of a gamma, Mach number, or angle out of range would
        # mislead.
        if not errors.keys() & {'gamma', 'mach', 'angle'}:
            message = self._check_attached()
            if message:
                errors['angle'] = message

    def _check_attached(self):
        """Return why the angle detaches a shock at this Mach number and
        gamma, naming the largest angle that does not, or ''."""
        if _attached(self.gamma, self.mach, self.angle):
            return ''
        title = self.TITLES['angle']
        text = number_text
        where = f"at Mach {text(self.mach)} and gamma {text(self.gamma)}"
        # Floored, so the bound read off the message is itself admissible.
        bound = math.floor(100.0 * max_deflection(self.gamma, self.mach))
        bound /= 100.0
        lo, hi = self.RANGES['angle']
        if bound < lo:
            return (f"{title} must stay below {bound:.2f} deg {where}, "
                    f"under its range of {text(lo)} to {text(hi)}; raise "
                    f"Mach or lower gamma.")
        return (f"{title} must stay below {bound:.2f} deg {where}, or the "
                f"reflected shock detaches.")

    def title(self):
        """Return the window title, ``Oblique shock reflection: Mach 3, 10
        deg, 64 x 16``."""
        return f"Oblique shock reflection: {self.summary()}"

    def summary(self):
        """Return the short name of the run, ``Mach 3, 10 deg, 64 x 16``."""
        text = number_text
        return (f"Mach {text(self.mach)}, {text(self.angle)} deg, "
                f"{text(self.nx)} x {text(self.ny)}")

    def session(self, max_steps=ReflectionSession.MAX_STEPS,
                steps_per_chunk=ReflectionSession.STEPS_PER_CHUNK):
        """Build the :class:`~._session.ReflectionSession` of the setup,
        ready to march from step 0.

        :raise ValueError: Naming the first field :meth:`check` finds
            wrong, so no session is built of an invalid setup.
        """
        error = self.first_error()
        if error:
            raise ValueError(error)
        return ReflectionSession(
            gamma=float(self.gamma), density=float(self.density),
            pressure=float(self.pressure), mach=float(self.mach),
            angle=float(self.angle), cell_type=self.cell_type,
            time_increment=float(self.time_increment), nx=int(self.nx),
            ny=int(self.ny), steps_per_chunk=steps_per_chunk,
            max_steps=max_steps)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
