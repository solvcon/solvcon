# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The parameters of a shock-tube run, and the checks that keep them
valid.
"""

import math

from ... import parameter
from ...parameter import integer, real
from ._riemann import ExactRiemann
from ._session import ShockTubeSession

__all__ = [
    'ShockTubeSetup',
    'number_text',
]

#: Write a number as short as it reads, as the messages do.
number_text = parameter.number_text

# A density or pressure spans decades either way, the tube stays inside a
# range a float spans finely, and the grid stays coarse enough to march at
# the frame rate.
_GAS = (1e-6, 1e6)


@parameter.schema
class ShockTubeSetup(parameter.ParameterSet):
    """Hold the parameters of one shock-tube run, as the forms edit them:
    the two gases at rest on either side of the diaphragm at x = 0, and the
    grid and the time step the run marches on.  The defaults pose Sod's
    problem.

    A setup holds whatever it is given, valid or not.  :meth:`check` names
    what is wrong, field by field, with the range each field has to lie
    in, and :meth:`session` builds the
    :class:`~._session.ShockTubeSession` of a valid setup only.
    """

    #: Density of the left gas.
    rho_left: float = real(1.0, "Left density", *_GAS, group='problem')
    #: Pressure of the left gas.
    p_left: float = real(1.0, "Left pressure", *_GAS, group='problem')
    #: Density of the right gas.
    rho_right: float = real(0.125, "Right density", *_GAS, group='problem')
    #: Pressure of the right gas.
    p_right: float = real(0.1, "Right pressure", *_GAS, group='problem')
    #: Ratio of specific heats.
    gamma: float = real(1.4, "Gamma", 1.01, 3.0, group='problem')
    #: The left end of the tube.
    xmin: float = real(-10.0, "x min", -1e6, 1e6, group='numerics')
    #: The right end of the tube.
    xmax: float = real(10.0, "x max", -1e6, 1e6, group='numerics')
    #: The grid points, an odd count.
    ncoord: int = integer(201, "Points", 5, 20001, group='numerics')
    #: The time step of the march.
    time_increment: float = real(0.05, "Time step", 1e-9, 1e3,
                                 group='numerics')

    #: The largest Courant number the march stays stable at.
    MAX_COURANT = 1.0

    def _check_more(self, name):
        # The solver keeps every other point, so it takes an odd count.
        if 'ncoord' == name and 0 == int(self.ncoord) % 2:
            return f"{self.TITLES[name]} must be odd; got {int(self.ncoord)}."
        return ''

    def _check_relations(self, errors):
        # The solver and the exact solution both put the diaphragm at 0.
        for name, side, inside in (('xmin', "left", self.xmin < 0.0),
                                   ('xmax', "right", self.xmax > 0.0)):
            if name not in errors and not inside:
                errors[name] = (f"{self.TITLES[name]} must lie {side} of "
                                f"the diaphragm at x = 0; got "
                                f"{number_text(getattr(self, name))}.")
        # A limit read off a field out of range would mislead.
        if not errors:
            message = self._check_courant()
            if message:
                errors['time_increment'] = message

    def _check_courant(self):
        """Return why the time step outruns the grid, naming the longest
        one that does not, or ''."""
        courant = self.courant()
        if courant <= self.MAX_COURANT:
            return ''
        bound = self.time_increment * self.MAX_COURANT / courant
        # Floored to three digits, so the bound read off the message is
        # itself admissible.
        scale = 10.0 ** (2 - math.floor(math.log10(bound)))
        bound = math.floor(bound * scale) / scale
        return (f"Time step must stay under {number_text(bound)} on "
                f"{number_text(self.ncoord)} points, or the march blows up "
                f"(Courant number {courant:.2f}).")

    def spacing(self):
        """Return the distance between two solution points, every other
        point of the grid."""
        # The solver keeps every other grid point and takes its CFL number
        # over this distance.
        return 2.0 * (self.xmax - self.xmin) / (self.ncoord - 1)

    def courant(self):
        """Return the Courant number of the fastest signal of the exact
        solution: the time step over the time the signal takes to cross
        :meth:`spacing`."""
        return (self.time_increment * self.exact().max_speed()
                / self.spacing())

    def exact(self):
        """Return the :class:`~._riemann.ExactRiemann` of the two gases."""
        return ExactRiemann((self.rho_left, 0.0, self.p_left),
                            (self.rho_right, 0.0, self.p_right),
                            gamma=self.gamma)

    def is_sod(self):
        """Return whether the two gases pose Sod's problem."""
        sod = type(self)()
        return all(getattr(self, name) == getattr(sod, name)
                   for name in self.PROBLEM)

    def problem(self):
        """Return the name of the problem, ``Sod`` or ``rho 1 | 0.125, p 1 |
        0.1, gamma 1.4``."""
        if self.is_sod():
            return "Sod"
        text = number_text
        return (f"rho {text(self.rho_left)} | {text(self.rho_right)}, "
                f"p {text(self.p_left)} | {text(self.p_right)}, "
                f"gamma {text(self.gamma)}")

    def title(self):
        """Return the window title, ``Shock tube: Sod``."""
        return f"Shock tube: {self.problem()}"

    def summary(self):
        """Return the short name of the run, ``Sod, 201 points``."""
        return f"{self.problem()}, {number_text(self.ncoord)} points"

    def session(self, max_steps=ShockTubeSession.MAX_STEPS,
                steps_per_chunk=ShockTubeSession.STEPS_PER_CHUNK):
        """Build the :class:`~._session.ShockTubeSession` of the setup,
        ready to march from step 0.

        :param max_steps: The step the run ends at.
        :param steps_per_chunk: The steps one advance marches.
        :raise ValueError: Naming the first field :meth:`check` finds
            wrong, so no session is built of an invalid setup.
        """
        error = self.first_error()
        if error:
            raise ValueError(error)
        return ShockTubeSession(
            rho_left=float(self.rho_left), p_left=float(self.p_left),
            rho_right=float(self.rho_right), p_right=float(self.p_right),
            gamma=float(self.gamma), xmin=float(self.xmin),
            xmax=float(self.xmax), ncoord=int(self.ncoord),
            time_increment=float(self.time_increment),
            steps_per_chunk=steps_per_chunk, max_steps=max_steps)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
