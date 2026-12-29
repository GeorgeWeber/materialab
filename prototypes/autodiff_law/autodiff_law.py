"""Prototype: a constitutive law given only as the equations of its update.

A law is two functions of the parameters ``p`` (a dict):

``initial_state(p)``
    dict of the state at one material point, including "stress" (Mandel, 6).

``residual(new, old, strain, p, dt)``
    dict of the same shape that is zero when ``new`` is the state reached from
    ``old`` after a time step ``dt`` ending at total strain ``strain``.

Everything is in the crystal frame. Autodiff supplies the Newton Jacobian of the
local solve, the consistent tangent and the parameter derivatives, so a law has
no hand-written derivatives. Loops and linear solves are plain NumPy. The object follows the constitutive model protocol
of SmallStrainFFT and works with Sensitivity.

Requires jax, which is not a dependency of materialite.
"""

import logging

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from materialite import Order4SymmetricTensor

jax.config.update("jax_enable_x64", True)


class AutodiffLaw:
    def __init__(self, residual, initial_state, parameters, scales, tolerance=1.0e-10):
        """``scales`` gives a typical magnitude for each entry of the state."""
        self.parameters = {k: float(v) for k, v in parameters.items()}
        self.tolerance = tolerance
        self.available_state_variables = []
        self._logger = logging.getLogger("AutodiffLaw")

        state = initial_state(self.parameters)
        flat, unravel = ravel_pytree(state)
        self._size = flat.size
        self._stress = np.asarray(unravel(jnp.arange(flat.size))["stress"], dtype=int)
        self._scale = np.asarray(
            ravel_pytree(
                {k: jnp.full(jnp.shape(v), scales[k]) for k, v in state.items()}
            )[0]
        )
        self._initial_state = lambda p: ravel_pytree(initial_state(p))[0]

        def flat_residual(x, old, strain, p, dt):
            return ravel_pytree(residual(unravel(x), unravel(old), strain, p, dt))[0]

        def explicit(x, old, strain, p, dt, d_old, d_p):
            # d_old (parameters, size) and d_p (dict of (parameters,)) are tangents
            def one(d_old_k, d_p_k):
                return jax.jvp(
                    lambda o, q: flat_residual(x, o, strain, q, dt),
                    (old, p),
                    (d_old_k, d_p_k),
                )[1]

            return jax.vmap(one)(d_old, d_p)

        def batched(function, extra=()):
            return jax.jit(jax.vmap(function, in_axes=(0, 0, 0, None, None) + extra))

        # Autodiff is used for these four functions only
        self._residual = batched(flat_residual)
        self._jacobian = batched(jax.jacfwd(flat_residual, 0))
        self._by_strain = batched(jax.jacfwd(flat_residual, 2))
        self._explicit = batched(explicit, (0, None))

    # SmallStrainFFT constitutive model protocol

    def initialize(self, orientations):
        self._rotation = np.asarray(orientations.rotation_matrix_mandel)
        num_points = self._rotation.shape[0]
        self._p = {k: jnp.asarray(v) for k, v in self.parameters.items()}
        self._old = np.tile(self._initial_state(self._p), (num_points, 1))
        self._new = self._old
        self._strain = np.zeros((num_points, 6))
        self._d_old = None
        # Elastic tangent: the linearization of a step of zero length
        by_strain = self._state_by_strain(0.0)[1]
        return Order4SymmetricTensor(self._to_specimen(by_strain), "p")

    def calculate_stress_and_tangent(self, strain, guess_stress, time_increment):
        self._strain = np.einsum("pji, pj -> pi", self._rotation, strain.components)
        new, iterations = self._solve_local(self._new, time_increment)
        if new is None:
            # second try, starting from the solver's guess for the stress
            start = self._old.copy()
            start[:, self._stress] = np.einsum(
                "pji, pj -> pi", self._rotation, guess_stress.components
            )
            new, iterations = self._solve_local(start, time_increment)
        if new is None:
            self._new = self._old
            return None, None, False
        self._new = new
        stress = type(strain)(
            np.einsum("pij, pj -> pi", self._rotation, new[:, self._stress]), "p"
        )
        # The solver's linear solve needs a symmetric operator. Using the symmetric
        # part changes how fast it converges, not what it converges to.
        tangent = self._to_specimen(self._state_by_strain(time_increment)[1])
        tangent = 0.5 * (tangent + np.swapaxes(tangent, 1, 2))
        return stress, Order4SymmetricTensor(tangent, "p"), iterations

    def _solve_local(self, x, dt, max_iterations=80):
        """Newton's method with backtracking on the size of the Newton correction."""
        scale = self._scale

        def residual(y):
            return np.asarray(self._residual(y, self._old, self._strain, self._p, dt))

        for iteration in range(1, max_iterations + 1):
            jacobian = np.asarray(
                self._jacobian(x, self._old, self._strain, self._p, dt)
            )
            try:
                inverse = np.linalg.inv(jacobian * scale)
            except np.linalg.LinAlgError:
                break
            step = -np.einsum("pij, pj -> pi", inverse, residual(x))
            size = np.max(np.abs(step), axis=1)
            alpha = np.ones(len(x))
            searching = size > self.tolerance
            for _ in range(30):
                if not np.any(searching):
                    break
                trial = np.einsum(
                    "pij, pj -> pi",
                    inverse,
                    residual(x + alpha[:, None] * step * scale),
                )
                # written so that a NaN trial also counts as too long
                searching &= ~(np.max(np.abs(trial), axis=1) <= (1 - alpha / 4) * size)
                alpha[searching] /= 2
            x = x + alpha[:, None] * step * scale
            if np.all(size <= self.tolerance):
                return x, iteration
        self._logger.info(
            f"Too many iterations in material loop: {np.sum(~(size <= self.tolerance))} points"
        )
        return None, 0

    def _state_by_strain(self, dt):
        """Jacobian of the converged residual, and d(state)/d(strain)."""
        jacobian = np.asarray(
            self._jacobian(self._new, self._old, self._strain, self._p, dt)
        )
        by_strain = np.asarray(
            self._by_strain(self._new, self._old, self._strain, self._p, dt)
        )
        return jacobian, -np.linalg.solve(jacobian, by_strain)

    def update_state_variables(self):
        self._old = self._new

    def generate_outputs(self, output_variables=None):
        return dict()

    def postprocess(self, output_variables=None):
        return dict()

    # Sensitivity protocol

    def linearizer(self, names):
        names = list(names)
        unknown = [n for n in names if n not in self.parameters]
        if unknown:
            raise ValueError(f"unknown material parameter: {unknown[0]}")
        d_p = {k: jnp.array([float(k == n) for n in names]) for k in self.parameters}
        num_points = self._old.shape[0]
        p = self._p
        d_initial = jax.vmap(
            lambda tangent: jax.jvp(self._initial_state, (p,), (tangent,))[1]
        )(d_p)
        self._d_old = jnp.tile(d_initial, (num_points, 1, 1))

        def linearize(stress, time_increment):
            # d(state) = by_strain . d(strain) + at_fixed_strain
            jacobian, by_strain = self._state_by_strain(time_increment)
            right_hand_side = self._explicit(
                self._new,
                self._old,
                self._strain,
                p,
                time_increment,
                self._d_old,
                d_p,
            )
            at_fixed_strain = -np.linalg.solve(
                jacobian, np.swapaxes(np.asarray(right_hand_side), 1, 2)
            )
            explicit = np.einsum(
                "pij, pjk -> kpi", self._rotation, at_fixed_strain[:, self._stress, :]
            )

            def update_history(d_stress, d_strain):
                crystal = np.einsum("pji, kpj -> pik", self._rotation, d_strain)
                self._d_old = np.swapaxes(by_strain @ crystal + at_fixed_strain, 1, 2)

            return self._to_specimen(by_strain), explicit, update_history

        return linearize, num_points

    def _to_specimen(self, by_strain):
        crystal = by_strain[:, self._stress, :]
        return self._rotation @ crystal @ np.swapaxes(self._rotation, 1, 2)
