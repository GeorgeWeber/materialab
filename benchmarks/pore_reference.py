"""Reference solution for the Pore benchmark.

High-order finite elements on a mesh that follows the sphere, written for this
purpose; it shares no code with materialite's FFT solver.

One eighth of the box is enough by symmetry. It is split into three blocks, each
running from a patch of the sphere to one outer face. On the planes through the
pore centre the normal displacement is zero; on each outer face it is one
unknown constant, and the force on that face is the mean stress times its area.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

H = 0.5  # half of the box side


def gll_nodes(p):
    """Gauss-Lobatto-Legendre nodes of order p on [-1, 1]."""
    inner = np.polynomial.legendre.Legendre.basis(p).deriv().roots()
    return np.concatenate([[-1.0], np.sort(inner.real), [1.0]])


def lagrange(nodes, x):
    """Values and derivatives of the Lagrange polynomials on `nodes` at points x."""
    n = len(nodes)
    coefficients = np.linalg.inv(np.polynomial.legendre.legvander(nodes, n - 1))
    values = np.polynomial.legendre.legvander(x, n - 1) @ coefficients
    derivatives = np.array(
        [
            np.polynomial.legendre.legval(
                x, np.polynomial.legendre.legder(coefficients[:, i])
            )
            for i in range(n)
        ]
    ).T
    return values, derivatives


def tensor_shapes(nodes, points):
    """Shape functions and reference gradients at the points (m, 3)."""
    (a, da), (b, db), (c, dc) = [lagrange(nodes, points[:, i]) for i in range(3)]
    product = lambda u, v, w: np.einsum("qi,qj,qk->qijk", u, v, w).reshape(len(u), -1)
    return product(a, b, c), np.stack(
        [product(da, b, c), product(a, db, c), product(a, b, dc)]
    )


def graded(r):
    """Finer near the pore, where the stress changes fastest."""
    return (3.0**r - 1) / 2


def block_map(axis, s, t, r, radius):
    """Point of the block that ends on the outer face normal to `axis`."""
    i, j = (axis + 1) % 3, (axis + 2) % 3
    outer = np.empty((*s.shape, 3))
    outer[..., axis] = H
    outer[..., i] = H * np.tan(np.pi / 4 * s)
    outer[..., j] = H * np.tan(np.pi / 4 * t)
    inner = radius * outer / np.linalg.norm(outer, axis=-1, keepdims=True)
    return inner + graded(r)[..., None] * (outer - inner)


class PoreFEM:
    def __init__(self, order, elements=(1, 1), radius=0.25, poisson=0.3, modulus=1.0):
        self.order, self.radius = order, radius
        self.na, self.nr = elements  # elements across a block, and outwards
        self.mu = modulus / (2 * (1 + poisson))
        self.lam = 2 * self.mu * poisson / (1 - 2 * poisson)
        self.nodes = gll_nodes(order)
        self._mesh()
        self._assemble()

    def _mesh(self):
        local = (self.nodes + 1) / 2
        coordinates = []
        self.element_keys = []
        for axis in range(3):
            for es in range(self.na):
                for et in range(self.na):
                    for er in range(self.nr):
                        s, t, r = np.meshgrid(
                            (es + local) / self.na,
                            (et + local) / self.na,
                            (er + local) / self.nr,
                            indexing="ij",
                        )
                        coordinates.append(
                            block_map(axis, s, t, r, self.radius).reshape(-1, 3)
                        )
                        self.element_keys.append((axis, es, et, er))
        stacked = np.concatenate(coordinates)
        _, first, ids = np.unique(
            np.round(stacked, 9), axis=0, return_index=True, return_inverse=True
        )
        self.x = stacked[first]
        self.elements = ids.reshape(len(coordinates), -1)

    def _assemble(self):
        gauss, weights = np.polynomial.legendre.leggauss(self.order + 2)
        points = np.stack(np.meshgrid(gauss, gauss, gauss, indexing="ij"), -1)
        points = points.reshape(-1, 3)
        w = np.einsum("i,j,k->ijk", weights, weights, weights).ravel()
        _, gradient = tensor_shapes(self.nodes, points)
        lam, mu = self.lam, self.mu
        n = self.elements.shape[1]
        rows, cols, values = [], [], []
        for element in self.elements:
            jacobian = np.einsum("dqa,ai->qdi", gradient, self.x[element])
            det = np.linalg.det(jacobian)
            det *= np.sign(det[0])
            assert det.min() > 0
            grad = np.einsum("qid,dqa->qai", np.linalg.inv(jacobian), gradient)
            scaled = (grad * np.sqrt(w * det)[:, None, None]).reshape(len(w), -1)
            A = (scaled.T @ scaled).reshape(n, 3, n, 3)
            K = lam * A + mu * A.transpose(0, 3, 2, 1)
            diagonal = mu * np.einsum("ajbj->ab", A)
            for i in range(3):
                K[:, i, :, i] += diagonal
            dofs = (3 * element[:, None] + np.arange(3)).ravel()
            rows.append(np.repeat(dofs, 3 * n))
            cols.append(np.tile(dofs, 3 * n))
            values.append(K.ravel())
        size = 3 * len(self.x)
        self.K = sparse.csc_matrix(
            (
                np.concatenate(values),
                (np.concatenate(rows), np.concatenate(cols)),
            ),
            shape=(size, size),
        )

    def solve_periodic(self, mean_stress=(0.0, 0.0, 1.0)):
        """Cubic array of pores under the given mean normal stresses."""
        size = 3 * len(self.x)
        on_plane = np.isclose(self.x, 0).ravel()
        on_face = np.isclose(self.x, H).ravel()
        free = ~(on_plane | on_face)
        column = np.full(size, -1)
        column[free] = np.arange(free.sum())
        axis = np.tile(np.arange(3), len(self.x))
        column[on_face] = free.sum() + axis[on_face]
        kept = column >= 0
        T = sparse.csc_matrix(
            (np.ones(kept.sum()), (np.arange(size)[kept], column[kept])),
            shape=(size, free.sum() + 3),
        )
        force = np.zeros(free.sum() + 3)
        force[-3:] = np.array(mean_stress) * H**2
        reduced = spsolve((T.T @ self.K @ T).tocsc(), force, permc_spec="MMD_AT_PLUS_A")
        self.mean_strain = reduced[-3:] / H
        self.u = (T @ reduced).reshape(-1, 3)
        return self

    def solve_given_boundary(self, displacement):
        """Prescribe `displacement(x)` on the outer faces (used to check the method)."""
        size = 3 * len(self.x)
        outer = np.repeat(np.isclose(self.x, H).any(1), 3)
        fixed = outer | np.isclose(self.x, 0).ravel()
        u = np.zeros(size)
        u[outer] = displacement(self.x).ravel()[outer]
        u[np.isclose(self.x, 0).ravel()] = 0
        free = ~fixed
        u[free] = spsolve(
            self.K[free][:, free].tocsc(),
            -self.K[free][:, fixed] @ u[fixed],
            permc_spec="MMD_AT_PLUS_A",
        )
        self.u = u.reshape(-1, 3)
        return self

    def stress(self, points):
        """Stress tensors (m, 3, 3) at points given relative to the pore centre,
        anywhere in the metal (mirrored into the first octant)."""
        points = np.asarray(points, float)
        signs = np.where(points < 0, -1.0, 1.0)
        out = np.empty((len(points), 3, 3))
        for m, x in enumerate(np.abs(points)):
            axis = int(np.argmax(x))
            i, j = (axis + 1) % 3, (axis + 2) % 3
            s = np.arctan(x[i] / x[axis]) * 4 / np.pi
            t = np.arctan(x[j] / x[axis]) * 4 / np.pi
            outer = H * np.sqrt(1 + (x[i] / x[axis]) ** 2 + (x[j] / x[axis]) ** 2)
            g = max((np.linalg.norm(x) - self.radius) / (outer - self.radius), 0)
            r = np.log1p(2 * g) / np.log(3)
            assert -1e-9 < r < 1 + 1e-9, "point is inside the pore or outside the box"
            counts = (self.na, self.na, self.nr)
            where = (s, t, r)
            cell = [min(int(v * n), n - 1) for v, n in zip(where, counts)]
            xi = np.array([2 * (v * n - c) - 1 for v, n, c in zip(where, counts, cell)])
            key = (axis, *cell)
            element = self.elements[self.element_keys.index(key)]
            for _ in range(4):  # the element's own geometry, not the exact map
                N, dN = tensor_shapes(self.nodes, xi[None])
                jacobian = np.einsum("dqa,ai->di", dN, self.x[element])
                xi = xi + np.linalg.solve(jacobian.T, x - N[0] @ self.x[element])
            _, dN = tensor_shapes(self.nodes, xi[None])
            jacobian = np.einsum("dqa,ai->di", dN, self.x[element])
            grad = np.linalg.solve(jacobian, dN[:, 0])
            H_u = grad @ self.u[element]
            strain = (H_u + H_u.T) / 2
            sigma = self.lam * np.trace(strain) * np.eye(3) + 2 * self.mu * strain
            out[m] = sigma * np.outer(signs[m], signs[m])
        return out


class ClassicalCavity:
    """Exact solution for a spherical cavity in an infinite body pulled along z
    (Southwell and Gough 1926; Goodier 1933), built from three Papkovich-Neuber
    potentials whose strengths are set by the traction-free surface."""

    def __init__(self, radius=0.25, poisson=0.3, modulus=1.0, stress=1.0):
        self.radius, self.nu, self.T = radius, poisson, stress
        self.mu = modulus / (2 * (1 + poisson))
        self.lam = 2 * self.mu * poisson / (1 - 2 * poisson)
        rng = np.random.default_rng(0)
        normals = rng.normal(size=(200, 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        _, grads = self._basis(radius * normals)
        traction = np.einsum("kmij,mj->kmi", self._hooke(grads), normals)
        applied = self.T * normals[:, 2:] * np.array([0.0, 0.0, 1.0])
        matrix = traction.reshape(3, -1).T
        self.c = np.linalg.lstsq(matrix, -applied.ravel(), rcond=None)[0]
        self.residual = np.abs(matrix @ self.c + applied.ravel()).max()

    def _hooke(self, grad):
        strain = (grad + np.swapaxes(grad, -1, -2)) / 2
        trace = np.einsum("...ii->...", strain)
        return self.lam * trace[..., None, None] * np.eye(3) + 2 * self.mu * strain

    def _basis(self, x):
        """Displacements (3, m, 3) and gradients (3, m, 3, 3) of the three fields."""
        r = np.linalg.norm(x, axis=1)
        d = np.eye(3)
        power = lambda k: r[:, None] ** -k
        xx = np.einsum("mi,mj->mij", x, x)
        g = [
            1 / r,
            -x * power(3),
            3 * xx * power(3)[..., None] ** (5 / 3) - d * power(3)[..., None],
        ]
        xxx = np.einsum("mij,mk->mijk", xx, x)
        dx = np.einsum("ij,mk->mijk", d, x)
        dx = dx + dx.transpose(0, 1, 3, 2) + dx.transpose(0, 3, 2, 1)
        g.append(
            -15 * xxx / r[:, None, None, None] ** 7
            + 3 * dx / r[:, None, None, None] ** 5
        )
        xxxx = np.einsum("mijk,ml->mijkl", xxx, x)
        dxx = sum(
            np.einsum(f"{a}{b},m{c}{e}->mijkl", d, xx, optimize=True)
            for a, b, c, e in ("ijkl", "ikjl", "iljk", "jkil", "jlik", "klij")
        )
        dd = sum(
            np.einsum(f"{a},{b}->ijkl", d, d)
            for a, b in (("ij", "kl"), ("ik", "jl"), ("il", "jk"))
        )
        rr = r[:, None, None, None, None]
        g.append(105 * xxxx / rr**9 - 15 * dxx / rr**7 + 3 * dd / rr**5)

        k = 1 / (4 * (1 - self.nu))
        u, grad = [], []
        # harmonic phi = 1/r, and phi = d2(1/r)/dz2
        u.append(-k * g[1])
        grad.append(-k * g[2])
        u.append(-k * g[3][:, :, 2, 2])
        grad.append(-k * g[4][:, :, :, 2, 2])
        # harmonic vector psi = (0, 0, d(1/r)/dz)
        psi = g[1][:, 2]
        d_psi = g[2][:, 2]
        dd_psi = g[3][:, 2]
        e = d[2]
        u3 = np.outer(psi, e) - k * (np.outer(psi, e) + x[:, 2:] * d_psi)
        g3 = np.einsum("i,mj->mij", e, d_psi) - k * (
            np.einsum("i,mj->mij", e, d_psi)
            + np.einsum("j,mi->mij", e, d_psi)
            + x[:, 2, None, None] * dd_psi
        )
        u.append(u3)
        grad.append(g3)
        return np.array(u), np.array(grad)

    def displacement(self, x):
        E = 2 * self.mu * (1 + self.nu)
        far = self.T / E * x * np.array([-self.nu, -self.nu, 1.0])
        x = np.where(np.linalg.norm(x, axis=1, keepdims=True) > 1e-12, x, np.nan)
        u, _ = self._basis(x)
        return far + np.einsum("k,kmi->mi", self.c, u)

    def stress(self, x):
        _, grad = self._basis(np.asarray(x, float))
        sigma = np.einsum("k,kmij->mij", self.c, self._hooke(grad))
        sigma[:, 2, 2] += self.T
        return sigma


def probe_points(radius=0.25):
    """Points relative to the pore centre: three spheres, meridians 0 and 45 degrees."""
    points = []
    for factor in (1.0, 1.2, 1.5):
        points.append((0, 0, factor * radius))
        for azimuth in (0, 45):
            for polar in (15, 30, 45, 60, 75, 90):
                a, b = np.radians(polar), np.radians(azimuth)
                direction = (np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a))
                points.append(tuple(factor * radius * np.array(direction)))
    return np.round(np.array(points), 6)


def outside(points, radius):
    """Push points that rounding left just inside the pore back onto its surface."""
    norm = np.linalg.norm(points, axis=1, keepdims=True)
    return points * np.maximum(1, radius / norm)


if __name__ == "__main__":
    points = outside(probe_points(), 0.25)
    nu = 0.3
    kt = (27 - 15 * nu) / (2 * (7 - 5 * nu))
    exact = ClassicalCavity(poisson=nu)
    print(
        f"classical: residual {exact.residual:.1e}, equator",
        exact.stress([[0.25, 0, 0]])[0, 2, 2],
        "formula",
        kt,
    )
    for order, na, nr in [
        [int(v) for v in s.split(",")] for s in sys.argv[1:] or ["9,1,2"]
    ]:
        t0 = time.time()
        fem = PoreFEM(order, (na, nr), poisson=nu)
        fem.solve_given_boundary(exact.displacement)
        check = np.abs(fem.stress(points)[:, 2, 2] - exact.stress(points)[:, 2, 2])
        fem.solve_periodic()
        szz = fem.stress(points)[:, 2, 2]
        peak = fem.stress([[0.25, 0, 0]])[0, 2, 2]
        print(
            f"order {order} elements {na}x{nr}: dofs {3 * len(fem.x)}, "
            f"check against classical max {check.max():.2e} mean {check.mean():.2e}, "
            f"periodic equator {peak:.6f}, mean strain {fem.mean_strain}, {time.time() - t0:.1f} s"
        )
    stored = Path(__file__).parents[1] / "materialite" / "benchmarks" / "pore.json"
    stored = json.loads(stored.read_text())["reference"]["szz"]
    print(f"largest difference from pore.json: {np.abs(szz - stored).max():.1e}")
