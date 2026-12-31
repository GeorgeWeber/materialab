"""An independent solution of the Sixty-four benchmark: finite elements.

python benchmarks/sixty_four_fem.py 4        # 4 bricks across a grain

27-node bricks on a periodic cube, backward Euler at every integration point and
Newton's method with a conjugate gradient solve preconditioned by FFT. It reads
the problem from sixty_four.json and shares no code with materialite, so that it
can check materialite's answer. Needs numpy and numba.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

PATH = Path(__file__).parents[1] / "materialite" / "benchmarks" / "sixty_four.json"
PROBLEM = json.loads(PATH.read_text())
C11, C12, C44 = (float(PROBLEM["elasticity"][k]) for k in ("C11", "C12", "C44"))
GAMMA0, EXPONENT, G0, HARDENING = (
    float(PROBLEM["slip"][k]) for k in ("gamma0", "n", "g_at_start", "h")
)
RATE, PEAK = PROBLEM["load"]["rate"], PROBLEM["load"]["peak"]
T_PULL = PEAK / RATE

S2 = np.sqrt(2.0)


def mandel(A):
    return np.array(
        [A[0, 0], A[1, 1], A[2, 2], S2 * A[1, 2], S2 * A[0, 2], S2 * A[0, 1]]
    )


def unmandel(v):
    a, b, c, d, e, f = v
    return np.array([[a, f / S2, e / S2], [f / S2, b, d / S2], [e / S2, d / S2, c]])


def bunge(phi1, Phi, phi2):
    """Columns are the crystal axes in sample coordinates."""
    p1, P, p2 = np.radians([phi1, Phi, phi2])
    z = lambda a: np.array(
        [[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]
    )
    x = np.array([[1, 0, 0], [0, np.cos(P), np.sin(P)], [0, -np.sin(P), np.cos(P)]])
    return (z(p2) @ x @ z(p1)).T


def crystals(euler):
    C = np.zeros((6, 6))
    C[:3, :3] = C12
    C[np.arange(3), np.arange(3)] = C11
    C[np.arange(3, 6), np.arange(3, 6)] = 2 * C44
    schmid = []
    for normal in ([1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]):
        for d in ([1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]):
            if np.dot(d, normal) == 0:
                s = np.array(d) / S2
                n = np.array(normal) / np.sqrt(3)
                schmid.append((np.outer(s, n) + np.outer(n, s)) / 2)
    assert len(schmid) == 12
    Cs, Ps = [], []
    for angles_ in euler:
        R = bunge(*angles_)
        Q = np.array([mandel(R @ unmandel(e) @ R.T) for e in np.eye(6)]).T
        Cs.append(Q @ C @ Q.T)
        Ps.append([mandel(R @ p @ R.T) for p in schmid])
    return np.array(Cs), np.array(Ps)


@njit(parallel=True, cache=True)
def update(strain, plastic, g_old, stress_old, grain, Cs, Ps, dt):
    """Backward Euler at each point: stress, slip resistance, plastic strain, tangent."""
    n_points = strain.shape[0]
    stress = np.empty((n_points, 6))
    g_new = np.empty(n_points)
    plastic_new = np.empty((n_points, 6))
    tangent = np.empty((n_points, 6, 6))
    failed = np.zeros(n_points, np.int64)
    for q in prange(n_points):
        C = Cs[grain[q]]
        P = Ps[grain[q]]
        x = np.empty(7)
        x[:6] = stress_old[q]
        x[6] = g_old[q]
        J = np.empty((7, 7))
        r = np.empty(7)
        ok = False
        for it in range(200):
            rate_sum = np.zeros(6)
            stiff = np.zeros((6, 6))
            dg_s = np.zeros(6)
            ds_g = np.zeros(6)
            total = 0.0
            g = x[6]
            for s in range(12):
                tau = 0.0
                for a in range(6):
                    tau += P[s, a] * x[a]
                ratio = abs(tau) / g
                power = ratio ** (EXPONENT - 1)
                rate = GAMMA0 * power * ratio * np.sign(tau)
                slope = GAMMA0 * EXPONENT * power / g
                total += abs(rate)
                for a in range(6):
                    rate_sum[a] += rate * P[s, a]
                    ds_g[a] += P[s, a] * (-EXPONENT * rate / g)
                    dg_s[a] += np.sign(tau) * slope * P[s, a]
                    for b in range(6):
                        stiff[a, b] += slope * P[s, a] * P[s, b]
            r[:6] = x[:6] - C @ (strain[q] - plastic[q] - dt * rate_sum)
            r[6] = g - g_old[q] - HARDENING * dt * total
            if np.max(np.abs(r[:6])) < 1e-8 and abs(r[6]) < 1e-9:
                ok = True
                break
            J[:6, :6] = np.eye(6) + dt * C @ stiff
            J[:6, 6] = dt * (C @ ds_g)
            J[6, :6] = -HARDENING * dt * dg_s
            J[6, 6] = 1 + HARDENING * dt * EXPONENT * total / g
            step = np.linalg.solve(J, -r)
            # keep any resolved shear from jumping by more than a fifth of g
            biggest = 0.0
            for s in range(12):
                change = 0.0
                for a in range(6):
                    change += P[s, a] * step[a]
                biggest = max(biggest, abs(change) / g)
            if biggest > 0.2:
                step *= 0.2 / biggest
            x += step
        if not ok:
            failed[q] = 1
        stress[q] = x[:6]
        g_new[q] = x[6]
        stiff = np.zeros((6, 6))
        rate_sum = np.zeros(6)
        for s in range(12):
            tau = 0.0
            for a in range(6):
                tau += P[s, a] * x[a]
            ratio = abs(tau) / x[6]
            power = ratio ** (EXPONENT - 1)
            for a in range(6):
                rate_sum[a] += GAMMA0 * power * ratio * np.sign(tau) * P[s, a]
                for b in range(6):
                    stiff[a, b] += GAMMA0 * EXPONENT * power / x[6] * P[s, a] * P[s, b]
        plastic_new[q] = plastic[q] + dt * rate_sum
        tangent[q] = np.linalg.solve(np.eye(6) + dt * C @ stiff, C)
    return stress, g_new, plastic_new, tangent, failed.sum()


class Mesh:
    def __init__(self, bricks):
        N = 4 * bricks  # elements per side of the box
        M = 2 * N  # periodic nodes per side
        self.N, self.M, h = N, M, 1.0 / N
        nodes = np.array([0.0, 0.5, 1.0])
        g, w = np.polynomial.legendre.leggauss(3)
        g, w = (g + 1) / 2, w / 2
        V = np.linalg.inv(np.vander(nodes, 3))  # Lagrange coefficients
        val = np.vander(g, 3) @ V
        der = np.stack([2 * g, np.ones(3), 0 * g], 1) @ V / h
        B = np.zeros((27, 6, 27, 3))
        for q, (a, b, c) in enumerate(np.ndindex(3, 3, 3)):
            for p, (i, j, k) in enumerate(np.ndindex(3, 3, 3)):
                dx = der[a, i] * val[b, j] * val[c, k]
                dy = val[a, i] * der[b, j] * val[c, k]
                dz = val[a, i] * val[b, j] * der[c, k]
                grad = (dx, dy, dz)
                for comp in range(3):
                    H = np.zeros((3, 3))
                    H[comp] = grad
                    B[q, :, p, comp] = mandel((H + H.T) / 2)
        self.B = B.reshape(27 * 6, 81)
        self.w = np.einsum("i,j,k->ijk", w, w, w).ravel() * h**3
        ex, ey, ez = [
            a.ravel() for a in np.meshgrid(*[np.arange(N)] * 3, indexing="ij")
        ]
        i, j, k = [a.ravel() for a in np.meshgrid(*[np.arange(3)] * 3, indexing="ij")]
        conn = (((2 * ex[:, None] + i) % M) * M + (2 * ey[:, None] + j) % M) * M + (
            2 * ez[:, None] + k
        ) % M
        self.dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(N**3, 81)
        self.ndof = 3 * M**3
        self.n_elements = N**3

    def strain(self, u):
        return (u[self.dofs] @ self.B.T).reshape(-1, 6)

    def force(self, stress):
        s = stress.reshape(self.n_elements, 27, 6) * self.w[None, :, None]
        f = s.reshape(self.n_elements, 162) @ self.B
        return np.bincount(self.dofs.ravel(), f.ravel(), self.ndof)

    def preconditioner(self, D):
        """Inverse of the same mesh filled with the one stiffness D, by FFT."""
        B = self.B.reshape(27, 6, 81)
        Ke = sum(self.w[q] * B[q].T @ D @ B[q] for q in range(27))
        N = self.N
        local = np.array(list(np.ndindex(3, 3, 3)))
        kind = (local % 2) @ np.array([4, 2, 1])
        shift = local // 2
        freq = (
            np.stack(
                np.meshgrid(
                    np.fft.fftfreq(N),
                    np.fft.fftfreq(N),
                    np.fft.rfftfreq(N),
                    indexing="ij",
                ),
                -1,
            )
            * 2
            * np.pi
        )
        flat = freq.reshape(-1, 3)
        A = np.zeros((len(flat), 24, 24), complex)
        for p in range(27):
            for r in range(27):
                phase = np.exp(1j * flat @ (shift[r] - shift[p]))
                A[:, 3 * kind[p] : 3 * kind[p] + 3, 3 * kind[r] : 3 * kind[r] + 3] += (
                    phase[:, None, None] * Ke[3 * p : 3 * p + 3, 3 * r : 3 * r + 3]
                )
        inv = np.empty_like(A)
        inv[1:] = np.linalg.inv(A[1:])
        inv[0] = np.linalg.pinv(A[0], rcond=1e-10, hermitian=True)
        M = self.M

        def apply(res):
            r = res.reshape(M, M, M, 3)
            cells = r.reshape(N, 2, N, 2, N, 2, 3).transpose(0, 2, 4, 1, 3, 5, 6)
            cells = cells.reshape(N, N, N, 24)
            hat = np.fft.rfftn(cells, axes=(0, 1, 2))
            out = np.einsum("kij,kj->ki", inv, hat.reshape(-1, 24), optimize=True)
            x = np.fft.irfftn(out.reshape(hat.shape), s=(N, N, N), axes=(0, 1, 2))
            x = x.reshape(N, N, N, 2, 2, 2, 3).transpose(0, 3, 1, 4, 2, 5, 6)
            return x.reshape(-1)

        return apply


def conjugate_gradient(matvec, b, precondition, tol, max_iterations=500):
    x = np.zeros_like(b)
    r = b.copy()
    z = precondition(r)
    p = z.copy()
    rz = r @ z
    target = tol * np.sqrt(rz)
    for it in range(1, max_iterations + 1):
        Ap = matvec(p)
        alpha = rz / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        z = precondition(r)
        rz_new = r @ z
        if np.sqrt(abs(rz_new)) < target:
            return x
        p = z + rz_new / rz * p
        rz = rz_new
    raise RuntimeError("linear solve did not converge")


def solve(bricks, dt=0.2):
    """Mean szz of each grain after the pull and after the push back, (64, 2)."""
    mesh = Mesh(bricks)
    Cs, Ps = crystals(np.array(PROBLEM["angles"]))
    N = mesh.N
    cell = np.arange(N) // bricks
    i, j, k = np.meshgrid(cell, cell, cell, indexing="ij")
    grain = np.repeat((16 * i + 4 * j + k).ravel(), 27)
    n_points = N**3 * 27
    w = np.tile(mesh.w, N**3)
    free = np.array([0, 1, 3, 4, 5])  # mean strains left to find
    u, E = np.zeros(mesh.ndof), np.zeros(6)
    plastic, stress = np.zeros((n_points, 6)), np.zeros((n_points, 6))
    g = np.full(n_points, G0)
    u_old, E_old = u.copy(), E.copy()
    u_older, E_older = u.copy(), E.copy()
    stress_scale = 60.0
    outputs = []
    for step in range(1, int(round(2 * T_PULL / dt)) + 1):
        t = step * dt
        # guess that this step goes like the last one, unless the load turned
        turned = abs(t - dt - T_PULL) < dt / 2
        u, E = u_old.copy(), E_old.copy()
        if step > 1 and not turned:
            u, E = 2 * u_old - u_older, 2 * E_old - E_older
        E[2] = PEAK - abs(PEAK - RATE * t)
        for iteration in range(30):
            strain = mesh.strain(u) + E
            s_new, g_new, p_new, D, failed = update(
                strain, plastic, g, stress, grain, Cs, Ps, dt
            )
            assert failed == 0, f"{failed} points failed"
            Ru = mesh.force(s_new)
            RE = (w @ s_new)[free]
            if (
                np.abs(Ru).max() < 2e-5 * stress_scale / N**2
                and np.abs(RE).max() < 2e-6 * stress_scale
            ):
                break
            D0 = np.einsum("q,qij->ij", w, D)
            solve_u = mesh.preconditioner(D0)
            inv_E = np.linalg.inv(D0[np.ix_(free, free)])

            def matvec(v):
                du, dE = v[: mesh.ndof], np.zeros(6)
                dE[free] = v[mesh.ndof :]
                ds = np.einsum("qij,qj->qi", D, mesh.strain(du) + dE, optimize=True)
                return np.concatenate([mesh.force(ds), (w @ ds)[free]])

            def precondition(r):
                return np.concatenate([solve_u(r[: mesh.ndof]), inv_E @ r[mesh.ndof :]])

            change = conjugate_gradient(
                matvec, -np.concatenate([Ru, RE]), precondition, 2e-3
            )
            u = u + change[: mesh.ndof]
            E[free] += change[mesh.ndof :]
        else:
            raise RuntimeError("Newton did not converge")
        stress, g, plastic = s_new, g_new, p_new
        u_older, E_older = u_old, E_old
        u_old, E_old = u.copy(), E.copy()
        if abs(t - T_PULL) < dt / 2 or abs(t - 2 * T_PULL) < dt / 2:
            total, volume = np.zeros(64), np.zeros(64)
            np.add.at(total, grain, w * stress[:, 2])
            np.add.at(volume, grain, w)
            outputs.append(total / volume)
    return np.array(outputs).T


if __name__ == "__main__":
    t0 = time.time()
    answers = solve(int(sys.argv[1]))
    np.savetxt(sys.stdout, answers, fmt="%.4f")
    reference = PROBLEM.get("reference")
    if reference:
        miss = np.abs(answers - reference["szz"]).mean()
        score = 100 * miss / PROBLEM["mean_stress_after_pull"]
        print(f"score {score:.3f}, {time.time() - t0:.0f} s", file=sys.stderr)
