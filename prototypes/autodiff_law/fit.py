"""Fit crystal plasticity laws to noisy stress-strain curves of a small polycrystal.

    python fit.py results.json

The data are synthetic: a law with known parameters is simulated and Gaussian
noise is added. Each fit is Levenberg-Marquardt style least squares on the log of
the parameters, with the Jacobian either from Sensitivity or from finite
differences. Changing the law changes one argument and nothing else.
"""

import json
import logging
import sys
import time

import numpy as np
from laws import make_law
from scipy.optimize import least_squares

from materialite import Material, Order2SymmetricTensor
from materialite.models.small_strain_fft import (
    LoadSchedule,
    Sensitivity,
    SmallStrainFFT,
)

NOISE = 2.0  # MPa, standard deviation
TIGHT = dict(
    global_tolerance=1.0e-9,
    strain_correction_tolerance=1.0e-9,
    linear_solver_tolerance=1.0e-8,
)
PATHS = {  # strain_zz at these times, at a strain rate of 1/s
    "tension": ([0, 0.012], [0, 0.012]),
    "cyclic": ([0, 0.006, 0.018, 0.030], [0, 0.006, -0.006, 0.006]),
}


def polycrystal(points=8, grains=20, seed=0):
    rng = np.random.default_rng(seed)
    return (
        Material(dimensions=[points] * 3, sizes=[1.0, 1.0, 1.0])
        .create_voronoi(num_regions=grains, rng=rng)
        .assign_random_orientations(rng=rng)
    )


def simulate(material, law, path, sensitivity=None, time_step=1.0e-3, **tolerances):
    """Mean strain_zz and stress_zz after each step, lateral stresses free."""
    times, strains = PATHS[path]
    direction = Order2SymmetricTensor(np.array([0.0, 0, 1, 0, 0, 0]))

    def strain_increment(t, dt):
        return direction * (
            np.interp(t + dt, times, strains) - np.interp(t, times, strains)
        )

    def no_stress(t, dt):
        return Order2SymmetricTensor.zero()

    mask = np.array([1.0, 1, 0, 1, 1, 1])
    solver = SmallStrainFFT(
        load_schedule=LoadSchedule(strain_increment, no_stress, no_stress, mask),
        end_time=times[-1],
        initial_time_increment=time_step,
        constitutive_model=law,
    )
    outputs = np.arange(1, round(times[-1] / time_step) + 1) * time_step
    result = solver(
        material, sensitivity=sensitivity, output_times=outputs, **tolerances
    )
    return (
        result.extract("strain").components.mean(axis=0)[:, 2],
        result.extract("stress").components.mean(axis=0)[:, 2],
    )


def fit(material, law, path, data, start, method="sensitivity"):
    """Least squares over the log of the parameters named in ``start``."""
    names = list(start)
    sensitivity = Sensitivity(names)
    evaluations, runs = {}, [0]
    clock = time.time()

    def evaluate(log_values, with_gradient):
        law.parameters.update(zip(names, np.exp(log_values)))
        runs[0] += 1
        _, stress = simulate(
            material, law, path, sensitivity if with_gradient else None
        )
        jacobian = None
        if with_gradient:
            jacobian = sensitivity.d_stress[:, :, 2] * np.exp(log_values) / NOISE
        evaluations[log_values.tobytes()] = jacobian
        history.append(
            dict(
                values=dict(zip(names, np.exp(log_values).tolist())),
                stress=stress.tolist(),
                rms=float(np.sqrt(np.mean((stress - data) ** 2))),
                seconds=time.time() - clock,
            )
        )
        return (stress - data) / NOISE

    history = []
    x0 = np.log(list(start.values()))
    options = dict(
        bounds=(x0 - np.log(6), x0 + np.log(6)), ftol=1e-5, xtol=1e-5, max_nfev=40
    )
    if method == "sensitivity":

        def jacobian(x):
            if evaluations.get(x.tobytes()) is None:
                evaluate(x, True)
            return evaluations[x.tobytes()]

        solution = least_squares(
            lambda x: evaluate(x, True), x0, jac=jacobian, **options
        )
    else:
        solution = least_squares(
            lambda x: evaluate(x, False), x0, jac="2-point", diff_step=1e-5, **options
        )
    seconds = time.time() - clock

    values = np.exp(solution.x)
    law.parameters.update(zip(names, values))
    result = dict(
        method=method,
        values=dict(zip(names, values.tolist())),
        rms=float(np.sqrt(np.mean((solution.fun * NOISE) ** 2))),
        runs=runs[0],
        seconds=seconds,
        history=history,
    )
    result.update(identifiability(solution.jac, names))
    return result


def identifiability(jacobian, names):
    """Linearized uncertainty, from d(residual / noise) / d(log parameter)."""
    _, singular, directions = np.linalg.svd(jacobian, full_matrices=False)
    covariance = directions.T @ np.diag(singular**-2.0) @ directions
    deviation = np.sqrt(np.diag(covariance))
    return dict(
        one_sigma_percent=dict(zip(names, (100 * deviation).tolist())),
        correlation=(covariance / np.outer(deviation, deviation)).tolist(),
        singular_values=singular.tolist(),
        weakest_direction=dict(zip(names, directions[-1].tolist())),
    )


def main(output):
    logging.disable(logging.CRITICAL)
    material = polycrystal()
    rng = np.random.default_rng(1)
    results = dict(noise=NOISE)

    def make_data(law_name, path, **kwargs):
        law = make_law(law_name)
        strain, stress = simulate(material, law, path, **TIGHT, **kwargs)
        noisy = stress + NOISE * rng.standard_normal(len(stress))
        truth = dict(law.parameters)
        return (
            dict(strain=strain.tolist(), clean=stress.tolist(), noisy=noisy.tolist()),
            truth,
        )

    starts = {
        "voce": dict(g0=150.0, theta0=1000.0, theta1=50.0, tau1=100.0),
        "backstress": dict(g0=120.0, c=15000.0, d=1600.0, b=40.0, gs=90.0),
    }

    def save():
        with open(output, "w") as file:
            json.dump(results, file)

    def run(key, law_name, path, data, **kwargs):
        results[key] = fit(
            material,
            make_law(law_name),
            path,
            np.array(data["noisy"]),
            starts[law_name],
            **kwargs,
        )
        r = results[key]
        print(
            f"{key}: rms {r['rms']:.2f} MPa, {r['runs']} runs, {r['seconds']:.0f} s",
            {k: round(v, 1) for k, v in r["values"].items()},
            {k: round(v, 1) for k, v in r["one_sigma_percent"].items()},
            flush=True,
        )
        save()

    tension, results["voce_truth"] = make_data("voce", "tension")
    cyclic, results["backstress_truth"] = make_data("backstress", "cyclic")
    results["tension_data"], results["cyclic_data"] = tension, cyclic

    run("voce_on_tension", "voce", "tension", tension)
    run("voce_on_cyclic", "voce", "cyclic", cyclic)
    run("backstress_on_cyclic", "backstress", "cyclic", cyclic)
    run("voce_on_tension_fd", "voce", "tension", tension, method="difference")
    run("backstress_on_cyclic_fd", "backstress", "cyclic", cyclic, method="difference")


if __name__ == "__main__":
    main(sys.argv[1])
