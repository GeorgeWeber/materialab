"""Checks behind the claims: where the gradients hold and where things break.

    python checks.py fits.json checks.json

``fits.json`` is the output of fit.py.
"""

import json
import logging
import sys
import time

import numpy as np
from fit import NOISE, TIGHT, fit, identifiability, polycrystal, simulate
from laws import make_law

from materialite.models.small_strain_fft import (
    ElasticViscoplastic,
    Sensitivity,
    voce,
)
from materialite import Order4SymmetricTensor, SlipSystem


class Failures(logging.Handler):
    """Counts local solves that did not converge, so the time step was halved."""

    count = 0

    def emit(self, record):
        if "Too many" in record.getMessage():
            Failures.count += 1


def gradient_error(material, law, path, names, step=1.0e-4, **kwargs):
    """Largest difference from central finite differences, per parameter."""
    sensitivity = Sensitivity(names)
    simulate(material, law, path, sensitivity, **TIGHT, **kwargs)
    errors = {}
    for k, name in enumerate(names):
        value = law.parameters[name]
        curves = []
        for sign in [1, -1]:
            law.parameters[name] = value * (1 + sign * step)
            curves.append(simulate(material, law, path, **TIGHT, **kwargs)[1])
        law.parameters[name] = value
        difference = (curves[0] - curves[1]) / (2 * step * value)
        analytic = sensitivity.d_stress[:, k, 2]
        errors[name] = float(
            np.abs(analytic - difference).max() / np.abs(difference).max()
        )
    return errors


def against_hand_derived(material):
    """The built-in law and the same law written as a residual."""
    names = ["C11", "C12", "C44", "rate0", "n", "g0", "theta0", "theta1", "tau1"]
    built_in_names = {
        "rate0": "reference_slip_rate",
        "n": "rate_exponent",
        "g0": "slip_resistance",
        "theta0": "theta_0",
        "theta1": "theta_1",
        "tau1": "tau_1",
    }
    law = make_law("voce")
    p = law.parameters
    built_in = ElasticViscoplastic(
        stiffness=Order4SymmetricTensor.from_cubic_constants(
            p["C11"], p["C12"], p["C44"]
        ),
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=p["rate0"],
        rate_exponent=p["n"],
        slip_resistance=p["g0"],
        hardening_function=voce,
        hardening_properties={
            "theta_0": p["theta0"],
            "theta_1": p["theta1"],
            "tau_1": p["tau1"],
        },
    )
    built_in.tolerance = 1.0e-11
    hand = Sensitivity([built_in_names.get(n, n) for n in names])
    auto = Sensitivity(names)
    seconds = []
    stresses = []
    for model, sensitivity in [(built_in, hand), (law, auto)]:
        clock = time.time()
        stresses.append(
            simulate(
                material, model, "tension", sensitivity, time_step=5.0e-4, **TIGHT
            )[1]
        )
        seconds.append(time.time() - clock)
    return dict(
        stress=float(np.abs(stresses[1] - stresses[0]).max() / stresses[0].max()),
        gradients={
            name: float(
                np.abs(auto.d_stress[:, k] - hand.d_stress[:, k]).max()
                / np.abs(hand.d_stress[:, k]).max()
            )
            for k, name in enumerate(names)
        },
        seconds_hand=seconds[0],
        seconds_autodiff=seconds[1],
    )


def identifiability_at(material, law_name, path, names):
    law = make_law(law_name)
    sensitivity = Sensitivity(names)
    simulate(material, law, path, sensitivity)
    values = np.array([law.parameters[n] for n in names])
    return identifiability(sensitivity.d_stress[:, :, 2] * values / NOISE, names), (
        sensitivity.d_stress[:, :, 2] * values
    )


def main(fits_file, output):
    logger = logging.getLogger()
    logger.addHandler(Failures())
    for name in ["AutodiffLaw", "SmallStrainFFT", "ElasticViscoplastic"]:
        logging.getLogger(name).setLevel(logging.INFO)
    with open(fits_file) as file:
        fits = json.load(file)
    results = {}
    material = polycrystal()

    def save():
        with open(output, "w") as file:
            json.dump(results, file)

    def report(key, value):
        results[key] = value
        print(key, json.dumps(value)[:600], flush=True)
        save()

    report("hand_derived", against_hand_derived(material))

    small = polycrystal(points=6, grains=8)
    report(
        "gradients",
        {
            "voce": gradient_error(
                small, make_law("voce"), "tension", ["g0", "n", "theta0"]
            ),
            "backstress": gradient_error(
                small, make_law("backstress"), "cyclic", ["g0", "c", "d", "b", "gs"]
            ),
            "density": gradient_error(
                small,
                make_law("density"),
                "tension",
                ["g0", "m", "alpha", "k1", "k2"],
            ),
        },
    )

    # The exact degeneracy: only g * rate0 ** (-1 / n) enters the flow rule
    names = ["rate0", "g0", "c", "d", "b", "gs"]
    analysis, scaled = identifiability_at(material, "backstress", "cyclic", names)
    expected = np.array([10.0, 1, 0, 0, 0, 1])  # c, d and b keep their values
    expected /= np.linalg.norm(expected)
    found = np.array(list(analysis["weakest_direction"].values()))
    report(
        "degeneracy",
        dict(
            singular_values=analysis["singular_values"],
            expected=expected.tolist(),
            found=(found * np.sign(found @ expected)).tolist(),
            residual=float(
                np.linalg.norm(scaled @ expected) / np.linalg.norm(scaled, 2)
            ),
        ),
    )

    # Which data can tell the parameters apart, at the true values
    names = ["g0", "c", "d", "b", "gs"]
    report(
        "identifiability",
        {
            path: identifiability_at(material, "backstress", path, names)[0]
            for path in ["tension", "cyclic"]
        },
    )

    # Where the local solve struggles
    stress_test = {}
    for label, changes, step in [
        ("n = 10, dt = 1e-3", {}, 1.0e-3),
        ("n = 50, dt = 1e-3", {"n": 50.0}, 1.0e-3),
        ("n = 10, dt = 4e-3", {}, 4.0e-3),
        ("n = 200, dt = 1e-3", {"n": 200.0}, 1.0e-3),
    ]:
        Failures.count = 0
        clock = time.time()
        try:
            simulate(
                small,
                make_law("voce", **changes),
                "tension",
                Sensitivity(["g0"]),
                time_step=step,
            )
            outcome = "finished"
        except (ValueError, np.linalg.LinAlgError) as error:
            outcome = f"failed: {error}"
        stress_test[label] = dict(
            outcome=outcome, step_halvings=Failures.count, seconds=time.time() - clock
        )
    report("stress_test", stress_test)

    # A harder test: data from a finer grid and finer time steps than the fit
    law = make_law("backstress")
    fine = polycrystal(points=16)
    stress = simulate(fine, law, "cyclic", time_step=5.0e-4)[1][1::2]
    noisy = stress + NOISE * np.random.default_rng(2).standard_normal(len(stress))
    start = dict(g0=120.0, c=15000.0, d=1600.0, b=40.0, gs=90.0)
    harder = fit(material, make_law("backstress"), "cyclic", noisy, start)
    harder.pop("history")
    coarse = np.array(fits["cyclic_data"]["clean"])
    harder["discretization_rms"] = float(np.sqrt(np.mean((stress - coarse) ** 2)))
    harder["truth"] = {n: law.parameters[n] for n in start}
    report("harder", harder)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
