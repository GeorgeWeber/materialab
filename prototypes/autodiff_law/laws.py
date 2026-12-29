"""Three FCC crystal plasticity laws, each written as update equations only."""

import jax.numpy as jnp
import numpy as np
from autodiff_law import AutodiffLaw

from materialite import Order4SymmetricTensor, SlipSystem

SCHMID = jnp.asarray(SlipSystem.octahedral().schmid_tensor.sym.components)  # (12, 6)
CUBIC = [
    jnp.asarray(Order4SymmetricTensor.from_cubic_constants(*unit).components)
    for unit in np.eye(3)
]


def stiffness(p):
    return p["C11"] * CUBIC[0] + p["C12"] * CUBIC[1] + p["C44"] * CUBIC[2]


def power(x, n):
    return jnp.abs(x) ** (n - 1) * x


def elasticity(new, old, strain, p, dt, rate):
    """The two equations every law here shares."""
    return {
        "stress": new["stress"] - stiffness(p) @ (strain - new["plastic_strain"]),
        "plastic_strain": new["plastic_strain"]
        - old["plastic_strain"]
        - dt * SCHMID.T @ rate,
    }


def base_state(**extra):
    return {"stress": jnp.zeros(6), "plastic_strain": jnp.zeros(6), **extra}


# Law A: materialite's ElasticViscoplastic with Voce hardening, as a residual


def voce_state(p):
    return base_state(strength=jnp.full(12, p["g0"]), slip=jnp.zeros(1))


def voce_residual(new, old, strain, p, dt):
    rate = p["rate0"] * power(SCHMID @ new["stress"] / new["strength"], p["n"])

    def curve(s):
        decay = jnp.exp(-p["theta0"] / p["tau1"] * s)
        return p["theta1"] * s - (p["tau1"] + p["theta1"] * s) * decay

    return {
        **elasticity(new, old, strain, p, dt, rate),
        "strength": new["strength"]
        - old["strength"]
        - (curve(new["slip"]) - curve(old["slip"])),
        "slip": new["slip"] - old["slip"] - dt * jnp.sum(jnp.abs(rate)),
    }


# Law B: kinematic hardening (Armstrong-Frederick backstress on each slip system)
# with saturating isotropic hardening


def backstress_state(p):
    return base_state(backstress=jnp.zeros(12), strength=jnp.full(12, p["g0"]))


def backstress_residual(new, old, strain, p, dt):
    driving = SCHMID @ new["stress"] - new["backstress"]
    rate = p["rate0"] * power(driving / new["strength"], p["n"])
    slip_rate = jnp.sum(jnp.abs(rate))
    recovery = new["backstress"] * jnp.abs(rate)
    hardening = p["b"] * (p["gs"] - new["strength"]) * slip_rate
    return {
        **elasticity(new, old, strain, p, dt, rate),
        "backstress": new["backstress"]
        - old["backstress"]
        - dt * (p["c"] * rate - p["d"] * recovery),
        "strength": new["strength"] - old["strength"] - dt * hardening,
    }


# Law C: dislocation density (Kocks-Mecking) with an exponential (sinh) flow rule


def density_state(p):
    return base_state(density=jnp.ones(12))  # in units of the initial density


def density_residual(new, old, strain, p, dt):
    strength = p["g0"] + p["alpha"] * (jnp.sqrt(jnp.sum(new["density"])) - 12**0.5)
    ratio = SCHMID @ new["stress"] / strength
    rate = p["rate0"] * jnp.sinh(p["m"] * ratio) / jnp.sinh(p["m"])
    production = p["k1"] * jnp.sqrt(new["density"]) - p["k2"] * new["density"]
    return {
        **elasticity(new, old, strain, p, dt, rate),
        "density": new["density"] - old["density"] - dt * production * jnp.abs(rate),
    }


SCALES = {
    "stress": 100.0,
    "plastic_strain": 1.0e-3,
    "strength": 100.0,
    "slip": 1.0e-2,
    "backstress": 10.0,
    "density": 10.0,
}

ELASTIC = {"C11": 168.0e3, "C12": 121.0e3, "C44": 75.0e3}

LAWS = {
    "voce": (
        voce_residual,
        voce_state,
        dict(rate0=1.0, n=10.0, g0=100.0, theta0=2000.0, theta1=100.0, tau1=60.0),
    ),
    "backstress": (
        backstress_residual,
        backstress_state,
        dict(rate0=1.0, n=10.0, g0=80.0, c=30000.0, d=800.0, b=20.0, gs=130.0),
    ),
    "density": (
        density_residual,
        density_state,
        dict(rate0=1.0, m=12.0, g0=100.0, alpha=25.0, k1=200.0, k2=10.0),
    ),
}


def make_law(name, **changes):
    residual, initial_state, parameters = LAWS[name]
    return AutodiffLaw(
        residual, initial_state, {**ELASTIC, **parameters, **changes}, SCALES
    )
