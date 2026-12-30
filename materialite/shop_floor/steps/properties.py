# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""Models that go from a grain structure to stress and strain."""

import re

from ..registry import Curve, Field, Need, Number, Setting, Step, register

FFT = "materialite.models.small_strain_fft"
STRESS, STRAIN = Field("stress", "MPa", "stress"), Field("strain", "", "strain")
EXAMPLE = (
    "Example value of the notebook on constitutive models; use that of your metal."
)
AXES = (("x", "x"), ("y", "y"), ("z", "z"))
CUBIC = (
    Setting("C11", "Elastic constant C11", EXAMPLE, unit="GPa", into="MPa", arg="stiffness.C11", default=243.3, low=1e-6, group="Metal", advanced=True, when=("behaviour", ("crystal", "elastic"))),
    Setting("C12", "Elastic constant C12", EXAMPLE, unit="GPa", into="MPa", arg="stiffness.C12", default=156.7, low=0.0, group="Metal", advanced=True, when=("behaviour", ("crystal", "elastic"))),
    Setting("C44", "Elastic constant C44", EXAMPLE, unit="GPa", into="MPa", arg="stiffness.C44", default=117.8, low=1e-6, group="Metal", advanced=True, when=("behaviour", ("crystal", "elastic"))),
)  # fmt: skip
CRYSTAL, PLASTIC = ("behaviour", "crystal"), ("behaviour", "isotropic")


def _pull(w, s):
    np = w.use("numpy", alias="np")
    if s.behaviour in ("crystal", "elastic"):
        Order4 = w.use("materialite", "Order4SymmetricTensor")
        stiffness = w.let("stiffness", Order4.from_cubic_constants(**s.arguments("stiffness")))  # fmt: skip
    if s.behaviour == "elastic":
        metal = w.use(FFT, "Elastic")(stiffness)
    elif s.behaviour == "crystal":
        metal = w.use(FFT, "ElasticViscoplastic")(
            stiffness=stiffness,
            slip_systems=w.use("materialite", "SlipSystem").octahedral(),
            **s.arguments("crystal"),
            hardening_function=w.use(FFT, "voce"),
        )
    else:
        metal = w.use(FFT, "IsotropicElasticPlastic")(
            **s.arguments("isotropic"), hardening_function=w.use(FFT, "linear")
        )
    metal = w.let("metal", metal)
    if s.pores:
        nothing = w.use(FFT, "Elastic")(w.use("materialite", "Order4SymmetricTensor").zero())  # fmt: skip
        metal = w.let("metal", w.use(FFT, "Multiphase").from_material(
            w.material, phase_label=s.pores, phases=[0, 1], constitutive_models=[metal, nothing]),
            f"Voxels with {s.pores} = 1 have no stiffness")  # fmt: skip
    pull = w.let("pull", w.use(FFT, "LoadSchedule").from_constant_uniaxial_strain_rate(**s.arguments("load")))  # fmt: skip
    points = 1 if s.behaviour == "elastic" else s.points
    end = w.let("end_time", s.strain / s.rate, "Strain divided by strain rate")
    model = w.let("model", w.use(FFT, "SmallStrainFFT")(load_schedule=pull, end_time=end, constitutive_model=metal))  # fmt: skip
    material = w.let("material", w.material.run(model, output_times=np.linspace(end / points, end, points), **s.arguments("run")))  # fmt: skip
    axis = "xyz".index(s.direction)
    strain = w.let("strain", np.insert(material.extract("strain").mean("p").components[:, axis], 0, 0.0), f"Means over the block, along {s.direction}")  # fmt: skip
    stress = w.let("stress", np.insert(material.extract("stress").mean("p").components[:, axis], 0, 0.0))  # fmt: skip
    w.let("last_stress", stress[-1])
    if s.behaviour == "elastic":
        w.let("modulus", stress[-1] / strain[-1])


def _pulled(s, line):
    """The model says "New increment: time 0.001 + 0.0005"."""
    found = re.search(r"time ([\d.e+-]+) \+", line)
    return float(found[1]) * s["rate"] / (s["strain"] / 100) if found else None


def _look_at_pull(s, before):
    if s["behaviour"] in ("crystal", "elastic") and s["C11"] <= abs(s["C12"]):
        yield "error", "C11", "C11 has to be larger than C12, otherwise the crystal is not stable."  # fmt: skip
    if (
        s["behaviour"] == "isotropic"
        and not s["shear"] * 2 <= s["modulus"] < s["shear"] * 3
    ):
        yield "error", "shear", "The shear modulus has to be between a third and a half of the modulus."  # fmt: skip
    if before and s["behaviour"] == "crystal" and before.points * s["points"] > 700_000:
        minutes = before.points * s["points"] / 40_960 * 2.5 / 60
        yield "warning", "points", f"This may take about {minutes:.0f} minutes or more. Fewer voxels or fewer points on the curve are faster."  # fmt: skip


register(
    Step(
        kind="pull",
        title="Pull test",
        group="Property models",
        purpose="Pulls the block in one direction and gives the stress-strain curve and the stress in every voxel.",
        covers=("models.SmallStrainFFT", "models.LoadSchedule", "models.Elastic", "models.ElasticViscoplastic", "models.IsotropicElasticPlastic", "SlipSystem"),  # fmt: skip
        targets={
            "stiffness": "materialite.tensor:Order4SymmetricTensor.from_cubic_constants",
            "crystal": FFT + ".elastic_viscoplastic:ElasticViscoplastic",
            "isotropic": FFT + ".isotropic_elastic_plastic:IsotropicElasticPlastic",
            "load": FFT
            + ".load_schedule:LoadSchedule.from_constant_uniaxial_strain_rate",
            "model": FFT + ".small_strain_fft:SmallStrainFFT",
            "run": FFT + ".small_strain_fft:SmallStrainFFT.run",
        },
        note="The block repeats itself in all directions, so opposite sides fit together.",
        settings=(
            Setting("behaviour", "The metal is", "Crystal plasticity: every grain slips on its own planes. Elastic: no plastic strain, only stiffness. Isotropic: grains do not matter.", kind="choice", default="crystal",
                    choices=(("crystal", "crystal plasticity"), ("elastic", "elastic crystals"), ("isotropic", "isotropic, plastic"))),
            Setting("direction", "Pull along", kind="choice", arg="load.direction", choices=AXES),
            Setting("strain", "Strain at the end", "Small strains only: the model does not follow the change of shape.", unit="%", feeds="model.end_time", default=1.0, low=1e-6, high=20.0, usual=(0.01, 5)),
            Setting("points", "Points on the curve", "Every point is a step of the calculation; the stress of every voxel is kept for each.", kind="integer", feeds="run.output_times", default=10, low=1, high=500, when=("behaviour", ("crystal", "isotropic"))),
            Setting("rate", "Strain rate", unit="1/s", arg="load.magnitude", low=1e-12, advanced=True, group="Test"),
            Setting("pores", "Pores are where", "Field that is 1 in a pore and 0 in the metal. The step 'Put in a sphere or a box' makes one.", kind="field", feeds="model.constitutive_model", default="", choices=(("", "no pores"),), advanced=True, group="Test"),
        ) + CUBIC + (
            Setting("resistance", "Slip resistance at the start", "Shear stress at which slip sets in. " + EXAMPLE, unit="MPa", into="MPa", arg="crystal.slip_resistance", default=143.0, low=1e-9, group="Metal", when=CRYSTAL),
            Setting("tau_1", "Hardening: rise tau_1", "Voce law. " + EXAMPLE, unit="MPa", into="MPa", arg="crystal.hardening_properties.tau_1", default=50.0, low=1e-9, group="Metal", advanced=True, when=CRYSTAL),
            Setting("theta_0", "Hardening: slope at the start theta_0", "Voce law. " + EXAMPLE, unit="MPa", into="MPa", arg="crystal.hardening_properties.theta_0", default=1450.0, group="Metal", advanced=True, when=CRYSTAL),
            Setting("theta_1", "Hardening: slope later theta_1", "Voce law. " + EXAMPLE, unit="MPa", into="MPa", arg="crystal.hardening_properties.theta_1", default=95.0, group="Metal", advanced=True, when=CRYSTAL),
            Setting("exponent", "Rate exponent", "High: strength hardly depends on the strain rate. " + EXAMPLE, arg="crystal.rate_exponent", default=10.0, low=1.0, group="Metal", advanced=True, when=CRYSTAL),
            Setting("slip_rate", "Reference slip rate", "Rate at which slip needs just the slip resistance. " + EXAMPLE, unit="1/s", arg="crystal.reference_slip_rate", default=1.0, low=1e-30, group="Metal", advanced=True, when=CRYSTAL),
            Setting("modulus", "Modulus of elasticity", EXAMPLE, unit="GPa", into="MPa", arg="isotropic.modulus", default=200.0, low=1e-6, group="Metal", when=PLASTIC),
            Setting("shear", "Shear modulus", EXAMPLE, unit="GPa", into="MPa", arg="isotropic.shear_modulus", default=77.0, low=1e-6, group="Metal", when=PLASTIC),
            Setting("yields", "Yield stress", EXAMPLE, unit="MPa", into="MPa", arg="isotropic.yield_stress", default=300.0, low=1e-9, group="Metal", when=PLASTIC),
            Setting("hardening", "Hardening slope", EXAMPLE, unit="MPa", into="MPa", arg="isotropic.hardening_properties.hardening_rate", default=1000.0, group="Metal", when=PLASTIC),
            Setting("balance", "Allowed error of the balance", "Of the stresses between voxels. Smaller is more exact and slower.", arg="run.global_tolerance", low=1e-12, group="Calculation", advanced=True),
            Setting("correction", "Allowed change of the last correction", arg="run.strain_correction_tolerance", low=1e-12, group="Calculation", advanced=True),
            Setting("solver", "Allowed error of the linear solver", arg="run.linear_solver_tolerance", low=1e-14, group="Calculation", advanced=True),
            Setting("scheme", "Differences between voxels", "How gradients are formed. The staggered one is the default of the model.", kind="choice", arg="run.G_type", choices=(("staggered", "staggered"), ("rotated", "rotated"), ("centered", "centred")), group="Calculation", advanced=True),
        ),  # fmt: skip
        needs=lambda s: [
            Need(
                "orientation",
                "every voxel needs a crystal orientation"
                + (
                    "; an isotropic metal ignores it, but the model asks for it"
                    if s["behaviour"] == "isotropic"
                    else ""
                ),
            )
        ]
        + ([Need(s["pores"], "it says where the pores are")] if s["pores"] else []),  # fmt: skip
        makes=lambda s: [STRESS, STRAIN],
        look=_look_at_pull,
        progress=_pulled,
        memory=lambda s, points: points * (36 * 8 * 8 + 24 * 8 * s["points"]),
        results=lambda s: (
            (
                Curve(
                    "Stress and strain",
                    ("strain", "Strain", "%"),
                    ("stress", "Stress", "MPa"),
                ),
            )
            if s["behaviour"] != "elastic"
            else ()
        )
        + (Number("last_stress", f"Stress along {s['direction']} at the end", "MPa"),)
        + ((Number("modulus", f"Stiffness along {s['direction']}", "MPa", "GPa"),) if s["behaviour"] == "elastic" else ()),  # fmt: skip
        build=_pull,
    )
)


def _strain_along(w, s):
    """Uniaxial strain without a change of volume."""
    strain = [-s.strain / 2] * 3
    strain["xyz".index(s.direction)] = s.strain
    Order2 = w.use("materialite", "Order2SymmetricTensor")
    return w.let("strain", Order2.from_strain_voigt([*strain, 0.0, 0.0, 0.0]))


def _taylor(w, s):
    strain = _strain_along(w, s)
    model = w.let("model", w.use("materialite.models", "TaylorModel")(applied_strain=strain, **s.arguments("model")))  # fmt: skip
    material = w.let("material", w.material.run(model))
    w.let("mean_factor", material.state["average_taylor_factor"])


TAYLOR = "materialite.models.taylor_model:TaylorModel"
register(
    Step(
        kind="taylor",
        title="Taylor factor",
        group="Property models",
        purpose="A quick estimate of strength from orientations alone: every grain takes the same strain, on the slip planes of an fcc crystal.",
        covers=("models.TaylorModel",),
        targets={"model": TAYLOR},
        settings=(
            Setting("direction", "Pull along", kind="choice", feeds="model.applied_strain", default="z", choices=AXES),
            Setting("strain", "Strain", "Only its direction counts for the Taylor factor.", unit="%", feeds="model.applied_strain", default=1.0, low=1e-9, high=100.0, advanced=True),
            Setting("resistance", "Slip resistance", "Shear stress at which slip sets in. " + EXAMPLE, unit="MPa", into="MPa", arg="model.critical_resolved_shear_stress", default=143.0, low=0.0),
        ),  # fmt: skip
        needs=lambda s: [Need("orientation", "the factor depends on nothing else")],
        makes=lambda s: [STRESS, Field("taylor_factor", "", "Taylor factor")],
        results=lambda s: (Number("mean_factor", "Mean Taylor factor"),),
        build=_taylor,
    )
)


def _decoupled(w, s):
    strain = _strain_along(w, s)
    stiffness = w.use("materialite", "Order4SymmetricTensor").from_cubic_constants(**s.arguments("stiffness"))  # fmt: skip
    material = w.let("material", w.material.create_uniform_field("stiffness", stiffness))  # fmt: skip
    model = w.let("model", w.use("materialite.models", "DecoupledCrystalElasticity")(applied_strain=strain))  # fmt: skip
    w.let("material", material.run(model))


register(
    Step(
        kind="decoupled",
        title="Stress of separate elastic grains",
        group="Property models",
        purpose="Elastic stress if every voxel took the same strain. A quick bound; neighbours do not feel each other.",
        covers=("models.DecoupledCrystalElasticity",),
        targets={"model": "materialite.models.decoupled_crystal_elasticity:DecoupledCrystalElasticity", "stiffness": "materialite.tensor:Order4SymmetricTensor.from_cubic_constants"},  # fmt: skip
        settings=(
            Setting("direction", "Strain along", kind="choice", feeds="model.applied_strain", default="z", choices=AXES),
            Setting("strain", "Strain", "Without a change of volume: the other two directions get minus half of it.", unit="%", feeds="model.applied_strain", default=0.1, low=1e-9, high=100.0),
        ) + tuple(Setting(c.name, c.label, c.help, unit=c.unit, into=c.into, arg=c.arg, default=c.default, low=c.low, group=c.group) for c in CUBIC),  # fmt: skip
        needs=lambda s: [Need("orientation", "stiffness depends on it")],
        makes=lambda s: [STRESS],
        build=_decoupled,
    )
)
