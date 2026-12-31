# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""Hot Swap as a step: heat, solidification and coarsening are chosen one by one."""

import copy
import math

from ..registry import Field, Need, Number, Setting, Step, register
from .change import SEED
from .make import GRAIN, orientation
from .process import DEVICES, KEYHOLES
from .process import HEAT as CONVOLUTION
from .process import (
    beam_settings,
    look_at_beam,
    only_cubes,
    write_beam,
    write_keyhole,
    write_layers,
)

SHEET = "Value for IN718 from its property sheet."
NOT_ALLOY = "A round number, not a measured one. Usually fitted to a melt pool."
LASERS = ("differences", "convolution", "rosenthal")
WITH_LASER = ("heat", LASERS)
CONDUCTING = ("heat", ("differences", "convolution"))
GRADIENT = ("heat", "directional")

# ------------------------------------------------------------------------------- the calls


def _path(w, s):
    """A LaserPath over all layers, inside of the block."""
    # A block that was cropped or moved does not start at 0
    low = w.let("low", w.material.origin)
    high = w.let("high", low + w.material.sizes)
    # The pool of the Rosenthal formula vanishes with the laser, so it leaves the block
    after = s.overrun if s.heat == "rosenthal" else 0.0
    scan = dict(
        hatch_spacing=s.hatch,
        x_bounds=[low[0] + s.edge, high[0] - s.edge],
        y_bounds=[low[1] + s.edge, high[1] - s.edge],
        velocity=s.speed,
        power=s.power,
        delay_between_scans=s.pause,
    )
    if after:
        scan["end_offset"] = after
    scan = w.let("scan", scan, "The same for every layer")
    return write_layers(w, s, scan, high[2], s.shown("angle"), s.shown("turn"))


def _differences(w, s):
    source = w.use("materialite.hot_swap", "FiniteDifferenceTemperature")
    melting = {}
    if s.fusion > 0:
        melting = dict(
            heat_of_fusion=s.fusion * s.density,
            solidus_temperature=s.solidus,
        )
    return source(
        _path(w, s),
        time_step=s.travel * w.material.spacing[0] / s.speed,
        **write_beam(w, s),
        conductivity=s.conductivity,
        volumetric_specific_heat=s.density * s.heat_capacity,
        absorptivity=s.absorbed,
        initial_temperature=s.start_temperature,
        liquidus_temperature=s.liquidus,
        cooling_time=s.pause,
        device=s.device,
        **melting,
    )


def _rosenthal(w, s):
    volumetric = s.density * s.heat_capacity
    return w.use("materialite.models", "RosenthalTemperature")(
        _path(w, s),
        time_step=s.travel * w.material.spacing[0] / s.speed,
        conductivity=s.conductivity,
        diffusivity=s.conductivity / volumetric,
        absorptivity=s.absorbed,
        initial_temperature=s.start_temperature,
    )


def _convolution(w, s):
    np = w.use("numpy", alias="np")
    module = CONVOLUTION[s.device]
    voxel = w.let("voxel", w.material.spacing[0])

    def voxels(length):
        return np.round(length / voxel, 6)

    top, thickness = w.material.dimensions[2], voxels(s.thickness)
    laser = w.use(module, "LaserBeam")(
        w.material,
        laser_power=s.power,
        laser_velocity=s.speed,
        beam_x_radius=s.beam,
        beam_y_radius=s.beam,
        beam_z_radius=s.beam_depth,
        num_layers=s.layers,
        layer_thickness=thickness,
        z_start=top - (s.layers - 1) * thickness if s.layers > 1 else top,
        hatch_spacing=voxels(s.hatch),
        hatch_offset_start=voxels(s.edge),
        hatch_offset_end=-voxels(s.edge),
        scan_offset_start=-voxels(s.edge),
        first_rotation_angle=s.angle,
        rotation_angle_increment=s.turn,
        time_between_scans=s.pause,
    )
    laser = w.let("laser", laser, "Lengths of the path are in voxels")
    w.let("", laser.create_build_path(w.material))
    volumetric = s.density * s.heat_capacity
    properties = dict(
        melt_temperature=s.liquidus,
        power_absorptivity=s.absorbed,
        thermal_diffusivity=s.conductivity / volumetric,
        volumetric_specific_heat=volumetric,
    )
    name = "ConvolutionModel" if s.device == "cpu" else "ConvolutionGPUModel"
    model = w.use(module, name)(
        thermophysical_props=properties,
        initial_temperature=s.start_temperature,
        z_range=np.ceil(np.round(s.window / voxel, 6)),
        **write_keyhole(s),
    )
    model = w.let("convolution", model)
    return w.use("materialite.hot_swap", "ConvolutionTemperature")(model, laser)


def _directional(w, s):
    return w.use("materialite.hot_swap", "DirectionalTemperature")(
        gradient=s.gradient, speed=s.pull, liquidus_temperature=s.liquidus
    )


HEAT = {
    "differences": _differences,
    "convolution": _convolution,
    "rosenthal": _rosenthal,
    "directional": _directional,
}


def _growth_law(w, s):
    if s.law == "sheet":
        sheet = w.use("materialite", "load_sheet")("IN718")
        return w.let("tip_speed", sheet.law("dendrite_growth_speed"))
    law = w.use("materialite.alloy", "PowerLaw")(a=s.growth, b=s.growth_power)
    return w.let("tip_speed", law)


def _solidification(w, s):
    law = _growth_law(w, s)
    if s.growing == "rodgers":
        return w.use("materialite.hot_swap", "RodgersSolidification")(
            law, smoothing=s.smoothing
        )
    nucleation = {}
    if s.sites > 0:
        nucleation = dict(
            site_density=s.sites,
            nucleation_undercooling=s.undercooling,
            nucleation_spread=s.undercooling_spread,
        )
    model = w.use("materialite.models", "SolidificationModel")(law, **nucleation)
    return w.use("materialite.hot_swap", "AutomatonSolidification")(model)


def _hot_swap(w, s):
    np = w.use("numpy", alias="np")
    parts = dict(
        temperature=w.let("temperature", HEAT[s.heat](w, s)),
        liquidus_temperature=s.liquidus,
        solidification=w.let("solidification", _solidification(w, s)),
    )
    if s.coarsening == "potts":
        potts = w.use("materialite.hot_swap", "PottsCoarsening")
        coarsening = potts(Q=s.activation, K_0=s.K_0, K_MC=s.K_MC)
        parts["coarsening"] = w.let("coarsening", coarsening)
    model = w.use("materialite.hot_swap", "HotSwap")(
        **parts, seed=s.seed, device=s.device
    )
    material = w.let("material", w.material.run(w.let("model", model)))
    frozen = np.isfinite(material.extract("capture_time"))
    frozen = w.let("frozen", frozen, "Where the metal has melted and frozen again")
    w.let("melted_share", np.mean(frozen))
    w.let("new_grains", np.unique(material.extract("grain")[frozen]).size)


def _end(settings, names):
    """Time at which the temperatures end. A fixed gradient is done too soon to need it."""
    if settings["heat"] == "directional":
        return None
    if settings["heat"] == "convolution":
        # The path gets its waits when it runs, and the model leaves out the last two points
        laser = copy.copy(names["laser"])
        if laser.dt_step is None:
            laser.adjust_beam_pathing_to_domain(names["material"], math.inf)
        return float(laser.time[-3])
    path, source = names["path"], names["temperature"]
    return float(path.end_times[-1]) + getattr(source, "cooling_time", 0.0)


# -------------------------------------------------------------------------------- the form


def _count_tries(s, before):
    """Too many tries of the Potts model take forever; the model itself does not say so."""
    x, y, z = (d * before.voxel for d in before.dimensions)
    if s["heat"] == "directional":
        time = 1.5 * z / (s["pull"] * 1e-3)
    else:
        length = max(x, y) + 2e-6 * s["overrun"] * (s["heat"] == "rosenthal")
        lines = max(min(x, y) / (s["hatch"] * 1e-6), 1)
        time = s["layers"] * lines * (length / (s["speed"] * 1e-3) + s["pause"] * 1e-3)
    slowed = math.exp(-s["activation"] * 1e3 / (8.314 * s["liquidus"]))
    tries = s["K_0"] / (before.voxel**2 * s["K_MC"]) * slowed * time * before.points
    if tries > 1e10:
        level = "error" if tries > 1e12 else "warning"
        yield level, "activation", f"With these coarsening constants the model would make about {tries:.0e} tries, which takes {'far too long' if level == 'error' else 'minutes or longer'}. Check K_0, K_MC and the activation energy."  # fmt: skip


def _look(s, before):
    if s["solidus"] >= s["liquidus"]:
        yield "error", "solidus", "Melting has to start below the liquidus."
    if s["heat"] != "directional" and s["start_temperature"] >= s["solidus"]:
        yield (
            "error",
            "start_temperature",
            "The block would be melting from the start.",
        )
    if s["heat"] == "differences":
        yield from look_at_beam(s)
    if before is None:
        return
    yield from only_cubes(before)
    if s["coarsening"] == "potts":
        yield from _count_tries(s, before)
    if s["heat"] == "directional":
        return
    um = before.voxel * 1e6
    x, y, z = (d * um for d in before.dimensions)
    if 2 * s["edge"] >= min(x, y):
        room = f"{min(x, y):.4g} µm"
        yield "error", "edge", f"The block is only {room} wide: no line is left."
    # The last layer is at the highest points, and the first has to reach the lowest ones
    if (s["layers"] - 1) * s["thickness"] > z - um * (1 - 1e-6):
        layers = f"{s['layers']} layers of {s['thickness']:.4g} µm"
        yield "error", "layers", f"From the lowest points of the block to the highest there are {z - um:.4g} µm, too few for {layers}."  # fmt: skip
    if s["heat"] != "rosenthal" and s["beam"] < 2 * um:
        size = f"{s['beam'] / um:.1f} voxels"
        yield (
            "warning",
            "beam",
            f"The beam radius is {size}. Below 2 the peak temperature is off by more than about 1 %; use smaller voxels.",
        )
    if s["heat"] == "convolution" and s["pause"] < 0.2:
        yield (
            "warning",
            "pause",
            "The melt may still be liquid when the next line starts or the run ends.",
        )


def _tell_of_shallow_window(voxel, window, depth, needed, missing):
    """The model counts voxels, and the form asks for a length."""
    advice = f"Set 'Depth in which heat is followed' to {int(needed) * voxel:.5g} µm or more"  # fmt: skip
    if missing:
        advice += f", and make the block {int(missing) * voxel:.5g} µm higher"
    return f"Heat is followed {window} µm deep, but the keyhole goes {depth} µm deep, so the melt pool will be too hot and too deep. {advice}."  # fmt: skip


HEATS = (
    ("differences", "heat equation, step by step"),
    ("convolution", "convolution"),
    ("rosenthal", "Rosenthal formula"),
    ("directional", "fixed gradient, no laser"),
)
GROWTHS = (
    ("rodgers", "molten zone (Rodgers)"),
    ("automaton", "cellular automaton"),
)
COARSENINGS = (("none", "none"), ("potts", "Potts"))
LAWS = (("sheet", "IN718 sheet"), ("power", "a · ΔT^b"))
POWER_LAW = ("law", "power")
AUTOMATON = ("growing", "automaton")
POTTS = ("coarsening", "potts")

SETTINGS = (
    Setting("heat", "Heat", "How the temperature is found. The heat equation knows the size of the beam and lets lines warm each other. The Rosenthal formula is for one point source at a time. A fixed gradient is for comparing growth rules.", kind="choice", default="differences", choices=HEATS, group="Parts"),
    Setting("growing", "Solidification", "How grains grow into the melt. Molten zone: a voxel joins a neighbour at random, aligned ones more often. Automaton: grains grow as octahedra along their <100> directions.", kind="choice", default="rodgers", choices=GROWTHS, group="Parts"),
    Setting("coarsening", "Coarsening", "Whether boundaries move in the solid while it is hot.", kind="choice", default="potts", choices=COARSENINGS, group="Parts"),
    Setting("device", "Calculate on", "The automaton always runs on the processor, and so does the Rosenthal formula.", kind="choice", default="cpu", choices=DEVICES, group="Parts", advanced=True),
    Setting("power", "Laser power", unit="W", default=150.0, low=0.0, usual=(20, 1000), group="Laser", when=WITH_LASER),
    Setting("speed", "Scan speed", unit="mm/s", default=1000.0, low=1e-3, usual=(50, 5000), group="Laser", when=WITH_LASER),
    *beam_settings(40.0, 40.0, CONDUCTING, ("heat", "differences")),
    Setting("hatch", "Distance between lines", unit="um", default=80.0, low=1e-3, group="Scan path", when=WITH_LASER),
    Setting("edge", "Lines keep away from the sides by", "Grains do not grow in from outside of the block, so the melt should stay away from its sides.", unit="um", default=60.0, low=0.0, group="Scan path", when=WITH_LASER),
    Setting("angle", "Direction of the lines", "0° is along x, 90° along y.", unit="deg", into="rad", default=0.0, group="Scan path", when=WITH_LASER),
    Setting("layers", "Layers", "The last one is at the top of the block.", kind="integer", default=1, low=1, high=50, group="Scan path", when=WITH_LASER),
    Setting("thickness", "Layer thickness", unit="um", default=40.0, low=1e-3, group="Scan path", advanced=True, when=WITH_LASER),
    Setting("turn", "Turn of the lines per layer", unit="deg", into="rad", default=67.0, group="Scan path", advanced=True, when=WITH_LASER),
    Setting("pause", "Pause after each line", "Laser off, so that the melt can freeze.", unit="ms", default=0.5, low=1e-6, group="Scan path", advanced=True, when=WITH_LASER),
    Setting("overrun", "Lines go on outside by", "The melt pool of the Rosenthal formula vanishes when the laser goes off, so it has to leave the block first.", unit="um", default=600.0, low=0.0, group="Scan path", advanced=True, when=("heat", "rosenthal")),
    Setting("gradient", "Gradient", "Of the temperature, along z.", unit="K/mm", default=1000.0, low=1e-6, group="Fixed gradient", when=GRADIENT),
    Setting("pull", "Speed of the front", unit="mm/s", default=100.0, low=1e-6, group="Fixed gradient", when=GRADIENT),
    Setting("liquidus", "Liquidus temperature", "Metal is liquid from here on. " + SHEET, unit="K", default=1609.0, low=1.0, group="Metal"),
    Setting("absorbed", "Absorbed share of the power", NOT_ALLOY, unit="%", default=40.0, low=0.0, high=100.0, group="Metal", when=WITH_LASER, example=True),
    Setting("start_temperature", "Starting temperature", unit="K", default=300.0, low=1.0, group="Metal", when=WITH_LASER),
    Setting("solidus", "Solidus temperature", SHEET, unit="K", default=1533.0, low=1.0, group="Metal", advanced=True),
    Setting("fusion", "Heat of melting", SHEET + " 0 leaves it out. Only the heat equation uses it.", unit="kJ/kg", default=210.0, low=0.0, group="Metal", advanced=True, when=("heat", "differences")),
    Setting("conductivity", "Heat conductivity", "One value for all temperatures: that of IN718 near 1400 K, from its property sheet.", unit="W/(m K)", default=25.0, low=1e-6, group="Metal", advanced=True, when=WITH_LASER),
    Setting("density", "Density", SHEET, unit="kg/m3", default=8190.0, low=1e-6, group="Metal", advanced=True, when=WITH_LASER),
    Setting("heat_capacity", "Specific heat", "That of IN718 near 1400 K, from its property sheet.", unit="J/(kg K)", default=635.0, low=1e-6, group="Metal", advanced=True, when=WITH_LASER),
    Setting("law", "Growth law", "How fast the solid grows at an undercooling ΔT. That of the sheet is calculated, and measured drops grew more slowly.", kind="choice", default="sheet", choices=LAWS, group="Grains", advanced=True),
    Setting("growth", "Growth law, factor a", "In m/s, for ΔT in K.", default=1.09e-10, low=1e-30, group="Grains", advanced=True, when=POWER_LAW),
    Setting("growth_power", "Growth law, exponent b", default=5.23, low=0.01, group="Grains", advanced=True, when=POWER_LAW),
    Setting("smoothing", "Smoothing chances per new voxel", "Evens out the boundary of what has just frozen.", kind="integer", default=1, low=0, high=100, group="Grains", advanced=True, when=("growing", "rodgers")),
    Setting("sites", "New grains in the melt", "Places per volume where a new grain can start; 0 for none.", unit="1/mm3", default=0.0, low=0.0, group="Grains", when=AUTOMATON),
    Setting("undercooling", "They start below the liquidus by", "On average.", unit="K difference", default=50.0, low=0.0, group="Grains", advanced=True, when=AUTOMATON),
    Setting("undercooling_spread", "Spread of that", "Standard deviation from place to place.", unit="K difference", default=5.0, low=0.0, group="Grains", advanced=True, when=AUTOMATON),
    Setting("activation", "Activation energy of coarsening", "Assumed in the property sheet of IN718.", unit="kJ/mol", default=285.0, low=0.0, group="Grains", advanced=True, when=POTTS),
    Setting("K_0", "Coarsening constant K_0", "In m²/s, for grain size as the cube root of the mean grain volume. Assumed in the property sheet of IN718.", default=0.2994, low=1e-30, group="Grains", advanced=True, when=POTTS),
    Setting("K_MC", "Coarsening constant K_MC", "Of the Potts model itself. Use 0.21 if K_0 is for the mean intercept.", default=0.27695, low=1e-30, group="Grains", advanced=True, when=POTTS),
    Setting("travel", "Beam travel per time step", unit="voxels", default=1.0, low=1e-3, high=10.0, group="Calculation", advanced=True, when=("heat", ("differences", "rosenthal"))),
    Setting("window", "Depth in which heat is followed", "Below the layer. The bottom of it reflects heat, so a shallow one makes the melt pool too hot.", unit="um", default=300.0, low=1e-3, group="Calculation", advanced=True, when=("heat", "convolution")),
    SEED,
)  # fmt: skip

register(
    Step(
        kind="hot_swap",
        title="Hot Swap: laser tracks to grains",
        group="Process models",
        purpose="A laser melts lines into the block, and the melt freezes into new grains. Heat, solidification and coarsening can be exchanged one by one.",
        covers=(
            "hot_swap.HotSwap",
            "hot_swap.FiniteDifferenceTemperature",
            "hot_swap.ConvolutionTemperature",
            "hot_swap.DirectionalTemperature",
            "hot_swap.RodgersSolidification",
            "hot_swap.AutomatonSolidification",
            "hot_swap.PottsCoarsening",
            "models.BeamShape",
            "models.RosenthalTemperature",
            "models.SolidificationModel",
            "load_sheet",
        ),
        gpu=lambda s: s["device"] == "gpu",
        note="One set of properties for all temperatures, no melt flow and no evaporation: compare settings with it rather than trust single values.",
        settings=SETTINGS,
        needs=lambda s: [
            Need("grain", "it holds the grains before the laser"),
            Need("orientation", "grains compete by their orientation", "grain"),
        ],
        makes=lambda s: [
            GRAIN,
            orientation("grain"),
            Field("capture_time", "s", "time at which the voxel last became solid"),
        ],
        results=lambda s: (
            Number("melted_share", "Melted share of the block", "", "%"),
            Number("new_grains", "Grains in the melted metal"),
        ),
        look=_look,
        hears=(
            *KEYHOLES,
            (
                r"^The thermal window is (\S+) um deep .* column of heat goes (\S+) um deep .* z_range >= (\d+)(?: and a Material with (\d+) more voxels)?",
                _tell_of_shallow_window,
            ),
            (
                r"dendrite_growth_speed of \S+ was asked at .* outside \S+ to (\S+) K",
                "The melt was undercooled by more than {0} K, where the growth law of the sheet ends. Its last speed was used there.",
            ),
            (
                r"^(\d+) points fell from the liquidus",
                "{0} voxels lost their heat in an instant when the laser went off, and got back the grain they had. With the Rosenthal formula, let the lines go on outside further.",
            ),
            (
                r"^(\d+) points were still liquid",
                "{0} voxels were still liquid at the end and got back the grain they had. Make the pause after each line longer.",
            ),
        ),
        memory=lambda s, points: 700 * points,
        cut="x",
        froze="capture_time",
        build=_hot_swap,
        ends=_end,
    )
)
