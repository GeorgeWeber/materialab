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

"""Models that go from a process to a grain structure."""

from dataclasses import replace

from .. import units
from ..registry import Curve, Field, Need, Number, Setting, Step, register
from .change import SEED, SPIN
from .make import GRAIN

TEMPERATURE = Field(
    "temperature", "K", "temperature at the end of the run, after cooling"
)
PHASE = Field("phase", "", "0 solid, 1 melting, 2 liquid, above: vapour", "label")
MODEL_SEED = replace(SEED, arg="model.seed")

# ------------------------------------------------------------------------------------ grain growth

COARSENING = "materialite.models.grain_coarsening_model:GrainCoarseningModel"


def _coarsen(w, s):
    model = w.let("model", w.use("materialite.models", "GrainCoarseningModel")(**s.arguments("model")))  # fmt: skip
    material = w.let("material", w.material.run(model, grain_label=s.grains))
    if s.record > 0:
        np = w.use("numpy", alias="np")
        w.let("energy", np.array(material.recorded_energy) / material.num_points, "Pairs of unlike neighbours per voxel, while the run went on")  # fmt: skip
        w.let("attempts", np.arange(energy_points(s)) * (s.record / 1.0e6))


def energy_points(s):
    return -(-s.attempts // s.record)


register(
    Step(
        kind="coarsening",
        title="Grain coarsening",
        group="Process models",
        purpose="Lets large grains grow at the cost of small ones, as in a heat treatment (Potts Monte Carlo).",
        covers=("models.GrainCoarseningModel",),
        targets={"model": COARSENING, "run": COARSENING + ".run"},
        note="Time is counted in flip attempts, not in seconds.",
        settings=(
            Setting("attempts", "Flip attempts", "How long to run. In one attempt a random voxel may take the grain of a neighbour. Ten to a hundred attempts per voxel give well-formed grains.", kind="integer", arg="model.num_flip_attempts", default=2_000_000, low=1, high=10**11),
            Setting("grains", "Grains are numbered in", "Field with the grain numbers.", kind="field", arg="run.grain_label", advanced=True),
            Setting("neighbours", "Voxels act on each other", "How far a voxel looks when it counts unlike neighbours.", kind="choice", feeds="model.neighborhood_distance", arg="model.neighborhood_distance", advanced=True, default=3**0.5,
                    choices=((1.0, "across faces (6)"), (2**0.5, "faces and edges (18)"), (3**0.5, "faces, edges and corners (26)"))),
            Setting("disorder", "Lattice temperature", "Above 0, flips that raise the energy are sometimes accepted, which roughens boundaries. No real temperature.", arg="model.kbTs", low=0.0, advanced=True),
            Setting("only_neighbours", "Try only grains next to the voxel", "Off: any grain number is tried, which is much slower.", kind="switch", arg="model.only_neighbors", advanced=True),
            Setting("largest", "Grain numbers to try", "Only if grains that are not next to the voxel are tried: 0 up to this minus 1.", kind="integer", arg="model.max_grain_id", low=1, advanced=True, when=("only_neighbours", False)),
            Setting("record", "Record the energy every", "Attempts between two points of the curve; 0 for no curve.", kind="integer", arg="model.record_frequency", low=0, advanced=True),
            MODEL_SEED,
        ),  # fmt: skip
        needs=lambda s: [Need(s["grains"], "it holds the grains that grow")],
        makes=lambda s: [Field(s["grains"], "", "grain number", "label"), Field("mobility", "", "chance that a flip is tried; 1 everywhere unless given"),
                         Field("temperature", "", "not used by this model; 1 everywhere unless given")],  # fmt: skip
        arrays=("temperature", "mobility"),
        look=lambda s, before: _enough_attempts(s, before),
        memory=lambda s, points: 27 * 24 * points,
        results=lambda s: (Curve("Grain boundary energy", ("attempts", "Flip attempts", "million"), ("energy", "Unlike neighbours per voxel", "")),) if s["record"] else (),  # fmt: skip
        build=_coarsen,
    )
)


def _enough_attempts(s, before):
    if before and s["attempts"] < before.points:
        yield "note", "attempts", f"That is less than one attempt per voxel ({units.plain(before.points)} voxels): little will change."  # fmt: skip
    if s["attempts"] > 3_000_000_000:
        yield "warning", "attempts", "This many attempts take minutes or longer, and the model cannot say how far it is."  # fmt: skip


# ------------------------------------------------------------------------------- laser, convolution

MICRO = "materialite.models.convolution_microstructure_model"
EXAMPLE = (
    "Example value of the notebook on the convolution model; use that of your metal."
)


def laser_settings(module):
    """Laser, path and metal, shared by the models that use `LaserBeam`."""
    return (
        Setting("power", "Laser power", unit="W", arg="laser.laser_power", default=200.0, low=0.0, usual=(20, 1000), group="Laser"),
        Setting("speed", "Scan speed", unit="mm/s", arg="laser.laser_velocity", low=1e-3, usual=(50, 5000), group="Laser"),
        Setting("beam", "Beam radius", "Distance from the centre at which the intensity is 1/e² of its peak.", unit="um", arg=("laser.beam_x_radius", "laser.beam_y_radius"), default=50.0, low=1e-3, usual=(10, 500), group="Laser"),
        Setting("beam_depth", "Depth of the heat source", "The heat goes in down to about this depth. Usually fitted to a measured melt pool.", unit="um", arg="laser.beam_z_radius", default=30.0, low=1e-3, group="Laser"),
        Setting("hatch", "Distance between lines", unit="um", feeds="laser.hatch_spacing", default=100.0, low=1e-3, group="Scan path"),
        Setting("first_line", "First line from the side", "The last line keeps about the same distance on the other side.", unit="um", feeds=("laser.hatch_offset_start", "laser.hatch_offset_end"), default=50.0, low=0.0, group="Scan path"),
        Setting("inset", "Lines start and end inside by", "Keeps the melt away from the ends of the block. Negative: lines reach outside, where the beam is off.", unit="um", feeds="laser.scan_offset_start", default=50.0, group="Scan path"),
        Setting("angle", "Direction of the lines", "0° is along x, 90° along y.", unit="deg", into="rad", arg="laser.first_rotation_angle", group="Scan path", advanced=True),
        Setting("pause", "Pause after each line", "Laser off, so that the melt can freeze. Too short a pause leaves liquid at the end.", unit="ms", arg="laser.time_between_scans", default=2.0, low=0.0, group="Scan path"),
        Setting("layers", "Layers", "Laser passes on top of each other. The last one is at the top of the block.", kind="integer", arg="laser.num_layers", low=1, high=1000, group="Scan path"),
        Setting("thickness", "Layer thickness", unit="um", feeds="laser.layer_thickness", default=40.0, low=1e-3, group="Scan path", advanced=True),
        Setting("turn", "Turn of the lines per layer", unit="deg", into="rad", arg="laser.rotation_angle_increment", default=67.0, group="Scan path", advanced=True),
        Setting("melting", "Melting temperature", "The model has one melting temperature. " + EXAMPLE, unit="K", arg="model.thermophysical_props.melt_temperature", default=1928.0, low=1.0, group="Metal"),
        Setting("absorbed", "Absorbed share of the power", "Usually fitted to a measured melt pool. " + EXAMPLE, unit="%", arg="model.thermophysical_props.power_absorptivity", default=48.0, low=0.0, high=100.0, group="Metal"),
        Setting("conductivity", "Heat conductivity", EXAMPLE, unit="W/(m K)", feeds="model.thermophysical_props.thermal_diffusivity", default=18.72, low=1e-6, group="Metal", advanced=True),
        Setting("density", "Density", EXAMPLE, unit="kg/m3", feeds="model.thermophysical_props.volumetric_specific_heat", default=4200.0, low=1e-6, group="Metal", advanced=True),
        Setting("heat_capacity", "Specific heat", EXAMPLE, unit="J/(kg K)", feeds="model.thermophysical_props.volumetric_specific_heat", default=656.2, low=1e-6, group="Metal", advanced=True),
        Setting("latent", "Count the heat of melting", "Melting and boiling take up heat. Off: only the specific heat counts, which is faster.", kind="switch", feeds="model.enthalpy_props", default=True, group="Metal", advanced=True),
        Setting("fusion", "Heat of melting", EXAMPLE, unit="kJ/kg", feeds="model.enthalpy_props.heat_of_fusion", default=370.0, low=0.0, group="Metal", advanced=True, when=("latent", True)),
        Setting("melt_range", "Melting starts below by", EXAMPLE, unit="K difference", arg="model.enthalpy_props.melt_range", default=25.0, low=0.0, group="Metal", advanced=True, when=("latent", True)),
        Setting("boiling", "Boiling temperature", EXAMPLE, unit="K", arg="model.enthalpy_props.vapor_temperature", default=3000.0, low=1.0, group="Metal", advanced=True, when=("latent", True)),
        Setting("vapour", "Heat of boiling", EXAMPLE, unit="kJ/kg", feeds="model.enthalpy_props.heat_of_vapor", default=10000.0, low=0.0, group="Metal", advanced=True, when=("latent", True)),
        Setting("boil_range", "Boiling starts below by", EXAMPLE, unit="K difference", arg="model.enthalpy_props.vapor_range", default=10.0, low=0.0, group="Metal", advanced=True, when=("latent", True)),
        Setting("start_temperature", "Starting temperature", "Of the whole block, for example of a heated plate.", unit="K", arg="model.initial_temperature", low=1.0, group="Metal"),
        Setting("window", "Depth in which heat is followed", "Below the layer. The bottom of this window reflects heat, so a shallow one makes the melt pool too hot.", unit="um", feeds="model.z_range", default=300.0, low=1e-3, group="Calculation", advanced=True),
        Setting("margin", "Extra space at the sides, in beam radii", "Room for the heat around the block.", kind="integer", arg="model.adjust_xy_radii_multiple", default=3, low=0, high=100, group="Calculation", advanced=True),
    )  # fmt: skip


def write_laser(w, s, module):
    """The calls for `LaserBeam` and its path, whose lengths are counted in voxels. Returns laser and voxel size."""
    np = w.use("numpy", alias="np")
    voxel = w.let("voxel", w.material.spacing[0])

    def voxels(length):
        return np.round(length / voxel, 6)

    thickness = voxels(s.thickness)
    top = w.material.dimensions[2]
    more = dict(
        hatch_spacing=voxels(s.hatch),
        hatch_offset_start=voxels(s.first_line),
        hatch_offset_end=-voxels(s.first_line),
        scan_offset_start=-voxels(s.inset),
        layer_thickness=thickness,
        z_start=top - (s.layers - 1) * thickness if s.layers > 1 else top,
    )
    laser = w.let("laser", w.use(module, "LaserBeam")(w.material, **s.arguments("laser"), **more), "Lengths of the path are in voxels")  # fmt: skip
    w.let("", laser.create_build_path(w.material, adjust_domain=True, domain_epsilon=voxel))  # fmt: skip
    return laser, voxel


def write_metal(w, s, voxel):
    """Keyword arguments for heat and metal."""
    density = w.let("density", s.density)
    volumetric = w.let("volumetric_heat", s.heat_capacity * density)
    given = s.arguments("model")
    given["thermophysical_props"] = {
        "thermal_diffusivity": s.conductivity / volumetric,
        "volumetric_specific_heat": volumetric,
        **given["thermophysical_props"],
    }
    if s.latent:
        given["enthalpy_props"] = {
            "vapor_temperature": s.boiling,
            "heat_of_fusion": s.fusion * density,
            "heat_of_vapor": s.vapour * density,
            "melt_range": s.melt_range,
            "vapor_range": s.boil_range,
        }
    else:
        given.pop("enthalpy_props", None)
    np = w.use("numpy", alias="np")
    given["z_range"] = np.ceil(np.round(s.window / voxel, 6))
    return given


def only_cubes(before):
    if not before.cubic:
        yield "error", "", "The voxels of the file are not cubes, and this model needs cubes."


def look_at_laser(s, before):
    if before is None:
        return
    yield from only_cubes(before)
    um = before.voxel * 1e6
    x, y, z = (d * um for d in before.dimensions)
    angle = s["angle"] % 180.0
    across, along = (y, x) if angle in (0.0,) else (x, y) if angle == 90.0 else (None, None)  # fmt: skip
    if across and s["first_line"] >= across:
        yield "error", "first_line", f"The block is only {across:.4g} µm wide across the lines, so there would be no line."  # fmt: skip
    if along and 2 * s["inset"] >= along:
        yield "error", "inset", f"The block is only {along:.4g} µm long, so nothing is left of the lines."  # fmt: skip
    if s["beam"] < 3 * um:
        yield "warning", "beam", f"The beam radius is {s['beam'] / um:.1f} voxels. Below 3 the heat source is too coarse; use smaller voxels."  # fmt: skip
    if s["layers"] > 1 and (s["layers"] - 1) * s["thickness"] >= z:
        yield "error", "layers", f"The block is {z:.4g} µm high, too low for {s['layers']} layers of {s['thickness']:.4g} µm."  # fmt: skip
    if s["latent"] and s["boiling"] <= s["melting"]:
        yield "error", "boiling", "Boiling has to be above melting."
    elif s["latent"] and s["vapour"] > 0 and s["boiling"] - s["boil_range"] < s["melting"]:  # fmt: skip
        yield "error", "boil_range", f"Boiling would start below melting. Boiling is {s['boiling'] - s['melting']:.4g} K above melting, so it can start at most that far below."  # fmt: skip
    if s["start_temperature"] >= s["melting"]:
        yield "error", "start_temperature", "The block would be liquid from the start."
    if s["pause"] < 0.2:
        yield "warning", "pause", "With a pause below 0.2 ms the last melt pool may still be liquid at the end (spin 0)."  # fmt: skip


def _laser_grains(w, s):
    laser, voxel = write_laser(w, s, MICRO)
    given = write_metal(w, s, voxel)
    orientations = w.let("orientations", w.material.extract_regional_field("spin", "orientation"))  # fmt: skip
    model = w.let(
        "model",
        w.use(MICRO, "ConvolutionMicrostructureGPUModel")(
            time_steps=laser.x_pos.size - 2,
            save_history=False,
            auto_assign_fields=True,
            progress_bar=True,
            orientations=orientations,
            max_spin=orientations.shape[0],
            **given,
        ),
        "All steps of the path; spin 0 is liquid",
    )
    w.let("material", w.material.run(model, laser=laser, temperature_label="temperature", spin_label="spin"))  # fmt: skip


GROWTH = (
    Setting("growth", "Growth law, factor a", "The solid grows with a · ΔT^b, in m/s for an undercooling ΔT in K. Belongs to an alloy.", arg="model.a_dendrite", low=0.0, group="Grains", advanced=True),
    Setting("growth_power", "Growth law, exponent b", "See the factor a.", arg="model.b_dendrite", low=0.0, group="Grains", advanced=True),
    Setting("sites", "New grains in the melt", "Places per volume where a new grain can start; 0 for none.", unit="1/mm3", arg="model.nucleation_density", low=0.0, group="Grains"),
    Setting("undercooling", "They start below melting by", "Mean undercooling at which such a place becomes a grain.", unit="K difference", arg="model.nucleation_undercooling", low=0.0, group="Grains", advanced=True),
    Setting("undercooling_spread", "Spread of that", "Standard deviation from place to place.", unit="K difference", arg="model.nucleation_undercooling_std", low=0.0, group="Grains", advanced=True),
    Setting("texture", "Preference for aligned grains", "0: near the front every grain has the same chance. Larger: grains whose <100> points along the heat flow win more often.", arg="model.texture_selection_exponent", low=0.0, group="Grains", advanced=True),
    Setting("activation", "Activation energy of coarsening", "How fast solid grains lose the ability to coarsen as they cool.", unit="kJ/mol", arg="model.Q", low=0.0, group="Grains", advanced=True),
    Setting("K_0", "Coarsening constant K_0", "Of the grain growth law; belongs to an alloy.", arg="model.K_0", low=1e-30, group="Grains", advanced=True),
    Setting("K_MC", "Coarsening constant K_MC", "Of the Monte Carlo method.", arg="model.K_MC", low=1e-30, group="Grains", advanced=True),
    Setting("flips", "Smoothing flips per new voxel", "Evens out the boundary of what has just frozen.", kind="integer", arg="model.number_additional_flips", low=0, high=100, group="Grains", advanced=True),
)  # fmt: skip


register(
    Step(
        kind="laser_grains",
        title="Laser melting to grains, convolution model",
        group="All-in-one laser models",
        purpose="A laser melts lines into the block; the melt freezes into new grains. Heat by the convolution method, grains by a Potts model.",
        covers=("models.ConvolutionMicrostructureGPUModel", "models.LaserBeam"),
        targets={"model": MICRO + ":ConvolutionMicrostructureGPUModel", "laser": MICRO + ":LaserBeam"},  # fmt: skip
        gpu=lambda s: True,
        note="A spin is an orientation, not a grain number. Spin 0 means liquid.",
        settings=laser_settings(MICRO) + GROWTH
        + (MODEL_SEED,),  # fmt: skip
        needs=lambda s: [Need("spin", "it holds the orientation of the metal before the laser"), Need("orientation", "the spins point into this list", "spin")],  # fmt: skip
        makes=lambda s: [
            SPIN,
            TEMPERATURE,
            PHASE,
        ]
        + ([Field("grain_origin", "", "0: grain was there before; above: number of the new grain", "label")] if s["sites"] > 0 else []),  # fmt: skip
        look=look_at_laser,
        hears=(
            (
                r"(\d+) points had not solidified",
                "{0} voxels were still liquid at the end and have spin 0. Make 'Pause after each line' longer.",
            ),
        ),
        memory=lambda s, points: 700 * points * 2.5,
        build=_laser_grains,
    )
)

# ------------------------------------------------------------------------------------- laser, heat

HEAT = {"cpu": "materialite.models.convolution_model", "gpu": "materialite.models.convolution_gpu_model"}  # fmt: skip
DEVICES = (("cpu", "processor"), ("gpu", "graphics card"))
FORMS = (
    ("gaussian", "round, Gaussian"),
    ("flat", "round, flat top"),
    ("ring", "ring"),
    ("ellipse", "ellipse, Gaussian"),
)


def beam_settings(radius, depth, conducting=None, shaped=None):
    """The beam and the keyhole, for the heat sources of our own. The last two say when they are there."""
    also = (shaped,) if shaped else ()
    return (
        Setting("form", "Shape of the beam", kind="choice", default="gaussian", choices=FORMS, group="Laser", advanced=True, when=shaped),
        Setting("beam", "Beam radius", "Distance from the centre at which the intensity is 1/e² of its peak. For a flat top and a ring the outer edge, for an ellipse the radius along x.", unit="um", default=radius, low=1e-3, usual=(10, 500), group="Laser", when=conducting),
        Setting("hole", "Inner radius of the ring", unit="um", default=radius / 2, low=1e-3, group="Laser", advanced=True, when=(*also, ("form", "ring"))),
        Setting("beam_y", "Radius of the ellipse along y", unit="um", default=radius / 2, low=1e-3, usual=(10, 500), group="Laser", advanced=True, when=(*also, ("form", "ellipse"))),
        Setting("beam_turn", "Turn of the ellipse", "Counterclockwise, seen from above. It does not turn with the lines.", unit="deg", default=0.0, group="Laser", advanced=True, when=(*also, ("form", "ellipse"))),
        Setting("beam_depth", "Depth of the heat source", "The same for the depth below the surface. Usually fitted to a measured melt pool.", unit="um", default=depth, low=1e-3, group="Laser", when=conducting),
        Setting("keyhole", "Share of the heat down a keyhole", "A strong, narrow or slow laser boils a hole into the metal, and a part of its heat arrives far below the surface. How deep comes from power, speed and beam. 0 for none. Fit it together with the absorbed share to a measured melt pool: near 60 % and 70 % for tracks on bare IN718.", unit="%", default=0.0, low=0.0, high=100.0, group="Laser", when=conducting),
    )  # fmt: skip


def write_beam(w, s):
    """Keyword arguments for the beam and the keyhole."""
    if s.form == "gaussian":
        given = {"beam_radius": s.beam}
    else:
        BeamShape = w.use("materialite.models", "BeamShape")
        if s.form == "flat":
            shape = BeamShape.flat_top(s.beam)
        elif s.form == "ring":
            shape = BeamShape.ring(s.hole, s.beam)
        else:
            shape = BeamShape.elliptical(s.beam, s.beam_y, angle=s.beam_turn)
        given = {"beam_shape": w.let("beam", shape)}
    return {**given, "beam_depth": s.beam_depth, **write_keyhole(s)}


def write_keyhole(s):
    return {"column_share": s.keyhole} if s.keyhole > 0 else {}


def look_at_beam(s, slimmest=100):
    """What the shapes refuse, and ellipses with one radius more than ``slimmest`` times the other."""
    if s["form"] == "gaussian":
        return
    if s["beam"] > 1e5:
        yield "error", "beam", "A beam with this shape can't have a radius above 0.1 m."
    if s["form"] == "ring" and s["hole"] >= s["beam"]:
        yield "error", "hole", "The ring has to be smaller inside than outside."
    if s["form"] == "ellipse":
        if s["beam_y"] > 1e5:
            yield "error", "beam_y", "A beam with this shape can't have a radius above 0.1 m."  # fmt: skip
        narrow, wide = sorted([s["beam"], s["beam_y"]])
        if wide > slimmest * narrow * (1 + 1e-9):
            yield "error", "beam_y", f"The ellipse is too slim: here one radius can be up to {slimmest} times the other."  # fmt: skip


# Warnings of the models about the beam, which name arguments that a form does not have
KEYHOLES = (
    (
        r"the laser digs a keyhole in (\d+) of (\d+) scans \(keyhole number up to ([\d.]+).* for this beam_shape only",
        "The laser digs a keyhole in {0} of {1} lines (keyhole number up to {2}), but its heat stays near the surface, so the melt pool will be too shallow. The number is that of a round beam of the same size, a rough guide only. Set 'Depth of the heat source' from a measurement of this beam.",
    ),
    (
        r"the laser digs a keyhole in (\d+) of (\d+) scans \(keyhole number up to ([\d.]+)",
        "The laser digs a keyhole in {0} of {1} lines (keyhole number up to {2}), but its heat stays near the surface, so the melt pool will be too shallow. Set 'Share of the heat down a keyhole', or a larger 'Depth of the heat source'.",
    ),
    (
        r"^The depth of the column .* For this beam_shape .* radius of (\S+) um",
        "The depth of the keyhole comes from a law for round beams. Here it is that of a round beam with a radius of {0} µm, so do not trust the depth of the melt pool. To set the depth from a measurement of this beam, set 'Share of the heat down a keyhole' to 0 and change 'Depth of the heat source'.",
    ),
    (
        r"^The points are too far apart for the finest parts .* spacing of (\S+) um or less",
        "The voxels are too coarse for the finest parts of this beam, such as the walls of a ring, so do not trust the temperature near the laser. Use voxels of {0} µm or less.",
    ),
    (
        r"^This beam_shape has fine parts.* very roughly (\d+) times",
        "This beam has fine parts. The map takes very roughly {0} times as long as with a round beam of the same size.",
    ),
)


def _heat(w, s):
    module = HEAT[s.device]
    laser, voxel = write_laser(w, s, module)
    given = write_metal(w, s, voxel)
    np = w.use("numpy", alias="np")
    name = "ConvolutionModel" if s.device == "cpu" else "ConvolutionGPUModel"
    steps = w.let("steps", np.round(s.until * (laser.x_pos.size - 2)).astype("int"))
    model = w.let("model", w.use(module, name)(time_steps=steps, save_history=False, auto_assign_fields=True, progress_bar=True, **given))  # fmt: skip
    material = w.let("material", w.material.run(model, laser=laser, temperature_label="temperature"))  # fmt: skip
    w.let("hottest", material.extract("temperature").max())
    w.let("time", laser.time[steps] * 1000.0)


register(
    Step(
        kind="laser_heat",
        title="Laser heating, convolution model",
        group="All-in-one laser models",
        purpose="Temperature of the block at one moment of the scan. No grains: for a quick look at the melt pool.",
        covers=("models.ConvolutionModel", "models.ConvolutionGPUModel"),
        targets={"model": HEAT["cpu"] + ":ConvolutionModel", "laser": HEAT["cpu"] + ":LaserBeam"},  # fmt: skip
        gpu=lambda s: s["device"] == "gpu",
        settings=(
            Setting(
                "device",
                "Calculate on",
                kind="choice",
                default="cpu",
                choices=DEVICES,
                group="Calculation",
            ),
            Setting(
                "until",
                "Stop after this share of the path",
                "Pauses are part of the path. 100 % is after the last pause, when the melt pool is gone.",
                unit="%",
                feeds="model.time_steps",
                default=30.0,
                low=0.0,
                high=100.0,
                group="Calculation",
            ),
        )
        + laser_settings(HEAT["cpu"]),  # fmt: skip
        makes=lambda s: [TEMPERATURE, PHASE],  # fmt: skip
        look=look_at_laser,
        memory=lambda s, points: 200 * points * 2.5,
        results=lambda s: (Number("hottest", "Hottest voxel", "K"), Number("time", "Time since the start", "ms")),  # fmt: skip
        build=_heat,
    )
)

# -------------------------------------------------------------------------------- laser, Rosenthal

ROSENTHAL = (
    "materialite.models.rosenthal_solidification_model:RosenthalSolidificationModel"
)
PATH = "materialite.models.laser_path:LaserPath.angled_raster_scan"
IN625 = "Value for Inconel 625 from the Rosenthal notebook."


def write_layers(w, s, scan, top, angle, turn):
    """The calls for a `LaserPath` over all layers, the last one at the top of the block. Angles in degrees."""
    LaserPath = w.use("materialite.models", "LaserPath")
    layers = []
    for n in range(s.layers):
        below = (s.layers - 1 - n) * s.thickness
        later = {"start_time": layers[-1].total_time + s.pause} if layers else {}
        path = LaserPath.angled_raster_scan(
            angle=angle + n * turn,
            z_height=top - below if below else top,
            **later,
            **{"**": scan},
        )
        layers.append(w.let("path" if s.layers == 1 else f"layer_{n + 1}", path))
    return layers[0] if s.layers == 1 else w.let("path", LaserPath.from_list(layers))


def _rosenthal(w, s):
    # A block that was cropped or moved does not start at 0
    low = w.let("low", w.material.origin)
    high = w.let("high", low + w.material.sizes)
    scan = s.arguments("path")
    scan.pop("angle")
    scan.update(x_bounds=[low[0], high[0]], y_bounds=[low[1], high[1]], domain_offset=s.hatch / 2)  # fmt: skip
    scan = w.let("scan", scan, "The same for every layer")
    path = write_layers(w, s, scan, high[2], s.angle, s.turn)
    given = s.arguments("model")
    given["time_step_duration"] = s.travel * w.material.spacing[0] / s.speed
    model = w.let("model", w.use("materialite.models", "RosenthalSolidificationModel")(laser_path=path, **given))  # fmt: skip
    w.let("", w.use("materialite.shop_floor.seeding", "seed_random_numbers")(s.seed), "This model has no seed of its own")  # fmt: skip
    w.let("material", w.material.run(model, grain_id_label="grain"))


register(
    Step(
        kind="rosenthal",
        title="Laser melting to grains, Rosenthal model",
        group="All-in-one laser models",
        purpose="A laser melts lines into the block, and the melt freezes into new grains. Heat by the Rosenthal formula for a point source, grains by a Potts model. Needs no graphics card.",
        covers=("models.RosenthalSolidificationModel", "models.LaserPath"),
        targets={"model": ROSENTHAL, "path": PATH},
        settings=(
            Setting("power", "Laser power", unit="W", arg="path.power", default=285.0, low=0.0, usual=(20, 1000), group="Laser"),
            Setting("speed", "Scan speed", unit="mm/s", arg="path.velocity", default=960.0, low=1e-3, usual=(50, 5000), group="Laser"),
            Setting("hatch", "Distance between lines", unit="um", arg="path.hatch_spacing", default=110.0, low=1e-3, group="Scan path"),
            Setting("angle", "Direction of the lines", "0° is along x, 90° along y.", unit="deg", arg="path.angle", default=67.0, group="Scan path"),
            Setting("layers", "Layers", "The last one is at the top of the block.", kind="integer", feeds="path.z_height", default=1, low=1, high=20, group="Scan path"),
            Setting("thickness", "Layer thickness", unit="um", feeds="path.z_height", default=40.0, low=1e-3, group="Scan path", advanced=True),
            Setting("turn", "Turn of the lines per layer", unit="deg", feeds="path.angle", default=67.0, group="Scan path", advanced=True),
            Setting("overrun", "Lines go on outside by", "So that the melt pool leaves the block before the line ends.", unit="um", arg="path.end_offset", default=900.0, low=0.0, group="Scan path", advanced=True),
            Setting("pause", "Time between lines", unit="us", arg="path.delay_between_scans", default=10.0, low=0.0, group="Scan path", advanced=True),
            Setting("melting", "Melting temperature", IN625, unit="K", arg="model.thermophysical_properties.melt_temperature", default=1609.0, low=1.0, group="Metal"),
            Setting("absorbed", "Absorbed share of the power", IN625, unit="%", arg="model.thermophysical_properties.absorptivity", default=46.0, low=0.0, high=100.0, group="Metal"),
            Setting("conductivity", "Heat conductivity", IN625, unit="W/(m K)", arg="model.thermophysical_properties.conductivity", default=29.6, low=1e-6, group="Metal", advanced=True),
            Setting("diffusivity", "Heat diffusivity", IN625, unit="mm2/s", arg="model.thermophysical_properties.diffusivity", default=4.79, low=1e-9, group="Metal", advanced=True),
            Setting("start_temperature", "Starting temperature", unit="K", arg="model.initial_temperature", low=1.0, group="Metal", advanced=True),
            Setting("growth", "Growth law, factor", "Set for Inconel 625 in the Rosenthal notebook.", arg="model.solidification_properties.prefactor", default=1.2e-5, low=0.0, group="Grains", advanced=True),
            Setting("growth_power", "Growth law, exponent", "Set for Inconel 625 in the Rosenthal notebook.", arg="model.solidification_properties.exponent", default=2.6, low=0.0, group="Grains", advanced=True),
            Setting("smoothing", "Smoothing passes", "Evens out the boundary of what has just frozen.", kind="integer", arg="model.smoothing_steps", low=0, high=100, group="Grains", advanced=True),
            Setting("depth_factor", "Depth scale", "Distances in depth are multiplied by this; below 1 the pool is deeper.", arg="model.z_scale_factor", low=1e-3, group="Calculation", advanced=True),
            Setting("travel", "Beam travel per time step", "Above 1 the beam jumps over voxels.", unit="voxels", feeds="model.time_step_duration", default=1.0, low=1e-3, high=10.0, group="Calculation", advanced=True),
            SEED,
        ),  # fmt: skip
        needs=lambda s: [Need("grain", "it holds the grains before the laser")],
        makes=lambda s: [GRAIN, replace(TEMPERATURE, wrapped=True)],
        look=lambda s, before: _look_at_rosenthal(s, before),
        memory=lambda s, points: 900 * points,
        build=_rosenthal,
    )
)


def _look_at_rosenthal(s, before):
    if before is None:
        return
    yield from only_cubes(before)
    height = (before.dimensions[2] - 1) * before.voxel * 1e6
    if (s["layers"] - 1) * s["thickness"] > height:
        yield "error", "layers", f"The block is {height:.4g} µm high, too low for {s['layers']} layers of {s['thickness']:.4g} µm."  # fmt: skip
    if s["start_temperature"] >= s["melting"]:
        yield "error", "start_temperature", "The block would be liquid from the start."
