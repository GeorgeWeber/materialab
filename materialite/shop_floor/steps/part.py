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

"""Core Sample as steps: the shape of a part, and the conditions in which it solidified."""

from math import radians, sin

from ..registry import Field, Number, Setting, Shape, Step, register
from ..units import convert
from .process import KEYHOLES, beam_settings, look_at_beam, write_beam

SOLID = Field("solid", "", "1 metal, 0 powder", "label")
FROM_SHEET = "That of IN718 near 1400 K, from its property sheet."

# ---------------------------------------------------------------------- shape of the part


def _part(w, s):
    spacing = [s.voxel, s.voxel, s.layer]
    if s.shape == "file":
        read_shape = w.use("materialite.core_sample", "read_shape")
        scale = convert(1.0, s.length, "m")
        w.let("material", read_shape(s.file, spacing=spacing, scale=scale))
        return
    Material = w.use("materialite", "Material")
    count = _count(s._shown)
    middle = [v / 2 for v in (s.voxel, s.voxel, s.layer)]
    block = Material(count, origin=middle, spacing=spacing)
    block = w.let("material", block.create_uniform_field("solid", 1))
    if s.shape == "block":
        return
    Box = w.use("materialite", "Box")
    half = s.height / 2
    # A wall stands on a block; the same shape upside down has a shelf over powder
    low, high = (half, None) if s.shape == "wall" else (None, half)
    beside = Box([s.wall, None, low], [None, None, high])
    w.let("material", block.insert_feature(beside, {"solid": 0}), "Powder beside it")


def _count(s):
    """Points along x, y and z of a shape that is not from a file."""
    voxel, layer = s["voxel"] * 1e-3, s["layer"] * 1e-3
    lengths = (s["width"] / voxel, s["depth"] / voxel, s["height"] / layer)
    return [max(int(round(n)), 1) for n in lengths]


def _part_shape(s, before):
    if s["shape"] == "file":
        return None
    cubic = abs(s["voxel"] - s["layer"]) < 1e-9 * s["voxel"]
    return Shape(tuple(_count(s)), s["voxel"] * 1e-6, cubic)


def _look_at_part(s, before):
    if s["shape"] == "file":
        return
    if s["shape"] != "block" and s["wall"] >= s["width"]:
        yield "error", "wall", "The wall has to be thinner than the part is wide."


SHAPES = (
    ("wall", "wall on a block"),
    ("shelf", "shelf over powder"),
    ("block", "block"),
    ("file", "from a file (STL)"),
)
LENGTHS = (("mm", "mm"), ("um", "µm"), ("m", "m"))
SURFACES = ((".stl", "Surfaces"), (".ply", "Surfaces"), (".vtp", "Surfaces"))
SIMPLE = ("shape", ("wall", "shelf", "block"))
FILE = ("shape", "file")

register(
    Step(
        kind="part",
        title="Shape of a printed part",
        group="Make",
        purpose="The metal of a part and the powder around it, for the thermal map. z is the direction in which it is built.",
        covers=("core_sample.read_shape", "Box"),
        starts=True,
        settings=(
            Setting("shape", "Shape", kind="choice", default="wall", choices=SHAPES),
            Setting("file", "File", "A closed surface.", kind="file", default="", choices=SURFACES, when=FILE),
            Setting("length", "Lengths in the file are in", kind="choice", default="mm", choices=LENGTHS, when=FILE),
            Setting("width", "Width along x", unit="mm", default=2.0, low=1e-3, when=SIMPLE),
            Setting("depth", "Depth along y", unit="mm", default=1.0, low=1e-3, when=SIMPLE),
            Setting("height", "Height along z", unit="mm", default=0.48, low=1e-3, when=SIMPLE),
            Setting("wall", "Thickness of the wall", "Of the narrow half along x: the wall, or what carries the shelf.", unit="mm", default=0.4, low=1e-3, when=("shape", ("wall", "shelf"))),
            Setting("voxel", "Distance between points", "In the plane of a layer.", unit="um", default=50.0, low=1.0, high=1e4),
            Setting("layer", "Layer thickness", "Each layer of points is one layer of the build.", unit="um", default=40.0, low=1.0, high=1e4),
        ),  # fmt: skip
        makes=lambda s: [SOLID],
        shape=_part_shape,
        look=_look_at_part,
        memory=lambda s, points: 200 * points,
        build=_part,
    )
)

# --------------------------------------------------------------------------- thermal map


def _thermal_map(w, s):
    np = w.use("numpy", alias="np")
    scan_layers = w.use("materialite.core_sample", "scan_layers")
    path = scan_layers(
        w.material,
        power=s.power,
        speed=s.speed,
        hatch_spacing=s.hatch,
        angle=s.angle,
        rotation=s.turn,
        inset=s.inset,
        turn_time=s.pause,
        layer_pause=s.layer_pause,
    )
    model = w.use("materialite.core_sample", "ThermalMap")(
        w.let("path", path),
        liquidus_temperature=s.liquidus,
        conductivity=s.conductivity,
        heat_capacity=s.density * s.heat_capacity,
        absorptivity=s.absorbed,
        **write_beam(w, s),
        initial_temperature=s.start_temperature,
        reheat_temperature=s.reheat,
        layers_above=s.above,
    )
    material = w.let("material", w.material.run(w.let("model", model)))

    def middle(name):
        return w.let(name, np.nanmedian(material.extract(name)))

    middle("last_cooling_rate")
    middle("front_speed")
    middle("preheat")


def _look_at_map(s, before):
    # Slim ellipses need such fine grids that the map takes hours or runs out of memory
    yield from look_at_beam(s, slimmest=10)
    radii = sorted([s["beam"], s["beam_y"]])
    if s["form"] == "ellipse" and 3 * radii[0] < radii[1] <= 10.001 * radii[0]:
        # The grids are fine across the ellipse only, but along x and y if it lies between
        longer = radii[1] / radii[0] * (1 + abs(sin(2 * radians(s["beam_turn"]))))
        yield "warning", "beam_y", f"The map takes very roughly {longer:.0f} times as long as with a round beam of the same size."  # fmt: skip
    if s["start_temperature"] >= s["liquidus"]:
        yield "error", "start_temperature", "The plate would be liquid."


register(
    Step(
        kind="thermal_map",
        title="Core Sample: thermal map of a part",
        group="Process models",
        purpose="Scans every layer of the part and says how each place solidified: thermal gradient, speed of the front, cooling rate, and how hot it was before and after.",
        covers=("core_sample.ThermalMap", "core_sample.scan_layers", "models.BeamShape"),
        note="Heat conduction alone, never compared with a measurement. Compare places in a part with it, more than the values themselves.",
        settings=(
            Setting("power", "Laser power", unit="W", default=250.0, low=1e-6, usual=(20, 1000), group="Laser"),
            Setting("speed", "Scan speed", unit="mm/s", default=1000.0, low=1e-3, usual=(50, 5000), group="Laser"),
            *beam_settings(80.0, 80.0),
            Setting("hatch", "Distance between lines", unit="um", default=100.0, low=1e-3, group="Scan path"),
            Setting("angle", "Direction of the first lines", "0° is along x, 90° along y.", unit="deg", default=0.0, group="Scan path"),
            Setting("turn", "Turn of the lines per layer", unit="deg", default=67.0, group="Scan path"),
            Setting("layer_pause", "Pause between layers", "In which new powder is spread.", unit="s", default=10.0, low=0.1, group="Scan path"),
            Setting("pause", "Pause between lines", unit="ms", default=0.5, low=0.0, group="Scan path", advanced=True),
            Setting("inset", "Lines stop short of the edge by", unit="um", default=0.0, low=0.0, group="Scan path", advanced=True),
            Setting("liquidus", "Liquidus temperature", "Value for IN718 from its property sheet.", unit="K", default=1609.0, low=1.0, group="Metal"),
            Setting("absorbed", "Absorbed share of the power", "A round number, not a measured one. Usually fitted to a melt pool.", unit="%", default=40.0, low=1e-6, high=100.0, group="Metal", example=True),
            Setting("start_temperature", "Temperature of the base plate", "New powder has it too.", unit="K", default=300.0, low=1.0, group="Metal"),
            Setting("conductivity", "Heat conductivity", FROM_SHEET, unit="W/(m K)", default=25.0, low=1e-6, group="Metal", advanced=True),
            Setting("density", "Density", "Value for IN718 from its property sheet.", unit="kg/m3", default=8190.0, low=1e-6, group="Metal", advanced=True),
            Setting("heat_capacity", "Specific heat", FROM_SHEET, unit="J/(kg K)", default=635.0, low=1e-6, group="Metal", advanced=True),
            Setting("reheat", "Count reheating above", unit="K", default=1000.0, low=1.0, group="Calculation", advanced=True),
            Setting("above", "Layers that are watched after a point's own", kind="integer", default=5, low=0, high=1000, group="Calculation", advanced=True),
        ),  # fmt: skip
        makes=lambda s: [
            Field("last_cooling_rate", "K/s", "cooling rate when the point solidified"),
            Field("front_speed", "m/s", "speed of the melting isotherm then"),
            Field("thermal_gradient", "K/m", "thermal gradient then, from cold to hot"),
            Field("preheat", "K", "lowest temperature before the pass that melted it"),
            Field("melt_count", "", "number of times the point was liquid"),
            Field("reheat_count", "", "number of times it got hot again"),
            Field("time_hot", "s", "time above the reheat temperature"),
            Field("solidification_time", "s", "time at which it last solidified"),
        ],
        results=lambda s: (
            Number("last_cooling_rate", "Cooling rate, median", "K/s"),
            Number("front_speed", "Speed of the front, median", "m/s", "mm/s"),
            Number("preheat", "Preheat, median", "K"),
        ),
        look=_look_at_map,
        hears=KEYHOLES,
        memory=lambda s, points: 1000 * points,
        build=_thermal_map,
    )
)
