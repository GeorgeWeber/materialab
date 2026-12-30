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

"""Steps that add fields to a material, cut it or write it to a file."""

from .. import units
from ..registry import Field, Need, Setting, Shape, Step, register
from ..units import convert
from .make import GRAIN, MATERIAL, orientation

SEED = Setting("seed", "Seed", "Start of the random numbers. The same seed gives the same result; another one gives another sample.",
               kind="integer", default=1, low=0, high=2**31 - 1)  # fmt: skip


def _rng(w, s):
    return w.use("numpy", alias="np").random.default_rng(s.seed)


# ------------------------------------------------------------------------------------------- grains


def _voronoi(w, s):
    material = w.material
    material = w.let("material", material.create_voronoi(num_regions=s.grains, label="grain", periodic=s.periodic, rng=_rng(w, s)))  # fmt: skip
    if s.turned:
        np = w.use("numpy", alias="np")
        w.let("material", material.assign_random_orientations("grain", rng=np.random.default_rng(s.seed + 1)))  # fmt: skip


register(
    Step(
        kind="voronoi",
        title="Grains (Voronoi)",
        group="Make",
        purpose="Fills the block with grains of similar size, each with a random crystal orientation.",
        covers=("Material.create_voronoi", "Material.assign_random_orientations"),
        targets={"voronoi": MATERIAL + ".create_voronoi", "turn": MATERIAL + ".assign_random_orientations"},  # fmt: skip
        settings=(
            Setting("grains", "Number of grains", "Grains grow from this many random points.", kind="integer", feeds="voronoi.num_regions", default=30, low=1, high=10_000_000),
            Setting("periodic", "Grains go on at the opposite side", "Needed for a pull test, which repeats the block in all directions.", kind="switch", feeds="voronoi.periodic", default=True),
            Setting("turned", "Give each grain a random orientation", "Needed for pull tests and for orientation colours.", kind="switch", feeds="turn.region_label", default=True, advanced=True),
            SEED,
        ),  # fmt: skip
        build=_voronoi,
        makes=lambda s: [GRAIN] + ([orientation("grain")] if s["turned"] else []),
        look=lambda s, before: [("warning", "grains", f"{units.plain(s['grains'])} grains in {units.plain(before.points)} voxels: less than 8 voxels per grain is too coarse to show their shape.")]
        if before and before.points < 8 * s["grains"] else [],  # fmt: skip
    )
)


def _random_grains(w, s):
    w.let("material", w.material.create_random_integer_field("grain", low=1, high=s.grains + 1, rng=_rng(w, s)))  # fmt: skip


register(
    Step(
        kind="random_grains",
        title="Random grain number in every voxel",
        group="Make",
        purpose="The usual start of a coarsening run: no grains yet, every voxel has a number of its own choice.",
        covers=("Material.create_random_integer_field",),
        targets={"random": MATERIAL + ".create_random_integer_field"},
        settings=(
            Setting("grains", "Different numbers", "Voxels get a number from 1 to this. Neighbours with the same number count as one grain.", kind="integer", feeds="random.high", default=20, low=1, high=10_000_000),
            SEED,
        ),  # fmt: skip
        build=_random_grains,
        makes=lambda s: [GRAIN],
    )
)


def _turn(w, s):
    w.let("material", w.material.assign_random_orientations(region_label=s.regions, rng=_rng(w, s)))  # fmt: skip


register(
    Step(
        kind="orientations",
        title="Random orientation for every grain",
        group="Change",
        purpose="Gives every grain a crystal orientation at random. Needed after models that only know grain numbers.",
        covers=("Material.assign_random_orientations",),
        targets={"turn": MATERIAL + ".assign_random_orientations"},
        settings=(
            Setting("regions", "Grains are numbered in", "Field with the grain numbers.", kind="field", arg="turn.region_label", default="grain", advanced=True),
            SEED,
        ),  # fmt: skip
        needs=lambda s: [Need(s["regions"], "it tells which voxels belong to the same grain")],  # fmt: skip
        makes=lambda s: [orientation(s["regions"])],
        build=_turn,
    )
)

SPIN = Field("spin", "", "orientation index; 0 = liquid", "label")


def _spins(w, s):
    np = w.use("numpy", alias="np")
    Orientation = w.use("materialite", "Orientation")
    rng = w.let("rng", _rng(w, s))
    material, count = w.material, s.spins if s.start == "voxels" else s.grains
    if s.start == "voxels":
        material = w.let("material", material.create_random_integer_field("spin", low=1, high=count + 1, rng=rng))  # fmt: skip
    else:
        material = w.let("material", material.create_voronoi(num_regions=count, label="spin", rng=rng))  # fmt: skip
        material = w.let("material", material.create_fields({"spin": material.extract("spin") + 1}))  # fmt: skip
    table = {"spin": np.arange(count + 1), "orientation": Orientation.random(count + 1, rng=rng)}  # fmt: skip
    w.let("material", material.create_regional_fields("spin", table), "One orientation per spin. Spin 0 is kept for liquid")  # fmt: skip


register(
    Step(
        kind="spins",
        title="Metal before the laser",
        group="Make",
        purpose="Gives every voxel an orientation from a random list, which the laser models need. The spin is the place in that list.",
        covers=("Material.create_random_integer_field", "Material.create_regional_fields", "Orientation"),  # fmt: skip
        targets={"random": MATERIAL + ".create_random_integer_field", "voronoi": MATERIAL + ".create_voronoi"},  # fmt: skip
        note="A spin is an orientation, not a grain number: two grains far apart can have the same spin. Spin 0 means liquid.",
        settings=(
            Setting("start", "The metal starts as", "Voxels at random are like fine powder; grains are like a plate.", kind="choice", default="grains", choices=(("grains", "grains"), ("voxels", "one-voxel grains at random"))),
            Setting("grains", "Number of grains", "Each has an orientation of its own.", kind="integer", feeds="voronoi.num_regions", default=400, low=2, high=1_000_000, when=("start", "grains")),
            Setting("spins", "Different orientations", "Voxels pick one of these at random.", kind="integer", feeds="random.high", default=5000, low=2, high=1_000_000, when=("start", "voxels")),
            SEED,
        ),  # fmt: skip
        makes=lambda s: [SPIN, orientation("spin")],
        build=_spins,
    )
)


# ------------------------------------------------------------------------------------- other fields


def _uniform(w, s):
    w.let("material", w.material.create_uniform_field(s.name, s.value))


register(
    Step(
        kind="uniform",
        title="Same number everywhere",
        group="Change",
        purpose="A field with one value in all voxels, for example a phase number.",
        covers=("Material.create_uniform_field",),
        targets={"make": MATERIAL + ".create_uniform_field"},
        settings=(
            Setting("name", "Name of the field", "Letters, digits and _ only.", kind="text", feeds="make.label", default="phase"),
            Setting("value", "Value", "In the unit that the model expects (kelvin for temperature).", feeds="make.value", default=1.0),
        ),  # fmt: skip
        makes=lambda s: [Field(s["name"], "", "set by you")] if s["name"] else [],
        look=lambda s, before: _bad_name(s["name"], "name"),
        build=_uniform,
    )
)


def _bad_name(name, setting):
    if not name.isidentifier():
        return [("error", setting, "Use letters, digits and _ only, and start with a letter.")]  # fmt: skip
    if name in ("x", "y", "z", "x_id", "y_id", "z_id"):
        return [("error", setting, f"'{name}' is a coordinate of the voxels. Choose another name.")]  # fmt: skip
    return []


def _shape(w, s):
    # As fractions of the block, so that the shape stays in place when the block changes
    centre = [w.material.origin[n] + s.centre[n] * w.material.sizes[n] for n in range(3)]  # fmt: skip
    if s.form == "sphere":
        what = w.use("materialite", "Sphere")(radius=s.radius, centroid=centre)
    else:
        half = [v / 2 for v in s.edges]
        ends = [[c - h for c, h in zip(centre, half)], [c + h for c, h in zip(centre, half)]]  # fmt: skip
        what = w.use("materialite", "Box")(min_corner=ends[0], max_corner=ends[1])
    w.let("material", w.material.insert_feature(what, {s.name: s.value}))


register(
    Step(
        kind="feature",
        title="Put in a sphere or a box",
        group="Change",
        purpose="Sets a field to a value inside a shape: a pore, a particle, a hard corner.",
        covers=("Material.insert_feature", "Sphere", "Box"),
        targets={"put": MATERIAL + ".insert_feature", "sphere": "materialite.material:Sphere", "box": "materialite.material:Box"},  # fmt: skip
        settings=(
            Setting("form", "Shape", kind="choice", default="sphere", choices=(("sphere", "sphere"), ("box", "box"))),
            Setting("radius", "Radius", unit="um", feeds="sphere.radius", default=20.0, low=0.0, when=("form", "sphere")),
            Setting("edges", "Edges in x, y, z", kind="place", unit="um", feeds="box.max_corner", default=[40.0, 40.0, 40.0], low=0.0, when=("form", "box")),
            Setting("centre", "Centre, as a share of the block", "50 % in all three directions is the middle.", kind="place", unit="%", feeds="sphere.centroid", default=[50.0, 50.0, 50.0]),
            Setting("name", "Field to set", "It is made, with 0 outside, if it is not there yet.", kind="text", feeds="put.fields", default="pore"),
            Setting("value", "Value inside", feeds="put.fields", default=1.0),
        ),  # fmt: skip
        makes=lambda s: (
            [Field(s["name"], "", "set by you", "label")] if s["name"] else []
        ),
        look=lambda s, before: _bad_name(s["name"], "name"),
        build=_shape,
    )
)


def _segment(w, s):
    w.let("material", w.material.segment(s.field, threshold=s.threshold, low=0, high=1, new_label=s.name))  # fmt: skip


register(
    Step(
        kind="segment",
        title="Split at a threshold",
        group="Change",
        purpose="A new field with 1 where another field is above a value, and 0 elsewhere.",
        covers=("Material.segment",),
        targets={"split": MATERIAL + ".segment"},
        settings=(
            Setting("field", "Field to split", kind="field", feeds="split.label", default="temperature"),
            Setting("threshold", "Threshold", "In the unit of that field, as the 3D view shows it (temperature in K).", feeds="split.threshold", default=1000.0),
            Setting("name", "Name of the new field", kind="text", feeds="split.new_label", default="above"),
        ),  # fmt: skip
        needs=lambda s: [Need(s["field"], "it is the field to split")],
        makes=lambda s: [Field(s["name"], "", "1 above the threshold, 0 below", "label")] if s["name"] else [],  # fmt: skip
        look=lambda s, before: _bad_name(s["name"], "name"),
        build=_segment,
    )
)


def _remove(w, s):
    w.let("material", w.material.remove_field(s.field))


register(
    Step(
        kind="remove",
        title="Remove a field",
        group="Change",
        purpose="Takes out a field that is no longer needed.",
        covers=("Material.remove_field",),
        targets={"remove": MATERIAL + ".remove_field"},
        settings=(Setting("field", "Field", kind="field", feeds="remove.field_label", default="temperature"),),  # fmt: skip
        needs=lambda s: [Need(s["field"], "it is the field to remove")],
        build=_remove,
    )
)

# --------------------------------------------------------------------------------------------- grid


def _crop(w, s):
    np, ranges = w.use("numpy", alias="np"), {}
    for n, axis in enumerate("xyz"):
        if (s.low[n], s.high[n]) != (0.0, 1.0):
            last = w.material.dimensions[n] - 1
            ranges[axis] = tuple(np.round(share * last) for share in (s.low[n], s.high[n]))  # fmt: skip
    w.let("material", w.material.crop_by_id(**ranges) if ranges else w.material)


def _cropped(s, before):
    """The rounding is that of the calls above."""
    if before is None:
        return None
    ends = [[round(convert(share, "%", "") * (d - 1)) for share, d in zip(s[k], before.dimensions)] for k in ("low", "high")]  # fmt: skip
    return Shape(tuple(max(b - a + 1, 0) for a, b in zip(*ends)), before.voxel)


register(
    Step(
        kind="crop",
        title="Crop",
        group="Change",
        purpose="Keeps a part of the block, for example without the metal that never melted.",
        covers=("Material.crop_by_id",),
        targets={"crop": MATERIAL + ".crop_by_id"},
        settings=(
            Setting("low", "Keep from (x, y, z)", "As a share of the block; 0 % is the start of the axis.", kind="place", unit="%", feeds="crop.x", default=[0.0, 0.0, 0.0], low=0.0, high=100.0),
            Setting("high", "Keep up to (x, y, z)", "As a share of the block; 100 % is the end of the axis.", kind="place", unit="%", feeds="crop.x", default=[100.0, 100.0, 100.0], low=0.0, high=100.0),
        ),  # fmt: skip
        shape=_cropped,
        look=lambda s, before: [
            (
                "error",
                "high",
                "Nothing is left: 'up to' has to be larger than 'from' in every direction.",
            )
        ]
        if (before and 0 in _cropped(s, before).dimensions) or any(a > b for a, b in zip(s["low"], s["high"])) else [],  # fmt: skip
        build=_crop,
    )
)


def _scale(w, s):
    material = w.let("material", w.material.scale(s.factor))
    if any(s.offset):
        w.let("material", material.translate(s.offset))


register(
    Step(
        kind="scale",
        title="Scale and move",
        group="Change",
        purpose="Changes the size of the voxels or the position of the block. The fields stay as they are.",
        covers=("Material.scale", "Material.translate"),
        targets={"scale": MATERIAL + ".scale", "move": MATERIAL + ".translate"},
        settings=(
            Setting("factor", "Factor for the size", feeds="scale.factor", default=1.0, low=1e-12, high=1e12),
            Setting("offset", "Move by (x, y, z)", kind="place", unit="um", feeds="move.offset", default=[0.0, 0.0, 0.0], advanced=True),
        ),  # fmt: skip
        shape=lambda s, before: before and Shape(before.dimensions, before.voxel * s["factor"]),  # fmt: skip
        build=_scale,
    )
)


def _colours(w, s):
    add = w.use("materialite", "add_ipf_colors_field")
    direction = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}[s.direction]
    w.let("material", w.material.run(add, direction=direction, unit_cell=s.cell))


register(
    Step(
        kind="ipf",
        title="Orientation colours as a field",
        group="Change",
        purpose="Stores the colours of the inverse pole figure in the material. Only needed for further use: the 3D view shows them without this step.",
        covers=("add_ipf_colors_field",),
        targets={"add": "materialite.get_ipf_colors:add_ipf_colors_field"},
        settings=(
            Setting("direction", "Colour by the crystal direction along", kind="choice", feeds="add.direction", default="z", choices=(("x", "x"), ("y", "y"), ("z", "z"))),
            Setting("cell", "Crystal", kind="choice", arg="add.unit_cell", choices=(("cubic", "cubic"), ("hcp", "hexagonal"))),
        ),  # fmt: skip
        needs=lambda s: [Need("orientation", "the colours stand for crystal orientations")],  # fmt: skip
        makes=lambda s: [Field("ipf_color", "", "orientation colours", "rgb")],
        build=_colours,
    )
)


def _file_name(name):
    """A recipe may come from somebody else: it must not write outside the folder of the run."""
    if not name.strip(" .") or any(c in name for c in '/\\:*?"<>|'):
        return [("error", "file", "Give a plain file name, without a folder.")]
    return []


def _export(w, s):
    w.let("", w.material.export_to_evpfft(output=s.file))


register(
    Step(
        kind="to_evpfft",
        title="Write an EVPFFT file",
        group="Change",
        purpose="Writes angles, grain and phase of every voxel as input for the EVPFFT code.",
        covers=("Material.export_to_evpfft",),
        targets={"write": MATERIAL + ".export_to_evpfft"},
        settings=(Setting("file", "File name", "The file is written into the folder of the run.", kind="text", arg="write.output", default="evpfft.txt"),),  # fmt: skip
        needs=lambda s: [Need("orientation", "the file holds angles"), Need("grain", "the file holds grain numbers"),
                         Need("phase", "the file holds phase numbers; add 'Same number everywhere' with the value 1")],  # fmt: skip
        look=lambda s, before: _file_name(s["file"]),
        build=_export,
    )
)
