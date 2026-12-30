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

"""Steps that make a material or read one from a file."""

from ..files import dream3d_contents, evpfft_shape, guess, spparks_shape
from ..registry import Field, Setting, Shape, Step, register

GRAIN = Field("grain", "", "grain number", "label")
MATERIAL = "materialite.material:Material"


def orientation(of=""):
    return Field("orientation", "", "crystal orientation", "orientation", of)


# -------------------------------------------------------------------------------------------- block


def _block(w, s):
    Material = w.use("materialite", "Material")
    w.let("material", Material(dimensions=s.size, spacing=[s.voxel] * 3))


register(
    Step(
        kind="block",
        title="Block of voxels",
        group="Make",
        purpose="An empty block, divided into small cubes. Later steps fill it with grains, temperature and so on.",
        covers=("Material",),
        targets={"material": MATERIAL},
        starts=True,
        settings=(
            Setting("size", "Voxels in x, y, z", "How many small cubes the block has in each direction. Run time and memory grow with their product.",
                    kind="sizes", feeds="material.dimensions", default=[40, 40, 40], low=1, high=1024),  # fmt: skip
            Setting("voxel", "Voxel size", "Edge of one cube. The laser models depend on it: use about a tenth of the beam or less. Grain coarsening and pull tests do not.",
                    unit="um", feeds="material.spacing", default=5.0, low=1e-4, high=1e6),  # fmt: skip
        ),
        memory=lambda s, points: 80 * points,
        build=_block,
        shape=lambda s, before: Shape(tuple(s["size"]), s["voxel"] * 1e-6),
    )
)


# ------------------------------------------------------------------------------------------ imports


def _to_metres(w, material, unit):
    """Files give lengths in a unit of their own; the models want metres."""
    factor = {"um": 1e-6, "mm": 1e-3, "m": 1.0}[unit]
    if factor != 1.0:
        material = w.let(
            "material",
            material.translate(-material.origin).scale(factor),
            f"The file is in {unit}; the models take metres",
        )
    return material


LENGTHS = Setting(
    "length", "Lengths in the file are in", "The file does not say it. The laser models need the true size; grain coarsening and pull tests do not depend on it.",
    kind="choice", default="um", choices=(("um", "µm"), ("mm", "mm"), ("m", "m")),
)  # fmt: skip
CELLS = "materialite.importers:"


def _dream3d(w, s):
    import_dream3d = w.use("materialite", "import_dream3d")
    asked = dict(file=s.file, simpl_geometry_path=s.geometry)
    if s.grains:
        asked["region_id_path"] = s.grains
    if s.angles:
        asked["field_paths"] = [s.angles]
    material = w.let("material", import_dream3d(**asked))
    material = _to_metres(w, material, s.length)
    new = {}
    if s.grains:
        new["grain"] = material.extract(_snake(s.grains))
    if s.angles:
        Orientation = w.use("materialite", "Orientation")
        name = _snake(s.angles)
        angles = material.extract([f"{name}_{n}" for n in (1, 2, 3)])
        new["orientation"] = Orientation.from_euler_angles(angles)
    if new:
        w.let("material", material.create_fields(new), "The names that the models look for")  # fmt: skip


def _snake(path):
    """As `materialite.util.camel_to_snake`, for the last part of a path in the file."""
    name = path.split("/")[-1]
    return "".join("_" + c.lower() if c.isupper() else c for c in name).lstrip("_")


def _dream3d_fill(settings, name):
    if name != "file":
        return {}
    found = dream3d_contents(settings["file"])
    return {
        "geometry": guess(found["geometry"]),
        "grains": guess(found["grains"], "FeatureIds"),
        "angles": guess(found["angles"], "EulerAngles"),
    }


def _dream3d_shape(s, before):
    size, spacing = dream3d_contents(s["file"])["sizes"].get(
        s["geometry"], (None, None)
    )
    if size is None:
        return None
    cubic = max(spacing) - min(spacing) <= 1e-6 * max(spacing)
    return Shape(
        size, spacing[0] * {"um": 1e-6, "mm": 1e-3, "m": 1.0}[s["length"]], cubic
    )


register(
    Step(
        kind="dream3d",
        title="Open a DREAM.3D file",
        group="Import",
        purpose="Grains and orientations measured or made with DREAM.3D (version 6 files, .dream3d).",
        covers=("import_dream3d",),
        targets={"read": CELLS + "import_dream3d"},
        starts=True,
        settings=(
            Setting("file", "File", "A .dream3d file on the computer that calculates.", kind="file", feeds="read.file", default="", choices=((".dream3d", "DREAM.3D files"),)),
            LENGTHS,
            Setting("geometry", "Grid", "Group in the file with the size of the grid.", kind="item", feeds="read.simpl_geometry_path", default="", advanced=True),
            Setting("grains", "Grain numbers", "Array in the file with the grain number of every voxel. Becomes the field 'grain'.", kind="item", feeds="read.region_id_path", default=""),
            Setting("angles", "Euler angles", "Array in the file with three angles for every voxel (Bunge, in radians). Becomes the field 'orientation'.", kind="item", feeds="read.field_paths", default=""),
        ),  # fmt: skip
        build=_dream3d,
        makes=lambda s: (
            [Field(_snake(s["grains"]), "", "grain number in the file", "label"), GRAIN]
            if s["grains"]
            else []
        )
        + ([orientation()] if s["angles"] else []),  # fmt: skip
        offers=lambda s, name: dream3d_contents(s["file"])[name],
        fill=_dream3d_fill,
        shape=_dream3d_shape,
    )
)


def _evpfft(w, s):
    import_evpfft = w.use("materialite", "import_evpfft")
    w.let("material", import_evpfft(s.file, spacing=[s.voxel] * 3, euler_angles_to_radians=s.degrees))  # fmt: skip


register(
    Step(
        kind="evpfft",
        title="Open an EVPFFT file",
        group="Import",
        purpose="Text file of the EVPFFT crystal plasticity code: angles, position, grain and phase of every voxel.",
        covers=("import_evpfft",),
        targets={"read": CELLS + "import_evpfft"},
        starts=True,
        settings=(
            Setting("file", "File", "Eight columns without a heading: three angles, x, y, z, grain, phase.", kind="file", feeds="read.file", default="", choices=((".txt", "Text files"), (".dat", "Text files"))),
            Setting("voxel", "Voxel size", "The file does not give it.", unit="um", feeds="read.spacing", default=5.0, low=1e-4, high=1e6),
            Setting("degrees", "Angles are in degrees", "Off: they are in radians.", kind="switch", feeds="read.euler_angles_to_radians", default=True, advanced=True),
        ),  # fmt: skip
        build=_evpfft,
        makes=lambda s: [GRAIN, Field("phase", "", "phase number", "label"), orientation()],  # fmt: skip
        shape=lambda s, before: Shape(evpfft_shape(s["file"]), s["voxel"] * 1e-6) if evpfft_shape(s["file"]) else None,  # fmt: skip
    )
)


def _spparks(w, s):
    import_spparks = w.use("materialite", "import_spparks")
    material = w.let("material", import_spparks(s.file, voxel_size=s.voxel, skiprows=s.skip))  # fmt: skip
    w.let("material", material.create_fields({"grain": material.extract("feature")}), "The name that the models look for")  # fmt: skip


register(
    Step(
        kind="spparks",
        title="Open a SPPARKS dump",
        group="Import",
        purpose="Text dump of the SPPARKS Monte Carlo code: number, grain, x, y, z of every site.",
        covers=("import_spparks",),
        targets={"read": CELLS + "import_spparks"},
        starts=True,
        settings=(
            Setting("file", "File", "A dump with the columns id, grain, x, y, z, separated by one space.", kind="file", feeds="read.file", default="", choices=((".dump", "SPPARKS dumps"), (".txt", "Text files"))),
            Setting("voxel", "Voxel size", "The file does not give it.", unit="um", feeds="read.voxel_size", default=5.0, low=1e-4, high=1e6),
            Setting("skip", "Lines before the numbers", "A SPPARKS dump starts with nine lines of heading.", kind="integer", feeds="read.skiprows", arg="read.skiprows", low=0, high=1000, advanced=True),
        ),  # fmt: skip
        build=_spparks,
        makes=lambda s: [Field("feature", "", "grain number in the file", "label"), GRAIN],  # fmt: skip
        shape=lambda s, before: Shape(spparks_shape(s["file"], s["skip"]), s["voxel"] * 1e-6) if spparks_shape(s["file"], s["skip"]) else None,  # fmt: skip
    )
)
