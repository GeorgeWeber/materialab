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

"""What the graphical interface knows about the steps of a recipe: words, units, limits, and the calls they stand for.

A step is described once (`Step`). Its form, the checks, the run and the exported script all follow from that.
To add a model: write a `Step` in `steps/`, with a `build` that calls the model as a script would, and take its
names out of `LEFT_OUT`. Defaults are not repeated here: a setting with `arg` takes the default of that argument.
"""

from dataclasses import dataclass, field

from . import signatures, units
from .script import Amount

SAME = object()  # the default is that of the argument in materialite
GROUPS = (
    "Make",
    "Import",
    "Change",
    "Process models",
    "All-in-one laser models",
    "Property models",
)
# These are at the top of their group in the menu
FIRST = ("hot_swap", "thermal_map")


@dataclass(frozen=True)
class Setting:
    """One line of a form.

    kind: number, integer, switch, choice, text, field (name of a field of the material), file, item (something
        inside the chosen file), name (of a file in the folder of the run), sizes (three integers), place (three numbers).
    unit: in which people type it. into: the unit that the model takes, if that is not the SI unit.
    arg: "target.argument" or "target.argument.key" that takes the value as it is; target is a name in
        `Step.targets`. Several may be given. feeds: the same, for a value that is worked on first.
    low, high: outside of these it cannot work. usual: outside of these a note is shown.
    when: (setting, values): only there if the other setting has one of the values. Several of these pairs may be given.
    example: the value stands for no particular material and is said to be an example.
    """

    name: str
    label: str
    help: str = ""
    kind: str = "number"
    unit: str = ""
    into: str = None
    arg: object = ()
    feeds: object = ()
    default: object = SAME
    low: float = None
    high: float = None
    usual: tuple = None
    choices: tuple = ()
    advanced: bool = False
    when: tuple = None
    group: str = ""
    example: bool = False

    @property
    def args(self):
        return (self.arg,) if isinstance(self.arg, str) else tuple(self.arg)

    @property
    def fed(self):
        return (self.feeds,) if isinstance(self.feeds, str) else tuple(self.feeds)

    @property
    def model_unit(self):
        """The unit that the model takes."""
        if self.into is not None:
            return self.into
        same = units.measures(self.unit)
        return next(u for u, (m, f, o, _) in units.UNITS.items() if m == same and f == 1.0 and o == 0.0) if self.unit != "%" else ""  # fmt: skip

    def active(self, settings):
        if self.when is None:
            return True
        pairs = self.when if isinstance(self.when[0], tuple) else (self.when,)
        return all(
            settings.get(name) in (wanted if isinstance(wanted, tuple) else (wanted,))
            for name, wanted in pairs
        )


@dataclass(frozen=True)
class Field:
    """A field of a material in words.

    kind: number; label, for numbers that only tell things apart; orientation; rgb.
    of: the label to which the values belong, for one orientation per grain or per spin.
    """

    name: str
    unit: str = ""
    meaning: str = ""
    kind: str = "number"
    of: str = ""
    wrapped: bool = False  # a `Scalar` and not an array, which some models cannot read


@dataclass(frozen=True)
class Need:
    name: str
    why: str
    of: str = ""  # see `Field`


@dataclass(frozen=True)
class Curve:
    """Two arrays that the calls of a step leave behind: (name, words, unit) for each axis."""

    title: str
    x: tuple
    y: tuple
    series: str = ""


@dataclass(frozen=True)
class Number:
    """A single result: the name that the calls give it, words, and the unit it has there and is shown in."""

    name: str
    label: str
    unit: str = ""
    shown: str = None


@dataclass(frozen=True)
class Shape:
    """The grid of the material after a step, as far as it is known before running."""

    dimensions: tuple
    voxel: float  # [m]
    cubic: bool = True

    @property
    def points(self):
        n = 1
        for d in self.dimensions:
            n *= int(d)
        return n


@dataclass(frozen=True)
class Step:
    """One kind of step.

    build(w, s): writes the calls into the `Script` w; s gives the settings in the units of the model.
    needs(s), makes(s): lists of `Need` and `Field`. shape(s, before): the `Shape` after the step.
    look(s, before): problems that depend on several settings, as (level, setting, text).
    offers(settings, name): what to choose from, for a setting of the kind item.
    fill(settings, name): other settings to change when the setting `name` was changed.
    progress(settings, line): share of the step that is done, read from a line that the model writes, or None.
    ends(settings, names): time at which the source of temperatures called "temperature" ends, or None. Shows how far a model is that says nothing itself.
    hears: (pattern, text) for warnings of the model that need other words here; {0} is the first group of the pattern. In place of the text, a function of the voxel size in um and the groups can make it.
    arrays: fields that the model reads if they are there, but only as arrays; see `Field.wrapped`.
    covers: names of materialite that this step makes available.
    """

    kind: str
    title: str
    group: str
    purpose: str
    build: object
    settings: tuple = ()
    targets: dict = field(default_factory=dict)
    covers: tuple = ()
    needs: object = lambda s: []
    makes: object = lambda s: []
    shape: object = lambda s, before: before
    look: object = lambda s, before: ()
    offers: object = lambda s, name: ()
    fill: object = None
    results: object = lambda s: ()
    gpu: object = lambda s: False
    progress: object = None
    ends: object = None
    hears: tuple = ()
    arrays: tuple = ()
    memory: object = (
        None  # function of (settings, points): bytes needed at the same time
    )
    starts: bool = False  # makes a new material, so it comes first
    cut: str = (
        ""  # axis across which the result is cut in half at first, if what matters is inside
    )
    note: str = ""
    froze: str = ""  # field that has a number where metal froze: the texture is that of these voxels

    def setting(self, name):
        for s in self.settings:
            if s.name == name:
                return s
        raise KeyError(f"{self.title} has no setting '{name}'")

    def default(self, setting):
        """In the unit of the setting."""
        if setting.default is not SAME:
            return setting.default
        target, argument, key = split(setting.args[0])
        value = signatures.parameters(self.targets[target])[argument]
        if key is not None:
            value = value[key]
        if value is signatures.REQUIRED or value is signatures.UNREADABLE:
            raise ValueError(f"{self.kind}.{setting.name} needs a default")
        if setting.kind == "number" and value is not None:
            value = units.convert(float(value), setting.model_unit, setting.unit)
        return list(value) if isinstance(value, (list, tuple)) else value

    def defaults(self):
        return {s.name: self.default(s) for s in self.settings}


def split(arg):
    """ "laser.beam_x_radius" and "model.thermophysical_props.melt_temperature" -> target, argument, key"""
    parts = arg.split(".")
    return parts[0], parts[1], parts[2] if len(parts) > 2 else None


class Values:
    """The settings of a step as its `build` sees them: in the units of the model."""

    def __init__(self, step, settings):
        self._step, self._shown = step, settings

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return self._amount(self._step.setting(name))

    def _amount(self, setting):
        value = self._shown[setting.name]
        if setting.kind not in ("number", "place") or value is None:
            return value
        if setting.kind == "place":
            return [self._one(setting, v) for v in value]
        return self._one(setting, value)

    @staticmethod
    def _one(setting, value):
        inner = setting.model_unit
        converted = units.convert(float(value), setting.unit, inner)
        if setting.unit in ("", "voxels", "steps"):
            return Amount(converted)
        same = converted == value
        return Amount(converted, units.shown(setting.unit) if same else units.text(value, setting.unit))  # fmt: skip

    def shown(self, name):
        return self._shown[name]

    def arguments(self, target):
        """Keyword arguments of one target: the settings that are in use, without advanced ones left at the default."""
        defaults = signatures.parameters(self._step.targets[target])
        plain, nested, changed = {}, {}, set()
        for setting in self._step.settings:
            if not setting.active(self._shown):
                continue
            for arg in setting.args:
                name, argument, key = split(arg)
                if name != target:
                    continue
                value = self._amount(setting)
                given = defaults.get(argument)
                if key is None:
                    if not (setting.advanced and _equal(value, given)):
                        plain[argument] = value
                else:
                    nested.setdefault(argument, {})[key] = value
                    if not (setting.advanced and isinstance(given, dict) and _equal(value, given.get(key))):  # fmt: skip
                        changed.add(argument)
        plain.update({k: v for k, v in nested.items() if k in changed})
        order = list(defaults)
        return dict(sorted(plain.items(), key=lambda item: order.index(item[0])))


def _equal(a, b):
    if type(a) is bool or type(b) is bool or isinstance(a, str) or isinstance(b, str):
        return a is b or (type(a) is type(b) and a == b)
    try:
        return a == b or abs(a - b) <= 1e-12 * max(abs(a), abs(b))
    except TypeError:
        return a == b


STEPS = {}


def register(step):
    if step.kind in STEPS:
        raise ValueError(f"two steps are called '{step.kind}'")
    if step.group not in GROUPS:
        raise ValueError(f"unknown group '{step.group}'")
    STEPS[step.kind] = step
    return step


def makers(field_name):
    """Kinds of steps that make a field and do not start a new material."""
    out = []
    for step in STEPS.values():
        if step.starts:
            continue
        try:
            made = [f.name for f in step.makes(step.defaults())]
        except (KeyError, OSError):
            continue
        if field_name in made:
            out.append(step.kind)
    return out


# Public names of materialite that no step offers yet, and why.
LEFT_OUT = {
    # Material
    "Material.apply": "takes a Python function",
    "Material.pipe": "takes a Python function",
    "Material.run": "every model step uses it",
    "Material.copy": "a recipe never changes an earlier result",
    "Material.create_fields": "takes arrays; steps use it",
    "Material.update_regional_field": "takes tables",
    "Material.extract": "steps use it",
    "Material.extract_regional_field": "steps use it",
    "Material.get_fields": "the 3D view and the numbers show the fields",
    "Material.get_region_indices": "gives lists for further programming",
    "Material.get_region_volume_fractions": "not yet: would be a table of results",
    "Material.region_centroids": "not yet: gives one vector per region",
    "Material.sample_from": "not yet: needs a second material, and a recipe has one",
    "Material.chop_by_point_count": "Crop does the same",
    "Material.crop": "Crop does the same, counted in voxels",
    "Material.plot": "replaced by the 3D view",
    "Material.export_to_vtk": "replaced by Save for ParaView, which keeps the voxel size",
    "Material.from_image": "not yet: needs a picture reader and a preview",
    # building blocks
    "Feature": "abstract",
    "Superellipsoid": "not yet: sphere and box are there",
    "Scalar": "building block of the models",
    "Vector": "building block of the models",
    "Order2Tensor": "building block of the models",
    "Order2SymmetricTensor": "building block of the models",
    "Order4SymmetricTensor": "building block of the models",
    "read_from_json": "for tensors; recipes have their own file",
    "write_to_json": "for tensors; recipes have their own file",
    "get_ipf_colors": "the 3D view uses it",
    "get_ipf": "not yet: a pole figure would be a new kind of picture",
    "import_vgstudio": "not yet: the file does not say its size, so it needs a form of its own",
    "Crop": "the step Crop calls Material.crop_by_id",
    "compare_materials": "the interface compares runs itself",
    "reroll": "every step has a seed",
    # parts for programming
    "hot_swap.Rule": "for writing your own",
    "hot_swap.State": "for writing your own",
    "hot_swap.Step": "for writing your own",
    "hot_swap.KeyholePores": "not yet: pores in the melt pools",
    "hot_swap.MaterialState": "not yet: the numbers of a field that Hot Swap can write",
    "hot_swap.TemperatureForStress": "not yet: the stress that a laser leaves",
    "hot_swap.UniformTemperature": "not yet: a heat treatment",
    # models
    "models.Model": "abstract",
    "models.FieldTemperature": "not yet: needs a recorded history",
    "models.Metal": "the steps have a setting for each property",
    "models.Beam": "the steps have a setting for each property",
    "models.FrontMorphology": "not yet: where the front is planar",
    "models.Nested": "not yet",
    "models.SolidificationConditions": "Hot Swap works these out itself",
    "models.StepErrorControl": "a setting of the solver, not yet offered",
    "models.Crop": "the step Crop calls Material.crop_by_id",
    "models.TemperatureHistory": "not yet: thermal strain needs a temperature for every voxel and time",
    "models.Multiphase": "used for pores; not yet for several metals",
    "models.Domain": "internal to the convolution models",
    "models.Field": "internal to the convolution models",
    "models.Build": "internal to LaserBeam",
    "models.Layer": "internal to LaserBeam",
    "models.AutoLayer": "internal to LaserBeam",
    "models.LaserScan": "internal to LaserBeam",
    "models.Transition": "internal to LaserBeam",
}

def _load():
    from .steps import change, make, melting, part, process, properties  # noqa: F401


_load()
