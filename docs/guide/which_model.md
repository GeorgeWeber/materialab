# Which model do I use?

This page is about going from a laser to grains. If you have not run anything yet, start
with [Getting started](getting_started.md), or with [Shop Floor](shop_floor.md), which runs
most of these models from the browser without code.

## Two ways in

| You have | Start with | You get |
|---|---|---|
| A few laser tracks on a small block | [Hot Swap](#hot-swap) | The grains, and how each point froze |
| A whole part and its scan path | [Core Sample](#core-sample) | How each place in the part froze, and from there estimates or maps of the grains |

Both take the same two descriptions, one of the metal and one of the laser beam:

```python
import numpy as np

from materialite import Material, load_sheet
from materialite.hot_swap import (
    Beam,
    FiniteDifferenceTemperature,
    HotSwap,
    LaserPath,
    RodgersSolidification,
)

in718 = load_sheet("IN718")
metal = in718.metal(at=1350)  # one value for each property: here those at 1350 K
beam = Beam(absorptivity=0.4, radius=40e-6)  # assumed: calibrate them for your machine
```

**A few tracks.** Make a block with grains, choose where the temperature comes from and how the
grains solidify, and run it:

```python
block = Material(dimensions=[60, 40, 20], spacing=[5e-6, 5e-6, 5e-6])
block = block.create_voronoi(400, "grain", rng=np.random.default_rng(1))
block = block.assign_random_orientations("grain", rng=np.random.default_rng(2))
path = LaserPath.single_line_scan(
    start=[6e-5, 1e-4, 95e-6], end=[2.4e-4, 1e-4, 95e-6], velocity=1.0, power=150.0
)

heat = FiniteDifferenceTemperature(path, 5e-6, metal=metal, beam=beam, cooling_time=5e-4)
grains = RodgersSolidification(in718.law("dendrite_growth_speed"))
block = block.run(HotSwap(heat, solidification=grains, record_conditions=True))
```

You get a warning here that says where the growth law of the sheet ends. You can also
[work one out](#growth-law-from-composition) from a composition.

**A whole part.** Read or make its shape, fill its layers with laser lines, and map it:

```python
from materialite.core_sample import ThermalMap, scan_layers

part = Material(dimensions=[20, 12, 4], spacing=[50e-6, 50e-6, 40e-6])
path = scan_layers(part, power=250.0, speed=1.0, hatch_spacing=100e-6)
part = part.run(ThermalMap(path, metal=metal, beam=Beam(absorptivity=0.4, radius=80e-6)))
```

[Getting started](getting_started.md) and [the Core Sample page](core_sample.md) go through
these step by step.

## What is behind them

The models form a chain. Each step reads what the one before it left in the `Material`:

```mermaid
flowchart LR
    A[Alloy data<br>property sheet, growth law] --> B[Temperature<br>a laser source]
    B --> C[How each point froze<br>SolidificationConditions]
    C --> D[Grains<br>SolidificationModel]
    D --> E[Numbers<br>materialite.structure]
    C --> F[Kind of front<br>FrontMorphology]
```

**Hot Swap** runs temperature, grains and coarsening together, in place of the middle of
this chain. **Core Sample** gives the freezing conditions for a whole part, where the
others work on a small block. It can also learn what the grains are like all over the part,
from a few small boxes in which they are simulated.

## Start from your question

| I want to know | Use |
|---|---|
| How fast and in how steep a gradient the metal froze under a few tracks | `SolidificationConditions` with a temperature source |
| The grains after one track | `SolidificationModel` |
| The grains after overlapping tracks | `HotSwap` with `AutomatonSolidification` |
| The grains after a layer of powder melts onto the metal | `HotSwap` with a solidification part and `melt_powder=True`. Points with a `solid` of 0 are powder |
| Where powder is left unmelted between tracks and layers, together with the grains | The same with `record_material_state=True` |
| What pores of a deep keyhole do to the grains | `HotSwap` with `KeyholePores` |
| How much the answer depends on the model | `HotSwap`, with one part exchanged at a time |
| Whether grains grow further in the hot solid | `HotSwap` with `PottsCoarsening` |
| How deep the melt pool is when the laser makes a keyhole | [The keyhole option](deep_end.md) of `FiniteDifferenceTemperature`, `ThermalMap` and the convolution models |
| Which places in a part freeze differently | Core Sample: `ThermalMap` |
| Where a part may have columnar or equiaxed grains, and how fine the dendrites are | Core Sample's grain estimates: `GrainEstimates` |
| Width, shape and texture of the grains all over a part | Core Sample's [grain boxes and maps](grain_maps.md): `simulate_heat`, `measure_grains` and `GrainMaps` |
| What a flat-top, ring-shaped or measured beam changes | [`BeamShape`](#beam-shapes) with `FiniteDifferenceTemperature` or `ThermalMap` |
| Where the front may not be dendritic | `FrontMorphology` |
| How grains coarsen in a furnace, over a time and a temperature | `HotSwap` with `UniformTemperature` and `PottsCoarsening` |
| How a grain structure coarsens in general | [`GrainCoarseningModel`](#graincoarseningmodel) |
| How fast dendrites grow in my alloy | `growth_law` in `materialite.alloy` |
| Where a material property came from | The [property sheet](#property-sheets): `load_sheet` |
| Grain size, shape and texture as numbers | `materialite.structure` |
| Stress and strain in the grains I have | `SmallStrainFFT`, see its [demos](../_sources/demos) |
| The stress that the laser leaves | [Hot Swap first, then the stress](#from-hot-swap-to-stress) |
| New grains and less stress in a furnace, after the print | [`HeatTreatment`](#from-the-print-to-a-furnace) |

## The pieces

`help(...)` on the names in this section gives their settings and, for the models, the details
of where they apply. Most have a short example too.

What you get depends on the values you give the models. Several of them, such as the
absorptivity, the growth law and the coarsening constants, have to be calibrated for your
alloy and your machine. Check the results against your own measurements.

### Property sheets

`from materialite import load_sheet`

A table of properties for one alloy in which every value says how it was obtained:
measured, from a handbook, calculated or assumed. Most name a source, and some a valid
range. `print(sheet.report())` lists what your run used. Alloy 718 comes with the package,
and you can load a sheet of your own. `sheet.metal(at=1350)` gives what the heat sources need as
one `Metal`.

*What to know.* The three constants for grain coarsening of 718 are marked as assumed.
Calibrate them if coarsening matters for you.

### Growth law from composition

`from materialite.alloy import ALLOYS, growth_law`

Works out how fast a dendrite tip grows at a given undercooling from the composition of
the alloy, and hands the result to `SolidificationModel` or Hot Swap.

*What to know.* It is for dilute alloys with straight liquidus and solidus lines. Two example
alloys are included, and 718 is not one of them: Ni-5Nb stands in for it. The law ends at
a top speed, about 0.26 m/s for Ni-5Nb with the default settings. Points that need more get
that speed and a warning. The top speed depends on two values that you can change: the
solute drag, which is the setting `drag` of `growth_law`, and the trapping speed, which is a
property of each `Solute` of the alloy (`trapping_speed`).

### SolidificationConditions

`from materialite.models import SolidificationConditions`

Watches a temperature source and records for each point when it froze, how fast it cooled,
the thermal gradient and the speed of the front. It makes no grains, but it is the input
of the models that do.

*What to know.* Choose a spacing that makes the melt pool several points wide. Let the track
run on past the block, so that the last melt freezes too and gets its record.

### SolidificationModel

`from materialite.models import SolidificationModel`

A cellular automaton. Grains at the edge of the melt grow back into it along their <100>
directions, and well-aligned grains outgrow the others. New grains can nucleate in the
melt if you give a `site_density`.

*What to know.* It models the last time that each point froze. For tracks that overlap, call it
after each track or use Hot Swap. Keep the same grid spacing in runs that you want to
compare, because the boundaries depend on it. A warning tells you when the grid is coarser
than the distance by which one grain leads another, which is usual in laser melting.

`sharing_distance` is an optional length in meters, and it is off by default. A grain whose
tips trail its neighbor's by no more than this length still counts as level with it, so
well-aligned grains take over more slowly. It is a calibration parameter with no recommended
value. Fit it to measured grain maps of your alloy and process, at the grid spacing you will
use, and check it on maps that you did not fit.

Compare runs with several tracks by averages, not point by point: tiny differences in the
temperatures, as between two machines, can move single points to another grain.

### Hot Swap

`from materialite.hot_swap import HotSwap`

One simulation with exchangeable parts:

| Part | Choices |
|---|---|
| Temperature | any source in the [table below](#temperature-sources), or your own |
| Solidification | `RodgersSolidification`, or `AutomatonSolidification`, which is `SolidificationModel` as a part |
| Coarsening | `PottsCoarsening`, or none |

Exchange one part and keep the rest to see what that part does to the answer. It runs on
a CPU, or on a GPU with `device="gpu"`. `AutomatonSolidification` does its work on the CPU,
unless its `SolidificationModel` has `device="gpu"` too. With `record_conditions=True` you also get
how each point froze, in the fields of `SolidificationConditions`.

With `record_material_state=True` the field `material_state` says what each point is made of.
Its numbers are those of `MaterialState`:

| Number | Name | What it is |
|---|---|---|
| 0 | `POWDER_LAYER` | Powder as it was spread |
| 1 | `UNMELTED_POWDER` | Powder below metal that has melted: lack of fusion |
| 2 | `KEYHOLE_PORE` | A pore that a keyhole left, only with `keyhole_pores=KeyholePores(...)` |
| 3 | `BASE` | Metal that has not melted |
| 4 | `MELTED` | Metal that has melted |

`KeyholePores` places pores at random along the laser path. Its default numbers are for
stainless steel 316L, so fit them to tracks of your alloy.

*What to know.* No grains grow in from outside of the block, so keep the melt away from its
sides. Powder turns into metal only with `melt_powder=True`. The Rodgers rule
has a `smoothing` setting, which decides how smooth the boundaries are.

#### From Hot Swap to stress

`from materialite.hot_swap import TemperatureForStress`

Metal that freezes wants to shrink, the cold metal around it holds it, and stress is left
behind. Run Hot Swap first. Then give the same heat to the stress solver, on the block that
Hot Swap returned. Here a track melts a layer of powder onto a plate:

```python
from materialite import Order2SymmetricTensor
from materialite.hot_swap import TemperatureForStress
from materialite.models import Coupled, RecordedTemperature
from materialite.models.small_strain_fft import (
    IsotropicElasticPlastic,
    LoadSchedule,
    Meltable,
    SmallStrainFFT,
    voce,
)

plate = Material(dimensions=[10, 16, 10], spacing=[20e-6, 20e-6, 20e-6])
plate = plate.create_voronoi(60, "grain", rng=np.random.default_rng(1))
plate = plate.assign_random_orientations("grain", rng=np.random.default_rng(2))
plate = plate.create_fields({"solid": 1.0 * (plate.extract("z") < 130e-6)})  # 0 is powder

path = LaserPath.single_line_scan(
    start=[-4e-5, 16e-5, 16e-5], end=[24e-5, 16e-5, 16e-5], velocity=1.0, power=150.0
)
heat = FiniteDifferenceTemperature(path, 2e-5, metal=metal, beam=beam, cooling_time=5e-3)
printed = plate.run(HotSwap(heat, solidification=grains, melt_powder=True))

no_load = Order2SymmetricTensor.zero()
held_in_plane = LoadSchedule.from_constant_rates(
    no_load, no_load, np.array([0, 0, 1, 1, 1, 0])
)
# Round numbers, in MPa. Each can also be a function of the temperature
model = IsotropicElasticPlastic(
    modulus=200e3,
    shear_modulus=77e3,
    yield_stress=lambda T: np.interp(T, [300, 1000, 1500], [600, 500, 50]),
    hardening_function=voce,
    hardening_properties={"tau_1": 100.0, "theta_0": 5000.0, "theta_1": 1000.0},
    thermal_expansion_coefficients=Order2SymmetricTensor([1.5e-5] * 3 + [0, 0, 0]),
)
stressed = printed.run(
    Coupled(
        [
            RecordedTemperature(TemperatureForStress(heat, before=plate, largest_change=50)),
            SmallStrainFFT(
                held_in_plane,
                constitutive_model=Meltable(model, metal.solidus_temperature),
            ),
        ],
        end_time=path.end_times[-1] + 5e-3,
        initial_time_increment=2e-5,
        max_time_increment=2e-4,
    ),
    remember=True,
    output_variables=["stored_energy"],
)
melted = np.isfinite(stressed.extract("capture_time"))
along_x = stressed.extract("stress").components[melted, 0].mean()
print(f"along the track: {along_x / 1000:.1f} GPa")
hottest = stressed.extract("temperature").components.max()
print(f"hottest point at the end: {hottest:.0f} K")
```

```text
along the track: 0.6 GPa
hottest point at the end: 335 K
```

`RecordedTemperature` plays the heat to the solver, and `Meltable` makes metal that freezes new
and free of stress. `TemperatureForStress` adds what Hot Swap knows: what the laser melts out
of powder or a later layer carries nothing until then. It needs the block from `before` the
run for that. Metal of a later layer that never melts is there from the start. With
`largest_change` the solver skips times at which no point has changed by more than that many
kelvin, which saves steps while the metal cools.

For the stress that is left in cold metal, look at the last temperature, as above. If it is
still too warm, raise `cooling_time` and `end_time` together. A slower or stronger laser needs
longer.

`held_in_plane` holds the block at its own sides, so the stress across the track depends on how
wide the block is. Make it as wide as the plate that you mean. If the plate is free to shrink
across the track, write `np.array([0, 1, 1, 1, 1, 0])`, which leaves no mean stress that way.

*What to know.* The stress run has the final grains from its start. It takes much longer than
the heat and the grains, so begin with a small block. For crystals, take `ElasticViscoplastic`
as the model, as in the [demo on melting](../_sources/demos/melting.ipynb). Put several tracks
or layers in one `LaserPath`, and run both once. To add a track later, let the block cool down
first, and run the stress with `remember=True`.

#### From the print to a furnace

`from materialite.hot_swap import HeatTreatment`

Dislocations store energy in printed metal. In a furnace some of it goes as the metal recovers,
new grains start where there is enough of it, and boundaries move. `HeatTreatment` takes the block
through a temperature cycle with all of these in turn. Give it the model of the metal, and the
stress of the print relaxes too. Here is the block from above, which remembers its stress:

```python
from materialite.hot_swap import HeatTreatment, UniformTemperature

furnace = UniformTemperature([0, 1800, 5400, 7200], [300, 1420, 1420, 300])  # s and K
treated = stressed.run(
    HeatTreatment(
        furnace,
        # Round numbers, chosen for this example. Measure or fit them for your metal
        boundary_mobility=lambda T: 1e-7 * np.exp(-280e3 / 8.314 * (1 / T - 1 / 1420)),
        boundary_energy=0.8e-6,  # MPa m, which is 0.8 J/m^2
        subgrain_radius=0.5e-6,
        sites_per_area=2e8,
        printed_energy=0.1,  # MPa, in metal that melted
        constitutive_model=model,
    )
)
history = treated.state["heat_treatment"]
print(f"stress left: {history['stress'][-1] / history['stress'][0]:.0%}")
```

```text
stress left: 38%
```

`history` has the values after each step, so you can plot them over `history["time"]`. The
field `is_recrystallized` marks the new grains. Without a stress run, leave
`constitutive_model` out and run it on the block that Hot Swap returned.

*What to know.* The cells of dislocations that freezing leaves are not simulated, so you give
their energy as `printed_energy`. The mobility, the number of sites and the size of the subgrains
need calibration for your alloy as well. New grains appear once they are 2.5 points in radius,
so they need a finer spacing than the block above. The share of new grains depends on the spacing,
because old boundaries and new grains compete for the stored energy. Run a second spacing before
you use it, and fit `sites_per_area` at the spacing that you will use. Particles that hold
boundaries back are left out. For grain growth alone, `HotSwap` with `UniformTemperature` and
`PottsCoarsening` needs fewer numbers.

### Core Sample

`from materialite.core_sample import ThermalMap, read_shape, scan_layers`

Takes the shape of a part, for example from an STL file, and the laser path over all of
its layers. It gives each point its gradient, front speed, preheat and the number of times
it was liquid (`melt_count`, which counts the first melting too).
Use it to find the places in a part that differ, such as a thin wall and a solid block.
[This example](core_sample.md) compares the two.

*What to know.* `ThermalMap` makes no grains, and it has no latent heat and no melt flow. For
a keyhole, turn on [the option for it](#keyholes). It works best for comparing places within a part.
Blocks and walls are the easiest case. For metal that hangs over loose powder, use a finer
spacing.
`help(ThermalMap)` says how it was checked against a finer simulation.

#### Grain estimates

`from materialite.core_sample import GrainEstimates, get_likely_texture`

`GrainEstimates` puts the map into formulas and quickly gives an estimate for each point:
columnar or equiaxed grains, the spacing of the dendrites and, if you give the coarsening
constants, how far the grains coarsen. `get_likely_texture` finds the cube axes that best fit
the growth directions of many points. Neither gives the width of the grains.

*What to know.* Whether new grains form depends on the number of places where they can start.
That needs calibration for your alloy and process, so you have to give it, and
`GrainEstimates.vary` shows the answer for a range of values. The spacings come from published
formulas for slow growth. Use them to compare places in a part, or calibrate them with a
spacing that you measured. `help(GrainEstimates)` has the formulas and their sources.

#### Grain boxes and maps

`from materialite.core_sample import pick_spots, simulate_heat, measure_grains, GrainMaps`

`simulate_heat` follows the heat in small boxes at a few spots of the part, and
`measure_grains` grows the grains in them with `SolidificationModel`. `GrainMaps` learns from
these boxes how wide, how long and how textured the grains are at every other point.
[This example](grain_maps.md) goes through the steps.

*What to know.* The width of the grains depends mostly on the site density, the number of
places where new grains can start. It has to be calibrated: `GrainMaps.find_site_density`
finds the one that fits a grain width that you measured. The maps are for conditions like
those in the boxes, and the field `is_like_boxes` marks where that is so. Growing the grains
in several boxes takes minutes to an hour.

### Keyholes

`Beam(column_share=...)` for `FiniteDifferenceTemperature` and `ThermalMap`, and
`column_share=...` in the convolution models

Sends part of the heat of the laser down a column, as a keyhole does. It is off unless you
set it. The first two warn when the laser would make a keyhole and it is off. [This
example](deep_end.md) runs one track with and without it.

*What to know.* It needs two numbers, the absorptivity and the share. Fit both to your own melt
pools, and use them only where the laser makes a keyhole: without one, metal absorbs less.
There is a warning when it makes none.

### FrontMorphology

`from materialite.models import FrontMorphology`

Labels each melted point by whether its front speed is in the range in which dendrites
grow. It changes nothing in the grains. It tells you where the growth law of the grain
models does not hold.

*What to know.* You choose the speeds that separate the kinds of front.
`help(FrontMorphology)` gives them for Ni-5Nb. Read the shares for fast fronts as upper ends:
latent heat, which most of the sources leave out, slows the front.

### GrainCoarseningModel

`from materialite.models import GrainCoarseningModel`

Coarsening of the solid by the Potts method, without a laser. A temperature can act through
`temperature_mobility_relationship`. See its [demo](../_sources/demos/grain_coarsening.ipynb).

*What to know.* It counts attempts to change a point, not seconds. `in_groups=True` is much faster
on large grids, and `device="gpu"` with it faster still.

### Grain and texture numbers

`from materialite.structure import describe_grains, mean_intercepts, fiber_fraction`

Grain size and shape, line intercepts, pole figures, texture strength and boundary angles,
as a metallographer would report them.

*What to know.* It does not fit an orientation distribution function and does not pick out
twins.

## Temperature sources

All of these work with Hot Swap. They work with `SolidificationConditions` too,
which finds the conditions on the CPU even when the source runs on a GPU.

| Source | Good for | Leaves out |
|---|---|---|
| `RosenthalTemperature` | Quick first look at one track | Beam size, latent heat, cooling after a scan, heat from earlier tracks |
| `FiniteDifferenceTemperature` | Several tracks, a beam with a size and a [shape](#beam-shapes), latent heat, a [keyhole](deep_end.md) | Properties that change with temperature, heat lost from the surface |
| `ConvolutionTemperature` | The same physics as the convolution models | Heat that leaves through the bottom of its window, which reflects it |
| `DirectionalTemperature` | Testing a growth rule against theory: a fixed gradient at a fixed speed | The laser |
| `UniformTemperature` | A heat treatment: the same temperature everywhere, that changes over time. Also for [`HeatTreatment`](#from-the-print-to-a-furnace) | Differences within the block |
| `FieldTemperature` | A temperature history from another program | |

The first two take `metal=` and `beam=`, and so does `ConvolutionTemperature.from_path`. `Metal`
and `Beam` are described once and work for all of them, with the same units:

```python
from materialite.hot_swap import ConvolutionTemperature, Metal

my_alloy = Metal(
    conductivity=26.0,  # W/(m K)
    volumetric_specific_heat=8000.0 * 650.0,  # density times specific heat, in J/(m^3 K)
    liquidus_temperature=1650.0,  # K
    solidus_temperature=1580.0,
    heat_of_fusion=0,  # J/m^3. 0 leaves latent heat out
)
heat = ConvolutionTemperature.from_path(path, 5e-6, my_alloy, beam, cooling_time=5e-4)
```

Each source uses what it has a use for. `RosenthalTemperature` leaves out the latent heat and the
radius of the beam. The other two need a `heat_of_fusion`, and stop if the `Metal` has none.

You can also make a `ConvolutionTemperature` from a convolution model and its `LaserBeam`. Then
give the model a deeper window (`z_range`) for long runs. The run ends with the path of the
`LaserBeam`, so that path needs a wait at its end with the laser off, in which the metal can
freeze.

All of them can be imported from `materialite.hot_swap`.

### Beam shapes

The laser is a round Gaussian by default. `FiniteDifferenceTemperature` and Core Sample's
`ThermalMap` also take a beam with a `shape` in place of a `radius`:

```python
from materialite.hot_swap import BeamShape

flat = BeamShape.flat_top(50e-6)
ring = BeamShape.ring(inner_radius=30e-6, outer_radius=50e-6)
ellipse = BeamShape.elliptical(radius_x=60e-6, radius_y=30e-6, angle=45)
beam = Beam(absorptivity=0.4, shape=ring)
```

`BeamShape.from_file("beam.csv", pixel_size=2e-6)` takes a measured beam, from a table or a
gray picture. Crop the picture to about 2.5 radii around the beam, and subtract what the
camera shows without the beam with `background`.

`RosenthalTemperature` has a laser without a size, so it cannot have a shape. The beams of
the convolution models are Gaussian.

## All-in-one laser models

These do heat and grains in one, or the heat alone. The best way in is their demos.

| Model | What it does | How it differs |
|---|---|---|
| `RosenthalSolidificationModel` | Laser, solidification and coarsening in one call, on a CPU. See its [demo](../_sources/demos/rosenthal_solidification_demo.ipynb) | Needs only grain numbers, not orientations, so it shows grain shapes and not how texture forms. Set its coarsening constants for your alloy. It shortens depths by its `z_scale_factor` (0.6), so its melt pool differs from that of `RosenthalTemperature` |
| `ConvolutionModel`, `ConvolutionGPUModel` | The temperature alone, with latent heat if you give `enthalpy_props`. See the [demo](../_sources/demos/convolution.ipynb) | Hot Swap can use them as a source |
| `ConvolutionMicrostructureGPUModel` | Laser and grains in one call. See its [demo](../_sources/demos/convolution_microstructure.ipynb) | Needs an NVIDIA GPU and CuPy |

`RosenthalSolidificationModel` is in `materialite.models`. Each
convolution model has a file of its own, with the `LaserBeam` that belongs to it:

```python
from materialite.models.convolution_model import ConvolutionModel, LaserBeam
```

The other two are in `materialite.models.convolution_gpu_model` and
`materialite.models.convolution_microstructure_model`. Importing those needs CuPy.

## What is not included

- No melt flow and no vapor. So the metal right under the laser can get hotter than its boiling
  point. Work out [the keyhole number](deep_end.md#1-ask-whether-there-is-a-keyhole) then. Where
  the laser makes a keyhole, turn on [the option for it](deep_end.md).
- The grains do not change the temperature.
