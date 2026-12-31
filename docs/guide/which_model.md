# Which model do I use?

This page is about going from a laser to grains. If you have not run anything yet, start
with [Getting started](getting_started.md), or with [Shop Floor](shop_floor.md), which runs
most of these models from the browser without code.

The models form a chain. Each step reads what the one before it left in the `Material`:

```mermaid
flowchart LR
    A[Alloy data<br>Heat Sheet, growth law] --> B[Temperature<br>a laser source]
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
| How much the answer depends on the model | `HotSwap`, with one part exchanged at a time |
| Whether grains grow further in the hot solid | `HotSwap` with `PottsCoarsening` |
| How deep the melt pool is when the laser makes a keyhole | [Deep End](deep_end.md), an option of `FiniteDifferenceTemperature`, `ThermalMap` and the convolution models |
| Which places in a part freeze differently | Core Sample: `ThermalMap` |
| Where a part may have columnar or equiaxed grains, and how fine the dendrites are | Core Sample's grain estimates: `GrainEstimates` |
| Width, shape and texture of the grains all over a part | Core Sample's [grain boxes and maps](grain_maps.md): `simulate_heat`, `measure_grains` and `GrainMaps` |
| What a flat-top, ring-shaped or measured beam changes | [`BeamShape`](#beam-shapes) with `FiniteDifferenceTemperature` or `ThermalMap` |
| Where the front may not be dendritic | `FrontMorphology` |
| How a grain structure coarsens in the solid, without a laser | `GrainCoarseningModel` |
| How fast dendrites grow in my alloy | `growth_law` in `materialite.alloy` |
| Where a material property came from | Heat Sheet: `load_sheet` |
| Grain size, shape and texture as numbers | `materialite.structure` |
| Stress and strain in the grains I have | `SmallStrainFFT`, see its [demos](../_sources/demos) |

## The named pieces

`help(...)` on the names in this section gives their settings and, for the models, the details
of where they apply. Most have a short example too.

What you get depends on the values you give the models. Several of them, such as the
absorptivity, the growth law and the coarsening constants, have to be calibrated for your
alloy and your machine. Check the results against your own measurements.

### Heat Sheet

`from materialite import load_sheet`

A table of properties for one alloy in which every value says how it was obtained:
measured, from a handbook, calculated or assumed. Most name a source, and some a valid
range. `print(sheet.report())` lists what your run used. Alloy 718 comes with the package,
and you can load a sheet of your own.

*What to know.* The three constants for grain coarsening of 718 are marked as assumed.
Calibrate them if coarsening matters for you.

### Growth law from composition, also called Tipster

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
unless its `SolidificationModel` has `device="gpu"` too.

*What to know.* No grains grow in from outside of the block, so keep the melt away from its
sides. Powder turns into metal only with `melt_powder=True`. The Rodgers rule
has a `smoothing` setting, which decides how smooth the boundaries are.

### Core Sample

`from materialite.core_sample import ThermalMap, read_shape, scan_layers`

Takes the shape of a part, for example from an STL file, and the laser path over all of
its layers. It gives each point its gradient, front speed, preheat and the number of times
it was liquid (`melt_count`, which counts the first melting too).
Use it to find the places in a part that differ, such as a thin wall and a solid block.
[This example](core_sample.md) compares the two.

*What to know.* `ThermalMap` makes no grains, and it has no latent heat and no melt flow. For
a keyhole, turn on [Deep End](#deep-end). It works best for comparing places within a part.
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

### Deep End

`column_share=...` in `FiniteDifferenceTemperature`, in `ThermalMap` and in the convolution
models

Sends part of the heat of the laser down a column, as a keyhole does. It is off unless you
set it. The first two warn when the laser would make a keyhole and it is off. [This
example](deep_end.md) compares it with a measured track.

*What to know.* It needs two numbers that you fit to measured melt pools: the absorptivity and
the share. We fitted 0.7 and 0.6 to single tracks with a keyhole on bare plates of alloy 718.
Fit them again for another alloy or for powder, and use them only where the laser makes a
keyhole: without one, metal absorbs less. There is a warning when it makes none.

### FrontMorphology

`from materialite.models import FrontMorphology`

Labels each melted point by whether its front speed is in the range in which dendrites
grow. It changes nothing in the grains. It tells you where the growth law of the grain
models does not hold.

*What to know.* You choose the speeds that separate the kinds of front.
`help(FrontMorphology)` gives them for Ni-5Nb. Read the shares for fast fronts as upper ends:
latent heat, which most of the sources leave out, slows the front.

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
| `FiniteDifferenceTemperature` | Several tracks, a beam with a size and a [shape](#beam-shapes), latent heat, a keyhole with [Deep End](deep_end.md) | Properties that change with temperature, heat lost from the surface |
| `ConvolutionTemperature` | The same physics as the convolution models | Heat that leaves through the bottom of its window, which reflects it |
| `DirectionalTemperature` | Testing a growth rule against theory: a fixed gradient at a fixed speed | The laser |
| `FieldTemperature` | A temperature history from another program | |

Give `ConvolutionTemperature` a deeper window (`z_range`) for long runs. Its run ends with the
laser path, so the path needs a wait at its end with the laser off, in which the metal can
freeze.

`RosenthalTemperature` and `FieldTemperature` are in `materialite.models`, the others in
`materialite.hot_swap`.

### Beam shapes

The laser is a round Gaussian by default. `FiniteDifferenceTemperature` and Core Sample's
`ThermalMap` also take a `beam_shape` in place of the `beam_radius`:

```python
from materialite.models import BeamShape

flat = BeamShape.flat_top(50e-6)
ring = BeamShape.ring(inner_radius=30e-6, outer_radius=50e-6)
ellipse = BeamShape.elliptical(radius_x=60e-6, radius_y=30e-6, angle=45)
```

`BeamShape.from_file("beam.csv", pixel_size=2e-6)` takes a measured beam, from a table or a
gray picture. Crop the picture to about 2.5 radii around the beam, and subtract what the
camera shows without the beam with `background`.

`RosenthalTemperature` has a laser without a size, so it cannot have a shape. The beams of
the convolution models are Gaussian.

## Models that do it all in one

These were in the package before the pieces above, and they still work. The best
way in is their demos.

| Model | What it does | How it differs |
|---|---|---|
| `RosenthalSolidificationModel` | Laser, solidification and coarsening in one call, on a CPU. See its [demo](../_sources/demos/rosenthal_solidification_demo.ipynb) | Needs only grain numbers, not orientations, so it shows grain shapes and not how texture forms. Set its coarsening constants for your alloy. It shortens depths by its `z_scale_factor` (0.6), so its melt pool differs from that of `RosenthalTemperature` |
| `ConvolutionModel`, `ConvolutionGPUModel` | The temperature alone, with latent heat if you give `enthalpy_props`. See the [demo](../_sources/demos/convolution.ipynb) | Hot Swap can use them as a source |
| `ConvolutionMicrostructureGPUModel` | Laser and grains in one call. See its [demo](../_sources/demos/convolution_microstructure.ipynb) | Needs an NVIDIA GPU and CuPy |
| `GrainCoarseningModel` | Coarsening of the solid, no laser. See its [demo](../_sources/demos/grain_coarsening.ipynb) | Counts attempts to change a point, not seconds. `in_groups=True` is much faster on large grids, and `use_gpu=True` with it faster still |

`RosenthalSolidificationModel` and `GrainCoarseningModel` are in `materialite.models`. Each
convolution model has a file of its own, with the `LaserBeam` that belongs to it:

```python
from materialite.models.convolution_model import ConvolutionModel, LaserBeam
```

The other two are in `materialite.models.convolution_gpu_model` and
`materialite.models.convolution_microstructure_model`. Importing those needs CuPy.

## What is not included

- No melt flow and no vapor. Where the laser makes a keyhole, turn on
  [Deep End](deep_end.md).
- The grains do not change the temperature.
