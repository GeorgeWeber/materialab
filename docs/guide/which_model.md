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
others work on a small block.

## Start from your question

| I want to know | Use |
|---|---|
| How fast and in how steep a gradient the metal froze under a few tracks | `SolidificationConditions` with a temperature source |
| The grains after one track | `SolidificationModel` |
| The grains after overlapping tracks | `HotSwap` with `AutomatonSolidification` |
| The grains after a layer of powder melts onto the metal | `SolidificationConditions` and `SolidificationModel`, run once for each track. Hot Swap never turns powder (`solid` = 0) into metal |
| How much the answer depends on the model | `HotSwap`, with one part exchanged at a time |
| Whether grains grow further in the hot solid | `HotSwap` with `PottsCoarsening` |
| How deep the melt pool is when the laser makes a keyhole | [Deep End](deep_end.md), an option of `FiniteDifferenceTemperature` and `ThermalMap` |
| Which places in a part freeze differently | Core Sample: `ThermalMap` |
| Where the front may not be dendritic | `FrontMorphology` |
| How a grain structure coarsens in the solid, without a laser | `GrainCoarseningModel` |
| How fast dendrites grow in my alloy | `growth_law` in `materialite.alloy` |
| Where a material property came from | Heat Sheet: `load_sheet` |
| Grain size, shape and texture as numbers | `materialite.structure` |
| Stress and strain in the grains I have | `SmallStrainFFT`, see its [demos](../_sources/demos) |

## The named pieces

`help(...)` on the names in this section gives their settings and, for the models, their
known limits. Most have a short example too.

### Heat Sheet

`from materialite import load_sheet`

A table of properties for one alloy in which every value says how it was obtained:
measured, from a handbook, calculated or assumed. Most name a source, and some a valid
range. `print(sheet.report())` lists what your run used. Alloy 718 comes with the package,
and you can load a sheet of your own.

*Limits.* A sheet shows where a number came from, not that it is right. The three constants
for grain coarsening of 718 are marked as assumed, and two of them, `coarsening_K_0` and
`coarsening_K_MC`, have no known source.

### Growth law from composition, also called Tipster

`from materialite.alloy import ALLOYS, growth_law`

Works out how fast a dendrite tip grows at a given undercooling from the composition of
the alloy, and hands the result to `SolidificationModel` or Hot Swap.

*Limits.* It is for dilute alloys with straight liquidus and solidus lines. Two example
alloys are included, and 718 is not one of them: Ni-5Nb stands in for it. The law ends at
a top speed. Points that need more get that speed and a warning. For Ni-5Nb the top speed is
about 0.26 m/s, but that rests on two choices: solute drag in full, and the highest of three
published trapping speeds for Nb. The other two give 0.18 and 0.15 m/s.

### SolidificationConditions

`from materialite.models import SolidificationConditions`

Watches a temperature source and records for each point when it froze, how fast it cooled,
the thermal gradient and the speed of the front. It makes no grains, but it is the input
of the models that do.

*Limits.* It is only as good as the temperatures it is given. The melt pool should be
several points wide, and a track must run on past the block, or the last melt has no
record of how it froze.

### SolidificationModel

`from materialite.models import SolidificationModel`

A cellular automaton. Grains at the edge of the melt grow back into it along their <100>
directions, and well-aligned grains outgrow the others. New grains can nucleate in the
melt if you give a `site_density`.

*Limits.* It models only the last time that a point froze. Called once for several tracks
that overlap, it skips what the earlier tracks did to the grains, so call it after each
track or use Hot Swap. Boundaries depend on the grid when it is coarser than the
distance by which one grain leads another, which is the usual case in laser melting. The
growth does not change the temperature.

*Comparing two runs.* Last-digit differences in the temperatures, as between two machines,
moved no point in the cases tried (up to 1 part in 10^13). From about 1 part in 10^12, runs
with several tracks can change, by up to 5 to 6 % of the melted points in the cases tried.
Compare such runs by averages, not point by point.

### Hot Swap

`from materialite.hot_swap import HotSwap`

One simulation with exchangeable parts:

| Part | Choices |
|---|---|
| Temperature | any source in the [table below](#temperature-sources), or your own |
| Solidification | `RodgersSolidification`, or `AutomatonSolidification`, which is `SolidificationModel` as a part |
| Coarsening | `PottsCoarsening`, or none |

Exchange one part and keep the rest to see what that part does to the answer. It runs on
a CPU, or on a GPU with `device="gpu"`. `AutomatonSolidification` always does its work on
the CPU.

*Limits.* No grains grow in from outside of the block, so keep the melt away from its
sides. Powder does not turn into metal: use `SolidificationModel` for that. The Rodgers
rule leaves some stray single points, and it was checked against a related paper and an
existing model, not against the original paper.

### Core Sample

`from materialite.core_sample import ThermalMap, read_shape, scan_layers`

Takes the shape of a part, for example from an STL file, and the laser path over all of
its layers. It gives each point its gradient, front speed, preheat and the number of times
it was liquid (`melt_count`, which counts the first melting too).
Use it to find the places in a part that differ, such as a thin wall and a solid block.
[This example](core_sample.md) compares the two.

*Limits.* It makes no grains. It has no latent heat and no melt flow, and no keyhole unless
you turn on [Deep End](#deep-end). Only single tracks have been compared with measurements,
not a part. Compare places within a part, and do not rely on the value at one of them.
Against a finer simulation of the same heat flow:

- Over loose powder it is too hot, by 10 to 55 K at the median, depending on the case. In
  blocks and walls the difference is 5 to 6 K.
- The melt count agrees at 99 % of the points of blocks and walls and at 93 % or more in
  parts with overhangs, but at only 64 % for AlSi10Mg.
- Preheat is off by more than 50 K at up to 6 % of the points, and at up to 15 % for
  AlSi10Mg.

`help(ThermalMap)` has the full table.

### Deep End

`column_share=...` in `FiniteDifferenceTemperature` and in `ThermalMap`

Sends part of the heat of the laser down a column, as a keyhole does. It is off unless you
set it, and both sources warn when the laser would make a keyhole. [This
example](deep_end.md) compares it with a measured track.

*Limits.* It needs two numbers that have to be fitted to measured melt pools. The ones we
have, an absorptivity of 0.7 and a share of 0.6, are for keyholes on bare plates of alloy
718. There the mean error in depth is 9 %, on the tracks of the fit. Where the laser makes no
keyhole they give a pool about twice as deep as measured, as on tracks of alloy 625.

### FrontMorphology

`from materialite.models import FrontMorphology`

Labels each melted point by whether its front speed is in the range in which dendrites
grow. It changes nothing in the grains. It tells you where the growth law of the grain
models does not hold.

*Limits.* The shares it gives for fast fronts are upper ends, because the temperature
sources without latent heat make the front too fast there.

### Grain and texture numbers

`from materialite.structure import describe_grains, mean_intercepts, fiber_fraction`

Grain size and shape, line intercepts, pole figures, texture strength and boundary angles,
as a metallographer would report them.

*Limits.* It does not fit an orientation distribution function and does not pick out twins.

## Temperature sources

All of these work with Hot Swap. They work with `SolidificationConditions` too,
which finds the conditions on the CPU even when the source runs on a GPU.

| Source | Good for | Leaves out |
|---|---|---|
| `RosenthalTemperature` | Quick first look at one track | Beam size, latent heat, cooling after a scan, heat from earlier tracks |
| `FiniteDifferenceTemperature` | Several tracks, a beam with a size, latent heat, a keyhole with [Deep End](deep_end.md) | Properties that change with temperature, heat lost from the surface |
| `ConvolutionTemperature` | The same physics as the convolution models | Heat that leaves downward: the bottom of its window (`z_range`) reflects heat, so long runs get too warm |
| `DirectionalTemperature` | Testing a growth rule against theory: a fixed gradient at a fixed speed | The laser |
| `FieldTemperature` | A temperature history from another program | |

With `ConvolutionTemperature` the run ends with the laser path, so the path needs a wait at
its end with the laser off, in which the metal can freeze.

`RosenthalTemperature` and `FieldTemperature` are in `materialite.models`, the others in
`materialite.hot_swap`.

## Models that do it all in one

These were in the package before the pieces above, and they still work. Start from their
demos: `help(...)` says little on some of them, and nothing on `GrainCoarseningModel`.

| Model | What it does | How it differs |
|---|---|---|
| `RosenthalSolidificationModel` | Laser, solidification and coarsening in one call, on a CPU. See its [demo](../_sources/demos/rosenthal_solidification_demo.ipynb) | Needs only grain numbers, not orientations, so it shows grain shapes and not how texture forms. Its coarsening is nearly off at the default constants. It shortens depths by its `z_scale_factor` (0.6), so its melt pool differs from that of `RosenthalTemperature` |
| `ConvolutionModel`, `ConvolutionGPUModel` | The temperature alone, with latent heat if you give `enthalpy_props`. See the [demo](../_sources/demos/convolution.ipynb) | Hot Swap can use them as a source |
| `ConvolutionMicrostructureGPUModel` | Laser and grains in one call. See its [demo](../_sources/demos/convolution_microstructure.ipynb) | Needs an NVIDIA GPU and CuPy |
| `GrainCoarseningModel` | Coarsening of the solid, no laser. See its [demo](../_sources/demos/grain_coarsening.ipynb) | Counts attempts to change a point, not seconds |

`RosenthalSolidificationModel` and `GrainCoarseningModel` are in `materialite.models`. Each
convolution model has a file of its own, with the `LaserBeam` that belongs to it:

```python
from materialite.models.convolution_model import ConvolutionModel, LaserBeam
```

The other two are in `materialite.models.convolution_gpu_model` and
`materialite.models.convolution_microstructure_model`. Importing those needs CuPy.

## What none of them do

- No melt flow and no vapor. Where the laser makes a keyhole, the melt pool is too shallow
  unless you turn on [Deep End](deep_end.md).
- The grains do not change the temperature.
- They are checked against theory and against one another, and the melt pools of Deep End
  against single tracks. Use them to compare cases, and check against your own measurements
  before you rely on a number.
