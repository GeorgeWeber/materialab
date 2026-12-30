# Which model do I use?

This page is about going from a laser to grains. If you have not run anything yet, start
with [Getting started](getting_started.md).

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
| The grains after overlapping tracks or several layers | `HotSwap` with `AutomatonSolidification` |
| How much the answer depends on the model | `HotSwap`, with one part exchanged at a time |
| Whether grains grow further in the hot solid | `HotSwap` with `PottsCoarsening` |
| Which places in a part freeze differently | Core Sample: `ThermalMap` |
| Where the front may not be dendritic | `FrontMorphology` |
| How a grain structure coarsens in the solid, without a laser | `GrainCoarseningModel` |
| How fast dendrites grow in my alloy | `growth_law` in `materialite.alloy` |
| Where a material property came from | Heat Sheet: `load_sheet` |
| Grain size, shape and texture as numbers | `materialite.structure` |
| Stress and strain in the grains I have | `SmallStrainFFT`, see its [demos](../_sources/demos) |

## The named pieces

`help(...)` on any name below gives its settings, its known limits and, for most, a short
example.

### Heat Sheet

`from materialite import load_sheet`

A table of properties for one alloy in which every value has a source, a valid range and
a note on how it was obtained. `print(sheet.report())` lists what your run used. Alloy 718
comes with the package, and you can load a sheet of your own.

*Limits.* A sheet shows where a number came from, not that it is right. Some values for 718
are marked as assumed, among them the constants for grain coarsening.

### Growth law from composition ("Tipster" in our pull requests)

`from materialite.alloy import ALLOYS, growth_law`

Works out how fast a dendrite tip grows at a given undercooling from the composition of
the alloy, and hands the result to `SolidificationModel` or Hot Swap.

*Limits.* It is for dilute alloys with straight liquidus and solidus lines. Two example
alloys are included, and 718 is not one of them: Ni-5Nb stands in for it. The law ends at
a top speed, about 0.26 m/s for Ni-5Nb. Points that freeze faster get that top speed and a
warning.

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

### Hot Swap

`from materialite.hot_swap import HotSwap`

One simulation with exchangeable parts:

| Part | Choices |
|---|---|
| Temperature | any source in the [table below](#temperature-sources), or your own |
| Solidification | `RodgersSolidification`, or `AutomatonSolidification`, which is `SolidificationModel` as a part |
| Coarsening | `PottsCoarsening`, or none |

Exchange one part and keep the rest to see what that part does to the answer. It runs on
a CPU, or on a GPU with `device="gpu"`.

*Limits.* No grains grow in from outside of the block, so keep the melt away from its
sides. Powder does not turn into metal: use `SolidificationModel` for that. The Rodgers
rule leaves some stray single points, and it was checked against a related paper and an
existing model, not against the original paper.

### Core Sample

`from materialite.core_sample import ThermalMap, read_shape, scan_layers`

Takes the shape of a part, for example from an STL file, and the laser path over all of
its layers. It gives each point its gradient, front speed, preheat and number of remelts.
Use it to find the places in a part that differ, such as a thin wall and a solid block.
[This example](core_sample.md) compares the two.

*Limits.* It makes no grains. It has no latent heat, no melt flow and no keyhole, and it
has not been compared with a measurement. Compare places within a part, and do not rely on
the value at one of them. It is least accurate over loose powder. `help(ThermalMap)` has a
table of its errors against a finer simulation.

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

All of these work with `SolidificationConditions` and with Hot Swap.

| Source | Good for | Leaves out |
|---|---|---|
| `RosenthalTemperature` | Quick first look at one track | Beam size, latent heat, cooling after a scan, heat from earlier tracks |
| `FiniteDifferenceTemperature` | Several tracks, a beam with a size, latent heat | Properties that change with temperature, heat lost from the surface |
| `ConvolutionTemperature` | The same physics as the convolution models, on a CPU or a GPU | Heat below its window: see `z_range` |
| `DirectionalTemperature` | Testing a growth rule against theory: a fixed gradient at a fixed speed | The laser |
| `FieldTemperature` | A temperature history from another program | |

`RosenthalTemperature` and `FieldTemperature` are in `materialite.models`, the others in
`materialite.hot_swap`.

## Models that do it all in one

These were in the package before the pieces above. They are still there and still work.

| Model | What it does | How it differs |
|---|---|---|
| `RosenthalSolidificationModel` | Laser, solidification and coarsening in one call, on a CPU. See its [demo](../_sources/demos/rosenthal_solidification_demo.ipynb) | Needs only grain numbers, not orientations, so it shows grain shapes and not how texture forms |
| `ConvolutionModel`, `ConvolutionGPUModel` | The temperature alone, with latent heat. See the [demo](../_sources/demos/convolution.ipynb) | Hot Swap can use them as a source |
| `ConvolutionMicrostructureGPUModel` | Laser and grains in one call. See its [demo](../_sources/demos/convolution_microstructure.ipynb) | Needs an NVIDIA GPU and CuPy |
| `GrainCoarseningModel` | Coarsening of the solid, no laser. See its [demo](../_sources/demos/grain_coarsening.ipynb) | Counts attempts to change a point, not seconds |

## What none of them do

- No melt flow and no keyhole. Where a real melt pool is a deep keyhole, these are too
  shallow unless you make the heat go deeper yourself.
- The grains do not change the temperature.
- They are checked against theory and against one another, not against measured grain maps.
  Use them to compare cases, and check against your own measurements before you rely on a
  number.
