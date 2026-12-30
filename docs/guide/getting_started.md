# Getting started: from a laser track to grains

This page takes you from an empty folder to a simulated grain structure: one laser
track over a block of nickel alloy 718, and the grains that grow back into the melt. It
needs no GPU. The code runs in under a minute on a laptop with four cores.

Read next: [Which model do I use?](which_model.md) If you would rather click than write code,
see [Shop Floor](shop_floor.md) after the install.

## Install

You need Git and Python 3.10 or newer. The process-structure models on this page are on
the branch `lab` of this repository. They are not in NASA's `materialite` repository or
on the branch `main`.

```bash
git clone -b lab https://github.com/GeorgeWeber/materialab.git
cd materialab
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
python -m pip install -e . jupyter
```

The package is still called `materialite`. Check that it is there:

```bash
python -c "import materialite; print('ready')"
```

If you prefer conda, `conda env create -f environment.yml` and `conda activate
materialite` do the same and also install CuPy for a GPU. conda-forge has no CuPy for
macOS, so on a Mac use the commands above, or take the line `cupy` out of the file first.

You can paste the code below into a notebook, or into one file and run that. In a
file, each plot opens a window, and the script goes on when you close it.

## 1. Make a block with grains

A `Material` is a box of points on a regular grid. Each point carries fields, such as the
number of its grain. A model takes a Material and returns a new one with more fields, or
with changed ones. All lengths here are in meters.

```python
import matplotlib.pyplot as plt
import numpy as np

from materialite import Material, add_ipf_colors_field, load_sheet

block = Material(dimensions=[80, 60, 30], spacing=[5e-6, 5e-6, 5e-6])
block = block.create_voronoi(
    num_regions=1000, label="grain", rng=np.random.default_rng(1)
)
block = block.assign_random_orientations(
    region_label="grain", rng=np.random.default_rng(2)
)
```

The block is about 0.4 x 0.3 x 0.15 mm, with 1000 grains of random orientation.

## 2. Look up the alloy

A Heat Sheet is a table of properties in which every value says how it was obtained. Most
name a source, and some are marked as assumed without one. The sheet for alloy 718 comes
with the package.

```python
in718 = load_sheet("IN718")
liquidus = in718["liquidus_temperature"]
conductivity = in718["liquid_thermal_conductivity"]
diffusivity = conductivity / (in718["density"] * in718["liquid_specific_heat"])
print(f"liquidus {liquidus:.0f} K, conductivity {conductivity:.1f} W/(m K)")
```

```text
liquidus 1609 K, conductivity 29.6 W/(m K)
```

`print(in718.report())` lists the values you have read so far, with their sources and
what is uncertain about them.

## 3. Run the laser over it

The laser moves along x over the middle of the top surface. The track starts before the
block and ends well past it, so that all of the melt in the block has time to freeze.

`RosenthalTemperature` gives the temperature around the laser from a formula.
`SolidificationConditions` watches it and writes down how each point froze.

```python
from materialite.models import (
    LaserPath,
    RosenthalTemperature,
    SolidificationConditions,
    SolidificationModel,
)

middle, top = block.sizes[1] / 2, block.sizes[2]
path = LaserPath.single_line_scan(
    start=[-0.2e-3, middle, top], end=[1.0e-3, middle, top], velocity=0.2, power=150
)
laser = RosenthalTemperature(
    path,
    time_step=5e-6,
    conductivity=conductivity,
    diffusivity=diffusivity,
    absorptivity=0.4,  # assumed: the sheet has no value
)
conditions = block.run(SolidificationConditions(laser, liquidus_temperature=liquidus))

melted = conditions.extract("melt_count") > 0
depth = top - conditions.extract("z")[melted].min()
speed = np.nanmedian(conditions.extract("front_speed"))
print(f"melt pool {depth * 1e6:.0f} um deep, median front speed {speed:.2f} m/s")
```

```text
melt pool 85 um deep, median front speed 0.09 m/s
```

## 4. Grow the grains

`SolidificationModel` lets the grains at the edge of the melt grow back into it along
their <100> directions. It needs to know how fast a dendrite tip grows at a given
undercooling. `growth_law` works that out from the composition of an alloy. The package
has no composition for 718 itself, so this uses Ni-5Nb, a common stand-in for it. The sheet
of 718 has a growth law too, `in718.law("dendrite_growth_speed")`, but that one is only valid
up to 33 K, or 0.1 m/s, and the front was faster than that in nearly half of this melt.

```python
from materialite.alloy import ALLOYS, growth_law
from materialite.structure import fiber_fraction

tip_speed = growth_law(ALLOYS["Ni-5Nb"], gradient=2e6)
grown = conditions.run(SolidificationModel(tip_speed))


def describe(name, material):
    grains = np.unique(material.extract("grain")[melted])
    orientations = material.extract("orientation")[melted]
    along_z = fiber_fraction(orientations, [1, 0, 0], [0, 0, 1])
    print(f"{name}: {len(grains)} grains, {along_z:.2f} with <100> near z")


describe("before", block)
describe("after", grown)

top_undercooling, top_speed = tip_speed.top
beyond = np.mean(grown.extract("capture_undercooling")[melted] > top_undercooling)
print(f"the growth law ends at {top_undercooling:.1f} K and {top_speed:.2f} m/s")
print(f"{beyond:.0%} of the melt froze beyond that")
```

```text
before: 403 grains, 0.11 with <100> near z
after: 240 grains, 0.15 with <100> near z
the growth law ends at 43.9 K and 0.26 m/s
34% of the melt froze beyond that
```

The first two lines are for the points that melted. Fewer grains fill the same metal, because
well-aligned grains outgrow the others. "Near" means within 15 degrees, for which random
grains give 0.10. This is one run of one small block, so do not read much into the second
number.

You will see warnings here. They are expected, and they say something about the result:

- **"A grain tilted by 20 degrees trails an aligned one by ..."** The grid is too coarse
  to follow how far one grain is ahead of another. The model still decides which grain
  leads. The notes of `SolidificationModel` say what that does to the boundaries.
- **"The growth law was asked for an undercooling above ..."** and **"... melted points
  became solid at an undercooling above 43.9 K"** These are the points that froze beyond the
  end of the growth law. The model uses the last speed for them. With a faster laser there are more of these points: that is
  why this track is slower than most powder bed machines run.

## 5. Look at it

The color of a grain says which crystal direction points along z: red for <100>, green
for <110>, blue for <111>.

```python
def show(materials):
    fig, axes = plt.subplots(
        2, len(materials), figsize=(4 * len(materials), 5), squeeze=False
    )
    for (across, above), (name, material) in zip(axes.T, materials.items()):
        colored = material.run(add_ipf_colors_field)
        colors = np.array(colored.extract("ipf_color").tolist())
        colors = colors.reshape(*material.dimensions, 3)
        across.imshow(colors[40].transpose(1, 0, 2), origin="lower")
        across.set(title=name, xlabel="y (points)", ylabel="z (points)")
        above.imshow(colors[:, :, -1].transpose(1, 0, 2), origin="lower")
        above.set(xlabel="x (points)", ylabel="y (points)")
    fig.tight_layout()
    plt.show()


show({"Before": block, "After": grown})
```

![The grains before and after the track: a cut across it, and the top surface](images/track.png)

The upper row is a cut across the track, the lower row the top surface. The grains lean
from both sides toward the middle of the track, and forward with the laser.

`grown.plot("grain")` opens the block in 3D, and `grown.export_to_vtk("track.vtk")` writes
a file for ParaView. The 3D view needs a display. On a server, use the file.

## 6. Exchange one part of the simulation

With Hot Swap you pick the temperature, the way grains solidify and whether they coarsen
in the solid, one by one. This keeps the same laser and the same growth law, takes the
solidification rule of Rodgers et al. instead, and adds coarsening:

```python
from materialite.hot_swap import HotSwap, PottsCoarsening, RodgersSolidification

simulate = HotSwap(
    temperature=laser,
    liquidus_temperature=liquidus,
    solidification=RodgersSolidification(tip_speed),
    coarsening=PottsCoarsening(
        Q=in718["coarsening_activation_energy"],
        K_0=in718["coarsening_K_0"],
        K_MC=in718["coarsening_K_MC"],
    ),
)
swapped = block.run(simulate)
describe("Hot Swap", swapped)
show({"SolidificationModel": grown, "Hot Swap, Rodgers rule": swapped})
```

```text
Hot Swap: 221 grains, 0.15 with <100> near z
```

![The same track with the two solidification rules](images/two_rules.png)

The two rules agree on the overall picture and differ in the shape of single grains, so do
not trust the shape of any one grain.

## What this example leaves out

- The temperature is that of a point heat source in a thick plate with constant
  properties: no melt flow, no evaporation, no latent heat and no keyhole. A real melt pool
  can be much deeper: see [Deep End](deep_end.md).
- The absorptivity is assumed, and the growth law is that of a stand-in alloy.
- No new grains nucleate in the melt, unless you give `SolidificationModel` a
  `site_density`.
- Nothing here was compared with a measured track.

Next: [Which model do I use?](which_model.md)
