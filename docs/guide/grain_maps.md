# Core Sample: the grains all over a part

[Core Sample](core_sample.md) shows where a part freezes differently. This page goes on to the
grains: it simulates them in a few small boxes, and learns from the boxes how wide, how long
and how textured the grains are at every other point. It needs no GPU. The code runs in a
minute or two on a laptop with four cores, because it loads the one slow step from a file.

If you have not installed the package yet, start with
[Getting started](getting_started.md).

## 1. Make the part and its thermal map

A block 1.1 mm wide and a wall 0.3 mm thick, 13 layers high. A box takes 11 layers, so a part
needs at least that many.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from materialite import Box, Material, add_ipf_colors_field, load_sheet
from materialite.alloy import ALLOYS, growth_law
from materialite.core_sample import (
    GrainMaps,
    ThermalMap,
    measure_grains,
    pick_spots,
    scan_layers,
    simulate_heat,
)
from materialite.models import Beam, SolidificationModel

part = Material(
    dimensions=[34, 16, 13],
    spacing=[50e-6, 50e-6, 40e-6],
    origin=[25e-6, 25e-6, 20e-6],
)
part = part.create_uniform_field("solid", 1)
gap = Box([1.1e-3, None, None], [1.4e-3, None, None])
part = part.insert_feature(gap, {"solid": 0})
path = scan_layers(part, power=285.0, speed=1.0, hatch_spacing=100e-6)

metal = load_sheet("IN718").metal(at=1350)
beam = Beam(absorptivity=0.6, radius=80e-6, depth=100e-6)  # assumed
thermal_map = ThermalMap(path, metal=metal, beam=beam)
part = part.run(thermal_map)
```

## 2. Simulate the grains in one box

`pick_spots` finds spots that cover the conditions in the part. `simulate_heat` follows the
heat again, now with points close enough together for grains, and `grow` grows the grains
layer by layer.

`SolidificationModel` needs two more values here than in
[Getting started](getting_started.md): the number of places per cubic meter where new grains
can start, and how far below the liquidus they do. Both have to be calibrated for your alloy.

```python
model = SolidificationModel(
    growth_law(ALLOYS["Ni-5Nb"], gradient=1e7),
    site_density=2.65e14,  # per m^3, assumed
    nucleation_undercooling=10.0,  # K, assumed
)

spots = pick_spots(part, 6)
box = simulate_heat(part, thermal_map, spots[:1], spacing=5e-6)[0]
grown = box.grow(model)
```

The points are 5 um apart here to save time. The default of 3.4 um is better for results.

```python
colors = np.array(grown.run(add_ipf_colors_field).extract("ipf_color").tolist())
colors = colors.reshape(*grown.dimensions, 3)
colors[~box.metal] = 0.6  # gray where there is powder
width, _, height = 1e6 * grown.sizes
low, high = [1e6 * (z - box.origin[2]) for z in box.measured]
middle = np.searchsorted(box.axes[2], np.mean(box.measured))

fig, (above, across) = plt.subplots(1, 2, figsize=(9, 5))
above.imshow(
    colors[:, :, middle].transpose(1, 0, 2),
    origin="lower",
    extent=[0, width, 0, width],
)
above.set(title="From above", xlabel="x (um)", ylabel="y (um)")
across.imshow(
    colors[:, colors.shape[1] // 2].transpose(1, 0, 2),
    origin="lower",
    extent=[0, width, 0, height],
)
across.hlines([low, high], 0, width, color="black", linestyle="--")
across.set(title="From the side", xlabel="x (um)", ylabel="z (um)")
fig.tight_layout()
plt.show()
```

![The grains in the box, from above and from the side](images/grain_box.png)

The color of a grain says which crystal direction points along z: red for <100>, green for
<110>, blue for <111>. Gray is the powder beside the part. The grains are measured between the
dashed lines. Below them they still depend on the grains that the box started from, and above
them later layers would melt them again. `box.measure(grown)` gives their size, shape and
texture as numbers.

## 3. Simulate all boxes

For the maps, the grains have to grow in four boxes or more, and here for three site
densities. `measure_grains` does that and gives a table. This is the slow step. It took about
40 minutes on four cores:

```py
boxes = simulate_heat(part, thermal_map, spots)
table = measure_grains(boxes, model, [1.2e14, 2.65e14, 6e14])
table.to_csv("grain_boxes.csv", index=False)
```

On a computer with many cores, `num_processes=8` runs eight simulations at the same time and gives
the same table. In a script, then put everything but the imports and functions below
`if __name__ == "__main__":`. Otherwise each of the eight makes the thermal map again.

This page loads the table that these lines made. Run the code from the folder `materialab`,
or change the path.

```python
table = pd.read_csv("docs/guide/data/grain_boxes.csv")
```

The table has two rows for each box and site density: one started from narrow grains and one
from wide grains. Where both end up alike, `is_settled` is true, and `GrainMaps` uses the row.

## 4. Make the maps

`GrainMaps` learns from the table how the grains depend on the conditions of freezing. Then it
fills in every point of the part.

```python
for site_density in [1.2e14, 2.65e14, 6e14]:
    mapped = part.run(GrainMaps(table, site_density=site_density))
    grain_width = 1e6 * np.nanmedian(mapped.extract("grain_width"))
    print(f"{site_density:.2e} sites per m^3: grains {grain_width:.0f} um wide")
```

```text
1.20e+14 sites per m^3: grains 14 um wide
2.65e+14 sites per m^3: grains 10 um wide
6.00e+14 sites per m^3: grains 8 um wide
```

The more places there are where new grains can start, the narrower the grains. In this part
the maps give the same width everywhere. The shape and the texture do change from place to
place:

```python
maps = GrainMaps(table, site_density=2.65e14)
mapped = part.run(maps)

is_known = mapped.extract("is_like_boxes") > 0
fig, axes = plt.subplots(1, 2, figsize=(11, 3))
for ax, field, title in [
    (axes[0], "grain_elongation", "Length over width of the grains"),
    (axes[1], "grain_texture", "Texture: 1 if all have <100> along z"),
]:
    values = np.where(is_known, mapped.extract(field), np.nan)
    layer = values.reshape(*mapped.dimensions)[:, :, 6]
    image = ax.imshow(layer.T, origin="lower", extent=[0, 1.7, 0, 0.8])
    fig.colorbar(image, ax=ax)
    ax.set(title=title, xlabel="x (mm)", ylabel="y (mm)")
fig.tight_layout()
plt.show()
```

![Shape and texture of the grains in one layer of the block and the wall](images/grain_maps.png)

This is one layer from above, with the block on the left and the wall on the right. Where the
heat flows out more nearly straight down, the grains are longer and more of them have <100>
along z. White is powder, or metal whose conditions are unlike those of the boxes: there
`is_like_boxes` is 0, and a warning gives the share of such points. More boxes fill the gaps, and
`maps.next_spots(part, 2)` says where two more help most.

## 5. Calibrate the site density

If you have measured the width of the grains in your part, as the mean distance between grain
boundaries along lines across the build direction, the maps can find the site density that
gives it. For a width of 12 um, which is made up here:

```python
site_density = maps.find_site_density(part, width=12e-6)
print(f"{site_density:.1e} sites per m^3")
```

```text
1.8e+14 sites per m^3
```

Then use it in `GrainMaps(table, site_density=site_density)`.

## Use it for your own part

- **Calibrate first.** The laser, the site density and the undercooling at which new grains
  start are assumed here, and the growth law is that of a stand-in alloy. Check the maps
  against your own measurements. Until then, use them to compare places in a part.
- **Use more boxes for more variety.** Six are enough to show the steps. For another power,
  speed or shape, add boxes from a part made that way. Give each part its own name with
  `build=...` in `measure_grains`, and join the tables with `pd.concat`.
- **Give more boxes of the same part new numbers**, with `first_number=6` after these six.
- **Keep the default spacing and size of the boxes**, unless you are only trying things out.
- **Read a map as an average.** A value stands for the metal within about 0.1 mm, not for one
  grain.

`help(GrainMaps)` says which formulas it can use, how it picks one and how it was checked.

Next: [Every grain in a small part](every_grain.md)
