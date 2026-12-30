# Core Sample: where does a part freeze differently?

A printed part has far too many points to grow its grains, and most of them have seen
nearly the same laser. Core Sample works out the heat alone, for all layers, and shows
which places differ. This page compares a thin wall with a solid block. It needs no GPU
and runs in under a minute on a laptop with four cores.

If you have not installed the package yet, start with
[Getting started](getting_started.md).

## 1. Make the part

A part is a Material with the field `solid`: 1 where there is metal, 0 where there is
powder. Each layer of points along z is one layer of the build. Here a block 1 mm wide
and a wall 0.3 mm thick stand side by side on the base plate, 12 layers of 40 um high.

```python
import matplotlib.pyplot as plt
import numpy as np

from materialite import Box, Material, load_sheet
from materialite.core_sample import ThermalMap, scan_layers

part = Material(
    dimensions=[38, 20, 12],
    spacing=[50e-6, 50e-6, 40e-6],
    origin=[25e-6, 25e-6, 20e-6],
)
part = part.create_uniform_field("solid", 1)
gap = Box([1.0e-3, None, None], [1.6e-3, None, None])
part = part.insert_feature(gap, {"solid": 0})
```

For a part of your own, `read_shape("bracket.stl", spacing=[50e-6, 50e-6, 40e-6],
scale=1e-3)` makes the same kind of Material from a file in mm.

## 2. Scan it and make the map

`scan_layers` fills each layer with parallel lines, turned by 67 degrees from one layer to
the next. `ThermalMap` follows the heat of all of them.

```python
path = scan_layers(part, power=250.0, speed=1.0, hatch_spacing=100e-6)

in718 = load_sheet("IN718")
near_melting = 1350.0  # K, close to the end of the measured range
alloy = {
    "liquidus_temperature": in718["liquidus_temperature"],
    "conductivity": in718.at("thermal_conductivity", near_melting),
    "heat_capacity": in718["density"] * in718.at("specific_heat", near_melting),
}
laser = {"absorptivity": 0.4, "beam_radius": 80e-6}  # assumed

part = part.run(ThermalMap(path, **alloy, **laser))
```

The map takes one value for each property. This uses the values near melting, which suit
the melt pool best.

## 3. Compare the two places

Each point now has the conditions under which it froze for the last time, and what
happened to it before and after. `help(ThermalMap)` lists all the fields.

```python
points = part.get_fields()
metal = points[points["solid"] > 0]
places = {"block": metal[metal["x"] < 1.0e-3], "wall": metal[metal["x"] > 1.6e-3]}

for name, place in places.items():
    cooling = place["last_cooling_rate"].median()
    preheat = place["preheat"].median()
    print(f"{name}: cooled at {cooling:.2e} K/s, preheated to {preheat:.0f} K")
```

```text
block: cooled at 1.07e+06 K/s, preheated to 779 K
wall: cooled at 9.32e+05 K/s, preheated to 795 K
```

```python
fig, (section, layers) = plt.subplots(1, 2, figsize=(11, 3.5))

rate = part.extract("last_cooling_rate").reshape(*part.dimensions) / 1e6
image = section.imshow(rate[:, 10].T, origin="lower", aspect="auto", vmax=2)
fig.colorbar(image, ax=section, label="cooling rate (million K/s)")
section.set(title="Cut through block and wall", xlabel="x (points)", ylabel="layer")

for name, place in places.items():
    by_layer = place.groupby("z_id")["last_cooling_rate"].median() / 1e6
    layers.plot(by_layer.index, by_layer, marker="o", label=name)
layers.set(xlabel="layer", ylabel="median cooling rate (million K/s)", ylim=(0, None))
layers.legend()
fig.tight_layout()
plt.show()
```

![Cooling rate in a cut through block and wall, and its median in each layer](images/core_sample.png)

The left picture is a cut through the middle of the part, with powder in white. The right
one has the median of each layer. The wall cools about 13 % more slowly than the block, and
it is slower in every layer. No heat leaves through the sides of the metal, and in the wall
every point is near a side.

How much slower changes from layer to layer, because the lines run in another direction in
each. So compare places over many layers, not in one. The top layer differs from the rest
because nothing is printed over it and melts it again.

`part.export_to_vtk("part.vtk")` writes the whole map to a file for ParaView.

## How far to trust it

- **In blocks and walls the map is most accurate.** Its temperatures are 5 to 6 K from those
  of a finer simulation at the median, and its gradients 1 to 2 %.
- **Over loose powder it is less accurate, and too hot.** That is metal that hangs over the
  edge of the layer below, such as a shelf or a sloped underside. There the median error is
  10 to 41 K with layers of 40 um, and about 55 K with layers of 20 um or a beam radius of
  60 um. More points in the plane make it smaller.
- **Melt count and preheat can jump.** Whether a point melts once more can hang on a few K.
  The melt count agrees with the finer simulation at 99 % of the points of blocks and walls,
  and at 93 % or more in parts with overhangs, but at only 64 % for AlSi10Mg. Preheat is off
  by more than 50 K at up to 6 % of the points (15 % for AlSi10Mg).
- **These errors are for the heat equation alone.** The model has no melt flow, no
  evaporation and no latent heat. Only the melt pools of single tracks have been compared
  with measurements, not a part. Compare places in a part, and do not rely on the value at
  one of them.
- **There is no keyhole unless you ask for one.** The laser here is too wide for a
  full one. If yours makes one, there is a warning, and [Deep End](deep_end.md) says what to do.
- **The absorptivity and the beam radius here are assumed.** Put in those of your machine.
- **It makes no grains.** It tells you which places are worth a closer look with the models
  in [Which model do I use?](which_model.md)

`help(ThermalMap)` has the full table of errors and the cases that were not tested.
