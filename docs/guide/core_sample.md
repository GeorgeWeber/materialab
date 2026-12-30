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

## Use it for your own part

- **Put in the values of your machine and alloy.** The absorptivity and the beam radius here
  are assumed. The results depend on them, so check against your own measurements.
- **Compare places in a part.** That is what the map is for. It has no melt flow, no
  evaporation and no latent heat.
- **Use a finer spacing where metal hangs over loose powder**, such as a shelf or a sloped
  underside. Blocks and walls need it less.
- **Look at many points for the melt count and the preheat.** Whether one point melts once
  more can hang on a few K.
- **For a keyhole, turn on [Deep End](deep_end.md).** The laser here is too wide for a full
  one. If yours makes one, there is a warning.
- **For a first idea of the grains**, [grain estimates](which_model.md#grain-estimates) show
  where to look. Then take the places that stand out and look at them with the models in
  [Which model do I use?](which_model.md)
- **For grains, simulate a few small boxes.** `simulate_heat` follows the heat in boxes at
  the spots of `pick_spots`, `measure_grains` grows the grains in them, and `GrainMaps`
  learns from the boxes how wide, how long and how textured the grains are at every other
  point of the part. Several boxes take minutes to an hour. `help(GrainMaps)` says more.

`help(ThermalMap)` says how the map was checked against a finer simulation.
