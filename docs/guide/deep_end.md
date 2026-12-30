# Deep End: when the laser digs a keyhole

A strong, narrow or slow laser boils a hole into the metal, the keyhole, and its heat
arrives far below the surface. A model that puts all of the heat near the top then gives a
melt pool that is much too shallow. Deep End is an option that sends part of the heat
down a column under the laser.

It is the setting `column_share` of `FiniteDifferenceTemperature` (Hot Swap) and of
`ThermalMap` (Core Sample). It is off unless you set it. This page runs one track with and
without it, next to a measurement. It needs no GPU and takes well under a minute.

If you have not installed the package yet, start with
[Getting started](getting_started.md).

## 1. Ask whether there is a keyhole

The keyhole number compares the power of the laser with what the metal can carry away.
Below 1.4 there is no keyhole, and above 6 there is a full one.

This is one of the tracks that NIST measured on bare plates of alloy 718
([AMB2022-03](https://www.nist.gov/system/files/documents/2022/05/26/AMB2022-03%20Measurement%20and%20Challenge%20Descriptions_1.01.pdf)):
285 W at 0.96 m/s, with a beam 67 um wide.

```python
import warnings

import matplotlib.pyplot as plt

from materialite import Material, load_sheet
from materialite.hot_swap import FiniteDifferenceTemperature
from materialite.models import LaserPath, SolidificationConditions
from materialite.models.keyhole import get_keyhole_number

power, speed, beam_radius = 285.0, 0.96, 33.5e-6
liquidus = load_sheet("IN718")["liquidus_temperature"]
conductivity, heat_capacity = 25.0, 8190.0 * 635.0  # W/(m K) and J/(m^3 K)

number = get_keyhole_number(
    0.4 * power, speed, beam_radius, conductivity, heat_capacity, liquidus - 300.0
)
print(f"keyhole number {number:.0f} if the metal absorbs 40 % of the power")
```

```text
keyhole number 13 if the metal absorbs 40 % of the power
```

## 2. Run the track without and with the column

```python
block = Material(dimensions=[30, 41, 45], spacing=[5e-6, 5e-6, 5e-6])
middle, top = block.sizes[1] / 2, block.sizes[2]
path = LaserPath.single_line_scan(
    start=[-0.9e-3, middle, top],
    end=[0.25e-3, middle, top],
    velocity=speed,
    power=power,
)


def melt(absorptivity, column_share):
    laser = FiniteDifferenceTemperature(
        path,
        time_step=5e-6,
        beam_radius=beam_radius,
        conductivity=conductivity,
        volumetric_specific_heat=heat_capacity,
        absorptivity=absorptivity,
        column_share=column_share,
        liquidus_temperature=liquidus,
        cooling_time=1.5e-3,
    )
    model = SolidificationConditions(laser, liquidus_temperature=liquidus)
    melted = block.run(model).extract("melt_count") > 0
    return melted.reshape(block.dimensions)[15]  # a cut across the track


with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # the first run warns of the missing column
    pools = {
        "Without the column": melt(absorptivity=0.4, column_share=0.0),
        "With the column": melt(absorptivity=0.7, column_share=0.6),
    }

for name, pool in pools.items():
    depth, width = 5 * pool.any(axis=0).sum(), 5 * pool.any(axis=1).sum()
    print(f"{name}: {depth} um deep, {width} um wide")
print("Measured: 140 um deep, 136 um wide")
```

```text
Without the column: 65 um deep, 125 um wide
With the column: 145 um deep, 125 um wide
Measured: 140 um deep, 136 um wide
```

```python
fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
for ax, (name, pool) in zip(axes, pools.items()):
    ax.imshow(
        pool.T, origin="lower", extent=[-102.5, 102.5, -222.5, 2.5], cmap="Oranges"
    )
    ax.axhline(-140, color="black", linestyle="--")
    ax.set(title=name, xlabel="across the track (um)")
axes[0].set_ylabel("height from the surface (um)")
axes[0].text(-98, -154, "measured depth")
fig.tight_layout()
plt.show()
```

![The melt pool without and with the column, and the measured depth](images/deep_end.png)

Without the column, and with a keyhole number above 6, the source warns that the melt pool
will be too shallow. The example hides that warning because it does this on purpose.

## How far to trust it

This track is one of the seven to which the two numbers, an absorptivity of 0.7 and a
share of 0.6, were fitted. So the picture shows what the option does, and is no test of it.

- **On the seven tracks** the mean error in depth is 9 %, against 55 % without the column.
  The narrowest beam comes out 22 % too shallow and the widest 18 % too deep. With each
  track left out of its own fit, the mean error is about 10 %.
- **On three tracks in alloy 625 that had no part in the fit**, with a beam 100 um wide, the
  depth was off by -27 to +18 %.
- **Use the two numbers for keyholes only.** Where the laser makes none, metal absorbs less.
  On three tracks with a beam 170 um wide the same numbers gave a pool about twice as deep as
  measured.
  There is a warning when the keyhole number is below 6.
- **Fit them again** for another alloy, for powder or with latent heat. All of these tracks
  are on bare plates.
- **The surface still cools too fast** just below melting: 1.6 to 2.3 times the measured
  rate on the seven tracks.
- **It is not a model of the keyhole.** There is no vapor, no melt flow and no pore. The
  depth of the column is an effective one, deeper than the melt pool.

In Core Sample, a pool deeper than `layers_above` layers needs a larger `layers_above`.
`help(FiniteDifferenceTemperature)` has the full table of errors, and
`help(materialite.models.keyhole)` the law for the depth and where it was measured.
`RosenthalTemperature` and the convolution models do not have this option.

Next: [Which model do I use?](which_model.md)
