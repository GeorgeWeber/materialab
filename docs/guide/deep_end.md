# Keyholes: when the laser boils a hole into the metal

A strong, narrow or slow laser boils a hole into the metal, the keyhole, and its heat
arrives far below the surface. An option of the heat sources sends part of the heat down a
column under the laser, so that the melt pool gets deep as well.

It is the `column_share` of a `Beam`, for `FiniteDifferenceTemperature` (Hot Swap) and
`ThermalMap` (Core Sample), and a setting of the convolution models. It is off unless you set it. This
page runs one track with and without it, next to a measurement. It needs no GPU and takes well
under a minute.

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
from materialite.models import Beam, LaserPath, Metal, SolidificationConditions
from materialite.models.keyhole import get_keyhole_number

power, speed, beam_radius = 285.0, 0.96, 33.5e-6
metal = Metal(
    conductivity=25.0,  # W/(m K)
    volumetric_specific_heat=8190.0 * 635.0,  # J/(m^3 K)
    liquidus_temperature=load_sheet("IN718")["liquidus_temperature"],
    heat_of_fusion=0,  # without latent heat
)

number = get_keyhole_number(
    0.4 * power,
    speed,
    beam_radius,
    metal.conductivity,
    metal.volumetric_specific_heat,
    metal.liquidus_temperature - 300.0,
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
    beam = Beam(absorptivity, radius=beam_radius, column_share=column_share)
    laser = FiniteDifferenceTemperature(
        path, time_step=5e-6, metal=metal, beam=beam, cooling_time=1.5e-3
    )
    model = SolidificationConditions(laser, metal.liquidus_temperature)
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

This track is one of the seven to which the two numbers, an absorptivity of 0.7 and a share of
0.6, were fitted. So the picture shows what the option does, and is no test of it.

If the laser makes a keyhole and the column is off, the source warns you. The example hides
that warning because it leaves the column off on purpose.

## Use it for your own tracks

- **Fit the absorptivity and the share to melt pools that you measured.** The two numbers here
  come from bare plates of alloy 718, without latent heat in the model. Another alloy, powder
  or latent heat needs its own.
- **Use them for keyholes only.** Where the laser makes none, metal absorbs less and the same
  numbers give a pool that is too deep. There is a warning when the keyhole number is below 6.
- **Read the depth of the column as an effective one.** It is deeper than the melt pool. There
  is no vapor, no melt flow and no pore in the model.
- **In Core Sample**, raise `layers_above` if the pool is deeper than that many layers.

`help(FiniteDifferenceTemperature)` says how the option was checked against measured tracks,
and `help(materialite.models.keyhole)` has the law for the depth and where it was measured.

The convolution models, and Hot Swap's `ConvolutionTemperature`, do not warn about a keyhole
while the column is off. With it on they need a deep window, and a warning names a `z_range`
that is enough. `RosenthalTemperature` does not have this option.

Next: [Which model do I use?](which_model.md)
