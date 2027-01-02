# Core Sample: every grain in a small part

[The maps of the page before](grain_maps.md) say what the grains are like on average. Sometimes
you want the grains themselves: to cut the part open anywhere, or to hand a block of it to a
model of its properties. `grow_part` grows every grain of a small part, pass by pass and layer
by layer. It needs no GPU. The example here is a third of a millimeter wide and takes under a
minute on a laptop with eight cores.

If you have not installed the package yet, start with
[Getting started](getting_started.md).

## 1. Make the part and its thermal model

These are the same steps as for [a thermal map](core_sample.md), for a block of four layers:

```python
import tempfile

import matplotlib.pyplot as plt
import numpy as np

from materialite import Material, add_ipf_colors_field, load_sheet
from materialite.alloy import ALLOYS, growth_law
from materialite.core_sample import GrownPart, ThermalMap, grow_part, scan_layers
from materialite.models import Beam, SolidificationModel

part = Material(
    dimensions=[7, 7, 4],
    spacing=[50e-6, 50e-6, 40e-6],
    origin=[25e-6, 25e-6, 20e-6],
)
part = part.create_uniform_field("solid", 1)
path = scan_layers(part, power=285.0, speed=0.96, hatch_spacing=110e-6)

metal = load_sheet("IN718").metal(at=1350)
beam = Beam(absorptivity=0.6, radius=80e-6, depth=100e-6)  # assumed
thermal_map = ThermalMap(path, metal=metal, beam=beam)
```

## 2. Grow the grains

The growth law and the nucleation are those of [the page before](grain_maps.md), and have to be
calibrated for your alloy in the same way.

```python
model = SolidificationModel(
    growth_law(ALLOYS["Ni-5Nb"], gradient=1e7),
    site_density=2.65e14,  # per m^3, assumed
    nucleation_undercooling=10.0,  # K, assumed
)

folder = tempfile.mkdtemp()  # for your own part, a folder that you keep
grown = grow_part(part, thermal_map, model, folder, spacing=5e-6)
nx, ny, nz = grown.grain.shape
print(f"{nx} x {ny} x {nz} points, {1e6 * grown.spacing:.0f} um apart")
```

```text
70 x 70 x 73 points, 5 um apart
```

The fine grid is only as high as the laser can melt, and moves up with the build. What lies
deeper is done, and waits in the folder. So the memory that a run needs depends on how wide the
part is, and not on how high.

The points of the base plate under the part are there too, since the first layers grow from its
grains.

## 3. Look at the grains

`cut` reads a block of the part as a Material, with the fields `grain`, `orientation`, `solid`
and `layer`. Here it is a slice through the middle, one point thick. Without limits it is the
whole part, which for a large part may not fit into memory.

```python
middle = part.sizes[1] / 2
slab = grown.cut(low=[None, middle, None], high=[None, middle + grown.spacing, None])
colors = np.array(slab.run(add_ipf_colors_field).extract("ipf_color").tolist())
colors = colors.reshape(*slab.dimensions, 3)[:, 0]
layers = slab.extract("layer").reshape(slab.dimensions)[:, 0]
extent = [0, 350, 0, 160]

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3))
left.imshow(colors.transpose(1, 0, 2), origin="lower", extent=extent)
left.set(title="Grains", xlabel="x (um)", ylabel="z (um)")
right.imshow(layers.T, origin="lower", extent=extent)
right.set(title="Layer that melted each point last", xlabel="x (um)")
fig.tight_layout()
plt.show()
```

![Grains in a cut through the block, and the layer that melted each point last](images/every_grain.png)

Each layer melts most of the two below it again, so a point gets its last grain one or two
layers after its own. The color of a grain says which crystal direction points along z: red for <100>, green for
<110>, blue for <111>.

`get_volumes` gives the volume of each grain, and `rotations` its orientation, both in the order
of the grain numbers:

```python
volumes = grown.get_volumes()
print(f"{1e9 * volumes.sum():.3f} mm^3 of metal")
```

```text
0.020 mm^3 of metal
```

The files stay. `GrownPart(folder)` opens them again, in another session or another program:

```python
again = GrownPart(folder)
```

## Use it for your own part

- **Calibrate first**, as for [the maps](grain_maps.md). The laser, the site density and the
  undercooling at which new grains start are assumed here, and the growth law is that of a
  stand-in alloy.
- **Start with a few layers.** The time goes with the volume, and steeply with the spacing. A
  cubic millimeter took 13 minutes with points 5 um apart and over an hour with 2.5 um, on a
  laptop with 24 cores of which it used 8.
- **Keep the spacing small, and try two of them.** The default is 2.5 um. This page uses 5 um only
  to save time. In the cubic millimeter the grains were as wide with both, but longer and with
  more <100> along z with 2.5 um.
- **Use the maps for a larger part.** They need grains in a few boxes only.
- **Give the thermal map more `layers_above`** if an error says that the laser melts deeper than
  the grid. That number of layers is how far down the grid goes.
- **Look at the sides of the part on their own.** The laser lines end there and no grain grows
  in from the powder, so the grains differ from those in the middle.

Next: [Which model do I use?](which_model.md)
