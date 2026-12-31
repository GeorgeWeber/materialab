# Pore

The first of two benchmarks. The second, a polycrystal, is
[Sixty-four](sixty_four.md).

**A cube with one spherical pore is pulled. What is the stress around the pore?**

The cube repeats in all directions and the pore is large, four fifths as wide as
the cube, so neighbouring pores feel each other and the textbook formula for a
single pore is far off.

The whole problem is in one file, [`pore.json`](../materialite/benchmarks/pore.json):
the cube, the pore, the material, the load, 39 points where the answer is wanted
and the reference answer. Your score is how far your 39 numbers are from the
reference on average, in percent of the applied stress. Lower is better.

```python
from materialite.benchmarks import Pore

pore = Pore()
solved = pore.material.run(my_model)   # a materialite model, or any function
pore.score(solved)                     # or pore.score("answers.txt")
```

`answers.txt` holds 39 numbers from any code, one per line:

```
python -m materialite.benchmarks pore answers.txt
```

`pore.material` is the cube with 32 points per side (`Pore(points_per_side=64)`
for finer), with the share of metal at each point in the field `solid`. A model
returns it with the field `stress`, the average over each point (zero where
there is no metal).

![Stress on the skin of one pore](pore.png)

| Method | Size | Score |
|---|---|---|
| No pore at all | | 80.1 |
| Textbook formula for one pore in an endless body | a formula | 30.0 |
| Finite elements fitted to the sphere | 171 unknowns | 12.9 |
| Voxels, all or nothing | 32³ | 8.8 |
| Voxels, all or nothing | 64³ | 6.5 |
| Voxels, partly solid | 32³ | 4.2 |
| Voxels, partly solid | 64³ | 3.6 |
| Voxels, partly solid, rotated scheme | 32³ | 3.0 |
| Voxels, partly solid, rotated scheme | 64³ | 2.4 |
| Finite elements fitted to the sphere | 915 unknowns | 1.2 |

The voxel rows use materialite's FFT solver; a partly solid point gets the
stiffness times its share of metal. [`pore_methods.py`](pore_methods.py) makes
this table and the picture.

**The reference** comes from high-order finite elements on a mesh that follows the
sphere ([`pore_reference.py`](pore_reference.py)), good to 0.0001 at every point.
Two differently refined meshes agree to 0.00003. The same code reproduces the
exact solution for one pore in an endless body to 0.000004, and the FFT solver
(64³, rotated scheme), which shares no code with it, agrees on how far the whole
box stretches to 0.1%.

**What it does not test.** Only linear elasticity and only the stress along the
load. The points on the pore's surface are read from voxels by linear
interpolation, which is where voxel methods lose most; a method may instead read
its own field and submit the numbers.
