# Pore

**A cube with one spherical pore is pulled. What is the stress around the pore?**

The whole problem is in one file, [`pore.json`](../materialite/benchmarks/pore.json):
the cube, the pore, the material, the load, 39 points where the answer is wanted
and the reference answer. Your score is how far your 39 numbers are from the
reference on average, in percent of the applied stress. Lower is better.

```python
from materialite.benchmarks import benchmark

pore = benchmark("pore")
pore.run(my_model)          # any function from a Material to a Material
pore.score("answers.txt")   # or 39 numbers from any code, one per line
```

```
python -m materialite.benchmarks pore answers.txt
```

`my_model` gets the cube as 32 points per side, with the share of metal at each
point in the field `solid`. It returns the Material with the field `stress`, the
average over each point (zero where there is no metal).

![Stress on the skin of one pore](pore.png)

| Method | Size | Score |
|---|---|---|
| No pore at all | | 52.4 |
| Voxels, all or nothing | 32³ | 7.8 |
| Voxels, all or nothing | 64³ | 7.9 |
| Voxels, partly solid | 32³ | 6.5 |
| Voxels, partly solid | 64³ | 3.6 |
| Voxels, partly solid, rotated scheme | 32³ | 4.5 |
| Voxels, partly solid, rotated scheme | 64³ | 2.5 |
| Textbook formula for an infinite body | a formula | 2.7 |
| Finite elements fitted to the sphere | 171 unknowns | 10.9 |
| Finite elements fitted to the sphere | 915 unknowns | 0.8 |

The voxel rows use materialite's FFT solver; a partly solid point gets the
stiffness times its share of metal. [`pore_methods.py`](pore_methods.py) makes
this table and the picture.

**The reference** comes from high-order finite elements on a mesh that follows the
sphere ([`pore_reference.py`](pore_reference.py)), good to 0.0001 at every point.
The same code reproduces the exact solution for a cavity in an infinite body to
0.000002, and the FFT solver (64³, rotated scheme) agrees with it on how far the
whole box stretches to about 0.001%.

**What it does not test.** Only linear elasticity and only the stress along the
load. The points on the pore's surface are read from voxels by linear
interpolation, which is where voxel methods lose most; a method may instead read
its own field and submit the numbers.
