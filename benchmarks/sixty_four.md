# Sixty-four

**64 grains are pulled to 1% and pushed back. How much stress does each grain carry?**

This page is the whole problem, so any code can enter. The same numbers, with the
reference answer, are in [`sixty_four.json`](../materialite/benchmarks/sixty_four.json).

## The problem

**Box.** A periodic cube of 4 × 4 × 4 equal, cube-shaped grains. Grain
`n = 16 i + 4 j + k`, with `i, j, k = 0..3` counting along x, y, z. Nothing has a
length scale, so the box may have any size.

**Orientations.** One row of Bunge Euler angles (φ1, Φ, φ2) in degrees per grain,
`angles` in the file. To check your convention: the crystal axis [001] points
along (sin φ1 sin Φ, −cos φ1 sin Φ, cos Φ).

**Material.** A face-centred cubic metal at small strain, the same in every grain:

```
strain        ε = εe + εp
stress        σ = C : εe          cubic: C11 = 168400, C12 = 121400, C44 = 75400 MPa
resolved      τs = σ : sym(ms ⊗ ns)        for the 12 slip systems {111}<110>,
                                           ms and ns unit vectors
slip rate     γ̇s = γ̇0 |τs / g|^n sign(τs)  γ̇0 = 0.001 /s,  n = 10
plastic       ε̇p = Σs γ̇s sym(ms ⊗ ns)
hardening     ġ = h Σs |γ̇s|                one g per material point,
                                           g = 20 MPa at the start,  h = 200 MPa
```

C44 is the shear stiffness: σ23 = 2 C44 εe23.

**Loading.** Everything starts at zero. The box's mean strain εzz rises at
0.001 /s to 0.01 at t = 10 s, then falls at the same rate to 0 at t = 20 s. All
other mean stresses stay zero. Stress is in equilibrium (div σ = 0) and the
displacement is the mean strain plus a periodic part.

**Answer.** The volume average of σzz over each grain, at t = 10 s and at
t = 20 s: a text file of 64 lines, one per grain in order, two numbers each.

**Score.** The mean distance of your 128 numbers from the reference, in percent
of the box's mean stress after the pull. Lower is better.

```
python -m materialite.benchmarks sixty-four answers.txt
```

## With materialite

```python
from materialite.benchmarks import SixtyFour
from materialite.models.small_strain_fft import SmallStrainFFT

problem = SixtyFour()                     # SixtyFour(points_per_side=32) for finer
model = SmallStrainFFT(
    problem.load_schedule,
    end_time=20,
    initial_time_increment=0.2,
    constitutive_model=problem.constitutive_model,
)
solved = problem.material.run(model, output_times=problem.times, G_type="rotated")
problem.score(solved)
```

`problem.material` carries the fields `grain` and `orientation`.

## Scores

| Method | Size | Score |
|---|---|---|
| Every grain strained like the whole box (Taylor) | 64 points | 18.7 |
| The right mean stress, the same in every grain | | 10.5 |
| FFT, 2 points across a grain | 8³ | 7.4 |
| Finite elements, 1 brick across a grain | 4³ bricks | 6.8 |
| FFT, 4 across | 16³ | 3.3 |
| Finite elements, 2 across | 8³ bricks | 2.4 |
| FFT, 8 across | 32³ | 1.6 |
| FFT, 4 across, rotated scheme † | 16³ | 0.33 |
| FFT, 4 across, rotated scheme, a third of the time steps † | 16³ | 0.33 |
| FFT, 8 across, rotated scheme † | 32³ | 0.09 |

The FFT rows are materialite's solver, with its default scheme or its rotated
one. On this problem the choice of scheme matters more than doubling the grid.

† These rows need the materialite fix that keeps the Nyquist frequencies in the
rotated scheme. Without it they are 0.49, 0.49 and 0.10. The reference's own FFT
run was made without it: the fix moves the answers on average by 0.31 on 16³ and
by 0.07 on 32³.

![Stress carried by each grain](sixty_four.png)

[`sixty_four_methods.py`](sixty_four_methods.py) makes the table and the picture.

## How far to trust the reference

The reference is the mean of two solutions that share no code: materialite's FFT
solver (64³ points, rotated scheme) and 27-node finite elements written for this
benchmark (48³ bricks, [`sixty_four_fem.py`](sixty_four_fem.py)). Both use 0.2 s
steps. In the units of the score:

| Check | Average per grain | Worst grain |
|---|---|---|
| FFT against finite elements, finest of each | 0.09 | 0.25 |
| FFT, 32³ to 64³ | 0.09 | 0.27 |
| Finite elements, 32³ to 48³ bricks | 0.11 | 0.31 |
| Both extrapolated to an endlessly fine grid, against each other | 0.03 | 0.12 |
| The reference against that extrapolation | 0.06 | 0.17 |

So **a score below about 0.1 means nothing more**. No outside code has solved the
problem yet. If yours settles somewhere else as you refine it, please say so.

## What it does not test

Only the average stress in each grain, at small strain, with one simple material
model and grain boundaries that lie on any voxel grid. It says nothing about
peaks at boundaries, about meshing curved grains, or about whether the model
describes a real metal. **It does not test time stepping either:** with a third as
many steps the answer moves by only 0.01.
