# Provenance: measurements and details

[← Back to the report](README.md)

## How it works

Restarting an analysis, and carrying its state into another, is well established in engineering codes [2, 3].

| You write | What happens |
|---|---|
| `material.run(model, remember=True)` | The result has one more field, `memory`. |
| `remembered.run(model)` | Starts from the memory and updates it. No option is needed. |
| `remembered.remove_field("memory")` | The next run starts from undeformed material again, and warns that the material was deformed before. |
| `forget(material, points)` | Makes those points new, for a model that remakes material without changing the crystal. |

A constitutive model takes part with one line, the names of the state variables that a time step starts from:

```python
class MyLaw:
    memory = ["plastic_strains", "yield_stresses"]
```

`Elastic`, `IsotropicElasticPlastic`, `ElasticViscoplastic` and `Multiphase` already do. A model without this line works as before, and stops with a clear message if it is asked to remember.

### What is remembered

`memory` is an ordinary field of the `Material`, with one row for each point: strain, stress, thermal strain, the strain at which the point became new material, the rotation of the crystal, two numbers that identify the constitutive law and its phase, and the state of that law. Cropping a `Material` crops its memory, and saving it saves the memory.

### What a continued run means

Strains add up over all runs. Prescribed stresses don't: the load schedule of the last run counts, so a component that was left under load and is now stress-free is released at once. The starting values of the law, such as `slip_resistance`, only count for new material.

### New material

A point is new where its crystal or its constitutive law differs from the remembered one. It starts without stress in its present shape, and with the starting values of the law. A warning says how many points are new, and if all of them are, the run stops with an error.

A law is the same if it is of the same class, starts from the same values, such as the slip resistance, and belongs to the same phase. Its other properties may change between runs, such as the stiffness for a run at another temperature.

Melting is one case that the rule can't see, because the same crystal may grow back, so `RosenthalSolidificationModel` and `ConvolutionModel` call `forget` for the points that they melt.

How much new grains soften the metal:

![Stress at 0.4 % stretch against the share of points taken over by another grain. It falls as more of the metal is new, and stays above the never compressed block in this range.](strength.svg)

*One block of 60 grains, 16 × 16 × 16 points, compressed by 2 %, unloaded, coarsened for longer and longer, then stretched by 0.4 %. With <!--v:share-->51<!--/v--> % of the points taken over, the stress is <!--v:regrown_stress-->403<!--/v--> MPa, against <!--v:worked_stress-->439<!--/v--> MPa with no growth and <!--v:fresh_stress-->378<!--/v--> MPa for a block never compressed.*

Published models don't all reset a new grain completely. For example, a full-field model of recrystallization in copper lets a new grain inherit 90 % of the geometrically necessary dislocation density and all of the statistically stored density [1, Section 2.5]. This feature has no such setting.

## Measurements

All of this compares the software with itself. It shows that a chain of runs behaves like one run, not that the constitutive models agree with experiments. Measured on commit <!--v:feature-->`0ea2e7d`<!--/v-->, compared with `main` at <!--v:main-->`41a99c5`<!--/v--> (Materialite 0.1.4).

### Two runs against one

Average stress in MPa along the pull at 0.6 % stretch, 12 × 12 × 12 points, 20 grains, tight solver tolerances. The last column is the largest difference between one run and two, at any point, in anything remembered, as a share of that quantity's largest value.

<!-- auto:halves -->

| Constitutive model | One run | Two runs, continued | Two runs, memory removed | Largest difference |
| --- | --: | --: | --: | --: |
| Elastic | 1273.1 | 1273.1 | 636.6 | 5×10⁻⁹ |
| Crystal, Voce hardening | 376.7 | 376.7 | 345.3 | 2×10⁻⁶ |
| Crystal, linear hardening | 357.7 | 357.7 | 339.1 | 3×10⁻⁶ |
| Crystal, Armstrong-Frederick | 496.3 | 496.3 | 383.9 | 2×10⁻⁷ |
| Crystal, no hardening | 344.3 | 344.3 | 335.3 | 2×10⁻⁶ |
| Isotropic, linear | 317.2 | 317.2 | 302.5 | 2×10⁻¹⁶ |
| Isotropic, Voce | 314.7 | 314.7 | 302.4 | 6×10⁻¹⁶ |
| Crystal matrix, stiff elastic ball | 411.8 | 411.8 | 368.9 | 2×10⁻⁶ |
| Crystal and isotropic layers | 343.1 | 343.1 | 319.9 | 2×10⁻⁶ |
| Crystal, heated by 60 degrees meanwhile | 366.6 | 366.6 | 335.0 | 2×10⁻⁶ |

<!-- /auto -->

### Harder cases

<!-- auto:harder -->

| Case | Result |
| --- | :-- |
| Stretch direction turns from z to x halfway | same as one run, within 2×10⁻⁵ |
| Stress-controlled load, in 2 runs | same as one run, within 6×10⁻⁸ |
| Strain cycle, in 4 runs | same as one run, within 2×10⁻⁵ |
| Solver's default tolerances instead of tight ones | same as one run, within 9×10⁻⁵ |
| Material pickled and loaded between runs | identical |

<!-- /auto -->

### When the time steps differ

The solver shortens a time step that does not converge. A second run begins without the solver's first guess from the step before, so it sometimes has to shorten a step that a single run gets through, and the answers then part. We stretched 100 small polycrystals (8 × 8 × 8 points, 12 grains, tight tolerances) by 0.4 %, once in one run and once in two.

- In <!--v:apart-->1 of 100<!--/v-->, the time steps differed. The stress was off by up to <!--v:apart_worst-->1.2<!--/v--> % of its largest value at the worst point, and by <!--v:apart_average-->0.2<!--/v--> % on average.
- In the others the steps were the same, and so was the stress at every point, within <!--v:alike_worst-->3×10⁻⁶<!--/v-->.

Remembering the first guess too would avoid this, but that guess is wrong for a region cut out of a larger block, whose surroundings are gone. So it is left out.

### Changing the load between runs

Changing which sides are free between runs also works, which a single run cannot do, because its load schedule fixes them. After a 2 % stretch along z, stretching along x gives <!--v:sideways-->441<!--/v--> MPa at 0.5 %, against <!--v:sideways_fresh-->374<!--/v--> MPa for undeformed metal.

### Nothing changes unless you ask

Ten constitutive setups, run twice in a row without `remember`, give <!--v:fields-->38<!--/v--> stress and strain fields that are identical to `main`, bit for bit.

The branch also contains three fixes that continued runs need. They can change other results:

- A run shorter than its first time step now ends at its end time. It used to take the whole step.
- A run no longer changes the first time step of its own `SmallStrainFFT`, which made later runs of the same model differ.
- In `IsotropicElasticPlastic`, a load that ends exactly at the yield limit can now be released. Rounding used to decide whether the point could unload.

<!-- auto:tests -->

| Tests | Result |
| --- | :-- |
| `tests/test_memory.py` (new) | 28 passed |
| Whole suite on the branch | 425 passed, 2 failed, 2 errors, 2 skipped |
| Whole suite on `main` | 394 passed, 2 failed, 2 errors, 2 skipped |

<!-- /auto -->

(The failures on both branches are laser path tests that need the optional CuPy package.)

### Cutting a region out of a deformed block

A region cut from a deformed block keeps its memory, so it can be studied on its own. To measure the error, a 32 × 32 × 32 block is stretched by 1 %, and then again by 0.5 %. The reference is the whole block doing both. The other runs do the second stretch on a smaller region around the central 12 × 12 × 12 points, where the error in stress is measured (mean norm of the difference over mean norm of the stress, averaged over two blocks, grains about 6 points wide).

<!-- auto:cut -->

| Second pull | Border (points) | Memory removed | Region deformed alone | Cut out with its memory |
| --- | --: | --: | --: | --: |
| along z | 2 | 29.6 % | 25.8 % | 20.9 % |
| along z | 4 | 24.3 % | 18.0 % | 13.8 % |
| along z | 6 | 20.7 % | 11.6 % | 9.0 % |
| along x | 2 | 23.7 % | 20.5 % | 20.6 % |
| along x | 4 | 19.2 % | 14.4 % | 14.7 % |
| along x | 6 | 15.9 % | 9.1 % | 9.4 % |

<!-- /auto -->

Along z, the region cut out with its memory is closer to the whole block than the region deformed alone. Along x, the two are within half a point of each other. Removing the memory is worse than both in every row. What error remains comes largely from the missing surroundings: a region deformed alone has it too, and it shrinks as the border grows.

### Cost

| Cost | Measured |
|---|---|
| Memory | <!--v:bytes-->528<!--/v--> bytes per point for crystal plasticity, against 96 for stress and strain. For 128 × 128 × 128 points that is <!--v:gigabytes-->1.1<!--/v--> GB. |
| Run time, 32 × 32 × 32 points | No difference beyond the noise: <!--v:kept_seconds-->5.7<!--/v--> s remembering, <!--v:plain_seconds-->5.8<!--/v--> s without (medians of 7 runs each, single runs from <!--v:fastest-->5.0<!--/v--> to <!--v:slowest-->7.2<!--/v--> s, one machine) |
| Code | <!--v:added-->264<!--/v--> lines added and <!--v:removed-->7<!--/v--> removed in `materialite/`, including the three fixes above |

## Limits

- Only `SmallStrainFFT` reads and updates the memory. The Taylor model and the decoupled elasticity model warn and ignore it, and the two GPU laser models refuse a material that has one.
- A point is either new or unchanged. A crystal turned on purpose counts as new, and hardening cannot be lowered in part.
- "Same as one run" assumes the same time steps, and holds to within the solver's tolerances. The length of the step is not remembered: if the solver had to shorten it in the first run, the second run begins with the long one again. See [When the time steps differ](#when-the-time-steps-differ).
- A region cut out of a deformed block is out of balance with its new surroundings, so its stresses change at the start of the next run.
- The measurements here go up to 32 × 32 × 32 points. Memory is counted from array sizes, not measured in a running process.
- The rule for new material has not been compared with experiments.

## How to try it

```bash
git clone https://github.com/GeorgeWeber/materialab
cd materialab
git checkout 0ea2e7d
pip install -e .
```

<!-- run -->
```python
import numpy as np
from materialite import Material, Order4SymmetricTensor, SlipSystem
from materialite.models.small_strain_fft import (
    ElasticViscoplastic, LoadSchedule, SmallStrainFFT, voce,
)

rng = np.random.default_rng(0)
material = (
    Material(dimensions=[8, 8, 8])
    .create_voronoi(num_regions=6, rng=rng)
    .assign_random_orientations(rng=rng)
)
law = ElasticViscoplastic(
    stiffness=Order4SymmetricTensor.from_cubic_constants(C11=250e3, C12=140e3, C44=120e3),
    slip_systems=SlipSystem.octahedral(),
    reference_slip_rate=1.0,
    rate_exponent=10.0,
    slip_resistance=143.0,
    hardening_function=voce,
    hardening_properties={"tau_1": 50.0, "theta_0": 1450.0, "theta_1": 95.0},
)

def pull(start, end):
    schedule = LoadSchedule.from_constant_uniaxial_strain_rate(1.0, "z")
    return SmallStrainFFT(schedule, start_time=start, end_time=end,
                          initial_time_increment=0.001, constitutive_model=law)

first = material.run(pull(0.0, 0.003), remember=True)
second = first.run(pull(0.003, 0.006))  # continues from the first
print(second.extract("stress").mean().cartesian[2, 2], "MPa")
```

A longer walk through, with grain growth between two runs, is in the demo notebook [`remembering.ipynb`](https://github.com/GeorgeWeber/materialab/blob/0ea2e7d/docs/_sources/demos/remembering.ipynb).

To rebuild every figure, table and number on this page (about 15 minutes on 4 cores), check out the `reports` branch with `main` and `feature/continue-steps` fetched, and run:

```bash
python reports/build.py provenance
```

The code for each experiment is in [`figures.py`](figures.py), and its results are in [`results.json`](results.json).

## References

1. P. Zhao, T. S. E. Low, Y. Wang and S. R. Niezgoda, "An integrated full-field model of concurrent plastic deformation and microstructure evolution: application to 3D simulation of dynamic recrystallization in polycrystalline copper". [arXiv:1509.04953](https://arxiv.org/abs/1509.04953)
2. Abaqus Analysis User's Guide, ["Restarting an analysis"](https://ceae-server.colorado.edu/v2016/books/usb/pt04ch09s01aus54.html) and ["Transferring results between Abaqus analyses"](https://ceae-server.colorado.edu/v2016/books/usb/pt04ch09s02aus55.html).
3. DAMASK, [grid solver load case files](https://damask.mpie.de/documentation/file_formats/grid_solver.html) (`f_restart`).
