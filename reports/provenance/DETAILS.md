# Provenance: measurements and details

[← Back to the report](README.md)

## Arguments

| Argument of `run` | Value | Meaning |
|---|---|---|
| `keep_history` | not given | Continue if the `Material` has a history. Otherwise start from undeformed metal, with a warning if it already has strains. |
| | `True` | As above, and return the history. |
| | `False` | Start from undeformed metal and remove the history. |
| `changed_crystals` | not given | Stop with an error if an orientation changed since the last run and the model has hardening. |
| | `"soft"` | A new crystal grew there: keep the change of shape, lose the hardening. |
| | `"keep"` | It is the same crystal: keep both. |

A constitutive model takes part by naming its state variables and by accepting starting values:

```python
from materialite.models.small_strain_fft.history import HARDENING, SHAPE

class MyLaw:
    history_variables = {"plastic_strains": SHAPE, "yield_stresses": HARDENING}

    def initialize(self, orientations, history=None):
        ...   # start from history["plastic_strains"] and so on, when history is given
```

`Elastic`, `IsotropicElasticPlastic`, `ElasticViscoplastic` and `Multiphase` already do. A model without `history_variables` works as before, and stops with a clear message if it is asked to keep a history.

### Where the state is kept

It is kept in ordinary fields of the `Material`, so it is cropped, plotted, saved and changed like any other field.

| Field | Contents | If a new crystal grows there (`"soft"`) |
|---|---|---|
| `history_strain`, `history_stress`, `history_thermal_strain` | Where the last run ended | Kept |
| `history_plastic_strains` | Permanent change of shape | Kept |
| `history_slip_resistances` | Resistance of each slip system | Starts again |
| `history_slip_system_shear_strains`, `history_accumulated_slip` | Slip on each system, and their total | Starts again |
| `history_orientation` | The crystal this history belongs to | Used to notice the change |

(The isotropic model keeps `yield_stresses` and `eq_plastic_strains` in place of the slip fields. An elastic model adds none.)

Plastic strain is stored in the axes of the sample, $`\boldsymbol\varepsilon^{p}_{\text{sample}} = \mathbf{Q}\, \boldsymbol\varepsilon^{p}_{\text{crystal}} \mathbf{Q}^{T}`$, where $`\mathbf{Q}`$ is the orientation. A change of shape therefore keeps its meaning when a different crystal takes over the point.

### What a continued run means

Strains count from the first run. A strain-controlled load adds to the strain the material already has. A stress-controlled component takes its value from the new load schedule in the first time step, so a component that was left under load and is now stress-free is released at once.

### New crystals

When a grain grows, its crystal takes over points that belonged to a neighbor. The change of shape of that material remains, but what happens to its hardening is a modeling choice, so there is no default.

The choice matters:

![Stress at 0.4 % stretch against the share of points taken over. With "keep" it stays nearly level. With "soft" it falls.](strength.svg)

*One block of 60 grains, 16 × 16 × 16 points, compressed by 2 %, unloaded, coarsened for longer and longer, then stretched by 0.4 %. With <!--v:share-->51<!--/v--> % of the points taken over, the two rules differ by <!--v:swing-->42<!--/v--> MPa.*

Published models do not all reset to zero. For example, a full-field model of recrystallization in copper lets a new grain inherit 90 % of the geometrically necessary dislocation density and all of the statistically stored density [1, Section 2.5]. A rule in between `"soft"` and `"keep"` can be applied by editing the history fields before the next run.

## Measurements

All of this compares the software with itself. It shows that a chain of runs behaves like one run, not that the constitutive models agree with experiments. Measured on commit <!--v:feature-->`c7cf4f6`<!--/v-->, compared with `main` at <!--v:main-->`41a99c5`<!--/v--> (Materialite 0.1.4).

### Two runs against one

Average stress in MPa along the pull at 0.6 % stretch, 12 × 12 × 12 points, 20 grains, tight solver tolerances. The last column is the largest difference between one run and two, at any point, in any history field, as a share of that field's largest value.

<!-- auto:halves -->

| Constitutive model | One run | Two runs, history kept | Two runs, no history | Largest difference |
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
| Stretch direction turns from z to x halfway | same as one run, within 6×10⁻⁶ |
| Stress-controlled load, in 2 runs | same as one run, within 5×10⁻⁸ |
| Strain cycle, in 4 runs | same as one run, within 2×10⁻⁵ |
| Solver's default tolerances instead of tight ones | same as one run, within 9×10⁻⁵ |
| Material pickled and loaded between runs | identical |

<!-- /auto -->

Changing which sides are free between runs also works, which a single run cannot do, because its load schedule fixes them. After a 2 % stretch along z, stretching along x gives <!--v:sideways-->441<!--/v--> MPa at 0.5 %, against <!--v:sideways_fresh-->374<!--/v--> MPa for undeformed metal.

### Nothing changes unless you ask

Ten constitutive setups, run twice in a row without `keep_history`, give <!--v:fields-->38<!--/v--> stress and strain fields that are identical to `main`, bit for bit.

<!-- auto:tests -->

| Tests | Result |
| --- | :-- |
| `tests/test_history.py` (new) | 20 passed |
| Whole suite on the branch | 414 passed, 2 failed, 2 errors, 2 skipped |
| Whole suite on `main` | 394 passed, 2 failed, 2 errors, 2 skipped |

<!-- /auto -->

(The failures on both branches are laser path tests that need the optional CuPy package.)

### Cutting a region out of a deformed block

A region cut from a deformed block keeps its history, so it can be studied on its own. To measure the error, a 32 × 32 × 32 block is stretched by 1 %, and then again by 0.5 %. The reference is the whole block doing both. The other runs do the second stretch on a smaller region around the central 12 × 12 × 12 points, where the error in stress is measured (mean norm of the difference over mean norm of the stress, averaged over two blocks, grains about 6 points wide).

<!-- auto:cut -->

| Second pull | Border (points) | History ignored | Region deformed alone | Cut out with its history |
| --- | --: | --: | --: | --: |
| along z | 2 | 29.6 % | 25.8 % | 20.9 % |
| along z | 4 | 24.3 % | 18.0 % | 13.8 % |
| along z | 6 | 20.7 % | 11.6 % | 9.0 % |
| along x | 2 | 23.7 % | 20.5 % | 20.6 % |
| along x | 4 | 19.2 % | 14.4 % | 14.7 % |
| along x | 6 | 15.9 % | 9.1 % | 9.4 % |

<!-- /auto -->

Along z, the region cut out with its history is closer to the whole block than the region deformed alone. Along x, the two are within half a point of each other. Dropping the history is worse than both in every row. What error remains comes largely from the missing surroundings: a region deformed alone has it too, and it shrinks as the border grows.

### Cost

| Cost | Measured |
|---|---|
| Memory | <!--v:bytes-->464<!--/v--> bytes per point for crystal plasticity, against 96 for stress and strain. For 128 × 128 × 128 points that is <!--v:gigabytes-->1.0<!--/v--> GB. |
| Run time, 32 × 32 × 32 points | <!--v:kept_seconds-->7.8<!--/v--> s keeping the history, <!--v:plain_seconds-->7.4<!--/v--> s without (median of 3 runs, one machine) |
| Code | <!--v:added-->341<!--/v--> lines added and <!--v:removed-->29<!--/v--> removed in `materialite/` |

## Limits

- Only `SmallStrainFFT` reads and updates the history. The Taylor model and the decoupled elasticity model ignore it, and grain growth and laser models carry the fields along without acting on them.
- A changed crystal is noticed by its orientation. A neighbor with the same orientation that takes over a point goes unnoticed.
- Melting and freezing have no rule yet. A point that needs state it never had stops the run with an error.
- "Same as one run" assumes the same time steps and applies to within the solver's tolerances.
- Nothing larger than 32 × 32 × 32 points was tried. Memory is counted from array sizes, not measured in a running process.
- The `"soft"` and `"keep"` rules have not been compared with experiments.

## How to try it

```bash
git clone https://github.com/GeorgeWeber/materialab
cd materialab
git checkout c7cf4f6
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

first = material.run(pull(0.0, 0.003), keep_history=True)
second = first.run(pull(0.003, 0.006))  # continues from the first
print(second.extract("stress").mean().cartesian[2, 2], "MPa")
```

To rebuild every figure, table and number on this page (about 15 minutes on 4 cores), check out the `reports` branch with `main` and `feature/continue-steps` fetched, and run:

```bash
python reports/build.py provenance
```

The code for each experiment is in [`figures.py`](figures.py), and its results are in [`results.json`](results.json).

## References

1. P. Zhao, T. S. E. Low, Y. Wang and S. R. Niezgoda, "An integrated full-field model of concurrent plastic deformation and microstructure evolution: application to 3D simulation of dynamic recrystallization in polycrystalline copper". [arXiv:1509.04953](https://arxiv.org/abs/1509.04953)
2. Abaqus Analysis User's Guide, ["Restarting an analysis"](https://ceae-server.colorado.edu/v2016/books/usb/pt04ch09s01aus54.html) and ["Transferring results between Abaqus analyses"](https://ceae-server.colorado.edu/v2016/books/usb/pt04ch09s02aus55.html).
3. DAMASK, [grid solver load case files](https://damask.mpie.de/documentation/file_formats/grid_solver.html) (`f_restart`).
