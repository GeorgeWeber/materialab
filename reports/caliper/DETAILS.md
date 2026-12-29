# Caliper: method, measurements and details

[← Back to the report](README.md)

## The argument

`stress_error_tolerance` of `SmallStrainFFT`'s `run` is the error accepted in the stress field, as a fraction of the stress. It must be at least 0.001, because the solver's own tolerances are too coarse for less. Without the argument the solver steps as before. Plasticity is integrated step by step in time [1, 2], and by default a step is shortened only when the solver fails to converge, so a step that converges is accepted however long it is.

`Elastic`, `IsotropicElasticPlastic`, `ElasticViscoplastic` and `Multiphase` work with it. Another constitutive model must keep its history in `state_variables`, replacing entries and not editing arrays in place, so that a step can be undone.

## How it works

Each step of length $`h`$ is solved twice from the same starting state: once whole, giving $`\boldsymbol\sigma_1`$, and once as two halves, giving $`\boldsymbol\sigma_2`$. Their difference estimates the error of the step. This is the classical method of step doubling [3].

One more check is needed. If all the yielding of a step happens in one of its halves, the two answers can agree and both be wrong. So the solver also compares the stress relaxed by inelastic strain in each half, $`\mathbf{R}_k = \mathbb{C} : \Delta\boldsymbol\varepsilon_k - \Delta\boldsymbol\sigma_k`$, where $`\Delta\boldsymbol\varepsilon_k`$ is the change of strain (without thermal strain) in half $`k`$:

```math
e = \frac{\max\left( \lVert \boldsymbol\sigma_2 - \boldsymbol\sigma_1 \rVert,\; \lVert \mathbf{R}_2 - \mathbf{R}_1 \rVert \right)}{s}
```

The norm is the root mean square over all points and $`s`$ is the largest stress so far. The step is kept if $`e \le \tau^{*}`$, and the next one is scaled from the error just seen:

```math
\tau^{*} = \tau \min\left(1, \frac{\tau}{0.01}\right),
\qquad
h_{\text{next}} = 0.9\, h \sqrt{\tau^{*} / e}
```

(with the growth or cut of one step limited). Here $`\tau`$ is the tolerance asked for. The limit on one step, $`\tau^{*}`$, falls with the square of $`\tau`$ because errors add up: the error of one step grows with $`h^2`$ and the number of steps with $`1/h`$, so the error of the whole run grows with $`h`$. The value 0.01 in $`\tau^{*}`$ comes from measurements, so **the tolerance is a calibrated goal, not a proven bound**.

Before a step is solved, it is also shortened until the load and temperature change almost linearly across it, judged at its quarter points.

The figure shows the steps taken for one polycrystal pulled to 1 % strain with 1 % asked. Steps are short where yielding sets in and grow once the flow is steady: <!--v:kept-->16<!--/v--> steps were kept and <!--v:thrown-->7<!--/v--> thrown away.

![Stress against strain, and below it the length of each step tried. Steps are short around yield and long afterwards.](trace.svg)

## Measurements

The true error is measured against a reference: two fine runs (200 and 400 equal steps) extrapolated to zero step length. In the 20 cases, the two fine runs differ by at most <!--v:reference-->0.044 %<!--/v-->.

### Twenty cases

Crystal plasticity with and without hardening and isotropic two-phase plasticity (each on two polycrystals of 10 grains, at 0.2, 0.4 and 1 % strain), and a hard ball in a soft matrix (at 0.4 and 1 %). All on 8 × 8 × 8 points.

<!-- auto:cases -->

| Error asked for | True error over asked: median / worst | Time over best equal steps: median | Run time: median / longest |
| --- | --: | --: | --: |
| 3 % | 0.18 / 0.54 | 4.2× (20 cases) | 1.5 / 48.1 s |
| 1 % | 0.34 / 0.97 | 5.3× (20 cases) | 1.7 / 59.9 s |
| 0.3 % | 0.42 / 0.85 | 5.2× (20 cases) | 2.9 / 60.4 s |
| 0.1 % | 0.42 / 0.86 | 6.2× (13 cases) | 6.4 / 95.9 s |

<!-- /auto -->

The largest share of the tolerance used by any run was <!--v:worst_share-->0.97<!--/v-->. "Best equal steps" is the smallest number from 1, 2, 4, 5, 10, 20, 40, 50 and 100 that reaches the same error, chosen by looking at the reference. Timings were taken with four single-threaded runs sharing a 4-core machine.

One case in detail shows the trade. Equal steps are cheaper for anyone who already knows how many they need. The error target pays for finding out.

![True error against run time for one case, for equal steps and for the error target. Equal steps reach a given error sooner.](cost.svg)

*Crystal plasticity without hardening, 0.4 % strain. Grey: equal steps, labeled with their number. Blue: the error target, labeled with the error asked.*

### Finer grids

One case (crystal plasticity without hardening, 0.4 % strain, the same 10 grains) at three resolutions. Each cell is the true error and the run time on one thread.

<!-- auto:grids -->

| Points a side | One step (default) | Asked 1 % | 4 equal steps | 8 equal steps |
| --- | --: | --: | --: | --: |
| 8 | 7.1 %, 0.1 s | 0.38 %, 1.4 s | 1.6 %, 0.2 s | 0.81 %, 0.3 s |
| 16 | 7.2 %, 0.8 s | 0.37 %, 7.6 s | 1.6 %, 1.1 s | 0.82 %, 1.6 s |
| 32 | 3.1 %, 18.6 s | 0.36 %, 90.1 s | 1.6 %, 10.8 s | 0.82 %, 13.2 s |

<!-- /auto -->

### Heating

With no load, a polycrystal whose grains expand differently in different directions is heated by 300 degrees. One step is off by <!--v:thermal_one-->5.4 %<!--/v-->; with 1 % asked the error is <!--v:thermal_target-->0.56 %<!--/v-->.

### What it cannot see

The load is only looked at at the quarter points of a step. A load that goes up to 0.4 % strain and back again before the first quarter of the run is missed by a run with 1 % asked, which returns an error of <!--v:blind_alone-->100 %<!--/v-->. `max_time_increment` alone does not help, because it does not shorten the first step (error <!--v:blind_only_max-->100 %<!--/v-->). Setting both it and `initial_time_increment` to one sixteenth of the run brings the error to <!--v:blind_limited-->0.7 %<!--/v-->. Set both whenever a load turns around.

### Runs that don't ask

The branch also carries three solver fixes that the error target relies on: the linear solve no longer stalls on very small steps, a load step that is far too large is halved instead of crashing, and a check of rotated tensors allows for rounding. Of <!--v:runs-->24<!--/v--> runs without the argument, <!--v:failed-->3<!--/v--> crash on `main`, or do not finish there within two minutes. All of those finish on the branch. Of the other <!--v:compared-->21<!--/v-->, <!--v:identical-->15<!--/v--> give stresses identical to `main`, and the others differ by at most <!--v:largest-->2×10⁻⁷<!--/v--> of the stress.

<!-- auto:tests -->

| Tests | Result |
| --- | :-- |
| `tests/test_step_error_target.py` (new) | 19 passed |
| Whole suite on the branch | 420 passed, 2 failed, 2 errors, 2 skipped |
| Whole suite on `main` | 394 passed, 2 failed, 2 errors, 2 skipped |

<!-- /auto -->

(The failures are laser path tests that need the optional CuPy package.)

## Limits

- The tolerance is calibrated on the cases above. It is not a bound, and a new material or load could exceed it.
- A load or temperature that leaves and returns between the quarter points of a step is not seen.
- At 32 points a side, the single step of the grid study fails to converge and is halved, which is why its error is lower than on the coarser grids.
- Each step costs at least three solves. An elastic run, which needs one, costs about three times as much.
- No estimate of the error is returned. Runs with equal or hand-set steps are not checked.
- Accuracy was measured on up to 32 × 32 × 32 points for one case, and on 8 × 8 × 8 for the others. Armstrong-Frederick hardening can be rolled back, but its accuracy was not measured.
- It is the error of time stepping only. The error from the grid resolution is not estimated.

## How to try it

A prototype, tested but not reviewed by the Materialite maintainers. Measured on commit <!--v:feature-->`89834ab`<!--/v-->, compared with `main` at <!--v:main-->`41a99c5`<!--/v--> (Materialite 0.1.4). The branch changes <!--v:added-->301<!--/v--> lines in and removes <!--v:removed-->14<!--/v--> lines from `materialite/`, the three fixes included.

```bash
git clone https://github.com/GeorgeWeber/materialab
cd materialab
git checkout 89834ab
pip install -e .
```

<!-- run -->
```python
import numpy as np
from materialite import Material, Order4SymmetricTensor, SlipSystem
from materialite.models.small_strain_fft import (
    ElasticViscoplastic, LoadSchedule, SmallStrainFFT, perfect_plasticity,
)

rng = np.random.default_rng(0)
material = (
    Material(dimensions=[8, 8, 8])
    .create_voronoi(num_regions=10, rng=rng)
    .assign_random_orientations(rng=rng)
)
law = ElasticViscoplastic(
    stiffness=Order4SymmetricTensor.from_cubic_constants(168e3, 121e3, 75e3),
    slip_systems=SlipSystem.octahedral(),
    reference_slip_rate=1.0,
    rate_exponent=10.0,
    slip_resistance=100.0,
    hardening_function=perfect_plasticity,
    hardening_properties=None,
)
schedule = LoadSchedule.from_constant_uniaxial_strain_rate(1.0, "z")
solver = SmallStrainFFT(schedule, end_time=0.004, constitutive_model=law)

for options in ({}, {"stress_error_tolerance": 0.01}):
    result = material.run(solver, **options)
    print(options, result.extract("stress").mean().cartesian[2, 2], "MPa")
```

To rebuild every figure, table and number on this page (about 20 minutes on 4 cores), check out the `reports` branch with `main` and `feature/step-error-target` fetched, and run:

```bash
python reports/build.py caliper
```

The code for each experiment is in [`figures.py`](figures.py), and its results are in [`results.json`](results.json).

## References

Choosing time steps from an error estimate is long established: step doubling is available in MOOSE [3], error-controlled substepping is used to integrate elastoplastic models at a material point [4], and Abaqus limits increments by a creep strain error tolerance [5]. What is particular here is that the whole full-field solve is doubled, that a second estimate watches for yielding inside a step, and that the number asked for is meant as the error of the run.

1. H. Moulinec and P. Suquet, "A numerical method for computing the overall response of nonlinear composites with complex microstructure", Computer Methods in Applied Mechanics and Engineering (1998). [doi:10.1016/S0045-7825(97)00218-1](https://doi.org/10.1016/S0045-7825(97)00218-1)
2. R. A. Lebensohn, A. K. Kanjarla and P. Eisenlohr, "An elasto-viscoplastic formulation based on fast Fourier transforms for the prediction of micromechanical fields in polycrystalline materials", International Journal of Plasticity 32–33, 59–69 (2012). [doi:10.1016/j.ijplas.2011.12.005](https://doi.org/10.1016/j.ijplas.2011.12.005)
3. MOOSE, ["DT2" time stepper](https://mooseframework.inl.gov/releases/moose/2022-06-10/source/timesteppers/DT2.html).
4. S. W. Sloan, A. J. Abbo and D. Sheng, ["Refined explicit integration of elastoplastic models with automatic error control"](https://www.newcastle.edu.au/__data/assets/pdf_file/0019/22771/67_Refined-explicit-integration-of-elastoplastic-models-with-automatic-error-control.pdf), Engineering Computations 18, 121–154 (2001).
5. Abaqus Analysis User's Guide, ["Rate-dependent plasticity: creep and swelling"](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-visco.htm).
