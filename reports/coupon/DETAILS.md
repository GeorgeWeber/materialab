# Coupon: how it works and what was measured

[← Back to the report](README.md)

## How it works

Every point of a `Part` has a field `luck`, one number in [0, 1) that depends only on its place and on the part's seed [3]. When a material has it, `create_voronoi`, `create_random_integer_field`, `assign_random_orientations` and `GrainCoarseningModel` take their chance from it. A step uses up the luck and leaves new luck behind, so that the next step gets other numbers.

`crop` calculates your region with more and more of its surroundings (4, 6, 9, 13, 19, 28, then 42 points), until what is added acts on every side of the calculated box but no longer on the region. If the region never settles, you get an error that says which field still changes.

| You write | What happens |
|---|---|
| `Part("nozzle.stl", spacing=0.05)` | A material inside a closed surface. Without a surface, an endless block. |
| `part.run(process)` | Adds a step. Nothing is calculated. |
| `part.crop(x, y, z)` | Calculates these ranges and returns an ordinary `Material`. |
| `part.crop(x, y, z, tolerance=0.05)` | Accepts changes of this size as the border grows, for stress. |
| `part.crop(x, y, z, border=13)` | Calculates once, with this border and no search. |
| `part.sample(20, size=1.0)` | Crops cubes at random places fully inside the shape, one after another. |

A model of your own takes its random numbers from `reroll(luck, 1)`, `reroll(luck, 2)` and so on, and leaves `reroll(luck, 0)` as the new luck.

## Measurements

All of this compares the software with itself, not with experiments. Measured on commit <!--v:feature-->`ddf63e0`<!--/v-->, compared with `main` at <!--v:main-->`41a99c5`<!--/v--> (Materialite 0.1.4).

### Crops against the whole

Each crop of 12 × 12 × 12 points is compared with the same points cut out of a much larger calculation. The grains are random Voronoi grains of the given width, or grains of 5 points after 10 sweeps of grain growth. A refused crop is one that ends in an error.

<!-- auto:crops -->

| Grains | Crops | Identical to the whole | Refused | Wrong points |
| --- | --: | --: | --: | --: |
| 3 points | 32 | 32 | 0 | 0 |
| 5 points | 32 | 32 | 0 | 0 |
| 8 points | 32 | 31 | 0 | 2 |
| 12 points | 32 | 32 | 0 | 0 |
| 20 points | 16 | 16 | 0 | 0 |
| 30 points | 16 | 16 | 0 | 0 |
| 5 points, then grown | 64 | 64 | 0 | 0 |

<!-- /auto -->

### Cutting time as well

Grain growth of 16 sweeps on 32 × 32 × 32 points, run in 2, 4 or 16 pieces, gives the same grains at every point as one run. During it <!--v:changed-->24<!--/v--> % of the points change grain.

### Does luck change the growth?

With luck, each point is picked for a flip by its own random clock, not from one stream of random numbers. After 40 sweeps on 48 × 48 × 48 points, this leaves <!--v:ratio-->0.988 ± 0.005<!--/v--> times as many grains as the model's own random numbers (mean and standard error of 8 runs).

### Stress

An elastic polycrystal is stretched by 0.1 %, and a crop of 16 × 16 × 16 points is compared with the same points from a calculation with 24 points more on every side. 16 seeds:

<!-- auto:stress -->

| `tolerance` | Median error | Range of errors |
| --- | --: | --: |
| 0.05 | 3.3 % | 1.6 to 5.5 % |
| 0.03 | 1.7 % | 0.6 to 2.4 % |

<!-- /auto -->

The large calculation is not exact either: it differs from a still larger one by up to <!--v:spread-->1.1<!--/v--> %.

### Steps that can't be cropped

A step that uses the whole box gives another result in every box. `crop` should then stop with an error:

<!-- auto:box -->

| A step that | Times it got through, of 24 |
| --- | --: |
| divides by the mean | 0 |
| divides by the maximum | 1 |
| ranks the points | 0 |
| uses a fixed random seed | 0 |

<!-- /auto -->

### A large part

A nozzle 120 mm long, at 0.05 mm between points, holds <!--v:billions-->0.9<!--/v--> billion points. A 1 mm cube of its wall (<!--v:cropped-->9,261<!--/v--> points in <!--v:nozzle_grains-->152<!--/v--> grains, after grain growth) took <!--v:seconds-->5<!--/v--> s, and <!--v:with_stress-->6<!--/v--> s with elastic stress (one thread, one machine). The shape is drawn by `nozzle_shape` in [`figures.py`](figures.py).

### Ordinary materials, tests and size

Seeded scripts that don't use a `Part` give <!--v:fields-->15<!--/v--> results that are identical to `main`, bit for bit.

<!-- auto:tests -->

| Tests | Result |
| --- | :-- |
| `tests/test_part.py` (new) | 20 passed |
| Whole suite on the branch | 414 passed, 2 failed, 2 errors, 2 skipped |
| Whole suite on `main` | 394 passed, 2 failed, 2 errors, 2 skipped |

<!-- /auto -->

(The failures are laser path tests that need the optional CuPy package.) The feature adds <!--v:added-->404<!--/v--> lines to `materialite/` and removes <!--v:removed-->21<!--/v-->.

## Limits

- Stress is close, not exact. `tolerance` is the change accepted as the border grows, not a bound on the error. Every crop is loaded in the same way, wherever it lies in the part.
- The border search can stop too early.
- A step that uses the whole box, such as dividing by the mean, can't be cropped. Dividing by the maximum got through <!--v:maximum-->1<!--/v--> times in 24.
- A model with its own random numbers has to learn to use luck. Grain growth has; the laser model has not, and cropping it gives an error.
- The shape has to be one closed surface. An open one gives an error, but bodies that overlap in a file can be filled wrongly without a warning.
- Each crop is calculated several times, unless you give `border`.

## How to try it

```bash
git clone https://github.com/GeorgeWeber/materialab
cd materialab
git checkout ddf63e0
pip install -e .
```

<!-- run -->
```python
import numpy as np
from materialite import Part
from materialite.models import GrainCoarseningModel

def process(material):
    material = material.create_voronoi(material.num_points / 125, label="grain")
    return material.run(GrainCoarseningModel(num_flip_attempts=10 * material.num_points))

part = Part(spacing=0.05).run(process)                  # an endless block, in mm
here = part.crop(x=[0, 1], y=[0, 1], z=[0, 1])
far = part.crop(x=[1000, 1001], y=[0, 1], z=[0, 1])     # a meter away
print(here.num_points, far.num_points)

for cube in part.sample(3, size=1.0):                   # three cubes at random places
    print(len(np.unique(cube.extract("grain"))), "grains")
```

To rebuild every figure, table and number on this page (about 10 minutes on 4 cores), check out the `reports` branch with `main` and `feature/coupon` fetched, and run:

```bash
python reports/build.py coupon
```

The code for each experiment is in [`figures.py`](figures.py), and its results are in [`results.json`](results.json).

## References

1. S. Worley, ["A cellular texture basis function"](https://cedric.cnam.fr/~cubaud/PROCEDURAL/worley.pdf), SIGGRAPH (1996).
2. J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw, ["Parallel random numbers: as easy as 1, 2, 3"](https://users.cs.utah.edu/~hari/teaching/bigdata/random123sc11.pdf), SC11 (2011).
3. G. L. Steele, D. Lea and C. H. Flood, "Fast splittable pseudorandom number generators", OOPSLA (2014): the generator, SplitMix64. [doi:10.1145/2660193.2660195](https://doi.org/10.1145/2660193.2660195)
