# Coupon: cut it anywhere

*An experimental feature for [Materialite](https://github.com/nasa/materialite), in [an independent fork](https://github.com/GeorgeWeber/materialab). Not part of Materialite, and not endorsed by NASA.*

**Chance belongs to a place, so you can calculate just the piece you want of a material too big to calculate.**

![Two mosaics of copper-colored grains, each made of nine squares calculated separately. On the left no grain continues from one square into the next. On the right the grains cross the squares without any seam.](tiles.png)

*A slice through grown grains, calculated as nine separate squares that meet at the black ticks. On the left, with ordinary materials, every grain is cut off where its square ends. On the right, with `Part`, the squares fit: all <!--v:points-->14,400<!--/v--> points equal one calculation of the full picture.*

## What you write

```python
def process(material):   # any function from Material to Material
    material = material.create_voronoi(material.num_points / 125, label="grain")
    return material.run(GrainCoarseningModel(num_flip_attempts=10 * material.num_points))

nozzle = Part("nozzle.stl", spacing=0.05).run(process)   # nothing is calculated yet
region = nozzle.crop(x=[24, 25], y=[0, 1], z=[60, 61])   # an ordinary Material

for cube in nozzle.sample(20, size=1):                   # 20 random cubes inside it
    ...
```

## The one equation

A crop of the result is the result of a slightly larger crop:

```math
\mathrm{crop}_R\big(f(\mathrm{part})\big) \;=\; \mathrm{crop}_R\big(f(\mathrm{crop}_{R+b}(\mathrm{part}))\big)
```

$`f`$ is your process, $`R`$ the region you ask for, and $`b`$ a border that `Part` finds by itself. It holds because every point has its own *luck*, a random number set only by where the point is.

## Evidence

| Check | Result |
| --- | --- |
| Crops of grain structures against a much larger calculation | <!--v:identical-->223<!--/v--> of <!--v:crops-->224<!--/v--> identical |
| Grain growth in 16 short runs against one long run | identical |
| Stress in a crop, with `tolerance=0.05` | errors of <!--v:loose_low-->1.6<!--/v--> to <!--v:loose_high-->5.5<!--/v--> % |
| A 1 mm cube of a nozzle with <!--v:billions-->0.9<!--/v--> billion points | <!--v:seconds-->5<!--/v--> s |

## Limits

- Stress is close, not exact, because every grain feels all the others a little. `tolerance` says when to stop growing the border; it is not a bound on the error.
- The border search can stop too early. It did in <!--v:missed-->1<!--/v--> of <!--v:crops-->224<!--/v--> crops, with <!--v:wrong_points-->2<!--/v--> wrong points.
- The laser model can't be cropped yet. A model with its own random numbers has to learn to use luck first.

A tested prototype at commit [`ddf63e0`](https://github.com/GeorgeWeber/materialab/tree/ddf63e0).

**[Measurements, details and how to try it](DETAILS.md)** · [all reports](../README.md)

## References

Growing cells from points that follow from their location is a classic of computer graphics [1], and random numbers computed from a key, instead of drawn in turn, are established in parallel computing [2]. Here the two carry a whole Materialite process.

1. S. Worley, ["A cellular texture basis function"](https://cedric.cnam.fr/~cubaud/PROCEDURAL/worley.pdf), SIGGRAPH (1996).
2. J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw, ["Parallel random numbers: as easy as 1, 2, 3"](https://users.cs.utah.edu/~hari/teaching/bigdata/random123sc11.pdf), SC11 (2011).
