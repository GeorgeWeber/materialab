# Provenance: metal that remembers

*An experimental feature for [Materialite](https://github.com/nasa/materialite), in [an independent fork](https://github.com/GeorgeWeber/materialab). Not part of Materialite, and not endorsed by NASA.*

**Two runs equal one run: a `Material` can now remember how it was deformed, and the next stress simulation starts from there.**

![Four views of one polycrystal. After compression every grain holds a pattern of slip. As grains grow, their moving boundaries leave white, unslipped crystal behind.](memory.png)

*A polycrystal compressed by 2 %, then left to grow. Darker means more slip remembered (black is <!--v:darkest-->10<!--/v--> % or more). Where a grain has grown over its neighbor, the metal is new again. The next stress simulation can start from any of these.*

## What you write

```python
rolled = material.run(roll, remember=True)   # ask once
grown  = rolled.run(grain_growth)            # any model in between
result = grown.run(pull)                     # starts where the metal left off
```

One rule: where the crystal or its constitutive law changed, the point is new material, without stress or hardening, and a warning says how many points that is. To make your own constitutive law rememberable, you add one line to it, such as `memory = ["plastic_strains", "yield_stresses"]`.

## The one equation

A run stopped halfway and picked up again is the same run, if both take the same time steps:

```math
\mathrm{run}_{t \to T} \circ \mathrm{run}_{0 \to t} \;=\; \mathrm{run}_{0 \to T}
```

It holds because the `Material` carries everything a time step needs from the past, in one field called `memory`.

## Evidence

![Stress against stretch. A second run that continues follows the single long run. With the memory removed, the metal starts again from zero stress.](curve.svg)

For ten constitutive setups, one run and two agree to <!--v:worst-->3×10⁻⁶<!--/v--> at every point. Scripts that don't ask to remember get results identical to Materialite 0.1.4, bit for bit, except where [three fixes](DETAILS.md#nothing-changes-unless-you-ask) apply.

## Limits

- Time steps are not remembered. If the solver has to shorten a step in the second run but not in the single run, the answers differ. That happened in <!--v:apart-->1 of 100<!--/v--> small polycrystals, by <!--v:apart_worst-->1.2<!--/v--> % of the largest stress at the worst point. The others agreed to <!--v:alike_worst-->3×10⁻⁶<!--/v-->.
- A point is either new or unchanged, a rule not yet compared with experiments. A crystal turned on purpose counts as new, and there is no partial softening.
- Only the FFT stress solver uses the memory. The Taylor and decoupled elasticity models warn that they ignore it.

A tested prototype at commit [`0ea2e7d`](https://github.com/GeorgeWeber/materialab/tree/0ea2e7d).

**[Measurements, details and how to try it](DETAILS.md)** · [all reports](../README.md)

## References

Restarting from saved state is long established [3]. Here the saved state is part of the microstructure: cropping a `Material` crops it, and new grains start without it.

1. H. Moulinec and P. Suquet, Computer Methods in Applied Mechanics and Engineering (1998): the FFT method. [doi:10.1016/S0045-7825(97)00218-1](https://doi.org/10.1016/S0045-7825(97)00218-1)
2. R. A. Lebensohn, A. K. Kanjarla and P. Eisenlohr, International Journal of Plasticity 32–33, 59–69 (2012): the elasto-viscoplastic form used here. [doi:10.1016/j.ijplas.2011.12.005](https://doi.org/10.1016/j.ijplas.2011.12.005)
3. MOOSE, ["Restart and Recover"](https://mooseframework.inl.gov/releases/moose/2024-03-08/application_usage/restart_recover.html).
