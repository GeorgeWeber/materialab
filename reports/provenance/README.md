# Provenance: metal that remembers

*An experimental feature for [Materialite](https://github.com/nasa/materialite), in [an independent fork](https://github.com/GeorgeWeber/materialab). Not part of Materialite, and not endorsed by NASA.*

**A simulation should start from what the metal has already been through, so the `Material` now carries its own past.**

![Four views of one polycrystal. After compression every grain holds a pattern of slip. As grains grow, their moving boundaries leave white, unslipped crystal behind.](memory.png)

*A polycrystal compressed by 2 %, then left to grow. Darker means more slip remembered (black is <!--v:darkest-->10<!--/v--> % or more). Growing grains leave clean, white crystal behind. The next stress simulation can start from any of these.*

## What you write

```python
worked = material.run(compress, keep_history=True)        # ask once
grown  = worked.run(grain_growth)                          # any model in between
result = grown.run(pull, changed_crystals="soft")          # continues; regrown grains start soft
```

## The one equation

A run stopped halfway and picked up again is the same run:

```math
\mathrm{run}_{t \to T} \circ \mathrm{run}_{0 \to t} \;=\; \mathrm{run}_{0 \to T}
```

It holds because the `Material` now carries all that a time step needs from the past: strain, stress, plastic strain and the hardening of each slip system.

## Evidence

![Stress against stretch. A second run that keeps the history follows the single long run. Without it, the metal starts again from zero stress.](curve.svg)

For ten constitutive setups, one run and two agree to <!--v:worst-->3×10⁻⁶<!--/v--> at every point. Scripts that don't ask get results identical to Materialite 0.1.4, bit for bit.

## Limits

- Only the FFT stress solver reads the history. Other models carry it along.
- Melting and freezing have no rule yet.
- What a regrown grain remembers is a modeling choice, not yet compared with experiments.

A tested prototype at commit [`c7cf4f6`](https://github.com/GeorgeWeber/materialab/tree/c7cf4f6). A smaller interface is being tried, so expect this page to change.

**[Measurements, details and how to try it](DETAILS.md)** · [all reports](../README.md)

## References

Restarting from saved state is long established [3]. Here the state is part of the microstructure, so other models can act on it.

1. H. Moulinec and P. Suquet, Computer Methods in Applied Mechanics and Engineering (1998): the FFT method. [doi:10.1016/S0045-7825(97)00218-1](https://doi.org/10.1016/S0045-7825(97)00218-1)
2. R. A. Lebensohn, A. K. Kanjarla and P. Eisenlohr, International Journal of Plasticity 32–33, 59–69 (2012): the elasto-viscoplastic form used here. [doi:10.1016/j.ijplas.2011.12.005](https://doi.org/10.1016/j.ijplas.2011.12.005)
3. MOOSE, ["Restart and Recover"](https://mooseframework.inl.gov/releases/moose/2024-03-08/application_usage/restart_recover.html).
