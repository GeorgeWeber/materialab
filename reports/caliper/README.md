# Caliper: load steps for the error you accept

*An experimental feature for [Materialite](https://github.com/nasa/materialite), in [an independent fork](https://github.com/GeorgeWeber/materialab). Not part of Materialite, and not endorsed by NASA.*

**Say how much stress error you accept, and the solver chooses the load steps.**

![Two maps of the same polycrystal. With one load step the error in stress is spread through the grains in dark copper. With 1 % asked the map is almost white.](error_map.png)

*A polycrystal pulled to 0.4 % strain. Darker means a larger error in the stress at that point (black is <!--v:top-->5.2 %<!--/v--> or more). Over the whole field the error is <!--v:map_one-->3.0 %<!--/v--> with the default single step and <!--v:map_asked-->0.41 %<!--/v--> with 1 % asked.*

## What you write

```python
result = material.run(solver, stress_error_tolerance=0.01)   # I accept 1 % in stress
```

An FFT stress simulation [1] that finishes can still be several percent wrong near yield, with no message. Now you name the error instead of guessing a number of steps.

## The one equation

Each step is solved whole, giving $`\boldsymbol\sigma_1`$, and as two halves, giving $`\boldsymbol\sigma_2`$ [2]. It is kept if they are close enough, and taken shorter if not:

```math
e = \frac{\max\left( \lVert \boldsymbol\sigma_2 - \boldsymbol\sigma_1 \rVert,\; \lVert \mathbf{R}_2 - \mathbf{R}_1 \rVert \right)}{s} \;\le\; \tau^{*}
```

$`\mathbf{R}_k`$ is the stress relaxed by yielding in half $`k`$, $`s`$ is the stress scale, and $`\tau^{*}`$ follows from the error you asked for.

## Evidence

![True stress error of 20 test cases. With one load step the errors range up to about 10 percent. With an error asked for, every case lies below the value asked.](errors.svg)

In twenty test cases, the single default step is off by a median of <!--v:one_median-->3.1 %<!--/v--> and at worst <!--v:one_worst-->10.4 %<!--/v-->. With an error asked for, the true error stayed below it every time (black bars). The price is run time: several times that of the best equal steps, which you can only know by also running much finer ones.

## Limits

- The tolerance is calibrated on test cases. It is a goal, not a proven bound, and it covers time stepping only, not the grid.
- A load that turns around and comes back between the quarter points of a step goes unseen. Then limit both `initial_time_increment` and `max_time_increment`.
- Each step costs at least three solves.

A tested prototype at commit [`89834ab`](https://github.com/GeorgeWeber/materialab/tree/89834ab).

**[Measurements, details and how to try it](DETAILS.md)** · [all reports](../README.md)

## References

Choosing steps from an error estimate is long established [2, 3]. Here the whole full-field solve is doubled, and a second estimate watches for yielding inside a step.

1. H. Moulinec and P. Suquet, Computer Methods in Applied Mechanics and Engineering (1998): the FFT method. [doi:10.1016/S0045-7825(97)00218-1](https://doi.org/10.1016/S0045-7825(97)00218-1)
2. MOOSE, ["DT2" time stepper](https://mooseframework.inl.gov/releases/moose/2022-06-10/source/timesteppers/DT2.html): step doubling.
3. S. W. Sloan, A. J. Abbo and D. Sheng, ["Refined explicit integration of elastoplastic models with automatic error control"](https://www.newcastle.edu.au/__data/assets/pdf_file/0019/22771/67_Refined-explicit-integration-of-elastoplastic-models-with-automatic-error-control.pdf), Engineering Computations 18, 121–154 (2001).
