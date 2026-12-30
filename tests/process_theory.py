"""Known results that the process models are compared with in the tests.

Temperature under a heat source that moves in a straight line at constant speed
along the insulated surface of a body that is deep and wide enough not to matter,
with constant properties and no latent heat:

- ``rosenthal_rise``: a point source that has been moving forever (Rosenthal).
- ``moving_gaussian_rise``: a source of finite size that started a given time ago.
  It becomes the Rosenthal solution far from the source and after a long time.
- ``moving_beam_rise``: the same for a flat top, a ring or an elliptical Gaussian.

Grain growth: ``hillert_3d_pdf`` and ``hillert_2d_pdf`` are the grain size
distributions of Hillert's mean field theory of normal grain growth.
"""

import numpy as np
from scipy.special import chndtr


def rosenthal_rise(ahead, across, depth, power, velocity, diffusivity, heat_capacity):
    """Temperature rise at a place given from the source: ahead of it along the
    line of travel, across from it, and below the surface. power is the absorbed
    power, and heat_capacity is per volume."""
    distance = np.sqrt(ahead**2 + across**2 + depth**2)
    conductivity = diffusivity * heat_capacity
    return (
        power
        / (2 * np.pi * conductivity * distance)
        * np.exp(-velocity * (ahead + distance) / (2 * diffusivity))
    )


def moving_gaussian_rise(
    ahead,
    across,
    depth,
    power,
    velocity,
    diffusivity,
    heat_capacity,
    source_width,
    time,
    num_points=2000,
    source_depth=None,
):
    """As rosenthal_rise, for a source that has been on for `time` and whose heat
    goes in as exp(-r^2 / (2 source_width^2)) around a point on the surface. With a
    source_depth, that takes the place of source_width below the surface.

    Each bit of heat spreads as a Gaussian whose variance grows by
    2 * diffusivity * age, and the insulated surface doubles it. The integral over
    age is taken over the width of that Gaussian, which keeps it smooth.
    """
    ahead, across, depth = np.broadcast_arrays(ahead, across, depth)
    last_width = np.sqrt(source_width**2 + 2 * diffusivity * time)
    widths = np.linspace(source_width, last_width, num_points)
    weights = np.full(num_points, widths[1] - widths[0])
    weights[[0, -1]] /= 2
    rise = np.zeros(ahead.shape)
    for width, weight in zip(widths, weights):
        age = (width**2 - source_width**2) / (2 * diffusivity)
        distance_squared = (ahead + velocity * age) ** 2 + across**2
        down = width
        if source_depth is not None:
            down = np.sqrt(source_depth**2 + width**2 - source_width**2)
        rise += (
            weight
            * (width / diffusivity)
            * (2 * np.pi) ** -1.5
            / (width**2 * down)
            * np.exp(-distance_squared / (2 * width**2) - depth**2 / (2 * down**2))
        )
    return 2 * power / heat_capacity * rise


def spread_disc(radius):
    """The intensity of a flat top after its heat has spread as a Gaussian with some
    variance: the chance that a point that is moved by that much ends up in the disc,
    which is a noncentral chi-squared distribution."""

    def get_intensity(x, y, variance):
        place, edge = (x**2 + y**2) / variance, radius**2 / variance
        # Before it has spread much the edge is as sharp as at first
        is_early = np.maximum(place, edge) > 2000
        inside = chndtr(np.where(is_early, 1, edge), 2, np.where(is_early, 1, place))
        inside = np.where(is_early, place < edge, inside)
        return inside / (np.pi * radius**2)

    return get_intensity


def spread_ring(inner_radius, outer_radius):
    """As spread_disc, for a disc less the one inside of it."""
    inner, outer = spread_disc(inner_radius), spread_disc(outer_radius)
    a, b = inner_radius**2, outer_radius**2
    return lambda *places: (b * outer(*places) - a * inner(*places)) / (b - a)


def spread_ellipse(radius_x, radius_y, angle):
    """As spread_disc, for a Gaussian with two radii at 1/e^2 that is turned
    counterclockwise by an angle in degrees."""
    cos, sin = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))

    def get_intensity(x, y, variance):
        along, across = x * cos + y * sin, y * cos - x * sin
        a, b = radius_x**2 / 4 + variance, radius_y**2 / 4 + variance
        power = -(along**2) / (2 * a) - across**2 / (2 * b)
        return np.exp(power) / (2 * np.pi * np.sqrt(a * b))

    return get_intensity


def moving_beam_rise(
    spread, ahead, across, depth, power, velocity, diffusivity, heat_capacity,
    source_depth, time, time_off=0.0, num_points=200,
):  # fmt: skip
    """As moving_gaussian_rise, for a beam whose intensity after some spreading is given
    by one of the functions above, and which went off a time ago at the place from which
    ahead and across are measured."""
    ahead, across, depth = [
        np.asarray(each, dtype=float)[..., None]
        for each in np.broadcast_arrays(ahead, across, depth)
    ]
    points, weights = np.polynomial.legendre.leggauss(num_points)
    first, last = np.sqrt(time_off), np.sqrt(time_off + time)
    roots = first + (points + 1) / 2 * (last - first)
    weights = weights * (last - first) * roots
    variance = 2 * diffusivity * roots**2
    down = source_depth**2 + variance
    rise = spread(ahead + velocity * (roots**2 - time_off), across, variance)
    rise = rise * np.exp(-(depth**2) / (2 * down)) / np.sqrt(2 * np.pi * down)
    return 2 * power / heat_capacity * (rise @ weights)


def hillert_3d_pdf(u):
    """Hillert's distribution of grain radius over mean radius in three dimensions."""
    u = np.asarray(u, dtype=float)
    # Hillert writes it for u = R / R_critical, and the mean of that u is 8/9
    u = u * 8 / 9
    inside = u < 2
    safe = np.where(inside, u, 0.0)
    pdf = (2 * np.e) ** 3 * 3 * safe / (2 - safe) ** 5 * np.exp(-6 / (2 - safe))
    return np.where(inside, pdf, 0.0) * 8 / 9


def hillert_2d_pdf(u):
    """Hillert's distribution of grain radius over mean radius in two dimensions."""
    u = np.asarray(u, dtype=float)
    inside = u < 2
    safe = np.where(inside, u, 0.0)
    pdf = (2 * np.e) ** 2 * 2 * safe / (2 - safe) ** 4 * np.exp(-4 / (2 - safe))
    return np.where(inside, pdf, 0.0)
