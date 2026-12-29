"""Average of a property over random regions of a part, with a check that it is settled."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t

CONFIDENCE = 0.95


@dataclass
class RegionStudy:
    """
    Result of ``Part.find_average``. Print it for a summary in words.

    Attributes
    ----------
    value : float
        Average of the property over the regions of the largest size.
    error : float
        Estimated largest error of `value`, with 95% confidence. It includes the
        random differences between regions and the effect of their size.
    is_settled : bool
        True if `error` is within the accuracy that was asked for, and the effect of
        the size is gone or shrinking.
    size : int
        Width of the regions in points.
    values : array
        The property in each region of that size.
    sizes : list of dict
        For each size that was tried: "size", "num_regions", "average" (of the
        regions), "in_blocks" (the average when each region is calculated as eight
        separate blocks), "spread" (standard deviation between regions), and "error".
    message : str
        What was found, and why.
    """

    value: float
    error: float
    is_settled: bool
    size: int
    values: np.ndarray
    sizes: list
    message: str

    def __str__(self):
        return self.message


def find_average(
    part,
    get_property,
    relative_accuracy,
    size=16,
    max_size=64,
    max_regions=100,
    seed=None,
    verbose=False,
):
    """See ``Part.find_average``."""
    if not 0 < relative_accuracy < 1:
        raise ValueError(
            "relative_accuracy is a fraction, such as 0.01 for 1% of the average."
        )
    if size < 2 or size % 2:
        raise ValueError("size has to be even, so that regions can be cut in half.")
    if max_regions < FIRST_REGIONS:
        raise ValueError(f"max_regions has to be at least {FIRST_REGIONS}.")

    sizes = []
    reason = "larger regions"
    while reason == "larger regions":
        previous = sizes[-1] if sizes else None
        try:
            places = _Places(part, size, seed)
        except ValueError as error:
            if not sizes:
                raise
            reason = f"Larger regions are needed, but they do not fit. {error}"
            break
        result, reason = _try_size(
            places, get_property, relative_accuracy, max_regions, previous, verbose
        )
        sizes.append(result)
        if reason == "larger regions" and 2 * size > max_size:
            reason = f"Larger regions are needed, but max_size is {max_size}."
        size *= 2
    return _summarize(sizes, reason, relative_accuracy)


# Regions calculated at each size before anything is decided
FIRST_REGIONS = 8

# The effect of the size has to shrink at least this much when the size doubles. It
# halves if it comes from the faces of the regions.
LARGEST_RATIO = 0.8


class _Places:
    """Random places of one size, each calculated whole and as eight blocks."""

    def __init__(self, part, size, seed):
        self.part = part
        self.size = size
        self.seed = seed
        self.places = []
        self.find(FIRST_REGIONS)

    def find(self, number):
        """Return the places that are new."""
        old = len(self.places)
        # The same seed gives the same places again, and more of them
        self.places = self.part.find_places(number, self.size, self.seed)
        return self.places[old:]

    def calculate(self, places, get_property):
        whole = self.part._calculate_sample(places)
        whole = [_evaluate(get_property, region) for region in whole]
        half = self.size // 2
        blocks = []
        for place in places:
            first, _ = self.part._get_grid_range(np.transpose(list(place.values())))
            corners = first + half * np.indices((2, 2, 2)).reshape(3, -1).T
            regions = (self.part._calculate(c, np.full(3, half)) for c in corners)
            blocks.append(np.mean([_evaluate(get_property, r) for r in regions]))
        return np.array(whole), np.array(blocks)


def _try_size(places, get_property, accuracy, max_regions, previous, verbose):
    """Add regions of one size until it is clear whether they are large enough."""
    whole, blocks = np.zeros(0), np.zeros(0)
    new = places.places
    while True:
        values = places.calculate(new, get_property)
        whole, blocks = np.append(whole, values[0]), np.append(blocks, values[1])
        result, reason, num_needed = _judge(whole, blocks, accuracy, previous)
        result = {"size": places.size, "num_regions": len(whole)} | result
        if verbose:
            print(
                f"{places.size} points, {len(whole)} regions: average {result['average']:.6g}, in blocks {result['in_blocks']:.6g}, error {result['error']:.2g}"
            )
        if reason != "more regions":
            return result, reason
        if len(whole) >= max_regions:
            if not np.isfinite(num_needed):
                return result, "larger regions"
            return (
                result,
                f"About {_round(num_needed)} regions of {places.size} points are needed, but max_regions is {max_regions}.",
            )
        number = int(np.ceil(np.clip(num_needed, 1.25 * len(whole), 2 * len(whole))))
        new = places.find(min(number, max_regions))


def _judge(whole, blocks, accuracy, previous):
    """
    Estimate the error of the average, and what would make it smaller.

    Cutting a region into blocks changes the answer by as much as twice the size would,
    if the effect of the size comes from the faces of the regions. If it shrinks more
    slowly from one size to the next, the remaining effect is larger by that much.
    """
    n = len(whole)
    margin = student_t.ppf((1 + CONFIDENCE) / 2, n - 1) / np.sqrt(n)
    average = whole.mean()
    limit = accuracy * abs(average)
    effects = whole - blocks
    effect = abs(effects.mean())
    effect_margin = margin * effects.std(ddof=1)
    is_real = effect > effect_margin
    ratio = smallest_ratio = 0.0
    if is_real and previous is not None:
        ratio = effect / previous["_effect"]
        smallest_ratio = effect / (previous["_effect"] + previous["_effect_margin"])
    does_not_shrink = smallest_ratio > LARGEST_RATIO
    remaining = 1
    if is_real:
        remaining = np.inf if ratio >= 1 else max(2, ratio / (1 - ratio))
    random_error = margin * (whole + effects).std(ddof=1)
    error = remaining * effect + random_error
    result = {
        "average": average,
        "in_blocks": blocks.mean(),
        "spread": whole.std(ddof=1),
        "error": error,
        "_effect": effect,
        "_effect_margin": effect_margin,
        "_values": whole,
    }
    if does_not_shrink:
        return result, "does not shrink", np.inf
    if error <= limit:
        # A real effect of the size has to be seen shrinking before it is trusted
        is_seen = not is_real or previous is not None
        return result, "settled" if is_seen else "larger regions", n
    if is_real and remaining * effect > limit:
        return result, "larger regions", np.inf
    room = limit - remaining * effect
    num_needed = n * (random_error / room) ** 2 if room > 0.1 * limit else np.inf
    return result, "more regions", num_needed


def _summarize(sizes, reason, accuracy):
    last = sizes[-1]
    values = last["_values"]
    table = [{k: v for k, v in s.items() if k[0] != "_"} for s in sizes]
    value, error, size = last["average"], last["error"], last["size"]
    is_settled = reason == "settled"
    in_percent = f"{100 * error / abs(value):.2g}%" if value else "unknown"
    change = f"{100 * last['_effect'] / abs(value):.2g}%" if value else "unknown"
    if is_settled:
        message = f"Settled: {_format(value, error)}, with an error of at most {in_percent}. Regions of {size} points are large enough: calculating each one as eight separate blocks changes the average by {change}. {len(values)} regions of this size were used."
    else:
        if reason == "does not shrink":
            reason = f"Calculating each region of {size} points as eight separate blocks changes the average by {change}, and this effect did not shrink from {size // 2} to {size} points. The property may depend on the size of the region itself, as a maximum or a sum does. If the grains are wider than {size // 2} points, start with a larger size."
        known = "" if np.isfinite(error) else ", with an unknown error"
        if np.isfinite(error):
            known = f", with an error of up to {in_percent}"
        message = f"Not settled within {100 * accuracy:.3g}%: {_format(value, error)} so far{known}. {reason}"
    return RegionStudy(value, error, is_settled, size, values, table, message)


def _evaluate(get_property, region):
    if callable(get_property):
        value = get_property(region)
    else:
        value = region.extract(get_property)
        if not isinstance(value, np.ndarray):
            raise TypeError(
                f"The field {get_property} holds tensors. Give a function that returns one number for a region, such as lambda region: region.extract({get_property!r}).cartesian[:, 2, 2].mean()."
            )
        value = value.mean()
    if np.ndim(value) != 0:
        raise TypeError(
            f"The property has the shape {np.shape(value)}. It has to be one number for each region."
        )
    if not np.isfinite(value):
        raise ValueError(f"The property is {value} in one of the regions.")
    return float(value)


def _format(value, error):
    # Two digits of the error, and as many of the value
    if not np.isfinite(error) or error == 0 or value == 0:
        return f"{value:.4g}"
    digits = 1 - int(np.floor(np.log10(error)))
    return f"{round(value, digits):.{max(digits, 0)}f}"


def _round(number):
    digits = 1 - int(np.floor(np.log10(number)))
    return int(np.ceil(number * 10.0**digits) / 10.0**digits)
