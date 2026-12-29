# Copyright 2026 Brodan Richter
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""
Where a solidification front has dendrites, and where it would be planar.

A front grows as dendrites or cells between two speeds. Below the lower one, the
limit of constitutional undercooling, which rises with the thermal gradient, a
planar front is stable. Above the upper one, near absolute stability, dendrite tips
end and the front is planar again. ``FrontMorphology`` compares the speed of the
front at each melted point with both and labels the point. It is a diagnostic: it
changes no grain and no orientation.
"""

import warnings

import numpy as np
from materialite.models.model import Model

#: The labels of ``FrontMorphology``, in the order of their numbers
KINDS = ("not melted", "dendritic", "slow", "fast", "unknown")
NOT_MELTED, DENDRITIC, SLOW, FAST, UNKNOWN = range(5)


class FrontMorphology(Model):
    """
    Label each melted point by the kind of front that solidified it.

    Parameters
    ----------
    slow_limit_per_gradient : float
        Speed in m/s below which a planar front is stable, for each K/m of thermal
        gradient: the limit of constitutional undercooling is this times the size of
        the gradient. In m^2/(K s).
    fast_limit : float
        Speed in m/s above which dendrite tips end. Infinite for no such limit.
    label : str, default "front_kind"
        Name of the new field.

    Notes
    -----
    The Material needs the fields ``front_speed`` and ``thermal_gradient`` of
    ``SolidificationConditions``, which are those of the last solidification of a
    point. The new field holds one number for each point:

    - 0, not melted: the point has no liquidus time, or no such field exists.
    - 1, dendritic: the speed of the front is between the two limits.
    - 2, slow: below the limit of constitutional undercooling, as at the bottom of a
      melt pool, where the front starts from rest. A planar front is stable.
    - 3, fast: above ``fast_limit``. Dendrite tips cannot keep up, and a growth law
      that ends there has no speed for them.
    - 4, unknown: melted, but frozen in a jump of the temperature source, so that
      its speed is not known.

    The speed is that of the liquidus isotherm along the thermal gradient. A grain
    whose <100> direction is tilted from the gradient needs a higher tip speed, so
    the label "dendritic" is for a grain that is aligned with the gradient.

    A model of grain growth does not use these labels. A point labeled slow or fast
    is one where its dendrite growth law does not hold.

    Examples
    --------
    >>> from materialite.alloy import ALLOYS
    >>> from materialite.models.front_morphology import FrontMorphology, get_shares
    >>> model = FrontMorphology.from_alloy(ALLOYS["Ni-5Nb"], gradient=2.0e6)
    >>> # material = model(material)
    >>> # get_shares(material)
    """

    def __init__(self, slow_limit_per_gradient, fast_limit, label="front_kind"):
        if not slow_limit_per_gradient >= 0 or not fast_limit > 0:
            raise ValueError(
                "The slow limit cannot be below 0 and the fast limit must be above 0."
            )
        self.slow_limit_per_gradient = slow_limit_per_gradient
        self.fast_limit = fast_limit
        self.label = label

    @classmethod
    def from_alloy(cls, alloy, gradient, label="front_kind", **options):
        """
        The limits of a dilute alloy from ``materialite.alloy``.

        The slow limit is ``constitutional_limit``. The fast limit is the speed at
        which the growth law of the alloy ends, if that is the end of dendrite tips
        (the law is ``complete``), and infinite with a warning if the law only ends
        where its table does.

        Parameters
        ----------
        alloy : DiluteAlloy
        gradient : float
            Thermal gradient in K/m for the growth law, such as the median of the
            melt. The end of the law hardly depends on it.
        label : str, default "front_kind"
        **options
            Options of ``growth_law``, such as ``drag`` and ``speeds``.
        """
        from materialite.alloy import constitutional_limit, growth_law

        law = growth_law(alloy, gradient, above="hold", **options)
        fast_limit = law.top[1]
        if not law.complete:
            warnings.warn(
                f"The growth law of {alloy.name} ends at {fast_limit:.3g} m/s where "
                "its table ends, not where dendrite tips end. No point is labeled "
                "fast."
            )
            fast_limit = np.inf
        return cls(constitutional_limit(alloy, 1.0), fast_limit, label)

    def run(self, material):
        self.verify_material(material, ["front_speed", "thermal_gradient"])
        speed = np.asarray(material.extract("front_speed"), dtype=float)
        gradient = material.extract("thermal_gradient")
        gradient = np.asarray(getattr(gradient, "components", gradient), dtype=float)
        gradient = np.linalg.norm(gradient.reshape(len(speed), -1), axis=1)
        if "liquidus_time" in material.get_fields():
            times = material.extract("liquidus_time")
            times = np.asarray(getattr(times, "components", times), dtype=float)
            melted = np.any(np.isfinite(times.reshape(len(speed), -1)), axis=1)
        else:
            melted = np.isfinite(speed)
        if "melt_count" in material.get_fields():
            melted |= np.asarray(material.extract("melt_count")) > 0

        known = np.isfinite(speed) & np.isfinite(gradient)
        kind = np.full(len(speed), NOT_MELTED)
        kind[melted] = UNKNOWN
        kind[known] = DENDRITIC
        with np.errstate(invalid="ignore"):
            kind[known & (speed < self.slow_limit_per_gradient * gradient)] = SLOW
            kind[known & (speed > self.fast_limit)] = FAST
        return material.create_fields({self.label: kind})


def get_shares(material, label="front_kind"):
    """
    The share of the melted points with each label of ``FrontMorphology``.

    Returns
    -------
    dict
        With the keys "dendritic", "slow", "fast" and "unknown", which add up to 1,
        and "num_melted". The shares are NaN if nothing melted.
    """
    kind = np.asarray(material.extract(label))
    num_melted = int(np.sum(kind != NOT_MELTED))
    shares = {
        name: float(np.sum(kind == number)) / num_melted if num_melted else np.nan
        for number, name in enumerate(KINDS)
        if number != NOT_MELTED
    }
    return shares | {"num_melted": num_melted}
