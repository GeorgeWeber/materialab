# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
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
Constitutive models around other ones, such as Meltable and Damageable, which stack in
either order.

A wrapper is the model inside it, except for what it changes. Where the material becomes
new, the innermost model starts again and every wrapper drops what it keeps.
"""

import numpy as np


def forget(model, points):
    """Make points new material in a constitutive model and in every wrapper inside it."""
    method = getattr(model, "forget", None)
    if method is not None:
        method(points)
    elif hasattr(model, "wrapped"):  # it would hide what is inside, silently
        raise TypeError(
            f"{type(model).__name__} wraps another constitutive model, so to make "
            "material new it has to be a subclass of Wrapper"
        )


class Wrapper:
    """
    What is shared by constitutive models that wrap another one.

    A wrapper has every method and attribute of the model inside it, so it only writes
    those that it changes, and then calls the inside. Reading an attribute of the inside
    works from outside, but set it on the model inside, such as ``wrapper.model``. What
    follows from that:

    - If it changes the stress and tangent, it does so in respond(stress, tangent), which
      also applies to those that receive(fields) of a wrapper inside gives.
    - If it keeps state of its own, it adds get_own_memory and set_own_memory (see
      materialite.models.memory). That state is remembered between runs, and points that
      are new material have none of it.
    - If it makes material new, it names the points in new_material(), along with those of
      the inside, and starts the innermost model again there in forget(points).
    - If it provides fields to other models, send() adds them to those of the inside.
    """

    def __init__(self, model):
        inside = model
        while inside is not None:
            if getattr(type(inside), "goes_outside", False):
                name = type(inside).__name__
                raise ValueError(
                    f"{name} goes outside other wrappers, and only once: "
                    f"{name}({type(self).__name__}(model), ...)"
                )
            inside = getattr(inside, "wrapped", None)
        self.model = model

    @property
    def wrapped(self):
        return self.model

    def __getattr__(self, name):
        # Only what the wrapper does not define itself comes here
        if name == "model" or name.startswith("__"):  # not there yet while copied
            raise AttributeError(name)
        return getattr(self.model, name)

    def respond(self, stress, tangent):
        """What this wrapper makes of the stress and tangent from inside."""
        return stress, tangent

    @property
    def receive(self):
        """receive of the model inside, if it takes fields, with the answer passed
        through respond."""
        receive = self.model.receive

        def through(fields):
            result = receive(fields)
            return None if result is None else self.respond(*result)

        return through

    def forget(self, points):
        """Make the points where this mask is True new material."""
        if hasattr(type(self), "get_own_memory"):  # its own, not that of the inside
            own = np.hstack([v.reshape(len(points), -1) for v in self.get_own_memory()])
            own[points] = 0.0
            self.set_own_memory(own)
        forget(self.model, points)
