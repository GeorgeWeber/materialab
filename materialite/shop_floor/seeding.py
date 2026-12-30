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

"""A seed for models that have none."""

import numpy as np


def seed_random_numbers(seed):
    """Seeds `np.random`, in Python and in functions compiled by numba, which have a generator of their own."""
    from numba import njit

    @njit
    def compiled(n):
        np.random.seed(n)

    np.random.seed(seed)
    compiled(seed)
