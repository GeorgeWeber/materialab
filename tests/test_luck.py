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


import numpy as np
from materialite import reroll


def test_reroll():
    luck = reroll(0.5, np.arange(100_000))
    assert np.all((luck >= 0) & (luck < 1)) and len(np.unique(luck)) == len(luck)
    np.testing.assert_array_equal(luck, reroll(0.5, np.arange(100_000)))
    for numbers in (luck, reroll(luck, 0), reroll(luck, 1)):
        counts, _ = np.histogram(numbers, 10, (0, 1))
        np.testing.assert_allclose(counts, 10_000, rtol=0.05)
    assert abs(np.corrcoef(luck, reroll(luck, 1))[0, 1]) < 0.02
