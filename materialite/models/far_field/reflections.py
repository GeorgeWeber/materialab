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
from scipy.spatial import cKDTree

from materialite.tensor import Orientation, Vector


class Reflections:
    """The reciprocal lattice vectors of a reference crystal, in its own axes.

    Parameters
    ----------
    vectors : Vector
        One vector per reflecting plane, of length 1 / plane spacing (1 / angstrom); -h is
        added for any h that lacks it. Use ``fcc``, ``bcc`` or ``hcp`` for those metals.
    """

    def __init__(self, vectors):
        h = np.atleast_2d(vectors.components)
        # the other side of each plane reflects too
        h = np.concatenate([h, -h[cKDTree(h).query(-h)[0] > 1e-6]])
        self.vectors = Vector(h, "h")
        lengths = self.vectors.norm.components
        self.families, self.family = np.unique(lengths.round(6), return_inverse=True)

    def __len__(self):
        return len(self.vectors)

    @classmethod
    def fcc(cls, lattice_parameter, num_families=4):
        """The first families of a face-centred cubic crystal: 111, 200, 220, 311, ..."""
        return cls._from_lattice(
            np.eye(3) / lattice_parameter,
            lambda h: np.ptp(h % 2, axis=1) == 0,
            num_families,
        )

    @classmethod
    def bcc(cls, lattice_parameter, num_families=4):
        """The first families of a body-centred cubic crystal: 110, 200, 211, 220, ..."""
        return cls._from_lattice(
            np.eye(3) / lattice_parameter,
            lambda h: h.sum(axis=1) % 2 == 0,
            num_families,
        )

    @classmethod
    def hcp(cls, a, c, num_families=6):
        """The first families of a hexagonal close-packed crystal, with a along X and c
        along Z."""
        basis = [[1 / a, 1 / (a * np.sqrt(3)), 0], [0, 2 / (a * np.sqrt(3)), 0]]
        return cls._from_lattice(
            np.array(basis + [[0, 0, 1 / c]]),
            lambda h: (h[:, 2] % 2 == 0) | ((h[:, 0] + 2 * h[:, 1]) % 3 != 0),
            num_families,
        )

    @classmethod
    def _from_lattice(cls, reciprocal_basis, reflects, num_families):
        largest = np.linalg.norm(np.linalg.inv(reciprocal_basis), axis=0).max()
        reach, lengths = 4, np.array([])
        while len(np.unique(lengths)) < num_families:
            reach *= 2
            hkl = np.indices((2 * reach + 1,) * 3).reshape(3, -1).T - reach
            hkl = hkl[reflects(hkl) & hkl.any(axis=1)]
            vectors = hkl @ reciprocal_basis
            lengths = np.linalg.norm(vectors, axis=1).round(6)
            # every reflection shorter than this is among those with |h|, |k|, |l| <= reach
            complete = lengths <= reach / largest
            vectors, lengths = vectors[complete], lengths[complete]
        return cls(Vector(vectors[lengths <= np.unique(lengths)[num_families - 1]]))

    def symmetries(self):
        """Every rotation of the crystal that maps this set of vectors onto itself."""
        h = self.vectors.components
        tree = cKDTree(h)
        a = h[0]
        b = h[np.argmax(np.linalg.norm(np.cross(h, a), axis=1) > 1e-6)]

        def triad(u, v):
            w = np.cross(u, v)
            return np.stack([u, w, np.cross(u, w)], axis=1) / [
                np.linalg.norm(u),
                np.linalg.norm(w),
                np.linalg.norm(np.cross(u, w)),
            ]

        found = []
        for c in h[np.isclose(np.linalg.norm(h, axis=1), np.linalg.norm(a))]:
            for d in h[np.isclose(np.linalg.norm(h, axis=1), np.linalg.norm(b))]:
                if np.isclose(c @ d, a @ b) and np.linalg.norm(np.cross(c, d)) > 1e-6:
                    rotation = triad(c, d) @ triad(a, b).T
                    if tree.query(h @ rotation.T)[0].max() < 1e-6:
                        found.append(rotation)
        return Orientation(np.unique(np.round(found, 12), axis=0), "q")
