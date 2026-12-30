# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""The turn and shift between two scans."""

import numpy as np
from scipy.ndimage import gaussian_filter

from .terms import point_positions, sample


def turn(degrees):
    angle = np.radians(degrees)
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def search(first, second, step=3.0):
    """Coarse alignment of two images, as (rotation, shift) about the middle of the first.

    In 2D every turn ``step`` degrees apart is tried, each with the best shift from one
    cross-correlation. In 3D only the shift is searched.
    """
    size = np.array(first.shape)
    middle = size / 2
    padded = tuple(2 * np.maximum(size, second.shape))
    first = gaussian_filter(first, 2.0)
    second = gaussian_filter(second, 2.0)
    first = first - first.mean()
    axes = tuple(range(len(size)))
    spectrum = np.conj(np.fft.rfftn(first, s=padded, axes=axes))
    positions = point_positions(first.shape)
    # shifts up to half the scan, each weighed by how much of the scan still overlaps, so
    # that chance agreement over a small overlap does not win
    lags = [np.abs(np.fft.fftfreq(p, 1 / p)) for p in padded]
    near = [lag <= n / 2 for lag, n in zip(lags, size)]
    kept = [np.maximum(1 - lag / n, 0.5) for lag, n in zip(lags, size)]
    allowed, overlap = near[0], kept[0]
    for axis, share in zip(near[1:], kept[1:]):
        allowed = allowed[..., None] & axis
        overlap = overlap[..., None] * share

    def rotation(angle):
        return turn(angle) if len(size) == 2 else np.eye(len(size))

    def best_shift(angle):
        turned = (positions - middle) @ rotation(angle).T + middle
        image = sample(second, turned, fill=second.mean()).reshape(first.shape)
        image = image - image.mean()
        transformed = np.fft.rfftn(image, s=padded, axes=axes)
        correlation = np.fft.irfftn(spectrum * transformed, s=padded, axes=axes)
        correlation = np.where(allowed, correlation / np.sqrt(overlap), -np.inf)
        peak_at = np.unravel_index(np.argmax(correlation), correlation.shape)
        peak = correlation[peak_at]
        shift = []
        for axis in range(len(size)):
            neighbors = []
            for step_ in (-1, 1):
                index = list(peak_at)
                index[axis] = (index[axis] + step_) % padded[axis]
                neighbors.append(correlation[tuple(index)])
            low, high = neighbors
            curvature = low - 2 * peak + high
            fraction = 0.0
            if np.isfinite(low + high) and curvature < 0:
                fraction = 0.5 * (low - high) / curvature
            whole = peak_at[axis]
            if whole >= padded[axis] / 2:
                whole -= padded[axis]
            shift.append(whole + fraction)
        score = peak / np.sqrt((first**2).sum() * (image**2).sum())
        return score, np.array(shift)

    angle = 0.0
    if len(size) == 2:
        angle = max(np.arange(-180, 180, step), key=lambda a: best_shift(a)[0])
        finer = np.arange(angle - step, angle + step + 1e-9, step / 6)
        angle = max(finer, key=lambda a: best_shift(a)[0])
    matrix = rotation(angle)
    return matrix, matrix @ best_shift(angle)[1]


def closest_rigid(first, second):
    """The rotation and translation of the means closest to moving first onto second."""
    mean_first, mean_second = first.mean(0), second.mean(0)
    u, _, vt = np.linalg.svd((first - mean_first).T @ (second - mean_second))
    proper = np.eye(first.shape[1])
    proper[-1, -1] = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ proper @ u.T, mean_first, mean_second
