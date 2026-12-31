# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""Where a model runs: on the CPU or on a GPU."""

import numpy as np


class RunsOnDevice:
    """
    A model with a ``device``, that also knows it by the name it had before.

    ``use_gpu`` is True where the ``device`` is "gpu", and sets it.
    """

    device = "cpu"

    @property
    def use_gpu(self):
        return self.device == "gpu"

    @use_gpu.setter
    def use_gpu(self, value):
        self.device = "gpu" if value else "cpu"


def check_device(device, use_gpu=False):
    """
    The device that a model was given, by either of the two names of the setting.

    ``use_gpu=True`` wins: a ``device`` of "cpu" may be the default, not a choice.
    """
    if device not in ("cpu", "gpu"):
        raise ValueError("The device must be 'cpu' or 'gpu'.")
    return "gpu" if use_gpu else device


def get_array_module(device):
    """NumPy for the CPU, and CuPy for the GPU."""
    return get_cupy() if check_device(device) == "gpu" else np


def to_host(values):
    """A NumPy array of values that may be a CuPy array."""
    return values.get() if hasattr(values, "get") else np.asarray(values)


def get_cupy():
    """CuPy with a device to run on, or an error that says what is missing."""
    try:
        import cupy
    except ImportError as error:
        raise ImportError(
            "Running on a GPU needs CuPy, which is not installed. Install the build of "
            "CuPy for your version of CUDA, or run on the CPU."
        ) from error
    try:
        cupy.cuda.Device().use()
    except Exception as error:
        raise RuntimeError(
            "Running on a GPU needs a CUDA GPU, and CuPy found none that it can use "
            f"({error}). Run on the CPU."
        ) from error
    return cupy
