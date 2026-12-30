"""Load a GPU model on a machine without a GPU, with NumPy standing in for CuPy.

This runs the model's own code, so it tests its logic. It does not test it on a
GPU: NumPy is more forgiving than CuPy about mixing host and device arrays. On a
machine where CuPy finds a GPU, the real modules are used instead.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import materialite
import numpy as np
import scipy.ndimage


def _asnumpy(array, out=None):
    """cupy.asnumpy, which can also fill an array that already exists."""
    if out is None:
        return np.asarray(array)
    out[...] = array
    return out


def load_gpu_model(name):
    """The module materialite.models.<name>."""
    try:
        import cupy

        has_gpu = cupy.is_available()
    except Exception:
        has_gpu = False
    # Outside the try: with a GPU, a model that can't be imported is an error
    if has_gpu:
        return importlib.import_module(f"materialite.models.{name}")

    cupy = ModuleType("cupy")
    cupy.__getattr__ = lambda attribute: getattr(np, attribute)
    cupy.asnumpy = _asnumpy
    cupy.get_default_memory_pool = Mock()
    cupy.get_default_pinned_memory_pool = Mock()
    cupyx = ModuleType("cupyx")
    cupyx.empty_pinned = np.empty
    cupyx.scipy = ModuleType("cupyx.scipy")
    cupyx.scipy.ndimage = scipy.ndimage
    stand_ins = {
        "cupy": cupy,
        "cupyx": cupyx,
        "cupyx.scipy": cupyx.scipy,
        "cupyx.scipy.ndimage": scipy.ndimage,
    }

    path = Path(materialite.__file__).parent / "models" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_on_numpy", path)
    module = importlib.util.module_from_spec(spec)

    # Only this module may see the stand-in, so put everything back afterwards
    before = {key: sys.modules.get(key) for key in stand_ins}
    sys.modules.update(stand_ins)
    try:
        spec.loader.exec_module(module)
    finally:
        for key, original in before.items():
            if original is None:
                del sys.modules[key]
            else:
                sys.modules[key] = original
    return module
