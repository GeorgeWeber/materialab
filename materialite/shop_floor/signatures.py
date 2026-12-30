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

"""Names and defaults of the settings of materialite, read from its source without importing it.

Importing the GPU models needs cupy; reading their text does not. It is also fast.

    parameters("materialite.models.grain_coarsening_model:GrainCoarseningModel")
    parameters("materialite.material:Material.create_voronoi")
"""

import ast
import math
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = object()  # a parameter without a default
UNREADABLE = object()  # a default that is not a plain number, text, list or dictionary


def source(module):
    parts = module.split(".")[1:]
    path = ROOT.joinpath(*parts)
    return path / "__init__.py" if path.is_dir() else path.with_suffix(".py")


@lru_cache(maxsize=None)
def tree(module):
    return ast.parse(source(module).read_text(encoding="utf-8"))


def find(target):
    """The class or function that `module:Class.method` names."""
    module, _, path = target.partition(":")
    node = tree(module)
    for name in path.split("."):
        found = [
            n
            for n in getattr(node, "body", [])
            if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name
        ]
        if not found:
            raise LookupError(f"materialite has no {path} in {module}")
        node = found[-1]
    return node


@lru_cache(maxsize=None)
def parameters(target):
    """{name: default} of a function, a method or the constructor of a class."""
    node = find(target)
    if isinstance(node, ast.ClassDef):
        inits = [n for n in node.body if getattr(n, "name", "") == "__init__"]
        if not inits:
            return _fields(node)
        node = inits[-1]
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    defaults = [REQUIRED] * (len(names) - len(args.defaults)) + [
        _read(d) for d in args.defaults
    ]
    out = dict(zip(names, defaults))
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        out[a.arg] = REQUIRED if d is None else _read(d)
    return {k: v for k, v in out.items() if k not in ("self", "cls")}


def _fields(node):
    """A dataclass has no constructor in its text; its parameters are its annotated fields."""
    return {
        n.target.id: REQUIRED if n.value is None else _read(n.value)
        for n in node.body
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
    }


def _read(node):
    try:
        return _value(node)
    except (ValueError, KeyError, TypeError):
        return UNREADABLE


_SIGNS = {
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Pow: lambda a, b: a**b,
}


def _value(node):
    """Numbers, text, lists, dictionaries and the arithmetic that defaults use, such as 1.09 * 10 ** (-10)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_value(n) for n in node.elts]
    if isinstance(node, ast.Dict):
        return {_value(k): _value(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_value(node.operand)
    if isinstance(node, ast.BinOp):
        return _SIGNS[type(node.op)](_value(node.left), _value(node.right))
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "np":  # fmt: skip
        return {"pi": math.pi, "inf": math.inf}[node.attr]
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        name = getattr(node.func, "attr", getattr(node.func, "id", ""))
        return {"sqrt": math.sqrt, "int": int, "float": float}[name](_value(node.args[0]))  # fmt: skip
    raise ValueError(ast.dump(node))


def public_names():
    """What the package offers: {"Material.crop", "import_dream3d", "models.TaylorModel", "hot_swap.HotSwap", ...}."""
    out = set()
    for node in tree("materialite").body:
        if isinstance(node, ast.ImportFrom):
            out |= {a.name for a in node.names}
    for node in find("materialite.material:Material").body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            if not any(getattr(d, "id", "") == "property" for d in node.decorator_list):
                out.add(f"Material.{node.name}")
    for path in sorted((ROOT / "models").rglob("*.py")):
        out |= {f"models.{n}" for n in _classes(path)}
    for package in ("hot_swap", "core_sample"):
        out |= {f"{package}.{n}" for n in _exported(ROOT / package / "__init__.py")}
    return out


def _classes(path):
    body = ast.parse(path.read_text(encoding="utf-8")).body
    return {
        n.name
        for n in body
        if isinstance(n, ast.ClassDef) and not n.name.startswith("_")
    }


def _exported(path):
    if path.name != "__init__.py":
        return set()
    names = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ImportFrom) and node.level:
            names |= {a.name for a in node.names if not a.name.startswith("_") and not a.asname}  # fmt: skip
        elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            names.add(node.name)
    return names
