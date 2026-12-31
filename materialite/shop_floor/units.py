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

"""Units as people write them, and the one place where they are converted."""

# name: (what it measures, factor to the SI unit, offset, how it is shown)
UNITS = {
    "": ("number", 1.0, 0.0, ""),
    "%": ("number", 1e-2, 0.0, "%"),
    "voxels": ("voxels", 1.0, 0.0, "voxels"),
    "steps": ("steps", 1.0, 0.0, "steps"),
    "m": ("length", 1.0, 0.0, "m"),
    "mm": ("length", 1e-3, 0.0, "mm"),
    "um": ("length", 1e-6, 0.0, "µm"),
    "nm": ("length", 1e-9, 0.0, "nm"),
    "s": ("time", 1.0, 0.0, "s"),
    "ms": ("time", 1e-3, 0.0, "ms"),
    "us": ("time", 1e-6, 0.0, "µs"),
    "1/s": ("rate", 1.0, 0.0, "1/s"),
    "m/s": ("speed", 1.0, 0.0, "m/s"),
    "mm/s": ("speed", 1e-3, 0.0, "mm/s"),
    "W": ("power", 1.0, 0.0, "W"),
    "K": ("temperature", 1.0, 0.0, "K"),
    "degC": ("temperature", 1.0, 273.15, "°C"),
    "K difference": ("temperature difference", 1.0, 0.0, "K"),
    "K/m": ("gradient", 1.0, 0.0, "K/m"),
    "K/mm": ("gradient", 1e3, 0.0, "K/mm"),
    "Pa": ("stress", 1.0, 0.0, "Pa"),
    "MPa": ("stress", 1e6, 0.0, "MPa"),
    "GPa": ("stress", 1e9, 0.0, "GPa"),
    "deg": ("angle", 1.0, 0.0, "°"),
    "rad": ("angle", 57.29577951308232, 0.0, "rad"),
    "W/(m K)": ("conductivity", 1.0, 0.0, "W/(m·K)"),
    "m2/s": ("diffusivity", 1.0, 0.0, "m²/s"),
    "mm2/s": ("diffusivity", 1e-6, 0.0, "mm²/s"),
    "kg/m3": ("density", 1.0, 0.0, "kg/m³"),
    "J/(kg K)": ("specific heat", 1.0, 0.0, "J/(kg·K)"),
    "J/(m3 K)": ("volumetric heat", 1.0, 0.0, "J/(m³·K)"),
    "J/kg": ("latent heat", 1.0, 0.0, "J/kg"),
    "kJ/kg": ("latent heat", 1e3, 0.0, "kJ/kg"),
    "J/mol": ("activation energy", 1.0, 0.0, "J/mol"),
    "kJ/mol": ("activation energy", 1e3, 0.0, "kJ/mol"),
    "m3/s": ("build rate", 1.0, 0.0, "m³/s"),
    "cm3/h": ("build rate", 1e-6 / 3600.0, 0.0, "cm³/h"),
    "1/m3": ("density of sites", 1.0, 0.0, "1/m³"),
    "1/mm3": ("density of sites", 1e9, 0.0, "1/mm³"),
}


def measures(unit):
    """What a unit measures. Two units can be converted if this is the same."""
    return UNITS[unit][0]


def shown(unit):
    return UNITS[unit][3] if unit in UNITS else unit


def convert(value, unit, into):
    """From one unit to another, rounded to 15 digits: 50 um is 5e-05 m and not 4.9999999999999996e-05."""
    if unit == into or value is None:
        return value
    if measures(unit) != measures(into):
        raise ValueError(f"cannot turn {shown(unit)} into {shown(into)}")
    _, factor, offset, _ = UNITS[unit]
    _, factor_into, offset_into, _ = UNITS[into]
    if factor < factor_into and not (offset or offset_into):
        return float(f"{value / (factor_into / factor):.15g}")
    return float(f"{(value * factor + offset - offset_into) / factor_into:.15g}")


def text(value, unit=""):
    """A number for people: four digits, with its unit."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, int) and abs(value) < 10_000_000:
        number = plain(value)
    elif value == 0 or 1e-3 <= abs(value) < 1e5:
        number = f"{value:.4g}" if _below_ten_thousand(value) else plain(round(value))
    else:
        number = f"{value:.3g}"
    unit = shown(unit)
    return number + ("" if unit in ("", "%", "°") else " ") + unit


def _below_ten_thousand(value):
    """Whether four digits show the number without an exponent: 9999.7 rounds to 10 000."""
    return abs(float(f"{value:.4g}")) < 1e4


def plain(value):
    """A number as one would type it, with spaces between groups of three digits from 10 000 on."""
    if value is None:
        return ""
    if isinstance(value, int):
        return f"{value:,}".replace(",", " ") if abs(value) >= 10_000 else str(value)
    if value == int(value) and abs(value) < 1e9:
        return plain(int(value))
    return f"{value:.12g}"


def short(value):
    """Three or four digits, for the ends of a colour bar and for tables."""
    if value == 0 or 1e-3 <= abs(value) < 1e6:
        return f"{value:.4g}" if _below_ten_thousand(value) else f"{value:.0f}"
    return f"{value:.3g}"
