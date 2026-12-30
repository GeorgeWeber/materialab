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

"""Curves as SVG, so that they need neither a plotting package nor the internet."""

import math
from html import escape

COLOURS = ("#257de0", "#f47230", "#00b894")  # tested for colour-blind readers
DASHES = ("", "7 4", "2 4")
INK, QUIET, LINE = "#191919", "#5f5f5f", "#dcdcdc"


def nice(low, high, count=5):
    """Round numbers that cover a range."""
    if not (math.isfinite(low) and math.isfinite(high)):
        return [0.0, 1.0]
    if high <= low:
        high = low + (abs(low) or 1.0)
    raw = (high - low) / count
    size = 10.0 ** math.floor(math.log10(raw))
    step = next(m * size for m in (1, 2, 2.5, 5, 10) if m * size >= raw * 0.999)
    first, last = math.floor(low / step + 1e-9), math.ceil(high / step - 1e-9)
    return [n * step for n in range(first, last + 1)]


def _tick(v, step):
    places = max(0, -math.floor(math.log10(step) + 1e-9)) if step < 1 else 0
    places += 1 if step < 10 and abs(step * 10**places - round(step * 10**places)) > 1e-6 else 0  # fmt: skip
    text = f"{v:,.{places}f}"
    return text.replace(",", " " if abs(v) >= 10_000 else "")


def curve(series, width=268, height=210, title=""):
    """series: [{"name", "x", "y", "x_label", "y_label"}], up to three with the same axes. Returns SVG as text."""
    series = [s for s in series if len(s["x"]) > 1][:3]
    if not series:
        return ""
    big = width > 400
    size, left, top, bottom = (13, 66, 14, 48) if big else (11, 52, 10, 38)
    right = 14
    xs = nice(min(min(s["x"]) for s in series), max(max(s["x"]) for s in series), 6 if big else 4)  # fmt: skip
    ys = nice(min(0.0, min(min(s["y"]) for s in series)), max(max(s["y"]) for s in series), 6 if big else 4)  # fmt: skip
    if min(min(s["y"]) for s in series) > 0.5 * max(max(s["y"]) for s in series):
        ys = nice(min(min(s["y"]) for s in series), max(max(s["y"]) for s in series), 5)
    w, h = width - left - right, height - top - bottom

    def px(v):
        return left + w * (v - xs[0]) / (xs[-1] - xs[0])

    def py(v):
        return top + h * (1 - (v - ys[0]) / (ys[-1] - ys[0]))

    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{escape(title)}" font-size="{size}" font-family="inherit">']  # fmt: skip
    for v in ys:
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="{LINE}"/>')  # fmt: skip
        out.append(f'<text x="{left - 6}" y="{py(v) + size * 0.35:.1f}" text-anchor="end" fill="{QUIET}">{_tick(v, ys[1] - ys[0])}</text>')  # fmt: skip
    for v in xs:
        out.append(f'<text x="{px(v):.1f}" y="{top + h + size + 5}" text-anchor="middle" fill="{QUIET}">{_tick(v, xs[1] - xs[0])}</text>')  # fmt: skip
    out.append(f'<line x1="{left}" x2="{width - right}" y1="{top + h}" y2="{top + h}" stroke="#8a8a8a"/>')  # fmt: skip
    s = series[0]
    out.append(f'<text x="{left + w / 2}" y="{height - 5}" text-anchor="middle" fill="{INK}">{escape(s["x_label"])}</text>')  # fmt: skip
    out.append(f'<text transform="translate({size + 1} {top + h / 2}) rotate(-90)" text-anchor="middle" fill="{INK}">{escape(s["y_label"])}</text>')  # fmt: skip
    for n, s in enumerate(series):
        points = [(px(a), py(b)) for a, b in zip(s["x"], s["y"]) if math.isfinite(b)]
        path = " ".join(f"{a:.1f},{b:.1f}" for a, b in points)
        dash = f' stroke-dasharray="{DASHES[n]}"' if DASHES[n] else ""
        out.append(f'<polyline points="{path}" fill="none" stroke="{COLOURS[n]}" stroke-width="2" stroke-linejoin="round"{dash}/>')  # fmt: skip
        for (a, b), x, y in zip(points, s["x"], s["y"]):
            words = f"{s['name'] + ': ' if s['name'] else ''}{s['x_label']} {x:.4g}, {s['y_label']} {y:.4g}"  # fmt: skip
            out.append(f'<circle class="dot" cx="{a:.1f}" cy="{b:.1f}" r="8" fill="{COLOURS[n]}"><title>{escape(words)}</title></circle>')  # fmt: skip
    return "".join(out) + "</svg>"


def label(axis):
    return axis["label"] + (f" ({axis['unit']})" if axis["unit"] else "")


def legend(names):
    """[{name, colour, dash}] for the entries below a curve."""
    return [dict(name=n, colour=c, dash=bool(d)) for n, c, d in zip(names, COLOURS, DASHES)]  # fmt: skip
