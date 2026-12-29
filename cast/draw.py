"""The materialab team, drawn with code. `python draw.py` writes one SVG each
and a group picture beside this file. One style: a rounded card, a dark outline,
the same eyes and cheeks, a soft shadow."""

import math
from pathlib import Path

INK = "#25233a"
OUT = Path(__file__).parent


def path(d, fill="none", stroke=INK, width=9, extra=""):
    return (
        f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" '
        f'stroke-linecap="round" stroke-linejoin="round" {extra}/>'
    )


def circle(x, y, r, fill="none", stroke=INK, width=9, extra=""):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" {extra}/>'


def ellipse(x, y, rx, ry, fill="none", stroke=INK, width=9, extra=""):
    return f'<ellipse cx="{x}" cy="{y}" rx="{rx}" ry="{ry}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" {extra}/>'


def eye(x, y, r=26, dx=3, dy=3):
    return (
        circle(x, y, r, "#fff", width=6)
        + circle(x + dx, y + dy, r * 0.52, INK, "none", 0)
        + circle(x + dx - r * 0.18, y + dy - r * 0.2, r * 0.18, "#fff", "none", 0)
    )


def cheeks(x1, x2, y, color="#ff7a7a"):
    return "".join(ellipse(x, y, 17, 10, color, "none", 0, 'opacity="0.55"') for x in (x1, x2))


def smile(x, y, w=26, h=16, width=7):
    return path(f"M{x - w} {y} Q{x} {y + h * 2} {x + w} {y}", width=width)


def grin(x, y, w=28, h=34):
    return path(f"M{x - w} {y} L{x + w} {y} Q{x} {y + h * 1.7} {x - w} {y} Z", "#7a2e3b", width=7)


def sparkle(x, y, s, color="#fff"):
    d = (
        f"M{x} {y - s} Q{x} {y} {x + s} {y} Q{x} {y} {x} {y + s} "
        f"Q{x} {y} {x - s} {y} Q{x} {y} {x} {y - s} Z"
    )
    return path(d, color, "none", 0)


def card(bg, body, shadow=True):
    ground = ellipse(240, 428, 138, 17, "#000", "none", 0, 'opacity="0.13"') if shadow else ""
    return f'<rect x="6" y="6" width="468" height="468" rx="58" fill="{bg}"/>{ground}{body}'


def nib():
    s = ""
    # arms and feet
    s += path("M132 290 Q92 300 80 340", width=12)
    s += path("M345 250 Q392 236 398 186", width=12)
    s += circle(399, 178, 15, "#f59f3a", width=8) + circle(80, 345, 15, "#f59f3a", width=8)
    s += path("M180 372 L178 418 L156 420", width=12) + path("M268 372 L270 418 L292 420", width=12)
    # the six flat faces (three showing)
    s += path("M128 182 L190 122 L380 122 L318 182 Z", "#ffc476")
    s += path("M318 182 L380 122 L380 314 L318 374 Z", "#d9771f")
    s += path("M128 182 L318 182 L318 374 L128 374 Z", "#f59f3a")
    s += eye(187, 252) + eye(259, 252) + cheeks(158, 289, 298) + smile(223, 298)
    # a face so flat it shines
    s += sparkle(355, 92, 22) + sparkle(100, 135, 15) + sparkle(146, 200, 11, "#fff3df")
    return card("#cde6f6", s)


def crucible():
    s = ""
    for x, o in ((178, 0), (240, -14), (302, 0)):
        s += path(f"M{x} {120 + o} q-20 -18 0 -36 q20 -18 0 -36", stroke="#fff", width=10)
    s += path("M100 190 L380 190 L340 372 Q332 412 290 414 L190 414 Q148 412 140 372 Z", "#eadbc0")
    s += path("M330 206 L305 366 Q300 394 272 404 L292 404 Q328 400 336 366 L370 206 Z", "#cdb38b", "none", 0)
    s += ellipse(240, 190, 140, 38, "#eadbc0")
    s += ellipse(240, 190, 112, 24, "#ff9d3c", width=7)
    s += ellipse(222, 186, 58, 11, "#ffd86b", "none", 0)
    # calm, closed eyes
    s += path("M168 280 Q193 252 218 280", width=9) + path("M262 280 Q287 252 312 280", width=9)
    s += cheeks(157, 323, 310) + smile(240, 318, 24, 11)
    return card("#e4dbf3", s)


def snip():
    s = ""
    dog = (
        "M150 72 L330 72 L330 176 C330 206 292 214 292 244 L292 292 "
        "C292 322 330 330 330 360 L330 416 L150 416 L150 360 C150 330 188 322 188 292 "
        "L188 244 C188 214 150 206 150 176 Z"
    )
    s += path(dog, "#b9c9dc")
    s += path("M298 84 L318 84 L318 176 C318 200 296 208 284 226 C290 200 298 196 298 170 Z", "#dbe6f2", "none", 0)
    s += eye(207, 134, 25, 2, 4) + eye(273, 134, 25, -2, 4)
    # a tailor who frets
    s += path("M184 94 Q204 96 228 84", width=8) + path("M296 94 Q276 96 252 84", width=8)
    s += cheeks(177, 303, 172) + path("M218 184 q11 -12 22 0 q11 12 22 0", width=7)
    # measuring tape worn as a belt, with its loose end
    s += path("M182 244 Q240 270 298 244 L300 278 Q240 304 180 278 Z", "#ffd449", width=7)
    for i in range(10):
        x = 192 + i * 11
        y = 251 + 26 * (1 - ((x - 240) / 58) ** 2) * 0.5
        s += path(f"M{x} {y:.0f} l0 {13 if i % 3 == 0 else 8}", width=3)
    s += path("M288 270 Q330 312 318 372 L346 376 Q362 306 300 254 Z", "#ffd449", width=7)
    for k, y in enumerate(range(304, 368, 13)):
        s += path(f"M{336 - (k == 0) * 6} {y} l{12 if k % 2 == 0 else 8} 1", width=3)
    # scissors
    s += path("M186 300 Q140 312 112 318", width=11)
    s += path("M104 318 L62 236", stroke=INK, width=14) + path("M104 318 L132 228", width=14)
    s += path("M104 318 L62 236", stroke="#eef2f7", width=5) + path("M104 318 L132 228", stroke="#eef2f7", width=5)
    s += circle(84, 350, 19, "none", "#d9546a", 11) + circle(132, 352, 19, "none", "#d9546a", 11)
    s += path("M104 318 L90 332 M104 318 L122 334", stroke="#d9546a", width=11)
    s += circle(104, 318, 7, INK, "none", 0)
    return card("#d6efd4", s)


def rusty():
    s = ""
    # the loose end of the coil
    s += path("M250 388 Q330 420 436 404 L428 372 Q340 384 300 350 Z", "#a9714c")
    s += circle(228, 244, 160, "#b07650")
    # rolled layers
    for r, a, b in ((140, 20, 330), (119, 200, 520), (99, 60, 370)):
        p = lambda t: (228 + r * math.cos(math.radians(t)), 244 + r * math.sin(math.radians(t)))
        x1, y1 = p(a)
        x2, y2 = p(b)
        s += path(f"M{x1:.0f} {y1:.0f} A{r} {r} 0 1 1 {x2:.0f} {y2:.0f}", stroke="#6f442c", width=6)
    s += circle(228, 244, 82, "#c99370", width=7)
    for x, y, r in ((118, 170, 13), (132, 190, 7), (335, 190, 10), (160, 352, 11), (300, 120, 8), (342, 296, 6)):
        s += circle(x, y, r, "#e2863f", "none", 0)
    s += eye(197, 230, 19, 2, 2) + eye(259, 230, 19, 2, 2)
    s += circle(197, 230, 29, width=6) + circle(259, 230, 29, width=6) + path("M225 224 q3 -6 6 0", width=6)
    s += path("M168 190 Q190 174 218 190", stroke="#f4f1ea", width=14)
    s += path("M238 190 Q266 174 288 190", stroke="#f4f1ea", width=14)
    s += path(
        "M228 270 C206 254 180 268 168 290 C190 284 208 296 228 282 C248 296 266 284 288 290 C276 268 250 254 228 270 Z",
        "#f4f1ea",
        width=6,
    )
    s += smile(228, 298, 14, 8, 6)
    # walking cane
    s += path("M404 408 L404 236 q0 -34 -30 -30", stroke=INK, width=20)
    s += path("M404 408 L404 236 q0 -34 -30 -30", stroke="#8a939f", width=8)
    return card("#dde6ee", s)


def comet():
    s = ""
    for x, y, r in ((74, 300, 5), (130, 396, 4), (392, 92, 6), (420, 190, 4), (300, 54, 4), (64, 214, 3), (196, 430, 4)):
        s += sparkle(x, y, r * 3, "#ffffff")
    s += path("M52 62 Q214 108 380 232 L246 372 Q122 222 52 62 Z", "#e8505b")
    s += path("M92 96 Q232 150 362 254 L266 356 Q162 232 92 96 Z", "#ff9d3c", "none", 0)
    s += path("M146 148 Q256 196 346 272 L282 340 Q204 250 146 148 Z", "#ffd449", "none", 0)
    s += circle(302, 290, 108, "#ffe27a")
    s += circle(318, 306, 78, "#fff3b8", "none", 0)
    s += eye(270, 272, 25, 6, 1) + eye(342, 272, 25, 6, 1)
    s += path("M240 228 L294 246", width=10) + path("M372 228 L318 246", width=10)
    s += cheeks(236, 376, 314) + grin(308, 318, 30, 28)
    for d in ("M50 150 L112 196", "M46 236 L100 270", "M150 62 L212 92"):
        s += path(d, stroke="#fff", width=8)
    return card("#343a73", s, shadow=False)


def gauge():
    s = ""
    s += path("M222 70 L258 70 L258 100 L222 100 Z", "#aeb6c2", width=7)
    s += path("M198 48 L282 48 L282 74 L198 74 Z", "#cfd5de", width=7)
    s += path("M224 390 L256 390 L256 420 L240 436 L224 420 Z", "#cfd5de", width=7)
    s += circle(240, 244, 156, "#b9c1cc")
    s += circle(240, 244, 130, "#fffdf6", width=7)
    for i in range(36):
        a = math.radians(i * 10)
        r1 = 104 if i % 3 == 0 else 114
        s += path(
            f"M{240 + r1 * math.cos(a):.1f} {244 + r1 * math.sin(a):.1f} L{240 + 121 * math.cos(a):.1f} {244 + 121 * math.sin(a):.1f}",
            width=5 if i % 3 == 0 else 3,
        )
    # half-closed, unimpressed eyes
    for x in (195, 285):
        s += eye(x, 220, 27, 0, 7)
        s += path(f"M{x - 27} 218 A27 27 0 0 1 {x + 27} 218 Z", "#e7e2d3", width=6)
    s += path("M164 176 L224 184", width=9) + path("M316 164 L258 180", width=9)
    s += circle(285, 222, 41, width=7, stroke="#c58b23")
    s += path("M314 252 Q350 300 330 366", stroke="#c58b23", width=5)
    # the needle sits where the mouth would be
    s += path("M240 298 L156 330", stroke="#d9364a", width=8) + circle(240, 298, 12, INK, "none", 0)
    s += path("M214 334 L268 334", width=8)
    return card("#e6ead0", s)


def doll(cx, base, k, coat, scarf, face=True):
    """A nesting doll, `k` times the size of the big one, standing on `base`."""
    s = f'<g transform="translate({cx},{base}) scale({k}) translate(-240,-420)">'
    s += path("M240 58 C172 58 140 112 140 170 C140 206 156 222 150 240 C108 280 100 330 114 372 Q128 420 176 420 L304 420 Q352 420 366 372 C380 330 372 280 330 240 C324 222 340 206 340 170 C340 112 308 58 240 58 Z", coat)
    s += path("M240 80 C188 80 162 122 162 166 C162 212 196 240 240 240 C284 240 318 212 318 166 C318 122 292 80 240 80 Z", scarf, width=7)
    s += circle(240, 166, 60, "#ffe1c6", width=7)
    if face:
        s += path("M184 150 Q214 96 250 118 Q276 134 296 150 Q280 108 240 106 Q200 108 184 150 Z", "#6b3f2a", "none", 0)
        s += eye(218, 166, 15, 1, 2) + eye(262, 166, 15, 1, 2) + cheeks(197, 283, 188) + smile(240, 192, 13, 8, 5)
    s += path("M220 240 L240 258 L260 240 L268 276 L240 262 L212 276 Z", "#ffd449", width=6)
    return s + "</g>"


def matryoshka():
    coat = "#d9546a"
    s = doll(194, 420, 1.0, coat, "#2f9c95")
    # the apron is a Material: points, and one of them opened up
    s += path("M132 284 Q194 268 256 284 L248 392 Q194 408 140 392 Z", "#fff6e6", width=7)
    for i in range(5):
        for j in range(5):
            if (i, j) != (2, 2):
                s += circle(154 + 20 * i, 300 + 20 * j, 5, INK, "none", 0)
    s += circle(194, 340, 24, "#cdeeea", width=5)
    s += doll(194, 360, 0.11, coat, "#2f9c95", face=False)
    # a smaller one of her, and a smaller one still
    s += doll(366, 424, 0.46, "#2f9c95", "#d9546a")
    s += doll(434, 426, 0.19, coat, "#2f9c95")
    return card("#f9dbe4", s)


def errata():
    s = ""
    s += path("M300 318 L408 426", width=52) + path("M300 318 L408 426", stroke="#8c5a3c", width=34)
    s += circle(208, 220, 150, "#8c5a3c")
    s += circle(208, 220, 122, "#d9f0fb", width=8)
    s += path("M118 196 Q128 136 188 116", stroke="#fff", width=16)
    # one eye is always closer to the glass
    s += eye(164, 214, 27, 5, 3) + eye(255, 206, 46, -6, 4)
    s += path("M136 172 Q160 160 188 172", width=8) + path("M212 146 Q254 116 298 144", width=9)
    s += cheeks(130, 296, 266) + grin(204, 272, 28, 26)
    # today's find
    s += '<g transform="translate(376,112) rotate(35)">'
    for dx in (-1, 1):
        for y in (-16, 4, 24):
            s += path(f"M{dx * 24} {y} l{dx * 20} {(y - 4) // 2}", width=6)
        s += path(f"M{dx * 8} -38 q{dx * 6} -20 {dx * 20} -22", width=6)
    s += circle(0, -28, 17, INK, width=6) + ellipse(0, 8, 32, 37, "#e8434f", width=7)
    s += path("M0 -26 L0 44", width=5)
    for x, y in ((-15, -6), (15, 2), (-13, 22), (13, 26)):
        s += circle(x, y, 6, INK, "none", 0)
    s += circle(-6, -32, 4, "#fff", "none", 0) + circle(7, -32, 4, "#fff", "none", 0)
    s += "</g>"
    return card("#fdefba", s)


TEAM = [
    ("nib", nib, "Nib", "front desk"),
    ("crucible", crucible, "Crucible", "lab manager"),
    ("snip", snip, "Snip", "Coupon"),
    ("rusty", rusty, "Rusty", "Provenance"),
    ("matryoshka", matryoshka, "Matryoshka", "Nested"),
    ("comet", comet, "Comet", "fast laser"),
    ("gauge", gauge, "Gauge", "checks"),
    ("errata", errata, "Errata", "bug hunt"),
]


def svg(width, height, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Inter, Helvetica, sans-serif">{body}</svg>'
    )


def text(x, y, size, content, weight=400, color=INK):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="middle">{content}</text>'


def group():
    w, h = 2060, 1290
    s = f'<rect width="{w}" height="{h}" rx="48" fill="#fbf8f2"/>'
    s += text(w / 2, 108, 76, "materialab", 800)
    s += text(w / 2, 162, 32, "cut it anywhere, get the same answer (we are working on it)", 400, "#6b6880")
    for i, (_, draw, name, role) in enumerate(TEAM):
        x, y = 40 + (i % 4) * 500, 204 + (i // 4) * 540
        s += f'<g transform="translate({x},{y})">{draw()}</g>'
        s += text(x + 240, y + 514, 38, f'{name} <tspan font-weight="400" fill="#6b6880">· {role}</tspan>', 700)
    return svg(w, h, s)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for slug, draw, _, _ in TEAM:
        (OUT / f"{slug}.svg").write_text(svg(480, 480, draw()))
    (OUT / "team.svg").write_text(group())
