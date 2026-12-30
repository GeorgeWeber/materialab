"""The two bosses, in the team's style. `python bosses.py` writes bosses.svg;
`node render.js` turns it into a PNG."""

from draw import INK, OUT, card, cheeks, circle, ellipse, eye, path, smile, svg, text


def person(coat, lining, headwear, hands):
    """A figure in a lab coat. Headwear covers the head, hands hold the story."""
    s = path("M132 420 Q138 300 240 296 Q342 300 348 420 Z", coat)
    s += path("M206 300 L240 366 L274 300 Z", lining, width=7)
    s += path("M240 366 L240 420", width=6)
    s += circle(240, 208, 92, "#f6d7bd")
    s += eye(207, 210, 20, 2, 3) + eye(273, 210, 20, -2, 3)
    s += cheeks(178, 302, 244) + smile(240, 248, 24, 13)
    return s + headwear + hands


def george():
    helmet = path("M142 178 Q146 88 240 86 Q334 88 338 178 Z", "#ffd449")
    helmet += path("M122 178 L358 178", width=18) + path("M126 178 L354 178", stroke="#ffd449", width=6)
    helmet += path("M240 88 L240 150", stroke="#e0a800", width=14)
    # Nib, held up and waving
    nib = path("M326 338 L346 316 L404 316 L384 338 Z", "#ffc476", width=7)
    nib += path("M384 338 L404 316 L404 372 L384 394 Z", "#d9771f", width=7)
    nib += path("M326 338 L384 338 L384 394 L326 394 Z", "#f59f3a", width=7)
    nib += eye(343, 362, 9, 1, 1) + eye(367, 362, 9, 1, 1) + smile(355, 376, 7, 4, 4)
    nib += ellipse(346, 398, 30, 15, "#f6d7bd", width=7)
    return card("#cde6f6", person("#fdfdfb", "#8fb8d8", helmet, nib))


def brodan():
    goggles = path("M148 174 Q158 98 240 96 Q322 98 332 174 Z", "#5b5f8a")
    goggles += path("M142 162 L338 162", width=16)
    goggles += ellipse(206, 146, 34, 24, "#9be3c0") + ellipse(274, 146, 34, 24, "#9be3c0")
    goggles += path("M190 140 q8 -10 20 -9 M258 140 q8 -10 20 -9", stroke="#fff", width=6)
    # a dendrite, grown one tip at a time
    dendrite = ""
    for d in (
        "M122 392 L122 296",
        "M122 370 L92 350 M122 370 L152 350",
        "M122 338 L100 322 M122 338 L144 322",
        "M122 310 L110 298 M122 310 L134 298",
    ):
        dendrite += path(d, stroke=INK, width=17)
    for d in (
        "M122 392 L122 296",
        "M122 370 L92 350 M122 370 L152 350",
        "M122 338 L100 322 M122 338 L144 322",
        "M122 310 L110 298 M122 310 L134 298",
    ):
        dendrite += path(d, stroke="#7fd4ee", width=6)
    dendrite += ellipse(122, 398, 30, 15, "#f6d7bd", width=7)
    return card("#f6e3d3", person("#3f8f86", "#e9f4f2", goggles, dendrite))


def bosses():
    w, h = 1040, 620
    s = f'<rect width="{w}" height="{h}" rx="40" fill="#fbf8f2"/>'
    for i, (draw, name, role) in enumerate(
        ((george, "George", "in the flesh"), (brodan, "Brodan", "next door"))
    ):
        x = 30 + i * 500
        s += f'<g transform="translate({x},30)">{draw()}</g>'
        s += text(x + 240, 570, 40, f'{name} <tspan font-weight="400" fill="#6b6880">· {role}</tspan>', 700)
    return svg(w, h, s)


if __name__ == "__main__":
    (OUT / "bosses.svg").write_text(bosses())
