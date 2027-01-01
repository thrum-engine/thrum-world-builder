"""An inferred occupied room per party wall, with a clear approach to each exterior door."""
from random import Random

from ....buildings.city.waterside.fixtures import bench, counter


def shelving(s, x, d, width):
    """Solid uprights and shelves. At desk scale the book spines share one atlas swatch."""
    s.select("Bookcase")
    for side in (-1, 1):
        s.box("Walnut", x + side * width * .5, d - .399, 1.176, .08, .356, 2.352)
    for i in range(7):
        z = .176 + i * .36
        s.box("Pitch", x, d - .414, z, width + .156, .431, .05)
        if i < 6:
            s.panel("Volumes" if i % 2 else "Bindings", x - width / 2, x + width / 2,
                    d - .539, z + .025, z + .339)
    s.box("Plank", x, d - .408, 2.394, width + .242, .466, .061)


def desk(s, c, w, d, i):
    s.select("Desk")
    span = min(3.4, w * .51)
    s.box("Walnut", c, d - .785, .818, span, .679, .096)
    s.box("Teal", c, d - .799, .87, .889, .522, .007)
    for side in (-1, 1):
        x = c + side * (span / 2 - .261)
        s.box("Walnut", x, d - .773, .389, .467, .587, .778)
        for k in range(3):
            s.box("Pitch", x, d - 1.083, .202 + .21 * k, .405, .026, .18)
            s.box("Brass", x, d - 1.11, .219 + .21 * k, .108, .036, .028)
    s.box("Paper", c, d - .83, .882, .571, .352, .016)
    s.rod("Brass", (c + .17, d - .919, .897), (c + .32, d - .81, .897), .009, 5)
    x = c + min(.694, span / 2 - .202) * (-1 if i % 2 else 1)
    y = d - .747
    s.select("TaskLight")
    s.turned("Brass", x, y, [(.87, .108), (.9, .096), (.926, .021), (1.328, .018)], 7)
    s.turned("Opal", x, y, [(1.116, .183), (1.271, .116), (1.306, .078)], 9)
    s.light(x, y - .157, 1.107, 31.8)
    s.lights[-1]["fixture"] = "desk"


def furnish(s, p, left, right, i):
    w, c = right - left, (right + left) / 2
    d = p["depth"]
    if d <= 4.65 or w <= 3.3:
        return
    if p["arcade"]:
        s.plan.width, s.plan.b = min(w, 6.7), d - .206
        with s.along((c, 0), (c + 1, 0)):
            counter(s, Random(924 + i))
    else:
        desk(s, c, w, d, i)
    if w >= 5.21:
        for side in (-1, 1):
            shelving(s, c + side * (w / 2 - .81), d, min(w * .148, .894))
    if d >= 7 and w >= 4.65:
        s.select("Runner")
        s.box("Rug", c, d * .566, .004, min(2.51, w * .456), d * .397, .008)
        bench(s, c + (1 if i % 2 else -1) * (w / 2 - .57), d * .579, 2.024)
    s.select("Mantel")
    s.box("Walnut", c, d - .266, 1.884, min(2, w * .41), .112, 1.182)
    s.box("Brass", c, d - .327, 1.884, min(1.919, w * .397), .015, 1.094)
    s.box("Print", c, d - .341, 1.884, min(1.87, w * .39), .021, 1.036)
