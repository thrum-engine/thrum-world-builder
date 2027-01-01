"""Street-level details shared by the civic and merchant profiles."""
from math import cos, sin, pi
from ...section import arc


def faces(s, a, b):
    """For each elevation, local negative y points out to the street."""
    yield 0, s.along((0, -b), (1, -b))
    yield 1, s.along((a, 0), (a, 1))
    yield 2, s.along((0, b), (-1, b))
    yield 3, s.along((-a, 0), (-a, -1))


def sash(s, x, sill, width, height, *, rounded=False, shutters=False, panes=2):
    a, top = width / 2, sill + height
    spring = top - a if rounded else top
    s.select("Recess")
    s.box("Limestone", x, -.035, (sill + spring) / 2, width + .20, .09, spring - sill)
    s.panel("Shadow", x - a, x + a, -.084, sill, spring)
    s.box("Plaster", x, -.082, sill, width + .37, .168, .112)
    if rounded:
        s.band("Plaster", x, spring, a, a + .113, 0, pi, -.123, 0, 9)
        s.prism("Shadow", arc(x, spring, a, count=9), -.085, -.037)
        for k in (-1, 0, 1):
            s.bar("Cream", (x, spring), (x + a * sin(k * .77), spring + a * cos(k * .77)),
                  -.101, .032, .027)
    else:
        s.box("Plaster", x, -.069, top, width + .27, .146, .116)
    s.select("Transoms")
    for j in range(panes + 1):
        cx = x - a + j * width / panes
        s.box("Paper", cx, -.096, (sill + spring) / 2, .041, .045, spring - sill)
    for k in (.54, 1):
        s.box("Cream", x, -.096, sill + (spring - sill) * k, width, .044, .044)
    if shutters:
        s.select("Shutters")
        for side in (-1, 1):
            cx = x + side * (a + .246)
            s.box(s.plan.paint, cx, -.074, (sill + spring) / 2, .285, .098, spring - sill)
            for k in range(6):
                z = sill + (k + .5) * (spring - sill) / 6
                s.panel("Pitch", cx - .107, cx + .107, -.126, z - .012, z + .012)


def entry(s, radius=1, spring=2.18):
    """Painted double door, fanlight and voussoirs. A sealed visual shell."""
    p = s.plan
    s.select("Portal")
    for sign in (-1, 1):
        x = sign * (radius + .115)
        s.box("Plaster", x, -.101, spring / 2, .21, .238, spring)
        s.box("Limestone", x, -.116, .195, .265, .264, .39)
        s.box("Plaster", x, -.133, spring, .312, .284, .132)
    s.band("Limestone", 0, spring, radius, radius + .22, 0, pi, -.168, .02, 16)
    for i in range(9):
        material = "Cream" if i == 4 else "Plaster"
        s.band(material, 0, spring, radius - .015, radius + (.32 if i == 4 else .22),
               pi * (i + .015) / 9, pi * (i + .985) / 9, -.224, -.159, 2)
    s.prism("Shadow", arc(0, spring, radius, count=16), -.084, .012)
    for i in range(1, 8):
        s.bar("Gold", (0, spring), (radius * cos(pi * i / 8), spring + radius * sin(pi * i / 8)),
              -.105, .037, .04)
    s.box("Plaster", 0, -.107, spring, radius * 2, .136, .111)
    s.select("Doors")
    for side in (-1, 1):
        x = side * radius * .5
        s.box(p.paint, x, -.041, spring / 2, radius - .014, .109, spring)
        for z, h in ((spring * .25, spring * .32), (spring * .716, spring * .407)):
            a = radius * .365
            s.box("Pitch", x, -.106, z, a * 2, .022, h)
            s.box(p.paint, x, -.128, z, a * 2 - .056, .044, h - .056)
        s.rod("Gold", (side * .085, -.143, .91), (side * .085, -.143, 1.17), .026, 6)
    s.box("Limestone", 0, -.20, .052, 2 * radius + .08, .459, .104)


def pennant(s, base, span, drop, sign=1):
    """Bicolour swallowtail, folded around a fixed halyard."""
    s.select("Colours")
    x, y, z = base
    for j in range(7):
        a, b = j / 7, (j + 1) / 7
        def at(t, f):
            reach = t * span - (.205 * span if t == 1 and f == .5 else 0)
            return (x + reach * sign, y + sin(t * 7) * span * .074 * t,
                    z - drop * (f + .14 * sin(t * 4.1) + .14 * t))
        for k, colour in enumerate(("Signal", "Paper")):
            points = [at(a, k / 2), at(b, k / 2), at(b, (k + 1) / 2), at(a, (k + 1) / 2)]
            # Two sides of cloth with a narrow turned hem, never duplicate
            # coincident faces with opposing normals.
            if sign > 0:
                points.reverse()
            s.mesh(colour, points + [(u, v + .011, w) for u, v, w in points],
                   [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2),
                    (2, 6, 7, 3), (3, 7, 4, 0)])


def disk(s, material, x, y, z, r, depth, sides=32):
    s.prism(material, arc(x, z, r, 0, 2 * pi, sides)[:-1], y - depth * .5, y + depth * .5)


def square_rim(s, mat, a, b, low, high, width):
    for k in (-1, 1):
        s.box(mat, 0, k * (b - width * .5), (low + high) / 2, 2 * a, width, high - low)
        s.box(mat, k * (a - width * .5), 0, (low + high) / 2, width, 2 * (b - width), high - low)


def cartouche(s, z, width, height):
    s.select("Fascia")
    s.box("Gold", 0, -.067, z, width + .113, .16, height + .075)
    s.box(s.plan.paint, 0, -.11, z, width, .128, height)
    s.sign(s.plan.sign, 0, -.179, z, width - .17, height * .58, "Paper")
