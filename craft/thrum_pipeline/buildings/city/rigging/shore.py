"""Members attach through ordinary prop sockets in the public SDK recipe."""
from math import ceil, cos, pi, sin

from ..frontage.trim import pennant
from .lines import line, mark, mix, spar


def signal(s, p):
    s.select("Signal")
    height, h = p.pole_height_m, p.anchor
    spar(s, (0, 0, .026), (0, 0, height), .126, tip=.453, paint="Fir")
    s.box("Iron", 0, 0, .042, .393, .393, .084)
    for sign in (-1, 1):
        s.box(p.paint, .122 * sign, 0, .48, .083, .211, .882)
        line(s, (sign * .027, 0, h - .404), (sign * .604, 0, h + .038), .031, "Grip")
    for z in (.226, .748, h - .324):
        s.turned("Iron", 0, 0, [(z, .171 if z < 1 else .106), (z + .076, .169 if z < 1 else .104)], 8)
    spar(s, (-.812, 0, h), (.812, 0, h), .065, tip=1, paint=p.paint)
    s.oval("Brass", 0, 0, height, .087, .087, .101, 8)
    pennant(s, (0, 0, height - .104), 1.114, .463)
    line(s, (-.774, 0, h), (-.129, 0, 1.113), .016, "Rope")
    return dict(pivot="ground", zone="quay", footprint_m=[.4, .4],
                sockets=dict(line=[0, h, 0], left=[-.759, h, 0], right=[.759, h, 0]))


def festoon(s, p):
    s.select("Festoon")
    a, b = (0, 0, 0), (p.span_m, 0, 0)
    line(s, a, b, .021, "Iron", sag=p.drop, sides=6)
    n = ceil(p.span_m / .599)
    for i in range(n):
        x, y, z = mix(a, b, (i + .5) / n, sag=p.drop)
        z -= .025 * (i % 3)
        line(s, (x, y, z + .057), (x, y, z - .141), .014, "Iron")
        s.turned("Grip", x, y, [(z - .17, .044), (z - .112, .039)], 7)
        s.turned("Opal", x, y, [(z - .311, .041), (z - .269, .078), (z - .208, .068),
                                 (z - .166, .036)], 8)
        s.turned(p.paint if i % 2 else "Oxide", x, y, [(z - .208, .114), (z - .163, .054)], 8)
    return dict(pivot="end", zone="overhead", sockets=dict(end=mark(b)), span_m=p.span_m,
                point_light=dict(position=[p.span_m / 2, -p.drop - .33, 0], intensity=21.4,
                                 color=[1, .622, .323], range=3.9))


def float_bead(s, x, y, z, colour, r):
    for start, end, size1, size2, mat in (
        (-1.36, -.43, .537, .993, colour), (-.43, .43, .993, .993, "Paper"),
        (.43, 1.36, .993, .537, colour)
    ):
        s.turned(mat, x, y, [(z + r * start, size1 * r), (z + r * end, size2 * r)], 7)


def net(s, p):
    w, h = p.net_width_m, 2.295
    half = w / 2
    s.select("Frame")
    for side in (-1, 1):
        x = half * side
        s.box("Pitch", x, 0, h / 2, .119, .108, h)
        s.box("Grip", x, 0, .057, .192, .818, .114)
        for sign in (-1, 1):
            line(s, (x, .36 * sign, .073), (x, .023 * sign, .739), .044, "Fir", sides=6)
        for i in range(3):
            s.box("Rope", x, 0, h - .314 + i * .041, .132, .128, .039)
    line(s, (-half - .146, 0, h - .134), (half + .146, 0, h - .134), .064, "Fir", sides=8)
    s.select("Net")
    top = h - .177
    def at(u, v):
        tension = sin(u * pi)
        fold = sin(17.5 * u + .66 * v)
        return (w * (u - .5) * (.971 - v * .06),
                -.036 + tension * (.095 * fold + .169 * v),
                top - .227 * tension - v * (1.322 + .115 * cos(13 * u) + .093 * fold))

    n, rows = ceil(w / .318), 11
    for j in range(rows):
        # Alternate a half-cell shift for a hanging diamond mesh. Keep the
        # same nodes for vertical tension, float lines and sinkers.
        for i in range(n + 1):
            a = at((i + (j % 2) * .5) / (n + .5), j / rows)
            for dx in (0, 1 if j % 2 else -1):
                if 0 <= i + dx <= n:
                    b = at((i + dx + ((j + 1) % 2) * .5) / (n + .5), (j + 1) / rows)
                    line(s, a, b, .0105, "Pine" if dx else "Pitch", sides=4)
    for j in (0, rows):
        last = None
        for i in range(n + 1):
            point = at((i + (j % 2) * .5) / (n + .5), j / rows)
            if not j:
                line(s, point, (point[0], 0, top + .047), .015, "Rope")
                if i % 2 == 0:
                    float_bead(s, *point, "Signal" if i % 4 else "Ochre", .089)
            else:
                s.oval("Iron", *point, .035, .031, .056, 5)
            if last:
                line(s, last, point, .021, "Rope")
            last = point
    return dict(pivot="ground", zone="quay", footprint_m=[w + .21, .829],
                sockets=dict(left=[-half - .108, h - .134, 0], right=[half + .108, h - .134, 0]))


def trade(s, p):
    s.select("Bracket")
    s.box("Iron", 0, -.047, 0, .224, .104, .587)
    for sign in (-1, 1):
        line(s, (0, -.088, sign * .207), (0, -.132, sign * .207), .039, "Gold", sides=7)
    line(s, (0, -.073, .146), (0, -1.329, .146), .054, "Iron", sides=7)
    line(s, (0, -.057, -.206), (0, -.617, .146), .031, "Iron", sides=6)
    s.oval("Gold", 0, -1.349, .146, .077, .09, .077, 9)
    with s.along((0, -.773), (0, .227)):
        for x in (-.324, .324):
            line(s, (x, 0, .149), (x, 0, -.251), .022, "Brass")
        s.select("Nameboard")
        s.box("Gold", 0, 0, -.531, 1.039, .133, .617)
        s.box(p.paint, 0, 0, -.531, .994, .154, .566)
    for sign in (-1, 1):
        with s.along((0, -.773), (0, -.773 + sign)):
            s.sign(p.trade, 0, -.084, -.644, .859, .158, "Paper")
            # A fish emblem remains legible from either approach.
            s.prism("Gold", [(-.258, -.447), (-.113, -.501), (.068, -.492), (.223, -.424),
                             (.128, -.355), (-.105, -.342), (-.208, -.395),
                             (-.334, -.329), (-.328, -.504)], -.105, -.074)
            line(s, (.116, -.093, -.402), (.116, -.11, -.402), .023, "Iron", sides=6)
    return dict(pivot="wall", zone="facade", outward=[0, 0, 1], sockets=dict(tip=[0, .144, 1.349]))
