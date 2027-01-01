"""Coastal workboat fittings. All profiles scale from the vessel stations."""
from math import cos, sin, tau

from .lines import line, mark, sweep


def house(s, p, sockets):
    a, d = .284 * p.beam_m, p.length_m * .071
    y = p.y(.212)
    z = p.deck(.212)
    h = 1.485 if p.two else 1.072
    roof = z + h
    s.select("Coachroof")
    s.box("Pitch", 0, y, z + .119, 2 * a + .09, 2 * d + .09, .388)
    s.box("Paper", 0, y, z + h / 2, 2 * a, 2 * d, h)
    s.box("Grip", 0, y, roof - .029, 2 * a + .29, 2 * d + .323, .116)
    s.box(p.paint, 0, y, roof + .01, 2 * a + .32, 2 * d + .344, .087)
    s.box("Paper", 0, y, roof + .081, 2 * a + .253, 2 * d + .287, .064)
    for sign in (-1, 1):
        x = sign * a
        line(s, (x * .807, y - d, roof + .185), (x * .807, y + d, roof + .185), .035, "Pitch", sides=7)
        for side in (-1, 1):
            s.box("Grip", x, y + side * d, z + h / 2, .115, .101, h)
            s.box("Brass", x * .807, y + side * d, roof + .143, .075, .093, .107)
            s.box("Pitch", x * .613, y + side * d, roof - .353, .584 * a, .097, h * .342)
            s.box("Shadow", x * .613, y + side * (d + .056), roof - .353, .51 * a, .023, h * .288)
        for i in range(-1, 2):
            yy = y + i * d * .592
            s.box("Grip", x, yy, roof - .377, .115, d * .529, h * .362)
            s.box("Shadow", x + .063 * sign, yy, roof - .377, .028, d * .439, h * .299)
            s.box("Felt", x + .082 * sign, yy, roof - .304, .023, d * .436, h * .143)
        s.box(p.paint, x, y, z + .33 * h, .126, 2 * d, .107)
    s.box("Grip", 0, y - d, z + h * .512, a * .562, .173, h * .881)
    for i in range(4):
        s.box(p.paint, (i - 1.5) * a * .128, y - d - .09, z + h * .51, a * .119, .051, h * .833)
    line(s, (-.109, y - d - .117, z + .57), (-.109, y - d - .176, z + .57), .037, "Brass")
    s.box("Grip", 0, y + d, roof - .353, a * .594, .097, h * .342)
    s.box("Shadow", 0, y + d + .056, roof - .353, .51 * a, .023, h * .288)
    x, yy = -.62 * a, y - .693 * d
    s.turned("Iron", x, yy, [(roof + .105, .094), (roof + .451, .094), (roof + .487, .141),
                            (roof + .525, .135)], 8)
    sockets["roof"] = mark((0, y, roof + .113))
    # A bronze wheel, hub and binnacle distinguish the companionway from a crate.
    s.select("Wheel")
    y, z = p.y(.083), p.deck(.083)
    s.turned("Pitch", 0, y, [(z - .033, .193), (z + .076, .207), (z + .153, .117),
                              (z + .727, .147), (z + .861, .191)], 10)
    s.turned("Brass", 0, y, [(z + .854, .198), (z + .92, .199), (z + 1.03, .061)], 10)
    line(s, (0, y - .231, z + .694), (0, y, z + .694), .082, "Iron", sides=8)
    s.band("Grip", 0, z + .694, .269, .321, 0, tau - .007, y - .221, y - .153, 18)
    for i in range(8):
        a = i * tau / 8
        line(s, (0, y - .178, z + .694), (.396 * cos(a), y - .178, z + .694 + .396 * sin(a)),
             .023, "Brass", sides=6)
    sockets["helm"] = mark((.474, y - .315, p.deck(.05)))


def cargo(s, p, sockets):
    s.select("Hatches")
    x, y, z = p.beam_m * .184, p.y(.475), p.deck(.475)
    for side in (-1, 1):
        cx = x * side
        s.box("Grip", cx, y, z + .179, x * 1.329, .132 * p.length_m, .377)
        for i in range(6):
            s.box("Plank" if i % 2 else "Cedar", cx + (i - 2.5) * .217 * x, y, z + .391,
                  x * .207, .134 * p.length_m, .048)
        for sign in (-1, 1):
            yy = y + sign * .047 * p.length_m
            s.box("Iron", cx, yy, z + .423, x * 1.308, .079, .026)
        sockets["cargo-port" if side < 0 else "cargo-starboard"] = mark((cx, y, z + .417))
    s.select("Windlass")
    y, z = p.y(.808), p.deck(.808)
    s.box("Grip", 0, y, z + .066, 1.278, .481, .224)
    for sign in (-1, 1):
        s.box("Pitch", sign * .411, y, z + .28, .092, .247, .486)
    line(s, (-.608, y, z + .369), (.608, y, z + .369), .118, "Brass", sides=9)
    for i in range(-4, 5):
        a = .058 * i
        line(s, (a - .026, y, z + .369), (a + .026, y, z + .369), .167, "Rope", sides=10)


def safety(s, p):
    """A lifering on each quarter and a belayed fall beside the helm."""
    s.select("Rings")
    for sign in (-1, 1):
        x, y = sign * (.284 * p.beam_m + .115), p.y(.212)
        z = p.deck(.212) + (.472 if p.two else .286)
        r = .257 if p.two else .186
        line(s, (x, y, z + r), (x - sign * .143, y, z + r), .057, "Iron", sides=6)
        rings = []
        colours = []
        for i in range(24):
            a = tau * i / 24
            ring = []
            for j in range(6):
                b = tau * j / 6
                size = r * (1 + .283 * cos(b))
                ring.append((x + .283 * r * sin(b), y + size * cos(a), z + size * sin(a)))
            rings.append(ring)
            colours.append("Paper" if i % 6 < 2 else "Signal")
        sweep(s, colours, rings, loop=True)
    s.select("Belayed")
    x, y = .688 * p.beam(.113), p.y(.113)
    z = p.rail(.113)
    line(s, (x, y, z + .044), (p.beam(.113), y, z + .008), .037, "Grip", sides=6)
    for k in range(3):
        z0 = z - .143 + k * .011
        points = [(x + k * .036, y + .119 * cos(i * tau / 11), z0 + .183 * sin(i * tau / 11))
                  for i in range(12)]
        for a, b in zip(points, points[1:]):
            line(s, a, b, .021, "Rope", sides=5)
