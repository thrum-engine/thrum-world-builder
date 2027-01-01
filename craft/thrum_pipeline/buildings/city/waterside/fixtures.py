"""A public waiting room or a cargo office assembled from the same fittings."""

from math import cos, sin, tau


def lantern(s, x, y, z, *, bracket=True):
    s.select("Lamps")
    if s.compact:
        s.box(s.plan.paint, x, y, z + 0.121, 0.211, 0.211, 0.049)
        s.box("Paper", x, y, z, 0.162, 0.162, 0.211)
        s.box("Pitch", x, y * 0.58, z - 0.125, 0.096, abs(y), 0.051)
        return
    if bracket:
        s.box("Iron", x, y / 2, z - 0.195, 0.073, abs(y), 0.051)
        s.box("Iron", x, -0.084, z - 0.145, 0.103, 0.061, 0.28)
    s.turned("Patina", x, y, [(z - 0.205, 0.093), (z - 0.178, 0.131), (z - 0.138, 0.11)])
    s.turned("Opal", x, y, [(z - 0.14, 0.105), (z + 0.107, 0.105), (z + 0.132, 0.112)])
    for k in range(6):
        u, v = x + 0.105 * cos(k * tau / 6), y + 0.105 * sin(k * tau / 6)
        s.rod("Brass", (u, v, z - 0.147), (u, v, z + 0.147), 0.006, 6)
    s.turned("Patina", x, y, [(z + 0.121, 0.143), (z + 0.143, 0.143), (z + 0.239, 0.04), (z + 0.276, 0.041)])
    s.light(x, y - 0.188, z - 0.082, 6.8 if bracket else 10)


def life_ring(s, x, y, z):
    s.select("Buoy")
    s.box("Iron", x, y * 0.6, z + 0.284, 0.055, abs(y), 0.062)
    for i in range(48):
        points = []
        for j in (i, i + 1):
            angle = j * tau / 48
            for k in range(10):
                arc = k * tau / 10
                size = 0.267 + 0.077 * cos(arc)
                points.append((x + cos(angle) * size, y + sin(arc) * 0.077, z + sin(angle) * size))
        faces = [(j, j + 10, (j + 1) % 10 + 10, (j + 1) % 10) for j in range(10)]
        s.mesh("Rope" if i % 12 in (0, 1, 11) else "Signal", points, faces)


def stove_position(p):
    return p.a - 0.714, p.b - 0.866


def roof_vent(s):
    p = s.plan
    x, y = stove_position(p)
    z = p.height - x * p.rise / p.a
    s.select("Chimney")
    s.turned("Iron", x, y, [(z - 0.202, 0.117), (z + 1.275, 0.117), (z + 1.297, 0.166)])
    s.turned("Patina", x, y, [(z - 0.11, 0.282), (z + 0.368, 0.143), (z + 0.435, 0.143)])
    for sign in (-1, 1):
        s.box("Iron", x + sign * 0.117, y, z + 1.36, 0.021, 0.022, 0.185)
    s.turned("Iron", x, y, [(z + 1.434, 0.218), (z + 1.455, 0.218), (z + 1.523, 0.047)])


def stove(s):
    p = s.plan
    x, y = stove_position(p)
    z = p.height - x * p.rise / p.a
    s.select("Stove", 0.003)
    s.box("Iron", x, y, 0.026, 0.934, 1.034, 0.052)
    for u in (-0.148, 0.148):
        for v in (-0.148, 0.148):
            s.box("Iron", x + u, y + v, 0.14, 0.051, 0.062, 0.188)
    s.turned("Iron", x, y, [(0.221, 0.338), (0.252, 0.338), (0.277, 0.295),
                             (0.91, 0.293), (0.931, 0.344), (0.99, 0.344)], 24)
    s.turned("Iron", x, y, [(0.986, 0.157), (1.052, 0.117), (z - 0.137, 0.117)])
    for h in (0.295, 0.851):
        s.turned("Brass", x, y, [(h, 0.307), (h + 0.023, 0.307)], 24)
    s.box("Iron", x, y - 0.303, 0.617, 0.38, 0.103, 0.318)
    for i in range(6):
        s.box("Ember", x + (i - 2.5) * 0.047, y - 0.356, 0.616, 0.022, 0.008, 0.148)
    s.light(x, y - 0.425, 0.621, 4.9)


def bench(s, x, y, length):
    s.select("Seats", 0.006)
    for side in (-1, 1):
        s.box("Pitch", x, y + side * (length / 2 - 0.245), 0.22, 0.431, 0.127, 0.44)
    for j in range(3):
        s.box("Plank", x + (j - 1) * 0.172, y, 0.459, 0.161, length, 0.064)


def keg(s, x, y, h):
    s.select("Kegs")
    profile = [(0.001, 0.292), (h * 0.345, 0.345), (h * 0.66, 0.345), (h, 0.292)]
    s.turned("Cedar", x, y, profile, 18)
    for lo, hi in zip(profile, profile[1:]):
        z0, r0 = lo
        z1, r1 = hi
        a, b = 0.46, 0.54
        s.turned("Iron", x, y, [(z0 * a + z1 * b, r0 * a + r1 * b + 0.007),
                                  (z0 * b + z1 * a, r0 * b + r1 * a + 0.007)][::-1], 18)
    s.turned("Pitch", x + 0.113, y + 0.065, [(h, 0.034), (h + 0.026, 0.032)])


def oars(s):
    """Two tapered blades, mounted horizontally above the seats."""
    s.select("Oars", 0.002)
    with s.along((-s.plan.a + 0.214, 0), (-s.plan.a + 0.214, -1)):
        for t in (0.654, 0.837):
            for x in (-0.736, 0.736):
                s.box("Iron", x, -0.057, t - 0.037, 0.036, 0.187, 0.057)
            s.rod("Plank", (-1.18, 0, t), (0.928, 0, t), 0.026)
            s.rod("Grip", (0.902, 0, t), (1.268, 0, t), 0.032)
            s.prism(s.plan.paint, [(-1.648, t - 0.077), (-1.025, t - 0.044), (-0.886, t),
                                   (-1.025, t + 0.044), (-1.648, t + 0.077)], -0.022, 0.022)


def counter(s, rng):
    p = s.plan
    y, width = p.b - 0.81, p.width * 0.528
    s.select("Counter", 0.009)
    for side in (-1, 1):
        s.box("Pitch", side * (width / 2 - 0.131), y, 0.449, 0.139, 0.643, 0.898)
    for j in range(7):
        s.box(p.paint, 0, y - 0.297, 0.077 + j * 0.123, width - 0.092, 0.103, 0.118)
    s.box("Plank", 0, y, 0.917, width, 0.756, 0.084)
    s.box("Brass", 0, y - 0.373, 0.903, width, 0.021, 0.024)
    s.select("Papers")
    for j in range(3):
        s.box("Paper", rng.uniform(-0.027, 0.027), y + rng.uniform(-0.031, 0.031),
              0.961 + j * 0.004, 0.631, 0.443, 0.004)
    s.select("Chart")
    s.box("Chart", 0, y, 0.973, 0.766, 0.415, 0.004)
    s.select("Papers")
    s.rod("Brass", (-0.26, y - 0.164, 0.981), (0.091, y + 0.119, 0.981), 0.006)
    s.select("Bell")
    s.turned("Pitch", 0.669, y - 0.157, [(0.96, 0.112), (0.986, 0.112), (1.002, 0.086)])
    s.turned("Brass", 0.669, y - 0.157, [(1.003, 0.094), (1.042, 0.087), (1.074, 0.061),
                                                   (1.09, 0.03), (1.099, 0.012), (1.117, 0.012),
                                                   (1.121, 0.03), (1.133, 0.024)], 16)
    s.select("Books")
    z = 0.959
    for i, color in enumerate(("Pitch", p.paint, "Oxide")):
        x = -width * 0.266 + rng.uniform(-0.032, 0.032)
        s.box("Paper", x, y, z + 0.041, 0.264, 0.324, 0.074)
        for side in (0.003, 0.08):
            s.box(color, x, y, z + side, 0.279, 0.337, 0.006)
        s.box(color, x, y - 0.166, z + 0.041, 0.279, 0.018, 0.083)
        z += 0.083
    lantern(s, width * 0.391, y, 1.164, bracket=False)


def pendant(s, top):
    s.select("Pendant")
    s.rod("Iron", (0, 0, 2.517), (0, 0, top), 0.011)
    s.turned("Patina", 0, 0, [(2.442, 0.256), (2.479, 0.256), (2.583, 0.089)], 20)
    s.oval("Opal", 0, 0, 2.456, 0.098, 0.098, 0.136, 14)
    s.light(0, 0, 2.256, 21.3)


def stockroom(s, rng):
    """A chart desk overlooking the quay and a wall of stocked open shelving."""
    p = s.plan
    z = p.stair["floor"]
    s.level = "Workshop"
    s.select("Desk")
    y = -p.b - 0.256
    for x in (-1.23, 1.23):
        s.box("Pitch", x, y, z + 0.397, 0.117, 0.684, 0.794)
    s.box("Plank", 0, y, z + 0.824, 2.731, 0.824, 0.064)
    s.select("Chart")
    s.box("Chart", 0, y, z + 0.861, 1.421, 0.707, 0.01)
    s.select("Scroll")
    for q in (-0.661, 0.661):
        s.rod("Rope", (q, y - 0.346, z + 0.897), (q, y + 0.346, z + 0.897), 0.036)
    lantern(s, 1.102, y, z + 1.061, bracket=False)
    s.select("Stool")
    s.turned("Cedar", 0, y + 0.844, [(z, 0.249), (z + 0.067, 0.22),
                                      (z + 0.173, 0.069), (z + 0.412, 0.087),
                                      (z + 0.443, 0.236), (z + 0.511, 0.236)])
    s.select("Shelves")
    xc = p.a - 0.431
    for u in (-1.642, 0, 1.642):
        s.box("Pitch", xc, u, z + 1.134, 0.571, 0.084, 2.268)
    for i in range(5):
        h = z + 0.17 + i * 0.494
        s.box("Cedar", xc, 0, h, 0.591, 3.437, 0.058)
        if i == 4:
            break
        for side in (-1, 1):
            for j in range(3):
                length = rng.uniform(0.344, 0.44)
                height = rng.uniform(0.253, 0.379)
                tint = rng.choice(("Cedar", "Plank", "Oxide", p.paint))
                v = side * (0.328 + j * 0.487)
                s.box(tint, xc, v, h + 0.029 + height / 2, 0.465, length, height)
                s.box("Paper", xc - 0.236, v, h + 0.228, 0.008, 0.216, 0.088)
    s.light(0.4, 0.413, z + 2.288, 18)


def chalk_rows(p):
    """Local Y-up anchors on the two ruled lines for a site-specific tide table."""
    return [dict(at=[0, round(1.873 - i * .304, 3), round(-p.b + .251, 5)],
                 size_m=[1.18, .14], normal=[0, 0, 1]) for i in range(2)]


def tide_board(s):
    """Public mark board behind the ticket desk, visible from the entrance."""
    p = s.plan
    s.select("Tides")
    x, y, z = 0, p.b - 0.168, 1.852
    s.box("Pitch", x, y, z, 1.483, 0.096, 1.147)
    s.box(p.paint, x, y - 0.056, z, 1.394, 0.041, 1.053)
    s.sign("HIGH WATER", x, y - 0.082, z + 0.316, 1.254, 0.12, "Paper", "Heading")
    for row, line in zip(chalk_rows(p), ("AM  06 40", "PM  19 10"), strict=True):
        x, h, face = row["at"]
        s.box("Cream", x, y - 0.081, h + 0.151, 1.31, 0.009, 0.012)
        s.sign(line, x, -face, h, *row["size_m"], "Paper", "Times")


def furnish(s, rng):
    p = s.plan
    s.level = "Inside"
    counter(s, rng)
    stove(s)
    keg(s, -p.a + 0.588, p.b - 0.61, 0.812)
    if p.use == "landing":
        tide_board(s)
        bench(s, -p.a + 0.559, -0.21, p.depth * 0.53)
        bench(s, p.a - 0.576, -0.394, p.depth * 0.424)
        oars(s)
    else:
        for i in range(4):
            keg(s, -p.a + 0.604 + 0.762 * (i % 2), 0.35 - i // 2, 0.82 - 0.059 * (i % 2))
    pendant(s, p.eave - 0.15)
