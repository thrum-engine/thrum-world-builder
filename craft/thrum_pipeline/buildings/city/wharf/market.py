"""One market bay. Fit the roof and the goods to the trade, with shared anchors."""

from math import cos, sin, tau
from random import Random


def frame(s):
    s.select("Frame")
    for x in (-1.087, 1.087):
        for y in (-0.483, 0.483):
            s.box("Pitch", x, y, 1.042, 0.098, 0.093, 2.084)
            s.box(s.plan.paint, x, y, 0.171, 0.118, 0.11, 0.342)
            for i in range(3):
                s.box("Rope", x, y, 1.945 + 0.031 * i, 0.117, 0.118, 0.027)
            s.bar("Plank", (x, 1.612), (x * 0.626, 2.003), y, 0.079, 0.079)
        s.box("Pitch", x, 0, 2.023, 0.073, 1.136, 0.081)
        with s.along((x, 0), (x, 1)):
            for y in (-0.573, 0.573):
                s.bar("Pitch", (0, 2.339), (y, 1.999), 0, 0.074, 0.072)
    s.box("Pitch", 0, 0, 2.345, 2.474, 0.099, 0.091)
    for y in (-0.584, 0.584):
        s.box("Pitch", 0, y, 2.004, 2.532, 0.076, 0.077)
    for i in range(11):
        s.box("Fir" if i % 2 else "Plank", (i - 5) * 0.191, -0.421, 0.483, 0.187, 0.05, 0.721)
    for h in (0.133, 0.771):
        s.box(s.plan.paint, 0, -0.462, h, 2.17, 0.059, 0.12)
    for x in (-1.053, 1.053):
        for i in range(5):
            s.box("Cedar", x, 0, 0.189 + i * 0.143, 0.061, 0.86, 0.128)
    s.box("Cedar", 0, 0, 0.838, 2.208, 0.92, 0.094)
    s.box("Pitch", 0, -0.489, 0.878, 2.309, 0.11, 0.086)
    s.box(s.plan.paint, 0, -0.489, 0.473, 1.754, 0.098, 0.295)
    for h in (0.354, 0.592):
        s.box("Rope", 0, -0.546, h, 1.695, 0.022, 0.016)
    s.sign(s.plan.sign, 0, -0.553, 0.474, 1.525, 0.135, "Paper")


def fly(s):
    """Sewn, sagging cloth strips with closed returns and a scalloped front."""
    s.select("Canopy")
    tea, sail = s.plan.goods == "tea", s.plan.goods == "sailcloth"
    n = 9 if tea else 7 if sail else 11
    for i in range(n):
        stripe = i in {1, 5} if sail else not tea and i % 2 == 1
        mat = "Paper" if stripe else "CanvasOchre" if s.plan.canopy == "Ochre" else s.plan.canopy
        x0, x1 = 2.6 * (i / n - 0.5), 2.6 * ((i + 1) / n - 0.5)
        for side in (-1, 1):
            pts = []
            for x in (x0, (x0 + x1) / 2, x1):
                for j in range(6):
                    t = j / 5
                    sag = 0.036 * sin(t * tau / 2)
                    fold = (0.008 if x0 < x < x1 else -0.008) * (1 - 0.2 * t)
                    pts.append((x, side * t * 0.651, 2.454 - 0.394 * t - sag + fold))
            # The underside needs the opposite winding. Separate faces avoid
            # double-sided flags on an otherwise opaque, single-draw model.
            bottom = [(x, y, z - 0.012) for x, y, z in pts]
            faces = []
            for col in (0, 6):
                for row in range(5):
                    a = col + row
                    top = (a, a + 6, a + 7, a + 1)
                    faces.append(top if side > 0 else top[::-1])
                    faces.append(tuple(v + 18 for v in reversed(faces[-1])))
            for a, b in ((5, 11), (11, 17), (12, 6), (6, 0)):
                face = (a, b, b + 18, a + 18)
                faces.append(face if side > 0 else face[::-1])
            for start in (0, 12):
                for j in range(5):
                    a = start + j
                    face = (a, a + 18, a + 19, a + 1)
                    faces.append(face if (side > 0) == (start == 0) else face[::-1])
            s.mesh(mat, pts + bottom, faces)
            y = side * 0.651
            if tea:
                shape = [(x0, 2.031), (x0, 1.941), ((x0 + x1) / 2, 1.838), (x1, 1.941), (x1, 2.031)]
                s.box("Gold", (x0 + x1) / 2, y, 1.953, x1 - x0, .036, .018)
            elif sail:
                shape = [(x0, 2.031), (x0, 1.928), (x1, 1.928), (x1, 2.031)]
                s.box("Claret", (x0 + x1) / 2, y, 1.928, x1 - x0, .036, .021)
            else:
                shape = [(x0, 2.031), (x0, 1.914), (x0 + 0.04, 1.872),
                         ((x0 + x1) / 2, 1.851), (x1 - 0.04, 1.872), (x1, 1.914), (x1, 2.031)]
            s.prism(mat, shape, y - 0.016, y + 0.016)
            s.box(mat, (x0 + x1) / 2, y, 2.036, x1 - x0, 0.048, 0.066)


def fish(s, x, y, z, size, tint):
    """Tapered body, dark dorsum, silver belly and a swept, forked tail."""
    n = 8
    shape = [(-0.49, 0.006), (-0.396, 0.087), (-0.219, 0.117), (0.084, 0.106),
             (0.32, 0.037), (0.413, 0.021)]
    ring = [(x + u * size, y + 0.114 * u * size + cos(tau * j / n) * r * size,
             z + sin(tau * j / n) * r * size * 0.601) for u, r in shape for j in range(n)]
    quads, colours = [], []
    for j in range(n):
        for k in range(len(shape) - 1):
            a, b = k * n + j, k * n + (j + 1) % n
            quads.append((a, b, b + n, a + n))
            colours.append("Nickel" if 2 <= j <= 5 else tint)
    quads += [tuple(reversed(range(n))), tuple(range(len(ring) - n, len(ring)))]
    s.mesh(tint, ring, quads)
    s.part.materials[-len(quads):-2] = colours
    for side in (-1, 1):
        a = (x + 0.378 * size, y + 0.043 * size, z)
        b = (x + 0.589 * size, y + (0.047 + side * 0.149) * size, z)
        c = (x + 0.512 * size, y + 0.054 * size, z)
        points = [a, b, c] if side < 0 else [c, b, a]
        s.mesh(tint, points + [(u, v, t - 0.003) for u, v, t in points],
               [(0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)])
    s.oval("Brass", x - 0.362 * size, y - 0.036 * size, z + 0.061 * size,
           0.015, 0.015, 0.006, n=6)
    s.oval("Iron", x - 0.362 * size, y - 0.036 * size, z + 0.066 * size,
           0.009, 0.009, 0.005, n=6)
    s.rod("Pitch", (x - 0.262 * size, y - 0.082 * size, z + 0.054 * size),
          (x - 0.231 * size, y + 0.032 * size, z + 0.074 * size), 0.0022, 4)


def scales(s):
    """A brass weighing pan hung from the outer crossbar, clear of the counter."""
    x, y = 0.847, -0.56
    s.select("Scales")
    s.rod("Iron", (x, y, 1.512), (x, y, 2.017), 0.007, 6)
    s.rod("Brass", (x, y - 0.038, 1.731), (x, y + 0.037, 1.731), 0.103, 14)
    s.rod("Paper", (x, y - 0.044, 1.731), (x, y - 0.04, 1.731), 0.087, 14)
    s.rod("Iron", (x, y - 0.048, 1.731), (x - 0.046, y - 0.048, 1.788), 0.006, 5)
    for i in range(3):
        u, v = x + 0.148 * cos(i * tau / 3), y + 0.048 + 0.148 * sin(i * tau / 3)
        s.rod("Iron", (x, y, 1.561), (u, v, 1.261), 0.004, 5)
    s.turned("Brass", x, y + 0.048, [(1.194, 0.081), (1.245, 0.147), (1.263, 0.158)], 14)


def catch(s):
    scales(s)
    rng = Random(s.plan.seed)
    s.select("Fish")
    for i in range(3):
        x = (i - 1) * 0.631
        s.box("Cream", x, -0.07, 0.932, 0.59, 0.672, 0.094)
        for side in (-1, 1):
            s.box("Pitch", x + side * 0.294, -0.07, 0.966, 0.034, 0.689, 0.174)
            s.box("Fir", x, -0.07 + side * 0.346, 0.966, 0.588, 0.033, 0.174)
        s.box("Linen", x, -0.07, 0.999, 0.55, 0.653, 0.04)
        for j in range(4):
            fish(s, x - 0.012, -0.292 + j * 0.144, 1.043, rng.uniform(0.35, 0.442),
                 rng.choice(("Lagoon", "Navy", "Patina")))
        s.box(s.plan.paint, x, -0.441, 0.986, 0.146, 0.016, 0.084)
        s.sign(str(2 + i), x, -0.453, 0.986, 0.118, 0.063, "Paper")


def stand(s):
    from .goods import sailcloth, tea
    frame(s)
    fly(s)
    {"fish": catch, "tea": tea, "sailcloth": sailcloth}[s.plan.goods](s)
