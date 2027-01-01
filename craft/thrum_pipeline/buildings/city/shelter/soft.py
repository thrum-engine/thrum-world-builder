"""Lofted canvas, webbing, cork flotation and a wet woven entrance mat."""

from math import cos, sin, tau
from random import Random

from .wall import fastener


def lobe(s, x, z, sign, color):
    # The shoulders taper into a narrower neck loop and the inflated
    # panels bulge between the webbing and the shoulder tape.
    rings = [
        (-.65, .108, .081, .027), (-.60, .108, .101, .053),
        (-.554, .108, .101, .055),
        (-.496, .108, .103, .052), (-.445, .108, .1, .05),
        (-.301, .106, .105, .062), (-.161, .111, .088, .065),
        (-.149, .111, .087, .063), (-.07, .117, .067, .055),
        (-.04, .118, .068, .048), (.028, .107, .052, .034),
        (.064, .081, .034, .019),
    ]
    n = 14
    pts = [(x + side * sign + w * cos(i * tau / n), -.116 - .04 * (t + .5) + d * sin(i * tau / n),
            z + t + .008 * cos(t * 27 + i * tau / n))
           for t, side, w, d in rings for i in range(n)]
    faces = [tuple(reversed(range(n))), tuple(range(len(pts) - n, len(pts)))]
    for k in range(len(rings) - 1):
        for i in range(n):
            a, b = k * n + i, k * n + ((i + 1) % n)
            faces.append((a, b, b + n, a + n))
    start = len(s.part.faces) + 2
    s.mesh(color, pts, faces)
    for k in (1, 7):
        stripe = start + k * n
        s.part.materials[stripe:stripe + n] = ["Linen"] * n


def rail(s):
    """Two emergency flotation vests on a varnished peg rail."""
    s.select("Pegs")
    s.box("Pitch", 0, -.021, 0, 1.029, .042, .128)
    for x in (-.475, 0, .475):
        fastener(s, x, -.042, 0, .014)
    for j, (x, color) in enumerate(((-.242, "Rescue"), (.242, "Wax"))):
        z = -.024 * j - .058
        s.rod("Steel", (x, -.036, .01), (x, -.153, .037), .015)
        s.oval("Brass", x, -.155, .041, .023, .017, .024, 8)
        for side in (-1, 1):
            s.select("Cable")
            s.rod("Iron", (x, -.14, .057), (x + .092 * side, -.137, z + .039), .009, 7)
            s.select("Cork")
            lobe(s, x, z, side, color)
            s.select("Straps")
            s.rod("Rope", (x + side * .023, -.135, z - .207), (x + side * .019, -.17, z - .34), .006, 6)
            # Stitched pockets with brass drain eyelets and a coloured hem.
            u = x + side * .114
            s.box("Wax" if j else "Rescue", u, -.174, z - .263, .119, .028, .107)
            s.box("Cream", u, -.191, z - .226, .13, .011, .026)
            s.rod("Steel", (u, -.184, z - .237), (u, -.199, z - .237), .008, 8)
            s.rod("Steel", (u, -.192, z - .297), (u, -.185, z - .297), .008, 8)
            s.rod("Iron", (u, -.193, z - .297), (u, -.19, z - .297), .005, 8)
        # A whistle and its short cord hang from the right shoulder.
        cord = [(x + .12, -.201, z - .095), (x + .082, -.214, z - .186),
                (x + .078, -.218, z - .248)]
        for a, b in zip(cord, cord[1:]):
            s.rod("Linen", a, b, .003, 5)
        s.box("Signal" if j else "Wax", x + .078, -.218, z - .274, .022, .021, .064)
        s.box("Iron", x + .078, -.229, z - .264, .014, .004, .011)
        for h in (-.352, -.491):
            s.box("Ink", x, -.174, z + h, .407, .019, .042)
            s.box("Ink", x, -.066, z + h, .407, .018, .042)
            for side in (-1, 1):
                s.box("Ink", x + side * .203, -.121, z + h, .02, .112, .042)
            s.box("Steel", x, -.187, z + h, .075, .016, .058)
            s.box("Ink", x + .008, -.196, z + h, .048, .004, .035)
            s.box("Gold", x + .003, -.199, z + h, .029, .006, .007)
    return [[x, 0, 0] for x in (-.475, .475)]


def bedroll(s):
    s.select("Blanket", .012)
    s.box("Felt", 0, 0, .046, .632, .372, .092)
    s.select("Hem")
    for x in (-.246, .246):
        s.box("Linen", x, 0, .048, .024, .376, .094)
        s.box("Velvet", x * .87, 0, .048, .016, .376, .094)
    s.select("BlanketRoll")
    s.rod("Canvas", (-.331, 0, .241), (.331, 0, .241), .142, 28)
    for side in (-1, 1):
        x = .331 * side
        for j in range(7):
            s.rod(("Felt", "Canvas")[j % 2], (x, 0, .241), (x + (j + 1) * .002 * side, 0, .241),
                  .131 - j * .019, 22)
        for step in (0, .022):
            s.rod("Cream", (x - (.021 + step) * side, 0, .241),
                  (x - (.036 + step) * side, 0, .241), .143, 28)
        x = side * .184
        s.rod("Grip", (x - .022, 0, .241), (x + .022, 0, .241), .149, 28)
        s.box("Grip", x, -.184, .123, .044, .014, .241)
        s.box("Brass", x, -.194, .133, .067, .013, .066)
        s.box("Grip", x, -.202, .133, .041, .009, .046)
        s.box("Gold", x, -.208, .143, .008, .005, .023)
        s.rod("Grip", (x, -.184, .235), (x, -.135, .277), .014, 8)
    s.rod("Grip", (-.174, 0, .381), (0, 0, .443), .013, 8)
    s.rod("Grip", (0, 0, .443), (.174, 0, .381), .013, 8)
    return [[x, 0, y] for x in (-.203, .203) for y in (-.13, .13)]


def mat(s):
    """A low coir mat with striped selvedges and wet tread marks."""
    rng = Random(s.plan.seed)
    s.select("Weave")
    s.box("Grip", 0, 0, .006, 1.04, 1.174, .012)
    for j in range(54):
        y = (j - 26.5) * .0215
        mat = "Teal" if min(j, 53 - j) in (1, 3, 4) else rng.choice(("Cedar", "Fir", "Plank"))
        s.box(mat, 0, y, .012, 1.018, .019, .007)
    for x in (-.509, .509):
        s.box("Teal", x, 0, .011, .023, 1.163, .01)
    s.select("WetTread")
    for j, x in enumerate((-.081, .115, -.096)):
        y = -.38 + j * .358
        step = (-.134, .048, -.086)[j]
        with s.along((x, y), (x + 1, y + step)):
            for k in range(12):
                v = -.131 + k * .024
                if k in (3, 4):
                    continue
                for side in (-1, 1):
                    if rng.random() < j * .096:
                        continue
                    w = [.032, .046, .044, 0, 0, .034, .042, .049, .053, .049, .04, .024][k]
                    u = (w / 2 + .003) * side
                    with s.along((u, v), (u + 1, v + side * .26)):
                        s.box("Mud" if k % 4 else "Grip", 0, 0, .016, w, .015, .0014)
            for _ in range(29 - 5 * j):
                r = rng.uniform(.002, .008)
                u, v = rng.uniform(-.114, .114), rng.uniform(-.158, .157)
                s.turned("Mud", u, v, [(.014, r), (.0169, r * .8)], 6)
    return [[x, 0, y] for x in (-.36, .36) for y in (-.426, .426)]
