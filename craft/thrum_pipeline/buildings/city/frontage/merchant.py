"""A deep timber balcony and dormered loft, or a low harbour customs hall."""
from math import cos, sin, pi
from random import Random

from .trim import cartouche, disk, entry, faces, pennant, sash


def body(s, eave, rise):
    p = s.plan
    a, b = p.a - .08, p.b - .083
    s.select("Limewash")
    s.block(p.plaster, -a, a, -b, b, 0, eave)
    with s.along((a, 0), (a, 1)):
        s.prism(p.plaster, [(-b, eave), (0, eave + rise), (b, eave)], 0, 2 * a)
        s.select("Tiles")
        for sign in (-1, 1):
            edge = sign * (b + .198)
            z = eave - .198 * rise / b
            cut = [(edge, z), (0, eave + rise), (0, eave + rise + .107), (edge, z + .107)]
            length = (2 * a + .396) / 3
            for i in range(3):
                start = -.198 + i * length
                s.prism(p.roof, cut, start, start + length)
    s.select("Verge")
    s.rod("Terracotta", (-a - .192, 0, eave + rise + .10),
          (a + .192, 0, eave + rise + .10), .088, 8)
    for side in (-1, 1):
        s.box(p.paint, 0, side * (b + .113), eave - .075, a * 2 + .34, .167, .157)


def closed_window(s, x, bottom, w, h):
    p = s.plan
    s.select("Louvres")
    s.box("Plaster", x, -.042, bottom + h / 2, w + .197, .112, h + .207)
    s.box(p.paint, x, -.112, bottom + h / 2, w, .054, h)
    for j in range(5):
        z = bottom + h * (j + 1) / 6
        s.panel("Shadow", x - w * .405, x + w * .405, -.142, z - .022, z + .022)
    s.box("Paper", x, -.146, bottom + h / 2, .039, .017, h)
    s.box("Limestone", x, -.071, bottom - .052, w + .297, .213, .097)


def side_street(s, width, eave, rise, side):
    p = s.plan
    tall = p.profile == "gallery"
    # Small changes of use are visible from oblique and elevated cameras.
    for sign in (-1, 1):
        x = sign * width * .226
        if side == 2 or sign < 0:
            closed_window(s, x, .896, 1.123, 1.49)
        else:
            sash(s, x, .896, 1.123, 1.535, panes=3)
        if tall:
            sash(s, x, 3.914, 1.088, 1.482, shutters=side != 2)
            closed_window(s, x, 6.835, .864, 1.192)
    if side != 2:
        s.select("Gable")
        for k in (-1, 1):
            s.bar("Plaster", (k * width / 2, eave), (0, eave + rise), -.077, .103, .134)
        z = eave + .412 * rise
        disk(s, "Limestone", 0, -.063, z, .412, .137, 12)
        disk(s, p.paint, 0, -.102, z, .322, .094, 12)
        for k in (-1, 0, 1):
            s.box("Shadow", 0, -.151, z + k * .122, .421, .015, .048)
    s.select("Leader")
    pipe = width * .5 - .217
    s.rod("Pitch", (pipe, -.109, .156), (pipe, -.109, eave), .058, 6)
    for z in (.54, 2.67, eave - .277):
        s.box(p.paint, pipe, -.103, z, .191, .157, .064)


def awning(s, x, top, width):
    """Nine stitched panels with a shallow scalloped valance."""
    s.select("SunCloth")
    n = 9
    for i in range(n):
        low = x - width / 2 + width * i / n
        high = low + width / n
        mat = s.plan.paint if i % 2 == 0 else "Paper"
        cloth = [(-.061, top), (-1.006, top - .38), (-1.006, top - .43), (-.061, top - .05)]
        s.mesh(mat, [(u, y, z) for u in (low, high) for y, z in cloth],
               [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
                (2, 3, 7, 6), (3, 0, 4, 7)])
        z = top - .421
        s.prism(mat, [(low, z), (low, z - .163), ((high + low) * .5, z - .213),
                      (high, z - .163), (high, z)], -1.019, -.978)
    for k in (-1, 1):
        u = x + k * (width * .5 - .045)
        s.rod("Pitch", (u, -.052, top - .859), (u, -1.02, top - .423), .024, 5)


def clump(s, mat, x, y, z, radius):
    verts = [(x + radius * cos(a * pi / 2), y + radius * .67 * sin(a * pi / 2),
              z + radius * .21 * (a % 3 - 1)) for a in range(4)]
    verts.extend(((x, y, z + radius), (x, y, z - radius)))
    s.mesh(mat, verts, [(i, (i + 1) % 4, 4) for i in range(4)] + [((i + 1) % 4, i, 5) for i in range(4)])


def bloom(s, colour, x, y, z, r, angle):
    """Five flared lobes and a warm centre that read against the foliage."""
    rim = []
    for i in range(10):
        a = angle + i * pi / 5
        scale = r * (.47 if i % 2 else 1)
        rim.append((x + scale * cos(a), y + r * (.25 if i % 2 else -.1), z + scale * sin(a)))
    faces = [(i, (i + 1) % 10, 10) for i in range(10)] + [((i + 1) % 10, i, 11) for i in range(10)]
    s.mesh(colour, rim + [(x, y - .27 * r, z), (x, y + .69 * r, z)], faces)
    clump(s, "Gold", x, y - .27 * r, z, r * .27)


def flowers(s, x, y, z, dice, colour):
    s.select("Garden")
    s.box("Terracotta", x, y, z, 1.294, .234, .221)
    s.box("Cream", x, y, z + .097, 1.335, .246, .041)
    for i in range(9):
        u = x + (i - 4) * .145
        h = dice.uniform(.094, .231)
        clump(s, "Plants" if i % 3 else "Leaf", u, y, z + .162, h)
        bloom(s, colour, u, y - .103, z + .135 + h, dice.uniform(.082, .122), i * .82)
        if i % 3 == 1:
            for j in range(3 + i % 3 + int(i == 4)):
                v = u + .067 * sin(j * 1.174 + i)
                clump(s, "Leaf" if j % 2 else "Plants", v, y - .129, z + .132 - .122 * j, .128 - j * .011)
                if (i + j) % 2:
                    bloom(s, colour, v + .048, y - .203, z + .15 - .123 * j, .076, j * .67)


def gallery(s, width):
    p, dice = s.plan, Random(s.plan.seed)
    span = width * .31
    for k in (-1, 0, 1):
        sash(s, k * span, 3.441, 1.172, 2.104, shutters=True)
        sash(s, k * span, 6.729, .96, 1.36, rounded=True, shutters=k != 0)
    s.select("Gallery")
    s.box("Pitch", 0, -.49, 3.315, width, 1.031, .172)
    s.box("Paper", 0, -.979, 3.305, width + .11, .131, .187)
    s.box(p.paint, 0, -.464, 5.749, width, .969, .136)
    s.box("Paper", 0, -.974, 5.794, width + .172, .166, .147)
    s.box(p.paint, 0, -.898, 4.397, width, .115, .101)
    s.box(p.paint, 0, -.898, 3.538, width, .095, .081)
    for i in range(33):
        x = width * .478 * (i / 16 - 1)
        s.box("Paper", x, -.901, 3.94, .043, .048, .808)
    for i in range(4):
        x = (i - 1.5) * span
        s.box(p.paint, x, -.893, 4.542, .125, .13, 2.344)
        s.box("Paper", x, -.894, 5.523, .193, .19, .222)
        s.rod("Pitch", (x, -.092, 2.665), (x, -.923, 3.278), .082, 6)
        for direction in (-1, 1):
            if 0 <= i + direction <= 3:
                s.bar(p.paint, (x, 5.11), (x + .568 * direction, 5.674), -.892, .073, .109)
    for k in (-1, 0, 1):
        flowers(s, k * span, -.99, 4.327, dice, "Signal" if k == 0 else "Velvet")


def loft(s, eave, rise):
    p = s.plan
    for side in (-1, 1):
        x = side * p.a * .462
        y = -.739 * p.b
        z = eave + rise * .29
        s.select("Dormer")
        s.prism(p.plaster, [(x - .63, z - .211), (x + .63, z - .211), (x + .63, z + .762),
                            (x, z + 1.273), (x - .63, z + .762)], y, -.21)
        with s.along((0, y), (1, y)):
            closed_window(s, x, z + .026, .74, .593)
        s.select("DormerClips")
        for k in (-1, 1):
            s.bar(p.roof, (x, z + 1.277), (x + .745 * k, z + .687), (y - .26) * .5,
                  .115, -y - .053)
            s.bar("Plaster", (x, z + 1.277), (x + .745 * k, z + .687), y - .133, .114, .089)
    s.select("Flue")
    x = p.a * .696
    for u in (-.122, .122):
        s.turned("Terracotta", x + u, .61, [(eave + rise + .27, .104), (eave + rise + .66, .113)], 8)
    s.box("BrownBrick", x, .61, eave + rise - .158, .58, .398, 1.271)
    s.box("Plaster", x, .61, eave + rise + .407, .659, .472, .131)


def customs(s, width):
    p = s.plan
    s.select("Crown")
    points = [(-width / 2, 4.031), (-width / 2, 4.712), (-2.67, 4.712), (-2.34, 4.437),
              (-1.82, 4.437), (-1.414, 4.851), (-1.21, 5.448), (-.711, 5.448), (-.502, 5.753)]
    outline = [*points, (0, 5.968), *[(-x, z) for x, z in points[::-1]]]
    s.prism(p.plaster, outline, -.226, .149)
    for a, b in zip(outline[1:-2], outline[2:-1]):
        s.bar("Plaster", a, b, -.192, .096, .284)
    s.box("Plaster", 0, -.101, 4.098, width + .084, .392, .152)
    disk(s, "Plaster", 0, -.248, 4.99, .531, .117, 18)
    disk(s, p.paint, 0, -.313, 4.99, .436, .053, 18)
    # A fouled anchor is a street-scale pictogram, legible from either approach.
    s.box("Gold", 0, -.354, 4.983, .058, .042, .551)
    s.box("Gold", 0, -.354, 5.117, .297, .042, .057)
    s.band("Gold", 0, 5.009, .239, .302, pi * 1.112, pi * 1.888, -.381, -.342, 10)
    for k in (-1, 1):
        s.turned("Plaster", k * (width * .5 - .212), -.026,
                 [(4.645, .16), (4.883, .112), (4.979, .173), (5.248, .025)], 8)
    x = -width * .334
    s.rod("Pitch", (x, .36, 4.136), (x, .36, 6.787), .047, 8)
    pennant(s, (x, .36, 6.73), 1.504, .667)


def merchant(s):
    p = s.plan
    tall = p.profile == "gallery"
    eave, rise = (8.64, 2.038) if tall else (4.046, 1.541)
    a, b = p.a - .08, p.b - .083
    body(s, eave, rise)
    for i, face in faces(s, a, b):
        with face:
            width = (a if i % 2 == 0 else b) * 2
            s.select("Courses")
            for sign in (-1, 1):
                s.box("Plaster", sign * (width / 2 - .105), -.034, eave / 2, .191, .126, eave)
            heights = (3.223, 5.934, 8.44) if tall else (3.873,)
            for t in heights:
                s.box("Plaster", 0, -.073, t, width + .17, .192, .13)
                s.box(p.paint, 0, -.069, t - .111, width + .151, .174, .068)
            edges = [(-width / 2, -.911), (.911, width / 2)] if i == 0 else [(-width / 2, width / 2)]
            for left, right in edges:
                s.block(p.paint, left, right, -.119, .018, 0, .456)
                s.block("Limestone", left, right, -.148, .023, .453, .559)
            if i:
                side_street(s, width, eave, rise, i)
                continue
            entry(s, .727 if tall else .84, 1.899 if tall else 2.19)
            for sign in (-1, 1):
                x = sign * p.a * .586
                sash(s, x, .875, 1.28, 1.304 if tall else 1.988, panes=3)
                if not tall:
                    awning(s, x, 3.151, 1.718)
                s.select("Counter")
                s.box("Pitch", x, -.206, .875, 1.62, .467, .115)
            if tall:
                gallery(s, width)
                # The sign hangs from the outer balcony lip. On the wall it
                # disappears behind both diagonal brackets from street level.
                for side in (-1, 1):
                    s.box("Pitch", .779 * side, -.975, 3.147, .062, .082, .291)
                with s.along((0, -.96), (1, -.96)):
                    cartouche(s, 2.954, 2.319, .295)
            else:
                cartouche(s, 3.493, 2.695, .366)
                customs(s, width)
    if tall:
        loft(s, eave, rise)
    return dict(storeys=3 if tall else 1, eave_m=eave)
