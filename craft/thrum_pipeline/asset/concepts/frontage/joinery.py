"""Window reveals, shutters, fanlights, movable leaves and ornamental metalwork."""
from math import cos, pi, sin
from random import Random
from types import SimpleNamespace

from ....buildings.city.geometry import Lot
from ....buildings.section import arc


def pigment(rgb):
    return "#" + "".join(f"{n:02x}" for n in rgb)


def arch_band(s, material, x, z, y, inner, outer, depth, count=20):
    """A continuous arch ring with no internal caps between contiguous segments."""
    points = [(x + cos(i * pi / count) * r, t, z + sin(i * pi / count) * r)
              for i in range(count + 1)
              for t, r in ((y, inner), (y, outer), (y + depth, outer), (y + depth, inner))]
    faces = [(3, 2, 1, 0), tuple(4 * count + i for i in range(4))]
    for k in range(0, 4 * count, 4):
        for i in range(4):
            a, b = k + i, k + (i + 1) % 4
            faces.append((a, b, b + 4, a + 4))
    s.mesh(material, points, faces)


def fanlight(s, a, lod):
    x, z, r = a["x"], a["top"] + .09, a["width"] / 2
    s.prism("Glass", arc(x, z, r, count=16), -.047, -.002)
    if lod < 2:
        arch_band(s, "Stone", x, z, -.16, r, r + .156, .18, 14)
        s.box("Stone", x, -.11, z, 2 * r + .42, .24, .106)
        s.box("Trim", x, -.126, z + r + .067, .136, .208, .231)
    if not lod:
        for i in range(1, 12):
            u, v = cos(i * pi / 12), sin(i * pi / 12)
            s.bar("Trim", (x + .115 * u, z + .115 * v), (x + r * u, z + r * v), -.087, .016, .034)
        for rad in (.114, r * .773):
            arch_band(s, "Trim", x, z, -.103, rad, rad + .017, .045, 16)


def doorway(s, a, lod):
    x, w, top = a["x"], a["width"], a["top"]
    mat = pigment(a["paint"])
    s.select("Surround")
    for side in (-1, 1):
        c = x + side * (w / 2 + .068)
        s.box("Stone", c, -.062, top / 2, .136, .197, top)
        if not lod:
            s.box(mat, x + side * (w / 2 - .036), .033, top / 2, .083, .032, top)
            s.box("Trim", c, -.173, top / 2, .082, .038, top)
            for z in (.145, top - .052):
                s.box("Stone", c, -.122, z, .198, .191, .102)
    s.box("Trim", x, -.061, top + .059, w + .347, .192, .118)
    if not lod:
        s.box(mat, x, .038, top - .015, w - .154, .045, .048)
    if a["fan"]:
        fanlight(s, a, lod)
    if lod:
        s.box(mat, x, .135, top / 2, w, .074, top)


def leaf(record, a):
    """Centre-bottom SDK pivot. The hinge remains at the measured left stile."""
    s = Lot(SimpleNamespace(id=record["mark"]))
    w, h, _ = record["size_m"]
    mat = pigment(a["paint"])
    s.select("Leaf")
    s.box(mat, 0, 0, .016 + h / 2, w, .072, h)
    if a["leaf"] == "planked":
        for i in range(7):
            s.box(mat, (i - 3) * w / 7, -.046, .016 + h / 2, w / 7 - .005, .029, h)
        s.select("Straps")
        for z in (.183, h - .166):
            x = -.49 * w
            s.prism("Iron", [(x, z - .047), (x + .295, z - .021), (x + .386, z),
                             (x + .295, z + .021), (x, z + .047)], -.083, -.059)
            for dx in (.059, .231):
                s.rod("Brass", (x + dx, -.078, z), (x + dx, -.093, z), .012, 6)
        x = w * .377
        s.box("Iron", x, -.077, 1.091, .105, .042, .209)
        s.box("Brass", x - .078, -.114, 1.132, .182, .049, .029)
        return s
    if a["leaf"] == "flush":
        s.select("Pull")
        for side in (-1, 1):
            for z in (.862, 1.324):
                s.box("Iron", w * .362, .07 * side, z, .028, .09, .043)
            s.rod("Lead", (w * .362, side * .11, .835), (w * .362, side * .11, 1.351), .016, 8)
        return s
    for side in (-1, 1):
        x = w * .222 * side
        for z, k in [(.21, .29), (.598, .378), (.892, .107)]:
            z *= h
            width, height = .35 * w, k * h
            s.box("Reveal", x, -.038, z, width, .015, height)
            s.box(mat, x, -.052, z, width - .051, .025, height - .052)
            for edge in (-1, 1):
                s.box(mat, x + edge * width * .5, -.051, z, .021, .04, height + .019)
                s.box(mat, x, -.051, z + edge * height * .5, width, .04, .021)
    s.select("Hardware")
    s.box("Brass", 0, -.057, .95, .306, .031, .073)
    s.box("Reveal", 0, -.077, .95, .222, .02, .023)
    s.rod("Brass", (0, -.043, 1.382), (0, -.097, 1.382), .042, 10)
    for i in range(14):
        start, end = [2 * pi * q / 14 for q in (i, i + 1)]
        s.bar("Brass", (.074 * cos(start), 1.31 + .074 * sin(start)),
              (.074 * cos(end), 1.31 + .074 * sin(end)), -.089, .018, .023)
    for side in (-1, 1):
        s.rod("Brass", (w * .436, 0, 1.067), (w * .436, .095 * side, 1.067), .023, 8)
        s.oval("Brass", w * .436, .095 * side, 1.067, .034, .032, .034, 6)
    return s


def window(s, a, lod):
    x, w = a["x"], a["width"]
    low, high = a["bottom"], a["top"]
    h, z = high - low, (high + low) / 2
    mat = pigment(a["trim"])
    s.select("Sash")
    # Solid glazing backs are deliberate collision surfaces. The frame,
    # glass and blind are at different depths inside an actual opening.
    s.box("Glass", x, .164, z, w, .04, h)
    if a["blind"] and not lod:
        s.box("Linen", x, .128, high - .174 * h, w - .035, .014, .345 * h)
    for side in (-1, 1):
        s.box(mat, x + side * (w / 2 - .045), .012, z, .105, .229, h)
    s.box(mat, x, -.052, high + .018, w + .094, .164, .106)
    s.box(mat, x, -.065, low - .008, w + .103, .319, .111)
    if lod:
        return
    s.box(mat, x, .037, z, .043, .115, h)
    s.box(mat, x, .061, low + .675 * h, w, .116, .044)
    if a["floor"] or a["lattice"]:
        for edge in (-1, 1):
            s.box(mat, x + edge * w * .177, .082, z, .022, .059, h)
        s.box(mat, x, .084, low + .309 * h, w, .047, .026)
    if a["shutter"]:
        for side in (-1, 1):
            u = x + side * (w / 2 + .177)
            s.box("Teal", u, -.071, z, .307, .126, h)
            for j in range(max(1, int(h / .12))):
                s.box("Green", u, -.142, low + .08 + j * .12, .267, .043, .054)
        edge = (w + .575) / 8
        for j in range(8):
            c, cloth = x + (j - 3.5) * edge, "Teal" if j % 2 else "Trim"
            s.bar(cloth, (c - .5 * edge, high + .147), (c + .5 * edge, high + .147),
                  -.177, .079, .421)
            hem = [(c + k * edge, high + z) for k, z in
                   ((-.5, .15), (-.5, .085), (-.29, .047), (.29, .047), (.5, .085), (.5, .15))]
            s.prism(cloth, hem, -.397, -.378)
    if a["planter"] and not a["shutter"]:
        s.select("Planter")
        s.box("Iron", x, -.213, low - .025, w, .244, .149)
        rng = Random(31 + a["index"])
        for j in range(13):
            u, v = x + rng.uniform(-.45, .45) * w, low + rng.uniform(.066, .179)
            s.bar("Leaf", (u, low), (u + rng.uniform(-.077, .077), v), -.23, .05, .047)
            if j % 2:
                s.box("Petal" if j % 3 else "Trim", u, -.221, v, .051, .076, .06)


def rails(s, left, right, y, base, top, lod, balcony=False):
    if right - left < .21 or top - base < .22:
        return
    s.select("Balcony" if balcony else "Guard")
    width = right - left
    for z in (base + .085, top - .016):
        s.box("Iron", (left + right) / 2, y, z, width, .043, .033)
    count = max(1, round(width / (.56 if lod else .169)))
    for j in range(count + 1):
        x = left + width * j / count
        broad = j % 7 == 0 or j == count
        if broad:
            s.box("Iron", x, y, (base + top) / 2, .049, .049, top - base)
        else:
            # Thin pickets terminate inside both rails. Omit their hidden caps.
            corners = [(x + u * .009, y + v * .009, z) for z in (base + .085, top - .016)
                       for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            s.mesh("Iron", corners, [(j, (j + 1) % 4, (j + 1) % 4 + 4, j + 4) for j in range(4)])
        if broad and not lod:
            s.turned("Iron", x, y, [(top, .039), (top + .052, .037), (top + .12, .008)], 5)
        if balcony and j and not lod:
            prev = left + width * (j - 1) / count
            for a, b in ((prev, x), (x, prev)):
                s.rod("Iron", (a, y, top - .026), (b, y, top - .205), .009, 3)
