"""Compile the measured front, inferred envelope and the accessible rooms separately."""
from math import cos, pi, sin
from types import SimpleNamespace

from ....buildings.city.geometry import Lot
from ....buildings.section import arc
from .interiors import furnish
from .joinery import arch_band, doorway, rails, window
from .returns import returns


def cuts(plan):
    rows = sorted({a["floor"] for a in plan["openings"]})
    levels = [[a for a in plan["openings"] if a["floor"] == f] for f in rows]
    limits = [0.]
    for floor, (lower, upper) in enumerate(zip(levels, levels[1:])):
        mid = (max(a["top"] for a in lower) + min(a["bottom"] for a in upper)) / 2
        limits.append(plan["ceiling"] if not floor else mid)
    limits.append(plan["eave"])
    return zip(levels, limits, limits[1:])


def facade(s, p, lod):
    for row, floor, ceiling in cuts(p):
        depth = p["gallery"] if not floor else 0
        # A setback runs between the end walls. Its caps may not share the
        # outside face of the return, or depth testing reveals a black seam.
        a = p["width"] / 2 - (.079 if depth else 0)
        s.level = f"Storey{row[0]['floor']}"
        with s.along((0, depth), (1, depth)):
            cursor = -a
            for aperture in row:
                w, x = aperture["width"], aperture["x"]
                left, right = x - w / 2, x + w / 2
                lo, hi = aperture["bottom"], aperture["top"]
                if cursor >= left - .015 or hi > ceiling + .001 or lo < floor - .001:
                    raise ValueError(f"Overlapping bay at floor {aperture['floor']}, column {aperture['bay']}")
                s.select("Masonry")
                s.block("Front", cursor, left, 0, .224, floor, ceiling)
                if lo > floor:
                    s.block("Front", left, right, 0, .224, floor, lo)
                if hi < ceiling:
                    s.block("Front", left, right, 0, .224, hi, ceiling)
                s.level = f"Storey{aperture['floor']}-Bay{aperture['bay']}"
                if aperture["kind"] == "door":
                    doorway(s, aperture, lod)
                    if p["sign"]:
                        s.panel("Sign", left - .122, right + .122, -.038, hi + .139, hi + .447)
                else:
                    window(s, aperture, lod)
                cursor = right
            s.select("Masonry")
            s.block("Front", cursor, a, 0, .224, floor, ceiling)


def loggia(s, p, lod):
    a = p["width"] / 2
    xs = [q["x"] for q in p["openings"] if not q["floor"]]
    piers = [-a + .142, *[(a + b) / 2 for a, b in zip(xs, xs[1:])], a - .142]
    s.level = "Arcade"
    s.select("Piers")
    height = p["ceiling"]
    spring = height - min(.98, .5 * min(r - l for l, r in zip(piers, piers[1:])))
    if spring < 2:
        spring = 2.
    for x in piers:
        s.box("Trim", x, .063, spring / 2, .236, .265, spring)
        s.box("Teal", x, .063, .134, .365, .371, .268)
        s.box("Trim", x, .063, spring - .064, .397, .372, .131)
        if not lod:
            for dx in (-.062, .062):
                s.box("Stone", x + dx, -.078, spring / 2, .024, .027, spring - .51)
            s.box("Teal", x, .063, spring - .152, .352, .344, .048)
    for left, right in zip(piers, piers[1:]):
        half = (right - left) / 2
        x = left + half
        inner = min(half - .105, height - spring - .077)
        arch_band(s, "Trim", x, spring, -.083, inner, inner + .12, .29, 12 if lod else 20)
        s.box("Stone", x, .03, height - .088, .207, .288, .19)
        radius = inner + .072
        for i in range(12):
            l, r = pi * i / 12, pi * (i + 1) / 12
            u, v = x + radius * cos(r), x + radius * cos(l)
            s.prism("Ochre", [(u, spring + radius * sin(r)), (v, spring + radius * sin(l)),
                               (v, height), (u, height)], -.018, .22)
    s.box("Teal", 0, .052, height, p["width"] + .104, .309, .075)
    s.box("Trim", 0, p["gallery"] / 2, height + .075, p["width"] + .186, p["gallery"] + .299, .113)


def roof(s, p, lod):
    a, d, h = p["width"] / 2, p["depth"], p["eave"]
    ridge = p["ridge"] if p["roof"] == "pitched" else h + .14
    s.level = "Roof"
    s.select("Slope")
    # A fully closed pitched volume. Its front slope receives the source's
    # diffuse shingles, with independent inferred material on hidden sides.
    with s.along((-a, d), (-a, 0)):
        if p["roof"] == "pitched":
            s.prism("Slope", [(0, h), (d, h), (d / 2, ridge)], 0, 2 * a)
        else:
            s.box("Tile", d / 2, a, (h + ridge) / 2, d + .043, 2 * a + .09, .14)
    s.box("Teal" if p["arcade"] else "Stone", 0, 0, h - .028, a * 2 + .149, .327, .117)
    if lod < 2:
        s.box("Lead", 0, d / 2, ridge, 2 * a + .03, .17, .098)
        s.box("Trim", 0, 0, h + .077, a * 2 + .087, .382, .108)
        for x in p["partitions"]:
            s.rod("Lead", (x, -.077, .035), (x, -.077, h), .057, 6)
            with s.along((-a, d), (-a, 0)):
                s.prism("Stone", [(0, h - .016), (d, h - .016), (d, h + .137),
                                   (d / 2, ridge + .137), (0, h + .137)], a + x - .078, a + x + .078)
    if not lod:
        count = round(a * 2 / .199)
        for j in range(count):
            x = -a + (j + .5) * 2 * a / count
            s.box("Stone", x, -.033, h - .126, .093, .17, .132)
            if p["arcade"] and p["roof"] == "parapet":
                s.prism("Tile", arc(x, h + .129, a / count, count=4), -.179, .282)
    s.select("Stacks")
    for left, right, cap in p["stacks"]:
        width, x = right - left, (right + left) / 2
        z = max(ridge + .21, cap - min(.84, (cap - ridge) * .55))
        y = d * .404
        s.box("Brick", x, y, (z + h) / 2, width * .912, .747, z - h)
        s.box("Stone", x, y, z, width, .794, .098)
        if lod < 2:
            radius = min(width * .29, .164)
            s.box("Lead", x, y, z - .096, width * .977, .778, .038)
            s.turned("Tile", x, y, [(z, radius), (cap - .12, radius * .75),
                                      (cap - .081, radius), (cap, radius)], 8)


def rooms(s, p):
    a, d, h = p["width"] / 2, p["depth"], p["ceiling"]
    s.level = "Interior"
    s.select("Floors")
    s.box("Boards", 0, d / 2, -.064, a * 2 - .004, d - .004, .128)
    s.box("Plaster", 0, (d - .205 + .161) / 2, h - .077, a * 2 - .334, d - .205 - .161, .154)
    for x in p["partitions"]:
        s.box("Plaster", x, (d + .222 - .206) / 2, h / 2, .134, d - .222 - .206, h)
    walls = [-a, *p["partitions"], a]
    for i, (l, r) in enumerate(zip(walls, walls[1:])):
        w, c = r - l, (r + l) / 2
        s.level = f"Room{i}"
        s.select("Finishes")
        for side in (-1, 1):
            x = c + side * (w / 2 - .123)
            s.box("Walnut", x, d * .577, .523, .146, d * .739, 1.046)
            s.box("Plank", x, d * .577, 1.053, .172, d * .739, .059)
        furnish(s, p, l, r, i)
        s.select("Pendants")
        # A desk at the far end of a deep plan cannot be served by one
        # pendant at the ceiling. Place the diffusers over clear floor.
        n = max(1, round(d / 5.2))
        z = min(3.21, h - .261)
        for j in range(n):
            y = d * ((j + .5) / n)
            s.rod("Brass", (c, y, z), (c, y, h - .098), .016, 6)
            s.turned("Opal", c, y, [(z - .171, .093), (z - .08, .177), (z, .166), (z + .076, .075)], 10)
            s.light(c, y, z - .241, 370 if h >= 3.34 else 236)
            s.lights[-1]["fixture"] = "pendant"


def construct(name, p, lod):
    s = Lot(SimpleNamespace(id=name, paint="Teal"))
    s.compact = False
    s.origin = (0, -p["depth"] / 2)
    w, d, h = p["width"], p["depth"], p["eave"]
    returns(s, p, lod)
    if lod == 2:
        s.box("Street", 0, .112, h / 2, w, .224, h)
    else:
        facade(s, p, lod)
        if p["arcade"]:
            loggia(s, p, lod)
        if p["balcony"]:
            q = p["ceiling"]
            s.box("Stone", 0, -.233, q, w, .489, .118)
            rails(s, -w / 2, w / 2, -.45, q, p["balcony"], lod, True)
        if p["fence"]:
            start = -w / 2
            for row in p["openings"]:
                if row["kind"] == "door":
                    x = row["x"]
                    rails(s, start, x - row["width"] * .5 - .207, -.524, 0, p["fence"], lod)
                    start = x + row["width"] * .5 + .207
            rails(s, start, w / 2, -.524, 0, p["fence"], lod)
    if lod == 0:
        rooms(s, p)
    else:
        s.box("Stone", 0, d / 2, -.045, w, d, .09)
    roof(s, p, lod)
    return s
