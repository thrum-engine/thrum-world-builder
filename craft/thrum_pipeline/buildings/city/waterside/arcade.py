"""Limewashed shop with an arcaded walk, a tiled roof and an upstairs workshop."""

from math import cos, pi, sin

from .fixtures import bench, counter, keg, lantern, pendant, stockroom
from .shutters import shutters
from .structure import leaf, sash

# Exterior projection from the lower wall. Leave a covered walkway between
# the shopfront and the piers, and stand each pier under an upper-floor beam.
BAY = 0.975


def colonnade(s):
    p = s.plan
    span = (p.width - 0.44) / 3
    r = span / 2 - 0.135
    spring = 2.084
    top = 3.13
    # A shallow segment replaces a full semicircle on especially wide plots.
    cap = min(r, top - spring - 0.18)
    n = 8 if s.compact else 20
    s.select("Pillars")
    for i in range(4):
        x = (i - 1.5) * span
        s.block("Plaster", x - 0.135, x + 0.135, -BAY - 0.131, -BAY + 0.131, 0, spring)
        s.box(p.paint, x, -BAY, 0.2, 0.346, 0.348, 0.4)
        s.box("Plaster", x, -BAY, 0.41, 0.39, 0.39, 0.078)
        s.box("Plaster", x, -BAY, spring - 0.061, 0.396, 0.396, 0.122)
        s.box(p.paint, x, -BAY, spring - 0.156, 0.318, 0.318, 0.072)
        if not s.compact:
            s.box("Paving", x, -BAY, 0.036, 0.411, 0.411, 0.072)
            s.box("Cream", x, -BAY, spring, 0.426, 0.426, 0.061)
            s.block("Pitch", x - 0.092, x + 0.092, -BAY, 0, 2.713, 2.896)
            for k in (-1, 0, 1):
                s.box(p.plaster, x + k * 0.078, -BAY - 0.142, 1.184, 0.034, 0.041, 1.283)
    s.select("Vaults")
    for i in (-1, 0, 1):
        x = i * span
        def arch(extra):
            return [(x - (r + extra) * cos(j * pi / n), spring + (cap + extra) * sin(j * pi / n))
                    for j in range(n + 1)]
        corners = [(x - span / 2, top), (x - span / 2, spring)]
        points = corners + arch(0) + [(x + span / 2, spring), (x + span / 2, top)]
        s.prism(p.plaster, points, -BAY - 0.137, -BAY + 0.137)
        s.prism("Plaster", arch(0.113) + arch(0)[::-1], -BAY - 0.172, -BAY - 0.12)
        s.prism("Cream", [(x - 0.076, spring + cap - 0.041),
                          (x + 0.076, spring + cap - 0.041), (x + 0.142, top),
                          (x - 0.142, top)], -BAY - 0.201, -BAY - 0.168)
    s.select("Cornice")
    for z, h, depth, colour in ((3.104, 0.078, 0.385, p.paint), (3.202, 0.124, 0.425, "Plaster"),
                                (p.eave - 0.19, 0.084, 0.282, p.paint),
                                (p.eave - 0.096, 0.108, 0.318, "Plaster")):
        s.box(colour, 0, -BAY, z, p.width, depth, h)
    for x in (-p.a + 0.135, p.a - 0.135):
        s.box("Plaster", x, -BAY, (3.24 + p.eave) / 2, 0.227, 0.263, p.eave - 3.24)
    if s.compact:
        return
    for i in range(24):
        s.box("Plaster", (i - 11.5) * p.width / 24, -BAY - 0.132,
              p.eave - 0.295, 0.117, 0.059, 0.135)


def opening_wall(s, span, low, high, openings):
    """Punch complete openings in the thick plastered wall, then line the reveals."""
    p = s.plan
    s.select("Render")
    if s.compact:
        s.block(p.plaster, -span / 2, span / 2, -0.051, 0.103, low, high)
    else:
        holes = []
        outline = [(-span / 2, low)]
        for x, z, w, h in sorted(openings):
            a, b = x - w / 2, x + w / 2
            ring = [(a, z), (a, z + h), (b, z + h), (b, z)]
            if z == low:
                outline.extend(ring)
            else:
                holes.append(ring)
        outline.extend([(span / 2, low), (span / 2, high), (-span / 2, high)])
        s.prism(p.plaster, outline, -0.051, 0.103, holes)
    for x, z, w, h in openings:
        if z:
            sash(s, x, z, w, h, 2 if z >= 3 else 3)


def blind(s, x, width, top):
    """Sun shade projected to the lot limit, with a folded cloth valance."""
    p = s.plan
    if p.shade == "eaves":
        s.select("Pediment")
        s.box("Plaster", x, -0.121, top + 0.118, width, 0.152, 0.068)
        s.prism("Plaster", [(x - width / 2, top + 0.141), (x, top + 0.369),
                             (x + width / 2, top + 0.141)], -0.163, -0.051)
        return
    s.select("Canvas")
    n = 9 if p.shade == "stripe" else 1
    stripe = width / n
    for i in range(n):
        mat = "Paper" if i % 2 else p.paint
        u = x - width / 2 + i * stripe
        # The blind hangs over the front shutters. The entire projection is
        # measured from the ground-storey line, including this valance.
        a = (-0.041, top + 0.321)
        b = (-0.218, top + 0.187)
        points = [(a[0], a[1]), (b[0], b[1]), (b[0], b[1] - 0.036), (a[0], a[1] - 0.036)]
        s.mesh(mat, [(xx, y, z) for xx in (u, u + stripe) for y, z in points],
               [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
                (2, 3, 7, 6), (3, 0, 4, 7)])
        h = top + 0.052
        lip = [(u, h), (u + stripe * 0.5, h - 0.041), (u + stripe, h),
               (u + stripe, h + 0.134), (u, h + 0.134)]
        s.prism(mat, lip, -0.221, -0.198)


def balcony(s, span):
    p = s.plan
    if p.balcony == "none":
        return
    s.select("Guard")
    if p.balcony == "juliet":
        for i in (-1, 0, 1):
            x = i * span
            for h in (3.567, 4.119):
                s.box("Pitch", x, -0.188, h, 1.441, 0.069, 0.047)
            for j in range(8):
                offset = (j - 3.5) * 0.188
                s.box(p.paint, x + offset, -0.191, 3.843, 0.043, 0.052, 0.548)
                s.box("Cream", x + offset, -0.193, 3.819, 0.081, 0.063, 0.117)
    if p.balcony == "rail":
        for h in (3.416, 3.662, 3.912):
            s.box("Pitch", 0, -0.184, h, p.width - 0.222, 0.064, 0.078)
        for j in range(12):
            x = (j - 5.5) * (p.width - 0.324) / 11
            s.box(p.paint, x, -0.183, 3.579, 0.067, 0.074, 0.73)
            s.box("Cream", x, -0.183, 3.952, 0.104, 0.081, 0.086)


def shopfront(s):
    p = s.plan
    span = (p.width - 0.44) / 3
    with s.along((0, -p.b), (1, -p.b)):
        s.level = "Street"
        openings = [(x, 0.824, 1.201, 1.398) for x in (-span, span)]
        opening_wall(s, p.width, 0, 3.0, [*openings, (0, 0, 1.49, 2.28)])
        leaf(s)
        for side in (-1, 1):
            s.select("Dado")
            x = side * (p.a + 0.843) / 2
            w = p.a - 0.843
            s.box(p.paint, x, -0.075, 0.372, w, 0.069, 0.687)
            s.box("Plaster", x, -0.086, 0.711, w, 0.099, 0.065)
            if not s.compact:
                s.box("Delft", x, -0.113, 0.383, w, 0.027, 0.553)
                lantern(s, side * 0.967, -0.277, 1.981)
        s.select("Sign")
        s.box(p.paint, 0, -0.118, 2.557, 2.335, 0.089, 0.357)
        for side in (-1, 1):
            s.box("Cream", 0, -0.165, 2.557 + side * 0.146, 2.272, 0.019, 0.021)
        s.sign(p.sign, 0, -0.172, 2.557, 1.44, 0.149, "Paper")
        colonnade(s)
        with s.along((0, -BAY), (1, -BAY)):
            s.level = "Gallery"
            windows = [(i * span, 3.659, 0.982, 1.531) for i in (-1, 0, 1)]
            opening_wall(s, p.width, 3.0, p.eave, windows)
            for x, z, w, h in windows:
                shutters(s, x, z, w, h, 0.312)
                blind(s, x, 1.836, z + h)
                s.select("Sill")
                s.box("Plaster", x, -0.117, z - 0.109, w + 0.424, 0.194, 0.084)
                if not s.compact:
                    for side in (-1, 1):
                        s.box("Cream", x + side * 0.49, -0.114, z - 0.219, 0.145, 0.172, 0.173)
            balcony(s, span)


def enclosure(s):
    p = s.plan
    for side in (-1, 1):
        with s.along((side * (p.a - 0.052), 0), (side * (p.a - 0.052), side)):
            s.level = "East" if side == 1 else "West"
            start, end = sorted([side * (-p.b - BAY), side * p.b])
            s.select("Gable")
            middle = (start + end) / 2
            points = [(-p.b, 0), (p.b, 0), (p.b, 2.86), (end, 2.86),
                      (end, p.eave), (middle, p.height), (start, p.eave),
                      (start, 2.86), (-p.b, 2.86)]
            # Keep the contour simple where the return is flush.
            points = [q for i, q in enumerate(points) if q != points[i - 1]]
            s.prism(p.plaster, points, -0.041, 0.063)
            s.box("Plaster", middle, -0.055, 3.17, end - start, 0.148, 0.143)
            s.box("Paving" if not s.compact else p.paint, 0, -0.064, 0.186, p.depth, 0.136, 0.372)
            for x in (start, end):
                s.bar("Plaster", (x, p.eave - 0.046), (middle, p.height - 0.046), -0.053, 0.152, 0.158)
            if not s.compact:
                s.select("Vent")
                s.box("Shadow", middle, -0.071, p.eave - 0.389, 1.492, 0.07, 0.676)
                for i in range(6):
                    s.box(p.paint, middle, -0.133, p.eave - 0.627 + i * 0.096, 1.455, 0.061, 0.051)
            # Flush shutters keep neighbouring lots independent. This wall is
            # blind in the occupied plan, even when the adjoining plot is empty.
            for dx in (-1.64, 1.64):
                u = middle + dx
                s.select("Grilles")
                s.box("Cream", u, -0.062, 4.528, 1.195, 0.103, 1.493)
                s.box(p.paint, u, -0.116, 4.528, 0.987, 0.061, 1.305)
                s.box("Plaster", u, -0.121, 3.826, 1.294, 0.121, 0.136)
                s.box("Pitch", u, -0.154, 4.528, 0.034, 0.021, 1.286)
                for j in range(4 if s.compact else 13):
                    k = (j + 0.5) / (4 if s.compact else 13) - 0.5
                    s.box("Pitch", u, -0.152, 4.53 + 1.22 * k, 0.924, 0.017, 0.022)
            s.select("Leader")
            pipe = side * (p.b - 0.141)
            s.rod("Pitch", (pipe, -0.136, 0.162), (pipe, -0.136, p.eave), 0.064, 8)
            for h in (0.66, 2.636, 4.031, p.eave - 0.43):
                s.box(p.paint, pipe, -0.127, h, 0.175, 0.151, 0.061)
    with s.along((0, p.b), (-1, p.b)):
        s.level = "Rear"
        base = [(x, 1.131, 1.142, 1.09) for x in (-1.71, 1.71)]
        upper = [(x, 3.942, 1.142, 1.347) for x in (-1.71, 0, 1.71)]
        opening_wall(s, p.width, 0, p.eave, base + upper)
        if not s.compact:
            for x, z, w, h in base:
                shutters(s, x, z, w, h, 0.354)
        s.select("Belt")
        s.box("Plaster", 0, -0.054, 3.136, p.width, 0.142, 0.194)


def canopy(s):
    p = s.plan
    s.level = "Roof"
    half = (p.depth + BAY) / 2
    pitch = p.rise / half
    centre = -BAY / 2
    n = round(p.width / 0.224)
    with s.along((0, centre), (0, centre + 1)):
        for side in (-1, 1):
            overhang = 0.201 if side == -1 else 0.357
            edge = (side * (half + overhang), p.eave - pitch * overhang)
            ridge = (0, p.height)
            s.select("Rafters")
            s.bar("Pitch", edge, ridge, 0, 0.127, p.width + 0.234)
            s.box(p.paint, edge[0], 0, edge[1] - 0.063, 0.085, p.width + 0.262, 0.184)
            s.select("Tiles")
            for j in range(3):
                # Lay each span in its own 0..1 UV square for the SDK.
                s.bar(p.tile, (edge[0], edge[1] + 0.079), (0, p.height + 0.079),
                      (j - 1) * (p.width + 0.266) / 3, 0.052, (p.width + 0.266) / 3)
        s.select("Ridge")
        s.rod("Terracotta", (0, -p.a - 0.14, p.height + 0.075),
              (0, p.a + 0.14, p.height + 0.075), 0.146, 12)
    if p.shade == "eaves":
        # A stepped coping makes the inn legible on a street of similar roofs.
        s.select("Pediment")
        y = -p.b - BAY - 0.119
        s.box(p.paint, 0, y, p.eave + 0.103, 2.824, 0.141, 0.186)
        s.box("Plaster", 0, y, p.eave + 0.306, 2.092, 0.136, 0.306)
        s.box("Cream", 0, y, p.eave + 0.433, 2.287, 0.157, 0.081)
        s.prism(p.plaster, [(-0.818, p.eave + 0.47), (0, p.eave + 0.818),
                             (0.818, p.eave + 0.47)], y - 0.054, y + 0.054)
        s.sign(p.sign, 0, y - 0.077, p.eave + 0.278, 1.849, 0.134, p.paint)
    if p.shade == "canvas":
        s.select("Monitor")
        s.box(p.paint, 0, centre, p.height + 0.149, 2.341, 0.928, 0.634)
        for i in range(4):
            s.box("Pitch", 0, centre - 0.484, p.height + 0.009 + i * 0.132, 2.301, 0.059, 0.061)
        s.box("Terracotta", 0, centre, p.height + 0.501, 2.632, 1.237, 0.122)
    if s.compact:
        return
    s.select("Copings")
    for j in range(n):
        x = (j + 0.5 - n / 2) * (p.width + 0.266) / n
        y = -p.b - BAY - 0.2
        z = p.eave - pitch * 0.201 + 0.062
        s.band("Terracotta", x, z, 0.058, 0.091, 0, pi, y - 0.024, y + 0.089, 6)
        if j % 3 == 0:
            s.box("Pitch", x, y + 0.089, z - 0.213, 0.111, 0.196, 0.111)


def loft(s):
    """Upper floor, sloping flights and guards. Bottoms of all risers stay sealed."""
    p, spec = s.plan, s.plan.stair
    x, start, end = spec["x"], spec["start"], spec["end"]
    width, rise, going = spec["width"], spec["rise"], spec["going"]
    floor = spec["floor"]
    left, right = x - width / 2, x + width / 2
    front = -p.b - BAY
    s.level = "Loft"
    s.select("Slab")
    for a, b, y0, y1 in ((-p.a, p.a, front, spec["cut"]), (-p.a, left, spec["cut"], end),
                          (right, p.a, spec["cut"], end), (-p.a, p.a, end, p.b)):
        s.block("Plank", a, b, y0, y1, floor - 0.154, floor)
    s.select("Steps")
    for j in range(spec["risers"] - 1):
        y = start + j * going
        z = (j + 1) * rise
        s.block("Pitch", left, right, y, y + going, 0, z - 0.038)
        s.block("Plank", left - 0.009, right + 0.009, y - 0.014, y + going, z - 0.038, z)
    s.select("Rail")
    for q in (left + 0.023, right - 0.023):
        for j in range(spec["risers"] - 1):
            s.box(p.paint, q, start + (j + 0.45) * going, (j + 1) * rise + 0.466,
                  0.048, 0.049, 0.932)
        s.rod("Pitch", (q, start, 0.852 + rise), (q, end, 0.852 + floor), 0.051)
    for j in range(12):
        y = spec["cut"] + (end - spec["cut"]) * j / 11
        s.box(p.paint, right + 0.085, y, floor + 0.49, 0.054, 0.054, 0.98)
    s.box("Pitch", right + 0.085, (end + spec["cut"]) / 2, floor + 0.98,
          0.094, end - spec["cut"] + 0.084, 0.064)
    for j in range(6):
        s.box(p.paint, left + width * j / 5, spec["cut"] - 0.064, floor + 0.49, 0.054, 0.054, 0.98)
    s.box("Pitch", x, spec["cut"] - 0.064, floor + 0.98, width + 0.192, 0.097, 0.065)
    s.rooms.append(dict(name="Workshop", target=(0, 0, floor)))


def arcade(s, rng):
    from .structure import floor
    p = s.plan
    shopfront(s)
    enclosure(s)
    canopy(s)
    if s.compact:
        # A visible soffit seals the overhang even on closed street instances.
        s.select("Soffit")
        s.block("Pitch", -p.a, p.a, -p.b - BAY, -p.b, 2.855, 3.014)
        return
    floor(s, rng)
    loft(s)
    s.level = "Inside"
    counter(s, rng)
    pendant(s, 2.846)
    s.select("Boards")
    for wall in (-p.a + 0.133, p.a - 0.133):
        s.box(p.paint, wall, 0, 0.102, 0.061, p.depth, 0.204)
        s.box("Pitch", wall, 0, 2.681, 0.079, p.depth, 0.131)
    s.box(p.paint, 0, p.b - 0.187, 1.838, 1.808, 0.089, 1.172)
    for k in (-1, 1):
        s.box("Cream", k * 0.863, p.b - 0.24, 1.838, 0.061, 0.026, 1.164)
        s.box("Cream", 0, p.b - 0.24, 1.838 + k * 0.543, 1.727, 0.027, 0.061)
    s.sign("SHIP STORES", 0, p.b - 0.248, 2.162, 1.515, 0.168, "Paper")
    s.sign("ROPE  -  SAIL", 0, p.b - 0.248, 1.842, 1.389, 0.121, "Paper")
    s.sign("LAMP OIL", 0, p.b - 0.248, 1.557, 1.389, 0.121, "Paper")
    for i in range(3):
        keg(s, p.a - 0.671, p.b - 0.614 - i * 0.753, 0.84 - 0.035 * i)
    bench(s, p.a - 0.504, -1.519, 1.51)
    stockroom(s, rng)
