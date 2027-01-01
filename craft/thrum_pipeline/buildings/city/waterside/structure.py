"""Raised timber construction in the shared Lot frame, Z up, Y into the building."""

from math import ceil
from random import Random

from ..geometry import Lot
from .fixtures import furnish, lantern, life_ring, roof_vent
from .shutters import shutters


def foundations(s):
    p = s.plan
    a, b = p.a, p.b
    s.level = "Piers"
    s.select("Piles", 0.012)
    rows = ceil((p.depth - 0.4) / 2.75)
    for i in range(rows + 1):
        y = (b - 0.21) * (2 * i / rows - 1)
        s.box("Pitch", 0, y, -0.212, p.width, 0.22, 0.252)
        if p.tide:
            continue
        for x in (-a + 0.21, 0, a - 0.21):
            s.block("Pitch", x - 0.125, x + 0.125, y - 0.125, y + 0.125, -p.pier_depth, -0.335)
            s.box("Iron", x, y, -0.44, 0.258, 0.258, 0.078)
            if i in (0, rows):
                for direction in (-1, 1):
                    end = x + direction * min(0.745, p.pier_depth * 0.46)
                    if abs(end) < a:
                        s.bar("Pitch", (x, -p.pier_depth * 0.74), (end, -0.29), y, 0.12, 0.13)
    for x in (-a + 0.08, a - 0.08):
        s.box("Pitch", x, 0, -0.176, 0.154, p.depth, 0.174)
    s.select("Slab")
    s.box("Pitch", 0, 0, -0.047, p.width, p.depth, 0.084)
    if p.tide:
        from .tide import substructure
        substructure(s)


def floor(s, rng):
    p = s.plan
    s.level = "Hall"
    s.select("Deck")
    # Keep one finished walking plane over both a graded pad and the pile cap.
    n = round(p.width / 0.174)
    span = p.width / n
    for i in range(n):
        x = -p.a + i * span
        k = rng.choice(("Cedar", "Cedar", "Fir", "Plank"))
        s.mesh(k, [(x, -p.b, 0), (x + span, -p.b, 0), (x + span, p.b, 0), (x, p.b, 0)], [(0, 1, 2, 3)])
        s.box("Pitch", x + 0.003, 0, 0.0007, 0.005, p.depth, 0.0014)


def sash(s, x, bottom, width, height, panes):
    """Fixed exterior frames with a true opening, open bottom sashes and slender muntins."""
    # Keep millimetre round-overs facing the deck and rear approach.
    # Flank windows over the water use square stock under the painted trim.
    square = s.plan.style == "timber" and s.level in {"West", "East"}
    s.select("Sashes", 0 if square else .003)
    z = bottom + height / 2
    if s.compact:
        s.box("Cream", x, -0.086, z, width + 0.17, 0.061, height + 0.17)
        s.panel("Shadow", x - width / 2, x + width / 2, -0.119, bottom, bottom + height)
        s.box("Cream", x, -0.132, z, 0.043, 0.034, height)
        for offset in (-1, 1):
            s.box("Cream", x, -0.133, z + offset * height / 6, width, 0.037, 0.032)
        s.box("Pitch", x, -0.118, bottom - 0.048, width + 0.22, 0.151, 0.08)
        return
    for side in (-1, 1):
        u = x + side * (width + 0.058) / 2
        s.box("Cream", u, -0.008, z, 0.093, 0.208, height + 0.17)
        s.box(s.plan.paint, u, -0.118, z, 0.061, 0.042, height + 0.09)
    s.box("Pitch", x, -0.015, bottom - 0.05, width + 0.26, 0.29, 0.103)
    s.box("Cream", x, -0.019, bottom + height + 0.034, width + 0.237, 0.211, 0.085)
    s.box("Patina", x, -0.041, bottom + height + 0.088, width + 0.295, 0.247, 0.026)
    s.select("Lights")
    # Leave real openings for sightlines, with collision supplied by the
    # actual timber bars. No blended or fake opaque window in the game GLB.
    for j in range(panes + 1):
        s.box("Cream", x + width * (j / panes - 0.5), 0.015, z, 0.035, 0.065, height)
    for j in range(4):
        t = 0.024 if j in (1, 2) else 0.043
        s.box("Cream", x, -0.008, bottom + j * height / 3, width, 0.055, t)
    s.windows.append(dict(center=s.world(x, 0, z), width=width, height=height, node=s.key))


def wall(s, span, openings, rng):
    """Clip the same siding courses to every rectangular opening, including the entry."""
    h = s.plan.eave
    holes = sorted((x - w / 2, x + w / 2, z, z + d) for x, z, w, d in openings if not s.compact)
    cuts = sorted({0, h, *(z for hole in holes for z in hole[2:])})
    s.select("Siding")
    for low, high in zip(cuts, cuts[1:]):
        segments, edge = [], -span / 2
        for left, right, base, top in holes:
            if low >= base and high <= top:
                segments.append((edge, left))
                edge = right
        segments.append((edge, span / 2))
        for left, right in segments:
            if right <= left:
                raise ValueError("Overlapping wall openings")
            s.block("Fir", left, right, 0.006, 0.083, low, high)
            n = max(1, round((high - low) / (0.25 if s.compact else 0.143)))
            for j in range(n):
                base = low + (high - low) * j / n
                top = low + (high - low) * (j + 1) / n
                # A lap rises inwards so rain runs off the lower edge.
                tint = rng.choice(("Cedar", "Cedar", "Fir", "Plank", "Fir"))
                shape = [(-0.066, base), (0.008, base), (0.008, top), (-0.043, top)]
                pts = [(x, y, z) for x in (left, right) for y, z in shape]
                s.mesh(tint, pts, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4),
                                   (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    for x, z, w, d in openings:
        if z:
            sash(s, x, z, w, d, max(2, round(w / 0.43)))
            shutters(s, x, z, w, d, min(w * 0.31, 0.295))


def leaf(s):
    s.select("Jambs", 0.005)
    for u in (-0.795, 0.795):
        s.box("Cream", u, -0.004, 1.141, 0.1, 0.207, 2.282)
    s.box("Cream", 0, -0.004, 2.32, 1.75, 0.219, 0.096)
    if s.compact:
        s.box(s.plan.paint, 0, -0.089, 1.13, 1.49, 0.051, 2.26)
        for z in (0.185, 1.051, 2.107):
            s.box("Pitch", 0, -0.126, z, 1.33, 0.039, 0.065)
        s.box("Cream", 0.56, -0.151, 1.076, 0.152, 0.054, 0.046)
        return
    if s.plan.style == "timber":
        stops(s)
    s.select("Entry", 0.003, pivot=(-0.7, 0, 0))
    s.doors[s.key] = dict(origin=s.part.pivot, role="entry", level="F0", degrees=90, clear_width=1.30)
    for i in range(9):
        x = (1.398 / 9) * (i - 4)
        s.box(s.plan.paint, x, 0, 1.132, 1.398 / 9 - 0.001, 0.057, 2.236)
    for x in (-0.63, 0.63):
        s.box(s.plan.paint, x, 0, 1.132, 0.14, 0.085, 2.236)
    for z in (0.116, 1.027, 2.174):
        s.box(s.plan.paint, 0, 0, z, 1.14, 0.087, 0.145)
    if s.plan.tide:
        from .tide import kickplate
        kickplate(s)
    hardware(s, s.plan.style == "timber")


def stops(s):
    # A stop covers the swing clearance on the weather side. Keep its rear
    # plane in front of the hinge knuckle even in the closed pose.
    for side in (-1, 1):
        s.box("Pitch", .719 * side, -.091, 1.141, .088, .036, 2.282)
        s.box("Cream", .753 * side, -.113, 1.141, .026, .019, 2.282)
        for z in (.148, 2.194):
            s.box("Pitch", .808 * side, -.019, z, .111, .218, .051)
    s.box("Pitch", 0, -.089, 2.257, 1.444, .036, .052)
    s.box("Cream", 0, -.055, 2.381, 1.84, .223, .037)


def hardware(s, forged):
    for z in (0.345, 1.908):
        if forged:
            s.prism("Iron", [(-.693, z - .039), (-.31, z - .024), (-.273, z - .016),
                             (-.241, z), (-.273, z + .016), (-.31, z + .024),
                             (-.693, z + .039)], -.053, -.025)
            s.rod("Brass", (-.681, -.048, z - .064), (-.681, -.048, z + .064), .014, 8)
        else:
            s.box("Iron", -0.474, -0.044, z, 0.44, 0.018, 0.056)
        s.box("Iron", -0.675, -0.044, z, 0.04, 0.027, 0.146)
        for x in (-0.66, -0.482, -0.296):
            s.rod("Brass", (x, -0.056, z), (x, -0.046, z), 0.011, 8)
    for side in (-1, 1):
        if forged:
            escutcheon(s, side)
        else:
            s.box("Iron", 0.581, side * 0.046, 1.025, 0.09, 0.014, 0.224)
        s.rod("Brass", (0.58, side * 0.041, 1.073), (0.58, side * 0.107, 1.073), 0.017)
        s.rod("Brass", (0.58, side * 0.104, 1.073), (0.431, side * 0.104, 1.073), 0.021)


def escutcheon(s, side):
    back, front = sorted((side * .035, side * .054))
    plate = [(.535, .927), (.548, .909), (.614, .909), (.627, .927),
             (.627, 1.121), (.607, 1.147), (.555, 1.147), (.535, 1.121)]
    s.prism("Iron", plate, back, front)
    for z in (.932, 1.126):
        s.rod("Brass", (.581, side * .051, z), (.581, side * .06, z), .008, 6)
    s.rod("Brass", (.58, side * .049, 1.073), (.58, side * .069, 1.073), .034, 12)
    s.rod("Brass", (.58, side * .051, .986), (.58, side * .061, .986), .019, 10)
    s.box("Iron", .58, side * .061, .986, .005, .006, .021)


def gable(s):
    p = s.plan
    s.select("Gable")
    s.prism("Fir", [(-p.a, p.eave), (p.a, p.eave), (0, p.height)], -0.041, 0.08)
    count = 0 if s.compact else round(p.width / 0.19)
    for j in range(count):
        x = p.width * (j / count - 0.5)
        height = p.rise * (1 - abs(x) / p.a)
        if height > 0.1:
            s.box("Cedar", x, -0.049, p.eave + height / 2, 0.032, 0.032, height)
    s.box("Pitch", 0, -0.055, p.eave + 0.055, p.width, 0.116, 0.141)
    z = p.eave + 0.40 * p.rise
    s.select("Louver")
    s.box("Iron", 0, -0.084, z, 1.09, 0.06, 0.562)
    for j in range(7):
        s.box(p.paint, 0, -0.132, z + (j - 3) * 0.076, 1.045, 0.078, 0.044)
    for k in (-1, 1):
        s.box("Cream", 0.559 * k, -0.138, z, 0.065, 0.108, 0.666)
        s.box("Cream", 0, -0.138, z + 0.311 * k, 1.18, 0.115, 0.061)


def roof(s):
    p = s.plan
    s.level = "Roof"
    edge = p.a + 0.465
    low = p.height - p.rise * edge / p.a
    for side in (-1, 1):
        a, b = (side * edge, low), (0, p.height)
        s.select("Boards")
        s.bar("Fir", a, b, -0.296, 0.113, p.depth + 1.38)
        s.select("StandingSeam")
        c, d = (a[0], a[1] + 0.078), (0, p.height + 0.078)
        s.bar("Patina", c, d, -0.297, 0.054, p.depth + 1.41)
        n = round((p.depth + 1.37) / (0.81 if s.compact else 0.405))
        for j in range(n + 1):
            y = -p.b - 0.98 + (p.depth + 1.37) * j / n
            s.bar("Patina", (c[0], c[1] + 0.036), (0, d[1] + 0.036), y, 0.034, 0.024)
        s.select("Fascia", 0.005)
        for y in (-p.b - 0.99, p.b + 0.39):
            s.bar(p.paint, a, b, y, 0.213, 0.086)
            s.bar("Cream", (a[0], a[1] + 0.049), (0, b[1] + 0.049), y, 0.066, 0.102)
        s.box(p.paint, side * (edge - 0.024), -0.3, low - 0.08, 0.104, p.depth + 1.42, 0.186)
        if s.compact:
            continue
        s.select("Rafters", 0.004)
        count = round((p.depth + 1.025) / 0.76)
        for j in range(count + 1):
            y = -p.b - 0.86 + (p.depth + 1.07) * j / count
            s.bar("Pitch", (a[0], a[1] - 0.13), (0, b[1] - 0.13), y, 0.151, 0.103)
    s.select("Ridge")
    s.box("Patina", 0, -0.3, p.height + 0.12, 0.235, p.depth + 1.49, 0.117)
    if s.compact:
        return
    for y in (-p.b + 0.125, 0, p.b - 0.125):
        s.select("Trusses", 0.006)
        s.box("Pitch", 0, y, p.eave - 0.17, p.width - 0.12, 0.166, 0.208)
        s.box("Pitch", 0, y, p.eave + p.rise / 2 - 0.117, 0.173, 0.152, p.rise - 0.03)
        for side in (-1, 1):
            s.bar("Pitch", (side * 0.13, p.eave - 0.13), (side * p.a * 0.52, p.eave + p.rise * 0.41), y, 0.104, 0.096)


def timber(s, rng):
    p = s.plan
    if not s.compact:
        foundations(s)
        floor(s, rng)
    s.level = "Hall"
    for x in (-p.a, p.a):
        for y in (-p.b, p.b):
            s.select("Corners", 0.007)
            s.box("Pitch", x, y, p.eave / 2, 0.2, 0.2, p.eave)
    x = p.width * 0.305
    f = min(p.width * 0.156, 1.22)
    for sign in (-1, 1):
        with s.along((0, -sign * p.b), (sign, -sign * p.b)):
            s.level = "Front" if sign == 1 else "Rear"
            openings = [(side * x, 0.93, f, 1.24) for side in (-1, 1)]
            if sign == 1:
                openings += [(0, 0, 1.49, 2.28)]
            wall(s, p.width, openings, rng)
            gable(s)
            if sign == 1:
                leaf(s)
                if p.tide:
                    from .tide import canopy
                    canopy(s)
                s.select("Nameboard", 0.008)
                s.box(p.paint, 0, -0.147, 2.62, 2.86, 0.145, 0.425)
                for z in (2.449, 2.791):
                    s.box("Brass", 0, -0.224, z, 2.8, 0.013, 0.015)
                if not s.compact:
                    for side in (-1, 1):
                        s.box("Brass", side * 1.385, -.224, 2.62, .014, .013, .342)
                        for z in (2.496, 2.742):
                            stud = side * 1.337
                            s.rod("Iron", (stud, -.208, z), (stud, -.233, z), .018, 6)
                s.sign(p.sign, 0, -0.224, 2.62, 2.56, 0.214, "Paper")
                for side in (-1, 1):
                    lantern(s, side * (p.a - 0.155), -0.264, 2.195)
                if p.use == "landing" and not s.compact:
                    life_ring(s, -x, -0.166, 0.484)
        with s.along((sign * p.a, 0), (sign * p.a, sign)):
            s.level = "East" if sign == 1 else "West"
            wall(s, p.depth, [(side * p.depth * 0.231, 1.04, p.depth * 0.219, 1.135) for side in (-1, 1)], rng)
    roof(s)
    roof_vent(s)
    if not s.compact:
        furnish(s, rng)


def construct(p, *, compact=False):
    from .arcade import arcade

    s = Lot(p)
    s.a, s.rise = p.a, p.rise
    s.compact = compact
    if not compact:
        s.rooms = [dict(name="Hall", target=(0, 0, 0)), dict(name="Counter", target=(0, p.b - 1.6, 0))]
    build = {"timber": timber, "arcade": arcade}[p.style]
    build(s, Random(p.seed))
    return s
