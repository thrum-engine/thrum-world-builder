"""A local water envelope in finished-floor coordinates, independent of world datum."""
from math import ceil, floor, isfinite
from random import Random

from ...surfaces import MATERIALS


def bearings(p):
    rows = ceil((p.depth - .4) / 2.75)
    return ([-p.a + .21, 0, p.a - .21],
            [(p.b - .21) * (2 * i / rows - 1) for i in range(rows + 1)])


def seating(p):
    xs, ys = bearings(p)
    clearance = p.tide.get("profile", {}).get("clearance_m", .34)
    return dict(**p.tide, piles_xz_m=[[round(x, 5), round(-y, 5)] for y in ys for x in xs],
                pile_width_m=.25, toe_m=-p.pier_depth,
                bed_min_m=round(-p.pier_depth + p.tide["embed_m"], 5), bed_max_m=-clearance,
                freeboard_m=-p.tide["surge_m"], gauge=[xs[-1], p.tide["mean_m"], -ys[0] + .274])


def validate_profile(p):
    """A fitted release can have water below the bed, or no tidal range."""
    def metres(v):
        return type(v) in (int, float) and isfinite(v)

    def levels(sample):
        keys = ("low_m", "mean_m", "high_m", "surge_m")
        if not all(metres(sample.get(k)) for k in keys):
            raise ValueError("Invalid water mark")
        a, b, c, d = (sample[k] for k in keys)
        if not a <= b <= c <= d <= -.37:
            raise ValueError("Water must rise in order and clear the gauge")

    info = p.tide["profile"]
    if not isinstance(info, dict) or info.get("kind") not in {"river", "coast"}:
        raise ValueError("Expected a fitted coastal or river survey")
    levels(p.tide)
    if (not metres(info.get("clearance_m")) or info["clearance_m"] < .72 or p.tide["embed_m"] <= 0
            or not metres(info.get("gauge_bed_m")) or info["gauge_bed_m"] > -.37):
        raise ValueError("Check gauge and bracing clearance and pile embedment")
    extent = seating(p)
    beds = info.get("bed_m")
    if (not isinstance(beds, list) or len(beds) != 2 or not all(map(metres, beds))
            or not extent["bed_min_m"] <= beds[0] <= beds[1] <= extent["bed_max_m"]):
        raise ValueError("Pier depth does not fit the surveyed bed range")
    stains = info.get("bearings")
    if not isinstance(stains, list) or len(stains) != len(extent["piles_xz_m"]):
        raise ValueError("Re-survey every pile after changing the footprint")
    for row, point in zip(stains, extent["piles_xz_m"], strict=True):
        if (not isinstance(row, dict) or row.get("xz_m") != point or not metres(row.get("bed_m"))
                or not beds[0] <= row["bed_m"] <= beds[1] or type(row.get("connected")) is not bool
                or not metres(row.get("threshold_m"))):
            raise ValueError("Check the position, bed and wetting threshold at every bearing")
        levels(row)


def weather(s, x, y, dice, tide):
    """Irregular salt line, marine growth and check marks on all four faces."""
    high, mean = tide["high_m"], tide["mean_m"]
    floor_z = -s.plan.pier_depth + .015
    deposit = "Mineral" if s.plan.tide.get("profile", {}).get("kind") == "river" else "Salt"
    for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        origin = x + dy * .125, y - dx * .125
        with s.along(origin, (origin[0] + dx, origin[1] + dy)):
            for kind, at, depth, width in (("TideMoss", high, -.002, .092),
                                            (deposit, high + .035, -.004, .028),
                                            ("TideMoss", mean - .08, -.003, .064)):
                if at < floor_z + .04:
                    continue
                pairs = []
                for i in range(7):
                    u = -.124 + .248 * i / 6
                    z = at + dice.uniform(-.031, .031)
                    pairs.extend([(u, depth, max(floor_z, z - width * dice.uniform(.4, 1.57))), (u, depth, z)])
                s.mesh(kind, pairs, [(i, i+2, i+3, i+1) for i in range(0, 12, 2)])
            for _ in range(4):
                u = dice.uniform(-.101, .101)
                z = dice.uniform(max(floor_z + .02, mean, tide.get("bed_m", floor_z)), high)
                s.panel(deposit, u, u + dice.uniform(.006, .016), -.005,
                        max(floor_z, z - dice.uniform(.018, .115)), z)


def truss(s, start, end):
    """Opposed diagonals land on opposite pile faces with through bolts."""
    p = s.plan
    high, low = -.483, min(-.84, p.tide["low_m"] * .89)
    if profile := p.tide.get("profile"):
        low = max(low, profile["bed_m"][1] + .102)
    elif p.water_history:
        bed = p.water_history["bank"]["bed_m"]
        if not -p.pier_depth + p.tide["embed_m"] <= bed <= -.72:
            raise ValueError("Check embedment and bracing clearance at the recorded bank")
        low = max(low, bed + .102)
    with s.along(start, end) as span:
        s.select("CrossBracing")
        for a, b, offset in ((high, low, -.179), (low, high, .179)):
            s.bar("Grip", (0, a), (span, b), offset, .166, .118)
            for x, z in ((0, a), (span, b)):
                s.rod("Iron", (x, offset - .077, z), (x, offset + .077, z), .043, 6)


def staff(s, x, y):
    """Metric scale with a local mean-water zero and an explicit red surge stripe."""
    t = s.plan.tide
    bottom = max(-s.plan.pier_depth + .12, t["low_m"] - .7)
    if profile := t.get("profile"):
        bottom = max(bottom, profile["gauge_bed_m"] - .063)
    top = -.343
    s.select("TideGauge")
    s.box("Pitch", x, y - .187, (bottom + top) / 2, .147, .125, top - bottom)
    s.box("Paper", x, y - .252, (bottom + top) / 2, .186, .031, top - bottom)
    for k in range(ceil((bottom - t["mean_m"] + .029) * 10), floor((top - t["mean_m"] - .027) * 10) + 1):
        z = t["mean_m"] + k * .1
        length = .126 if k % 5 == 0 else .058
        s.panel("Iron", x - .091, x - .091 + length, y - .269, z - .011, z + .011)
        if k % 10 == 0:
            s.sign(str(k // 10), x + .036, y - .271, z + .044, .079, .062, "Iron", "Reading")
    # Close marks share a stripe. Give the surge stripe priority and
    # never let a stage below the bank create a detached piece of paint.
    marks = [("Lagoon", t["low_m"]), ("Marine", t["high_m"]), ("Signal", t["surge_m"])]
    for i, (mat, z) in enumerate(marks):
        if z < bottom + .022 or any(abs(z - h) < .044 for _, h in marks[i + 1:]):
            continue
        s.box(mat, x, y - .267, z, .219, .013, .043)


def substructure(s):
    p = s.plan
    xs, ys = bearings(p)
    dice = Random(p.seed)
    MATERIALS.update({
        "Salt": ("d6cfad", .78, 0, "stone"),
        "Mineral": ("c39262", .8, 0, "stone"),
        "TideMoss": ("536141", .94, 0, "stone"),
        "TideWood": ("635645", .77, 0, "wood"),
        "WetWood": ("493f35", .45, 0, "wood")
    })
    rows = p.tide.get("profile", {}).get("bearings")
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            t = rows[j * len(xs) + i] if rows else p.tide
            # A dry bank behind a levee has no tide scar even at the same
            # geometric elevation as an exposed bearing across the channel.
            wet = not rows or (t["connected"] and t["high_m"] >= max(t["threshold_m"], t["bed_m"]))
            toe = -p.pier_depth
            high = max(toe, t["high_m"]) if wet else toe
            mean = max(toe, t["mean_m"]) if wet else toe
            s.select("TidePiles")
            for bottom, top, mat in ((toe, mean, "WetWood"), (mean, high, "TideWood"), (high, -.335, "Pitch")):
                if top > bottom:
                    s.block(mat, x - .125, x + .125, y - .125, y + .125, bottom, top)
            s.box("Iron", x, y, -.44, .258, .258, .078)
            if wet:
                weather(s, x, y, dice, t)
    for y in (ys[0], ys[-1]):
        for left, right in zip(xs, xs[1:]):
            truss(s, (left, y), (right, y))
    for x in (xs[0], xs[-1]):
        for start, end in zip(ys, ys[1:]):
            truss(s, (x, start), (x, end))
    staff(s, xs[-1], ys[0])


def canopy(s):
    """Sloped sheet metal with rolled drip rail and side outriggers above the approach."""
    s.select("StormHood")
    x = 1.47
    shape = [(-.047, 3.054), (-1.018, 2.845), (-1.018, 2.886), (-.047, 3.095)]
    points = [(a, y, z) for a in (-x, x) for y, z in shape]
    s.mesh("Patina", points, [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1),
                              (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)])
    for i in range(7):
        a = (i - 3) * .478
        s.rod("Patina", (a, -.049, 3.101), (a, -1.019, 2.893), .016, 5)
    s.rod("Brass", (-x, -1.016, 2.841), (x, -1.016, 2.841), .034, 8)
    for a in (-1.251, 1.251):
        # Set the knee below the fascia, leaving room for the nameboard and
        # its trim at the closest approach to the strut.
        s.box("Iron", a, -.073, 2.287, .153, .069, .206)
        s.rod("Pitch", (a, -.086, 2.236), (a, -.911, 2.856), .061, 6)
        s.rod("Pitch", (a, -.055, 3.006), (a, -1.016, 2.812), .054, 6)


def kickplate(s):
    s.box("Brass", 0, -.047, .119, 1.105, .011, .107)
    for x in (-.521, .521):
        s.rod("Iron", (x, -.054, .119), (x, -.048, .119), .013, 8)
