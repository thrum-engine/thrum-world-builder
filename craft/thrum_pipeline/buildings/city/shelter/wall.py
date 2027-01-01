"""Fittings in local Z-up construction coordinates. The wall is at Y=0."""

from math import cos, pi, sin, tau
from random import Random


def fastener(s, x, y, z, r=.01):
    s.rod("Brass", (x, y, z), (x, y - .005, z), r, 8)
    s.box("Pitch", x, y - .005, z, r * 1.31, .001, .002)


def hood(s):
    """Marine chart lamp with curved hood, standoffs and protective cage."""
    paint = s.plan.enamel
    s.select("Mount")
    for x in (-.371, .371):
        s.box(paint, x, -.015, 0, .107, .03, .165)
        for z in (-.058, .058):
            fastener(s, x, -.03, z)
        s.rod("Patina", (x, -.025, 0), (x, -.417, .061), .021)
        s.rod("Brass", (x, -.045, .003), (x, -.102, .012), .027)
        s.rod("Brass", (x, -.402, .062), (x, -.435, .062), .032)
    s.select("Shade")
    cy = -.443
    n = 14
    profile = [(cy + .113 * cos(pi * k / n), -.013 + .094 * sin(pi * k / n)) for k in range(n + 1)]
    # Keep one continuous curved outer shell with integral returns.
    with s.along((0, 0), (0, 1)):
        s.prism(paint, profile, -.589, .589)
    for side in (-1, 1):
        x = .58 * side
        s.rod("Brass", (x - .011, cy, -.013), (x + .011, cy, -.013), .107, 22)
        s.rod(paint, (x, cy, -.013), (x + side * .023, cy, -.013), .092, 22)
        s.rod("Nickel", (x, cy, -.013), (x + side * .033, cy, -.013), .026, 10)
        s.box("Brass", 0, cy + side * .111, -.015, 1.16, .016, .016)
    s.rod("Opal", (-.577, cy, -.034), (.577, cy, -.034), .069, 20)
    for n in range(-4, 5):
        x = n * .127
        arc = [(x, cy + .091 * cos(i * pi / 8), -.015 - .109 * sin(i * pi / 8)) for i in range(9)]
        for a, b in zip(arc, arc[1:]):
            s.rod("Patina", a, b, .005, 6)
    s.rod("Brass", (-.583, cy, -.122), (.583, cy, -.122), .006, 7)
    return [[x, 0, 0] for x in (-.371, .371)]


def barometer(s):
    """An aneroid weather gauge. The red telltale records the previous reading."""
    s.select("Back", .005)
    s.box("Pitch", 0, -.024, 0, .296, .048, .498)
    s.select("Dial")
    for mat, y, r in [("Brass", -.081, .193), ("Patina", -.095, .188), ("Gold", -.103, .177),
                      ("Iron", -.107, .17), ("Ivory", -.111, .162)]:
        s.rod(mat, (0, -.036, 0), (0, y, 0), r, 44)
    for z in (-.221, .221):
        fastener(s, 0, -.048, z)
    def angle(t):
        return pi * (1.22 - 1.44 * t)

    def at(t, r):
        return r * cos(angle(t)), r * sin(angle(t))

    for k in range(51):
        t = k / 50
        s.bar("Iron", at(t, .148), at(t, .121 if k % 5 == 0 else .133),
              -.112, .004 if k % 5 == 0 else .0015, .001)
    for lo, hi, mat in ((0, .33, "Oxblood"), (.33, .71, "Ochre"), (.71, 1, "Marine")):
        s.band(mat, 0, 0, .15, .16, angle(hi), angle(lo), -.113, -.111, 12)
    for value in (945, 995, 1045):
        x, z = at((value - 945) / 100, .095)
        s.sign(str(value), x, -.114, z, .048, .013, "Iron")
    s.sign("STORM", -.078, -.114, .013, .064, .013, "Oxblood")
    s.sign("FAIR", .081, -.114, .013, .051, .013, "Navy")
    s.sign("hPa", 0, -.114, -.082, .049, .018, "Iron")
    for i, t in enumerate((.66, (s.plan.pressure_hpa - 945) / 100)):
        s.bar(("Oxblood", "Iron")[i], at(t, -.048), at(t, .133), -.118 - i * .006, .007, .004)
    s.rod("Brass", (0, -.112, 0), (0, -.137, 0), .017, 12)
    return [[0, z, 0] for z in (-.221, .221)]


def dispatch(s):
    """Three message pockets, route cards and a brass clip at the watch desk."""
    rng = Random(s.plan.seed)
    s.select("Rack")
    s.box(s.plan.enamel, 0, -.013, 0, .426, .026, .718)
    for side in (-1, 1):
        s.box("Plank", side * .191, -.052, 0, .032, .086, .716)
        for z in (-.323, .323):
            fastener(s, side * .191, -.095, z)
    for j in range(3):
        z = (j - 1) * .221
        s.box("Pitch", 0, -.052, z - .098, .35, .074, .015)
        s.box("Cedar", 0, -.084, z - .055, .378, .024, .093)
        s.box("Brass", 0, -.097, z - .054, .122, .007, .064)
        s.box("Paper", 0, -.101, z - .054, .102, .004, .048)
        s.sign(("A", "B", "C")[j], 0, -.104, z - .054, .077, .03, "Oxblood")
        for k, mat in enumerate(("Ochre", "Paper", "Mint")):
            x, y = -.096 + k * .086 + rng.uniform(-.011, .011), -.037 - .014 * k
            h = z + rng.uniform(.048, .122)
            s.box(mat, x, y, (z - .09 + h) * .5, .145, .007, h - z + .09)
            s.box("Signal" if k == j else "Teal", x - .012, y - .005, h - .016, .092, .002, .007)
            for r in range(3):
                s.box("Pitch", x, y - .005, h - .032 - r * .011, .116, .002, .002)
    return [[x, 0, 0] for x in (-.19, .19)]


def refuge(s):
    """Painted, scuffed enamel counter sign. The roof mark reads across the room."""
    rng = Random(s.plan.seed)
    s.select("Plate")
    s.box("Paper", 0, -.007, 0, 1.081, .014, .276)
    s.box("Oxblood", 0, -.015, 0, 1.052, .006, .247)
    s.sign("SHELTER", .114, -.019, 0, .69, .118, "Paper")
    s.prism("Paper", [(-.465, .014), (-.362, .104), (-.259, .014), (-.277, -.006),
                     (-.362, .07), (-.447, -.006)], -.021, -.017)
    s.box("Paper", -.362, -.019, -.027, .131, .004, .091)
    s.box("Oxblood", -.362, -.022, -.047, .049, .002, .061)
    for x in (-.499, .499):
        for z in (-.091, .091):
            fastener(s, x, -.018, z)
    for i in range(29):
        x, z = rng.uniform(-.467, .467), rng.choice((-1, 1)) * rng.uniform(.104, .122)
        s.box(rng.choice(("Russet", "Rug", "Cream")), x, -.0185, z, rng.uniform(.002, .027), .002, .004)
    return [[x, 0, 0] for x in (-.467, .467)]
