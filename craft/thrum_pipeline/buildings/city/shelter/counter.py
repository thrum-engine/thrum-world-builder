"""A maritime watch receiver and a tea break on the service counter."""

from math import cos, pi, sin, tau

from .wall import fastener


def radio(s):
    p = s.plan
    s.select("Feet")
    feet = []
    for x in (-.148, .148):
        for y in (-.065, .065):
            s.turned("Iron", x, y, [(0, .018), (.014, .022)], 10)
            feet.append([x, 0, -y])
    s.select("Cabinet", .008)
    s.box("Pitch", 0, 0, .124, .407, .194, .226)
    s.box(p.enamel, 0, -.096, .124, .383, .021, .204)
    s.select("Controls")
    for x in (-.178, .178):
        for z in (.039, .205):
            fastener(s, x, -.107, z, .006)
    s.rod("Shadow", (-.083, -.107, .124), (-.083, -.111, .124), .081, 28)
    for j in range(-8, 9):
        half = (.08 ** 2 - (.009 * j) ** 2) ** .5
        s.box("Steel", -.083, -.113, .124 + .009 * j, half * 2, .005, .003)
    s.box("Iron", .086, -.11, .165, .143, .01, .07)
    s.box("Opal", .085, -.116, .165, .131, .004, .058)
    s.sign(str(p.radio_channel).zfill(2), .087, -.119, .165, .077, .042, "Iron")
    for x, r in ((.049, .029), (.127, .024)):
        s.rod("Nickel", (x, -.107, .078), (x, -.12, .078), r, 12)
        s.rod("Iron", (x, -.119, .078), (x, -.139, .078), r * .85, 12)
        s.box("Paper", x, -.14, .086, .004, .002, .015)
    for x in (-.105, .105):
        s.box("Patina", x, 0, .261, .018, .027, .059)
        s.box("Steel", x, 0, .24, .047, .047, .009)
    s.rod("Iron", (-.111, 0, .289), (.111, 0, .289), .014, 9)
    s.turned("Steel", -.163, .062, [(.233, .016), (.264, .016), (.272, .008)])
    for j in range(3):
        s.rod("Nickel", (-.163 + .01 * j, .062, .27 + .094 * j),
              (-.153 + .01 * j, .062, .365 + .094 * j), .005 - j * .001, 8)
    s.oval("Iron", -.133, .062, .553, .007, .007, .008)
    # A spiral push-to-talk lead hangs in a gentle U in front of the box.
    points = []
    for i in range(75):
        t = i / 74
        phi = t * tau * 11
        points.append((-.184 + .195 * t, -.12 - .064 * sin(pi * t) + .008 * cos(phi),
                       .116 - .093 * sin(pi * t) + .008 * sin(phi)))
    for a, b in zip(points, points[1:]):
        s.rod("Iron", a, b, .0035, 6)
    s.rod("Nickel", (.011, -.104, .116), (.011, -.126, .116), .013, 8)
    s.rod("Iron", (.011, -.122, .116), (.011, -.133, .116), .009, 8)
    s.select("Handset", .006)
    s.box("Ink", -.166, -.13, .13, .05, .047, .104)
    for k in range(4):
        s.box("Zinc", -.166, -.154, .125 + .009 * k, .039, .004, .003)
    s.box("Signal", -.192, -.128, .123, .008, .015, .034)
    return feet


def tea(s):
    """Enamel flask, half-empty cup, perforated tickets and a pencil."""
    paint = s.plan.enamel
    s.select("Flask")
    x, y = -.071, .053
    s.turned("Steel", x, y, [(0, .056), (.015, .063), (.248, .063), (.274, .044)], 22)
    s.turned(paint, x, y, [(.018, .064), (.239, .064)], 22)
    for z in (.032, .215):
        s.turned("Paper", x, y, [(z, .065), (z + .005, .065)], 22)
    s.turned("Iron", x, y, [(.27, .046), (.297, .045)], 18)
    s.turned("Tile", x, y, [(.296, .056), (.353, .052), (.362, .049)], 18)
    s.select("Cup")
    u, v = .052, -.034
    s.turned("Tile", u, v, [(0, .044), (.009, .05), (.094, .055), (.098, .057)], 22)
    s.turned(paint, u, v, [(.092, .058), (.101, .058)], 22)
    s.turned("Coffee", u, v, [(.099, .051), (.102, .052)], 22)
    s.band("Tile", u + .047, .054, .023, .033, -pi * .56, pi * .56, v - .007, v + .007, 14)
    s.select("Tickets")
    for j in range(4):
        z = .001 + .002 * j
        s.box("Cream" if j % 2 else "Paper", -.065 + .002 * j, -.076, z, .128, .062, .002)
    s.box("Signal", -.099, -.076, .009, .017, .059, .001)
    for k in range(8):
        s.box("Iron", -.023, -.101 + .007 * k, .009, .001, .003, .001)
    for k in range(4):
        s.box("Marine", -.055, -.091 + k * .009, .009, .049, .002, .001)
    s.rod("Wax", (-.11, -.121, .005), (.044, -.122, .005), .005, 6)
    s.rod("Pitch", (.044, -.122, .005), (.052, -.122, .005), .003, 6)
    return [[x, 0, -y], [u, 0, -v], [-.065, 0, .076]]
