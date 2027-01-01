"""A four-faced port clock, open watch bell and copper lantern."""
from math import cos, sin, pi
from .trim import cartouche, disk, entry, faces, pennant, sash, square_rim

DIAL = 9.16
BELL = 12.63


def stone_base(s):
    p = s.plan
    a, b = p.a - .17, p.b - .17
    s.select("PortOffice")
    s.block("Limestone", -a, a, -b, b, 0, 4.175)
    for i, face in faces(s, a, b):
        with face:
            width = (a if i % 2 == 0 else b) * 2
            s.select("Rustication")
            for k in range(10):
                t = .38 + k * .39
                s.panel("Mortar", -width / 2, width / 2, -.006, t, t + .022)
            for sign in (-1, 1):
                for k in range(8):
                    x = sign * (width / 2 - .24)
                    w = .71 if k % 2 else .48
                    s.box("Plaster", x, -.049, .545 + k * .46, w, .102, .438)
            s.select("WaterTable")
            spans = ((-a, -1.134), (1.134, a)) if i == 0 else ((-width / 2, width / 2),)
            for left, right in spans:
                s.block("Mortar", left, right, -.125, .021, 0, .289)
                s.block("Patina", left, right, -.115, .034, .281, .529)
                s.block("Limestone", left, right, -.146, .034, .518, .593)
            if i == 0:
                entry(s)
                cartouche(s, 3.74, 2.85, .373)
                for side in (-1, 1):
                    sash(s, 1.882 * side, 1.08, .58, 1.78, rounded=True, panes=1)
                    lantern(s, side * 1.173)
            else:
                for x in (-1.02, 1.02):
                    sash(s, x, .78, 1.27, 2.58, rounded=True)
    s.select("Cap")
    for mat, w, z, h in (("Plaster", .08, 3.997, .14), (p.paint, .14, 4.125, .13),
                          ("Plaster", .208, 4.26, .184), ("Limestone", .233, 4.388, .113)):
        s.box(mat, 0, 0, z, 2 * (a + w), 2 * (b + w), h)
    square_rim(s, "Limestone", a + .055, b + .055, 4.38, 4.73, .177)
    square_rim(s, "Plaster", a + .089, b + .089, 4.73, 4.82, .245)
    for k in (-1, 1):
        for j in (-1, 1):
            x, y = k * (a - .137), j * (b - .137)
            s.box("Plaster", x, y, 4.82, .41, .41, .386)
            s.turned("Gold", x, y, [(4.997, .14), (5.16, .08), (5.23, .153), (5.45, .012)], 8)


def lantern(s, x):
    s.select("Lanterns")
    s.box("Shadow", x, -.382, 2.452, .051, .47, .049)
    s.rod("Shadow", (x, -.208, 2.32), (x, -.53, 2.458), .019, 5)
    s.rod("Shadow", (x, -.574, 2.327), (x, -.574, 2.45), .022, 5)
    s.turned("Brass", x, -.574, [(2.194, .194), (2.31, .092), (2.337, .041)], 6)
    s.turned("Opal", x, -.574, [(1.862, .105), (2.197, .149)], 6)
    s.turned("Shadow", x, -.574, [(1.748, .017), (1.842, .148), (1.877, .148)], 6)
    for k in range(6):
        u, v = cos(k * pi / 3), sin(k * pi / 3)
        s.rod("Shadow", (x + .109 * u, -.574 + .109 * v, 1.862),
              (x + .155 * u, -.574 + .155 * v, 2.2), .012, 5)


def dial(s):
    """High contrast ticks and swept hands, readable above the roofs."""
    s.select("Clock")
    disk(s, "Gold", 0, -.063, DIAL, 1.54, .179, 48)
    disk(s, s.plan.paint, 0, -.162, DIAL, 1.485, .107, 48)
    disk(s, "Paper", 0, -.212, DIAL, 1.314, .059, 48)
    disk(s, "Gold", 0, -.231, DIAL, .181, .09, 16)

    def xy(angle, distance):
        return sin(angle) * distance, DIAL + cos(angle) * distance

    for j in range(12):
        t = j * pi / 6
        if j % 3 == 0:
            s.bar("Gold", xy(t, 1.35), xy(t, 1.476), -.228, .065, .035)
            x, z = xy(t, 1.025)
            s.sign(("XII", "III", "VI", "IX")[j // 3], x, -.262, z, .487, .326, "Shadow", "Hours")
        else:
            s.bar("Shadow", xy(t, .985), xy(t, 1.23), -.256, .087, .035)
    h, m = map(int, s.plan.time.split(":"))
    for t, length, width, y in ((pi * (h + m / 60) / 6, .76, .152, -.29),
                                (pi * m / 30, 1.107, .096, -.342)):
        s.bar("Shadow", xy(t, -.221), xy(t, length), y, width, .061)
        s.prism("Shadow", [xy(t - .128, length * .82), xy(t + .128, length * .82),
                           xy(t, length * 1.105)], y - .038, y + .008)
    disk(s, "Gold", 0, -.389, DIAL, .101, .081, 12)


def clock(s):
    p = s.plan
    s.select("Clockhouse")
    s.block(p.plaster, -2.04, 2.04, -2.04, 2.04, 4.35, 10.96)
    for _, face in faces(s, 2.04, 2.04):
        with face:
            for k in (-1, 1):
                s.select("Pilasters")
                x = k * 1.85
                s.box("Plaster", x, -.083, 7.684, .318, .204, 6.37)
                s.box("Cream", x, -.109, 5.01, .404, .238, .524)
                s.box("Plaster", x, -.151, 10.642, .431, .257, .386)
                sash(s, k * .534, 5.132, .69, 1.917, rounded=True, panes=1)
            dial(s)
    s.select("Gallery")
    for z, half, h, mat in ((7.327, 2.17, .168, "Plaster"), (7.471, 2.211, .123, p.paint),
                            (10.91, 2.216, .213, "Plaster"), (11.095, 2.325, .158, p.paint),
                            (11.213, 2.418, .134, "Plaster")):
        s.box(mat, 0, 0, z, half * 2, half * 2, h)


def belfry(s):
    s.select("Bell")
    profile = [(-.62, .892), (-.55, .91), (-.38, .69), (-.28, .63),
               (.24, .526), (.36, .506), (.431, .428), (.49, .221)]
    s.turned("Brass", 0, 0, [(BELL + z, r) for z, r in profile], 20)
    s.turned("Shadow", 0, 0, [(BELL - .64, .844), (BELL - .61, .836)], 20)
    s.turned("Gold", 0, 0, [(BELL - .918, .033), (BELL - .81, .153),
                            (BELL - .72, .121), (BELL - .66, .067), (BELL - .566, .067)], 10)
    s.box("Pitch", 0, 0, 13.196, 3.08, .294, .263)
    s.box("Gold", 0, 0, 13.079, .637, .34, .18)
    for sign in (-1, 1):
        s.box("Pitch", sign * 1.425, 0, 13.386, .237, 2.916, .237)
        s.box("Brass", sign * 1.425, 0, 13.249, .318, .18, .458)
        s.rod("Pitch", (sign * .923, 0, 13.26), (sign * 1.446, 0, 13.91), .056, 6)
    for x in (-1.431, 1.431):
        for y in (-1.431, 1.431):
            s.select("BellPiers")
            for mat, width, low, high in (("Limestone", .764, 11.24, 11.75), ("Plaster", .56, 11.74, 13.19),
                                          ("Cream", .701, 13.04, 13.233), ("Plaster", .756, 13.224, 13.34)):
                s.box(mat, x, y, (low + high) / 2, width, width, high - low)
    for _, face in faces(s, 1.431, 1.431):
        with face:
            s.select("BellVault")
            arc = [(-1.107 * cos(j * pi / 12), 13.32 + .73 * sin(j * pi / 12)) for j in range(13)]
            s.prism(s.plan.plaster, [(-1.763, 14.339), (-1.763, 13.312), *arc,
                                     (1.763, 13.312), (1.763, 14.339)], -.313, .313)
            rim = [(x * 1.137, 13.32 + (z - 13.32) * 1.151) for x, z in arc]
            s.prism("Plaster", [*arc, *rim[::-1]], -.379, -.299)
            s.box("Cream", 0, -.367, 14.164, .237, .179, .252)
    s.select("Cornice")
    s.box("Plaster", 0, 0, 14.39, 3.837, 3.837, .191)
    s.box(s.plan.paint, 0, 0, 14.571, 4.09, 4.09, .189)


def crown(s):
    s.select("Copper")
    profile = [(14.617, 2.211), (14.748, 2.241), (14.967, 1.953), (15.363, 1.843),
               (15.955, 1.698), (16.337, 1.422), (16.677, .919), (16.831, .747)]
    s.turned(s.plan.roof, 0, 0, profile, 16)
    for i in range(8):
        t = pi * i / 4
        points = [(r * cos(t), r * sin(t), z) for z, r in profile[1:]]
        for a, b in zip(points, points[1:]):
            s.rod("Gold", a, b, .031, 5)
    s.turned("Plaster", 0, 0, [(16.802, .804), (17.028, .804)], 8)
    for i in range(8):
        t = pi * i / 4
        s.box("Plaster", .637 * cos(t), .637 * sin(t), 17.371, .119, .119, .723)
    s.turned(s.plan.roof, 0, 0, [(17.716, .812), (17.824, .84), (18.069, .534),
                                (18.437, .279), (18.693, .103)], 12)
    s.turned("Gold", 0, 0, [(18.639, .087), (18.803, .18), (18.978, .087),
                            (19.09, .048), (20.247, .038)], 10)
    pennant(s, (0, -.009, 20.186), 1.943, .847)


def tower(s):
    stone_base(s)
    clock(s)
    belfry(s)
    crown(s)
    return dict(clock=s.plan.time, dial_m=DIAL, bell_m=BELL, sound=[0, BELL, 0],
                lamps=[[sign * 1.173, 2.01, s.plan.b + .404] for sign in (-1, 1)])
