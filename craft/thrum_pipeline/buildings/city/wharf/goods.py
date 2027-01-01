"""Counter displays for a tea merchant and a sailmaker."""
from math import cos, sin, tau


def kettle(s, x, y, z):
    s.select("Kettle")
    s.turned("Brass", x, y, [(z, .113), (z + .061, .167), (z + .167, .162), (z + .223, .103),
                             (z + .227, .089)], 16)
    s.turned("Patina", x, y, [(z + .225, .099), (z + .235, .107), (z + .258, .047)], 14)
    s.oval("Iron", x, y, z + .265, .032, .032, .022, 8)
    # Wire handle spans both shoulders. A dark insert at the spout reads
    # as a hollow mouth even when the light catches the rolled lip.
    s.band("Iron", x, z + .19, .145, .16, 0, tau / 2, y - .011, y + .011, 14)
    for sign in (-1, 1):
        s.rod("Patina", (x + .149 * sign, y, z + .145), (x + .152 * sign, y, z + .205), .016, 7)
    root = x - .132, y, z + .099
    elbow = x - .209, y, z + .156
    lip = x - .254, y, z + .254
    s.rod("Brass", root, elbow, .041, 9)
    s.rod("Brass", elbow, lip, .032, 9)
    s.rod("Iron", lip, (x - .255, y, z + .256), .023, 9)


def tea(s):
    s.select("Caddies")
    for i, mat in enumerate(("Claret", "Pine", "Navy", "Velvet", "Marine", "Olive", "Mahogany")):
        x, y, top = (i - 3) * .265, .218, 1.174 + (i % 3) * .085
        s.turned(mat, x, y, [(.884, .109), (top, .109)], 10)
        s.turned("Brass", x, y, [(top - .027, .112), (top, .113), (top + .014, .093)], 10)
        s.box("Paper", x, y - .105, 1.033, .117, .011, .127)
        s.rod("Oxblood", (x, y - .119, 1.041), (x, y - .11, 1.041), .031, 8)
        s.box("Gold", x, y - .112, .993, .091, .009, .011)
    s.select("Service")
    s.box("Pitch", .258, -.181, .913, 1.242, .357, .068)
    for i in range(5):
        x, y = -.223 + .233 * i, -.179
        s.turned("Tile", x, y, [(.947, .069), (.957, .092), (.968, .105)], 12)
        s.turned("Tile", x, y, [(.967, .044), (1.041, .073), (1.063, .076)], 12)
        s.turned("Mahogany", x, y, [(1.062, .066), (1.065, .064)], 12)
        s.turned("Navy", x, y, [(1.035, .073), (1.05, .076)], 12)
    kettle(s, -.586, -.193, .885)
    s.select("TeaLantern")
    for x in (-.556, .556):
        y = -.555
        s.rod("Iron", (x, y, 1.758), (x, y, 2.013), .006, 5)
        s.oval("Opal", x, y, 1.611, .114, .114, .177, 12)
        for z, r in ((1.461, .068), (1.61, .116), (1.757, .066)):
            s.turned("Claret", x, y, [(z - .011, r), (z + .011, r)], 12)
        s.rod("Gold", (x, y, 1.369), (x, y, 1.463), .012, 6)


def bolt(s, x, z, mat):
    """Alternating end rings pick out each turn of the canvas."""
    s.rod(mat, (x, -.332, z), (x, .36, z), .111, 14)
    for y in (-.211, .205):
        s.rod("Rope", (x, y, z), (x, y + .022, z), .114, 14)
    for i, r in enumerate((.092, .081, .065, .054, .027)):
        y = -.334 - .002 * i
        tint = "Pitch" if i == 4 else "Curtain" if i % 2 == 0 else mat
        s.rod(tint, (x, y, z), (x, y + .003, z), r, 12)


def sailcloth(s):
    s.select("Bolts")
    colours = ("Paper", "Claret", "Felt", "Cream", "Indigo", "Ivory", "Ochre")
    for row in range(3):
        for column in range(4 - row):
            bolt(s, -.818 + (column + row / 2) * .232, .996 + row * .197, colours[(column + row * 3) % 7])
    # A hanging length folds over its crossbar, with weighted bottom hem,
    # paired coloured selvage and brass eyelets.
    s.select("Samples")
    s.rod("Pitch", (-.062, .14, 1.775), (1.081, .14, 1.775), .022, 8)
    for x in (.023, .944):
        s.rod("Rope", (x, .14, 1.765), (x, 0, 2.351), .008, 6)
    for i, mat in enumerate(("Felt", "Linen", "Velvet")):
        a = .061 + .297 * i
        low = 1.188 + i * .105
        for j in range(6):
            x = a + j * .045
            y = .095 + .014 * sin(tau * j / 3)
            tint = "Cream" if j == 1 else mat
            s.box(tint, x, y, (1.793 + low) / 2, .049, .029, 1.793 - low)
        s.box("Cream", a + .1125, .091, low, .286, .051, .022)
        for x in (a, a + .225):
            s.rod("Brass", (x, .061, low + .047), (x, .103, low + .047), .015, 8)
    s.select("Folded")
    for stack in range(2):
        for i in range(3 + stack):
            bottom = .885 + i * .069
            x = .267 + stack * .469 + .011 * cos(i * 3)
            s.box(colours[i + stack * 3], x, -.023, bottom + .035, .441, .659, .069)
            s.box("Rope", x, -.023, bottom + .035, .033, .662, .072)
