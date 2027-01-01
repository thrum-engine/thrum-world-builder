"""Section-built coastal hull, coaming, laid deck and shared attachment points."""
from math import hypot

from .lines import line, mark


def section(p, t):
    """Run the turn of the bilge into a flared bow, cap rail and inner wall."""
    w, y = p.beam(t), p.y(t)
    deck, rail = p.deck(t), p.rail(t)
    # Normalise the keel curve at its deepest station (t≈.5111).
    rocker = p.draft_m * (1 - .63 * (1 - t)**4 - .863 * t**5) / .933908603
    rake = p.scale * (.327 * (1 - t)**6 - .781 * t**5)
    trim = min(.084, .37 * w)
    return [
        (.038 * w, y + rake, -rocker),
        (.358 * w, y + rake * .83, -.902 * rocker),
        (.622 * w, y + rake * .66, -.732 * rocker),
        (.806 * w, y + rake * .52, -.427 * rocker),
        (.899 * w, y + rake * .41, -.073 * rocker),
        (.927 * w, y + rake * .33, .079),
        (.941 * w, y + rake * .28, .143),
        (.968 * w, y + rake * .15, deck * .472),
        (.988 * w, y + rake * .08, deck * .758),
        (w, y, deck - .136),
        (w + .023, y, deck - .109),
        (w + .023, y, deck - .042),
        (w, y, deck - .018),
        (w, y, rail - .133),
        (w, y, rail - .092),
        (w + .025, y, rail - .085),
        (w + .025, y, rail),
        (w - trim, y, rail),
        (w - trim * .74, y, rail - .078),
        (w - trim * .74, y, deck),
    ]


def shell(s, p):
    s.select("Carvel")
    # Share vertices through every stripe instead of stacking coloured
    # skins. One ring runs from keel to starboard, across deck, back to port.
    row = ["Oxide"] * 5 + ["Paper", p.paint, p.paint, p.paint, "Grip", "Gold", "Grip", p.paint,
                          "Paper", "Pitch", "Pitch", "Plank", "Pitch", "Paper"]
    stations = 38 if p.two else 29
    rings = []
    for i in range(stations + 1):
        half = section(p, i / stations)
        rings.append(half + [(-x, y, z) for x, y, z in reversed(half)])
    n = len(rings[0])
    colours = row + ["Fir"] + row[::-1] + ["Oxide"]
    assert len(colours) == n
    faces = [tuple(range(n)), tuple(reversed(range(n * stations, n * (stations + 1))))]
    for k in range(stations):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            faces.append((a, a + n, b + n, b))
    s.mesh(p.paint, [v for ring in rings for v in ring], faces)
    s.part.materials[2:] = colours * stations
    # Deck seams run parallel to the keel. Thin inlaid strips fit the same
    # longitudinal stations as the walking surface.
    s.select("Caulking")
    for k in range(1, int(p.beam_m / .34) + 1):
        for sign in (-1, 1):
            x = sign * k * .164
            points = []
            for i in range(stations + 1):
                t = i / stations
                if abs(x) > p.beam(t) - .056:
                    continue
                points.extend((x + dx, p.y(t), p.deck(t) + .002) for dx in (-.0048, .0048))
            if len(points) > 2:
                s.mesh("Grip", points, [(i, i + 1, i + 3, i + 2) for i in range(0, len(points) - 2, 2)])
    s.select("Stem")
    stem = section(p, 1)
    for i in (0, 3, 5, 7):
        j = {0: 3, 3: 5, 5: 7, 7: 16}[i]
        line(s, (0, *stem[i][1:]), (0, *stem[j][1:]), .085 * p.scale, "Grip", sides=8)
    transom = p.y(0)
    s.box("Pitch", 0, transom, p.rail(0) - .031, 2 * p.beam(0), .159, .107)
    s.box(p.paint, 0, transom + .014, p.deck(0) + .154, 1.94 * p.beam(0), .074, .334)
    s.box("Gold", 0, transom - .073, p.deck(0) + .128, p.beam(0) * 1.732, .057, .319)
    s.box("Iron", 0, transom - .087, p.deck(0) + .128, p.beam(0) * 1.676, .057, .289)
    s.sign(p.name, 0, transom - .119, p.deck(0) + .128, p.beam(0) * 1.512, .19, "Paper")


def edge(p, t, sign, offset=0):
    return (p.beam(t) * sign + sign * offset, p.y(t), p.rail(t))


def portlights(s, p):
    s.select("Portlights")
    for sign in (-1, 1):
        for t in ((.179, .26, .359, .449, .535, .628, .702) if p.two else (.22, .349, .48, .614)):
            _, y, z = edge(p, t, sign)
            slope = (p.beam(t + .01) - p.beam(t - .01)) / (.02 * p.length_m)
            d = hypot(slope, 1)
            axis = (sign / d, -slope / d)
            x = p.beam(t) * .984 * sign
            h = p.deck(t) - .399 * p.scale
            def at(q):
                return (x + q * axis[0], y + q * axis[1], h)
            r = .127 * p.scale
            line(s, at(-.041), at(.037), r, "Brass", sides=12)
            line(s, at(.032), at(.043), r * .793, "Shadow", sides=12)
            line(s, at(.041), at(.047), r * .60, "Felt", sides=10)


def rails(s, p, sockets):
    s.select("Stanchions")
    for sign, side in ((-1, "port"), (1, "starboard")):
        for run in ((.022, .112, .203, .286, .379, .447), (.549, .654, .745, .831, .909, .973)):
            former = None
            for t in run:
                x, y, z = edge(p, t, sign, -.036)
                rise = .457 + .071 * t
                line(s, (x, y, z - .061), (x, y, z + rise), .029, "Brass", sides=6)
                if former:
                    line(s, former, (x, y, z + rise), .034, "Grip", sides=6)
                    line(s, (former[0], former[1], former[2] - .253),
                         (x, y, z + rise - .253), .015, "Rope", sides=5)
                former = (x, y, z + rise)
        for t, key in ((.164, "aft"), (.832, "bow")):
            x, y, z = edge(p, t, sign, -.041)
            s.box("Iron", x, y, z + .071, .107, .184, .146)
            line(s, (x, y - .209, z + .136), (x, y + .209, z + .136), .05, "Brass", sides=8)
            sockets[side + "-" + key] = mark((x, y, z + .084))
        for t, key in ((.357, "aft"), (.621, "bow")):
            x, y, z = edge(p, t, sign)
            post = x + sign * .202, y, z + .032
            line(s, (x - sign * .025, y, z), post, .039, "Iron", sides=6)
            sockets[side + "-fender-" + key] = mark(post)
        sockets[side + "-board"] = mark(edge(p, .5, sign))
