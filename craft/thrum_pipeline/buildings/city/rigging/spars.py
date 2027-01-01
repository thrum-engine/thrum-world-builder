"""Standing rigging, gaffs and sailcloth stowed for a night in harbour."""
from math import ceil, sin
from random import Random

from ..frontage.trim import pennant
from .hull import edge
from .lines import furled, line, mark, mix, spar


def shrouds(s, p, station, upper, top):
    s.select("Shrouds")
    for sign in (-1, 1):
        x = sign * p.beam_m * .199
        spread = (x, *upper[1:])
        line(s, upper, spread, .06, "Fir", sides=7)
        line(s, spread, top, .0165)
        ends = []
        for offset in (-.053, 0, .053):
            point = edge(p, station + offset, sign, -.04)
            end = upper[0] + sign * .081, upper[1] + p.length_m * offset * .217, upper[2]
            ends.append((point, end))
            line(s, point, end, .022, "Iron")
            line(s, point, mix(point, end, .077), .053, "Grip", sides=6)
            line(s, mix(point, end, .032), mix(point, end, .055), .061, "Rope", sides=7)
        # A narrower run of ratlines follows the two outer stays.
        n = ceil((upper[2] - ends[0][0][2]) / .361)
        for i in range(2, n):
            line(s, mix(*ends[0], i / n), mix(*ends[-1], i / n), .012, "Grip", sides=4)
        line(s, ends[-1][0], spread, .014)


def colours(s, p, a, b):
    """Signal cloth follows the sag of a line between two mastheads."""
    s.select("Pennants")
    span = b[1] - a[1]
    count = max(4, round(span / .645))
    dice = Random(s.plan.seed)
    for i in range(count):
        centre = (i + .5) / count
        w = dice.uniform(.153, .201) / span
        top = mix(a, b, centre, .098)
        side = [.053 * sin(7 * centre + q) for q in (0, .35, .59)]
        drop = dice.uniform(.47, .61) * p.scale
        folds = [mix(a, b, centre + u, .098) for u in (-w, 0, w)]
        seam = [(q[0] + side[j] + .083, q[1] + .021, q[2] - .44 * drop) for j, q in enumerate(folds)]
        foot = (top[0] + .197, top[1] + .088, top[2] - drop)
        upper = folds + seam
        g = dice.choice(("Marine", "Signal", "Cream", "Claret"))
        for shade, points, faces in (
            (g, upper, [(0, 3, 4, 1), (1, 4, 5, 2)]),
            ("Gold" if i % 3 else "Paper", seam + [foot], [(0, 3, 1), (1, 3, 2)]),
        ):
            n = len(points)
            back = [tuple(n + j for j in reversed(face)) for face in faces]
            s.mesh(shade, points + [(x + .008, y, z) for x, y, z in points], faces + back)


def mast(s, p, station, height, aft, is_main, sockets):
    s.select("Mainmast" if is_main else "Foremast")
    y = p.y(station)
    heel = 0, y, p.deck(station) - .035
    head = 0, y - .031 * height, height
    d = .139 * p.scale
    spar(s, heel, head, d, tip=.407, paint="Fir")
    s.turned("Iron", 0, y, [(heel[2], d + .103), (heel[2] + .177, d + .093),
                             (heel[2] + .266, d + .026)], 9)
    headstay = mix(heel, head, .937)
    hounds = mix(heel, head, .721)
    shrouds(s, p, station, hounds, headstay)
    if is_main:
        pennant(s, (0, head[1], height - .088), 1.587 * p.scale, .685 * p.scale)
        for sign in (-1, 1):
            line(s, edge(p, .061, sign), headstay, .018)
        # A short stern davit carries a removable light clear of the wheel.
        x, y0, z = edge(p, .016, -1, -.02)
        hook = (x, y0 - .351, z + 1.037)
        line(s, (x, y0, z), (x, y0, z + 1.041), .038, "Brass", sides=6)
        line(s, (x, y0, z + 1.041), hook, .035, "Brass", sides=6)
        sockets["lamp"] = mark(hook)
    else:
        # Bound topsail on the fore yard breaks the two parallel mast lines.
        reach = .628 * p.beam_m
        a = (-reach, hounds[1] + .215, hounds[2] + .197)
        b = (reach, hounds[1] - .095, hounds[2] + .466)
        spar(s, a, b, d * .564, tip=.956, paint="Pitch")
        for end in (a, b):
            line(s, headstay, end, .013, "Grip")
        sail = [(x, y + .084, z - .169) for x, y, z in (mix(a, b, .053), mix(a, b, .949))]
        furled(s, *sail, p.canvas, .165 * p.scale, 8)
    # Gaff lowered onto the boom. Small gaps between the folds and bindings
    # survive reduction to one atlas and make the resting rig readable.
    s.select("Boom")
    boom = p.deck_m + (2.31 if is_main else 1.945)
    start = mix(heel, head, (boom - heel[2]) / (height - heel[2]))
    end = (0, p.y(aft), boom + .217)
    spar(s, start, end, .106 * p.scale, paint="Grip")
    gaff = [(0, y, z + r * p.scale) for (_, y, z), r in ((start, .49), (end, .812))]
    spar(s, *gaff, .079 * p.scale)
    cloth = [(0, y, z + r * p.scale) for (_, y, z), r in ((mix(start, end, .039), .31),
                                                                  (mix(start, end, .954), .336))]
    furled(s, *cloth, p.canvas, .247 * p.scale, 7 if is_main else 6)
    for tip in (end, gaff[1]):
        line(s, tip, hounds, .0145, "Grip")
    line(s, gaff[1], headstay, .013, "Grip", sag=.078)
    for sign in (-1, 1):
        line(s, edge(p, station - .079, sign), hounds, .017, "Rope")
        line(s, end, edge(p, aft, sign), .016, "Grip")
    return headstay


def rig(s, p, sockets):
    if p.two:
        main = mast(s, p, .354, p.mast_height_m, .014, True, sockets)
        fore = mast(s, p, .676, p.mast_height_m * .861, .394, False, sockets)
        line(s, main, fore, .019, "Iron", sag=.098)
        colours(s, p, main, fore)
        line(s, main, (0, p.y(.676), p.deck(.676) + .36), .018, "Grip")
    else:
        fore = mast(s, p, .615, p.mast_height_m, .047, True, sockets)
    s.select("Bowsprit")
    root = 0, p.y(.862), p.deck(.862) + .424
    tip = 0, p.y(1.19), p.rail(1) + .426
    spar(s, root, tip, .121 * p.scale)
    line(s, tip, fore, .022)
    line(s, (0, p.y(1) - .108, .423), tip, .021)
    for sign in (-1, 1):
        line(s, edge(p, .856, sign), mix(root, tip, .928), .0195)
    close = mix(root, tip, .61)
    line(s, close, fore, .016)
    # Jib lashed forward, tied into the lower stay and held off the deck.
    start, end = mix(root, tip, .232), mix(root, tip, .959)
    furled(s, (0, start[1], start[2] + .226), (0, end[1], end[2] + .197),
           p.canvas, .226 * p.scale, 6, sag=.016)
