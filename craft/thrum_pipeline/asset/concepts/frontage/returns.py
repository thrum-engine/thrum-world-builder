"""Inferred service elevations. Never observations, never a second source image."""
from math import floor
import cv2
import numpy as np


SIDES = {"Yard": (1, 1), "East": (0, 1), "West": (0, -1)}


def infer(p):
    """Align secondary windows to measured floor bands, with fewer lights at the back."""
    w, d, h = p["width"], p["depth"], p["eave"]
    limits = [0, *[round(w / 2 - x, 4) for x in reversed(p["partitions"])], w]
    heights = []
    for level in sorted({a["floor"] for a in p["openings"]}):
        rows = [a for a in p["openings"] if a["floor"] == level]
        lower = max(.96, rows[0]["bottom"] + .18) if not level else rows[0]["bottom"] + .25
        upper = min(h - .24, min(a["top"] for a in rows if a["kind"] == "window")
                    if any(a["kind"] == "window" for a in rows) else p["ceiling"] - .42)
        spacing = min(1.81, upper - lower)
        if spacing > .79:
            heights.append((level, round(upper - spacing, 4), round(upper, 4)))
    wings = {}
    for wall in SIDES:
        yard = wall == "Yard"
        extent = w if yard else d
        starts = limits if yard else [0, d]
        openings = []
        for i, (l, r) in enumerate(zip(starts, starts[1:])):
            n = max(1, min(5, floor((r - l) / (2.68 if yard else 4.65))))
            if r - l < 1.65:
                continue
            for j in range(n):
                x = l + (j + .5) * (r - l) / n
                for level, sill, head in heights:
                    if not yard and n > 1 and (level + j) % 3 == 2:
                        continue
                    width = 1.01 if yard else .83
                    colour = ["Sash", "Frost", "LinenSash"][(13 * i + j * 2 + level * 2) % 3]
                    openings.append(dict(x=round(x, 4), sill=sill, head=head,
                                         width=width, finish=colour))
        wings[wall] = dict(length=extent, limits=starts, openings=openings,
                           pipes=limits[1:-1] or [round(w * .087, 4)] if yard else [round(d * .91, 4)])
    return wings


def returns(s, p, lod):
    """Masonry faces and cap returns are atlas aligned across every level."""
    w, d, h = p["width"], p["depth"], p["eave"]
    s.level = "Service"
    s.select("Walls")
    s.box("Yard", 0, d - .105, h / 2, w, .21, h)
    for side, mat in ((-1, "West"), (1, "East")):
        s.box(mat, side * (w / 2 - .091), d * .5 + .006, h / 2, .182, d - .432, h)
    if lod == 2:
        return
    a = w / 2
    for name, (start, end) in {"Yard": ((a, d), (-a, d)), "East": ((a, 0), (a, d)),
                               "West": ((-a, d), (-a, 0))}.items():
        s.level = name
        s.select("Dress")
        with s.along(start, end) as span:
            q = p["returns"][name]
            for z, k, lead in ((.175, .35, "Stone"), (.372, .059, "Lead"), (h - .098, .165, "Stone")):
                s.box(lead, span / 2, -.018, z, span + .057, .121, k)
            z = p["ceiling"]
            if z < h - 1:
                s.box("Trim", span / 2, -.032, z, span + .094, .145, .133)
            if name == "Yard" or p["roof"] == "parapet":
                s.box("Teal" if p["arcade"] else "Lead", span / 2, -.072, h + .022, span + .114, .188, .092)
            else:
                for x in (0, span):
                    s.bar("Stone", (x, h + .026), (span / 2, p["ridge"] + .053), -.044, .145, .148)
                if p["ridge"] - h > 1.25:
                    mid, z = span / 2, h + .28
                    s.panel("Vent", mid - .33, mid + .33, -.016, z, z + .59)
                    s.box("Stone", mid, -.069, z, .77, .153, .072)
            for x in q["pipes"]:
                s.rod("Lead", (x, -.092, .119), (x, -.092, h), .057, 6)
                if not lod:
                    for z in np.arange(.69, h, 2.67):
                        s.box("Iron", x, -.088, z, .153, .16, .04)
            s.select("Sashes")
            for row in q["openings"]:
                x, t, z = row["x"], row["head"], row["sill"]
                u = row["width"] / 2
                s.panel(row["finish"], x - u, x + u, -.009, z, t)
                s.box("Stone", x, -.056, z - .039, u * 2 + .157, .184, .084)
                if not lod:
                    s.box("Trim", x, -.037, t + .052, u * 2 + .171, .093, .116)
                    for dx in (-u, u):
                        s.box("Lead" if p["arcade"] else "Stone", x + dx, -.023,
                              (z + t) / 2, .061, .07, t - z)


def sash(name, edge):
    """Small repeatable service-window swatches. Geometry supplies the profile."""
    pane = np.full((edge, edge, 3), [47, 58, 65] if name != "Frost" else [74, 81, 77], "uint8")
    if name == "Vent":
        for y in range(0, edge, max(2, edge // 8)):
            cv2.line(pane, (0, y), (edge - 1, y), (112, 111, 101), max(1, edge // 20))
        return pane
    if name == "LinenSash":
        pane[:edge // 3] = [135, 120, 99]
    frame = (164, 151, 129) if name != "Frost" else (104, 100, 91)
    cv2.rectangle(pane, (0, 0), (edge - 1, edge - 1), frame, max(1, round(edge * .09)))
    for x in (.35, .65):
        cv2.line(pane, (int(x * edge), 0), (int(x * edge), edge), frame, max(1, edge // 45))
    for y in (.286, .567, .771):
        t = int(y * edge)
        cv2.line(pane, (0, t), (edge, t), frame, max(1, edge // (28 if y == .567 else 60)))
    return pane


def strip(plan, colours, width, rng, masonry):
    """A continuous metric chart per outside wall. Never stretch a single brick across an end wall."""
    h = plan["ridge"]
    density = (width - 24) / (2 * plan["depth"] + plan["width"])
    height = max(8, min(width, round(h * density)))
    packed = np.zeros((height + 8, width, 3), "uint8")
    at, rectangles = 0, {}
    for name, q in plan["returns"].items():
        n = max(2, floor(density * q["length"]))
        band = np.zeros((height, n, 3), "uint8")
        for i, (l, r) in enumerate(zip(q["limits"], q["limits"][1:])):
            a, b = [round(x / q["length"] * n) for x in (l, r)]
            if b <= a:
                continue
            index = -1 - i if name == "Yard" else -1 if name == "East" else 0
            colour = np.array(colours[index])
            wall = masonry(colour, (height, b - a), density, rng)
            base = int(min(height - 1, density * .53))
            if base:
                wall[-base:] *= np.linspace(1., .69, base)[:, None, None]
            band[:, a:b] = wall.clip(0, 255)
        for ap in q["openings"]:
            x, w = ap["x"], ap["width"] * .5
            l, r = [round(v / q["length"] * n) for v in (x - w, x + w)]
            t, b = [round(height * (1 - z / h)) for z in (ap["head"], ap["sill"])]
            if min(r - l, b - t) > 0:
                band[t:b, l:r] = cv2.resize(sash(ap["finish"], 96), (r - l, b - t), interpolation=cv2.INTER_AREA)
        packed[:, at:at + n + 8] = np.pad(band, ((4, 4), (4, 4), (0, 0)), "edge")
        rectangles[name] = (at + 4.5, n - 1, height - 1)
        at += n + 8
    return packed, rectangles
