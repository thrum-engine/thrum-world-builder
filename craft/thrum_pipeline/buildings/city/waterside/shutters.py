"""Louvred folding leaves. Widths here are the actual stack at each jamb."""

def shutters(s, x, bottom, width, height, stack):
    p = s.plan
    dressed = s.level == "Front" and p.style == "timber"
    s.select("Shutters")
    z = bottom + height * 0.5
    for side in (-1, 1):
        cx = x + side * (width / 2 + 0.102 + stack / 2)
        if s.compact:
            s.box(p.paint, cx, -0.084, z, stack, 0.086, height)
            for k in range(5):
                s.box("Pitch", cx, -0.131, z + (k - 2) * height / 6, stack - 0.055, 0.018, 0.027)
            continue
        s.box("Pitch", cx, -0.083, z, stack - 0.028, 0.051, height - 0.065)
        for k in (-1, 1):
            s.box(p.paint, cx + k * (stack / 2 - 0.021), -0.112, z, 0.042, 0.095, height)
            # Seat rails in the stiles, leaving a small tenon. Flush, overlapping
            # end faces here turn black at grazing angles from the landing.
            rail = stack - .079 if dressed else stack
            s.box(p.paint, cx, -0.125, z + k * (height / 2 - 0.038), rail, 0.081, 0.076)
            s.box("Iron", cx - side * (stack / 2 - 0.006), -0.139,
                  z + k * (height / 2 - 0.124), 0.046, 0.067, 0.112)
            if dressed:
                u, v = cx - side * (stack / 2 - .006), z + k * (height / 2 - .124)
                s.rod("Brass", (u, -.149, v), (u, -.182, v), .012, 6)
        n = round((height - 0.152) / 0.092)
        pitch = (height - 0.152) / n
        for j in range(n):
            t = bottom + 0.076 + pitch * j
            # The lower edge kicks out to shed rain and shade the opening.
            outline = [(-0.174, t), (-0.11, t + 0.038), (-0.11, t + pitch)]
            if dressed:
                outline.extend([(-.168, t + pitch - .034), (-.174, t + pitch - .041)])
            else:
                outline.append((-.174, t + pitch - .038))
            pts = [(u, a, b) for u in (cx - stack / 2 + 0.04, cx + stack / 2 - 0.04)
                   for a, b in outline]
            count = len(outline)
            sides = [(i, (i + 1) % count, (i + 1) % count + count, i + count) for i in range(count)]
            s.mesh(p.paint, pts, [tuple(reversed(range(count))), tuple(range(count, 2*count)), *sides])
