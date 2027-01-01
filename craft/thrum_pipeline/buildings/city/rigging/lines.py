"""Lengths of sagging cord, spars and gathered canvas along arbitrary spans."""
from math import cos, sin, tau


def mix(a, b, t, sag=0):
    x, y, z = (u + (v - u) * t for u, v in zip(a, b))
    return x, y, z - sag * 4 * t * (1 - t)


def sweep(s, materials, rings, *, loop=False):
    """Successive closed rings with section normals facing along the run."""
    n = len(rings[0])
    intervals = len(rings) if loop else len(rings) - 1
    if len(materials) not in (1, intervals):
        raise ValueError("Provide one finish or one material per interval")
    start = len(s.part.faces)
    last = (len(rings) - 1) * n
    faces = [] if loop else [tuple(reversed(range(n))), tuple(range(last, last + n))]
    start += len(faces)
    for k in range(intervals):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            faces.append((a, b, (b + n) % (last + n), (a + n) % (last + n)))
    s.mesh(materials[0], [p for ring in rings for p in ring], faces)
    if len(materials) > 1:
        # Keep shared vertices at paint boundaries, including the transom.
        s.part.materials[start:] = [colour for colour in materials for _ in range(n)]


def tube(s, a, b, stations, materials, sides, *, sag=0, wrinkle=0):
    from mathutils import Vector

    tangent = (Vector(b) - Vector(a)).normalized()
    u = tangent.orthogonal().normalized()
    v = tangent.cross(u)
    rings = []
    for t, radius in stations:
        centre = Vector(mix(a, b, t, sag))
        ring = []
        for j in range(sides):
            q = j * tau / sides
            r = radius * (1 + wrinkle * cos(3 * q + 22.4 * t))
            ring.append(tuple(centre + (cos(q) * u + sin(q) * v) * r))
        rings.append(ring)
    sweep(s, materials, rings)


def line(s, a, b, r=.018, mat="Iron", *, sag=0, sides=5):
    if sag:
        tube(s, a, b, [(i / 9, r) for i in range(10)], [mat], sides, sag=sag)
    else:
        s.rod(mat, a, b, r, sides)


def spar(s, a, b, radius, *, tip=.71, paint="Fir"):
    stations = [(0, 1), (.058, 1), (.072, 1), (.773, tip * 1.11), (.79, tip * 1.1), (.963, tip), (1, tip)]
    tube(s, a, b, [(t, r * radius) for t, r in stations],
         ["Pitch", "Iron", paint, "Iron", paint, "Paper"], 10)


def furled(s, a, b, canvas, radius, ties, *, sag=.035):
    """Sail rolls gather at each gasket and taper at both clews."""
    stations, cloth = [], []
    for i in range(ties):
        t = i / ties
        for offset, size, colour in ((0, .674, canvas), (.24, 1.026, canvas), (.55, 1.075, canvas),
                                     (.831, .934, canvas), (.936, .742, "Grip")):
            p = t + offset / ties
            edge = min(1, .32 + 6 * min(p, 1 - p))
            stations.append((p, radius * size * edge * (1 + .097 * sin(14.55 * p))))
            cloth.append(colour)
    stations.append((1, radius * .153))
    tube(s, a, b, stations, cloth, 9, sag=sag, wrinkle=.139)


def mark(p):
    """Blender Z-up local anchor to runtime Y-up metres."""
    return [round(x, 5) for x in (p[0], p[2], -p[1])]
