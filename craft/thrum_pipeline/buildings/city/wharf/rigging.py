"""Small working-quay fixtures. Hook origins are at z=0 with all mass below."""

from math import cos, sin, tau

import numpy as np

from ..waterside.fixtures import keg, lantern


def hook(s, radius, thickness):
    s.select("Hook")
    s.band("Iron", 0, -radius, radius - thickness, radius, 0, tau - 0.008,
           -thickness / 2, thickness / 2, 20)


def ship_light(s):
    hook(s, 0.059, 0.014)
    s.box("Iron", 0, 0, -0.126, 0.057, 0.054, 0.08)
    lantern(s, 0, 0, -0.426, bracket=False)


def fender(s):
    with s.along((0, 0), (0, 1)):
        hook(s, 0.073, 0.022)
    s.select("Fender")
    s.turned("Pitch", 0, 0, [(-0.783, 0.067), (-0.706, 0.124), (-0.244, 0.124),
                             (-0.167, 0.078), (-0.119, 0.041)], 12)
    for i in range(13):
        z = -0.764 + i * 0.046
        r = min(0.142, 0.104 + 0.019 * min(i, 12 - i))
        mat = "Rope" if i not in (2, 3, 10, 11) else s.plan.paint
        s.turned(mat, 0, 0, [(z, r - 0.016), (z + 0.013, r), (z + 0.031, r),
                             (z + 0.046, r - 0.016)], 12)
    for i in range(8):
        x, y = 0.144 * cos(tau * i / 8), 0.144 * sin(tau * i / 8)
        s.rod("Plank", (x, y, -0.668), (x, y, -0.259), 0.008, 5)
    for z in (-0.699, -0.264):
        s.turned("Rope", 0, 0, [(z, 0.126), (z + 0.029, 0.152), (z + 0.044, 0.129)], 16)


def mooring(s):
    s.select("Bollard")
    s.turned("Pitch", 0, 0, [(0, 0.147), (0.117, 0.147), (0.154, 0.132), (0.847, 0.141),
                             (0.924, 0.139), (0.961, 0.124)], 14)
    s.box("Iron", 0, 0, 0.026, 0.456, 0.448, 0.052)
    for x in (-0.172, 0.172):
        for y in (-0.167, 0.167):
            s.turned("Patina", x, y, [(0.052, 0.031), (0.077, 0.031), (0.085, 0.023)], 6)
    for z in (0.092, 0.641, 0.851):
        s.turned("Iron", 0, 0, [(z, 0.149), (z + 0.051, 0.149)], 14)
    s.rod("Iron", (-0.356, 0, 0.779), (0.356, 0, 0.779), 0.045)
    for x in (-0.359, 0.359):
        s.oval("Patina", x, 0, 0.779, 0.041, 0.055, 0.055, 8)
    for i in range(4):
        z = 0.455 + i * 0.041
        s.turned("Rope", 0, 0, [(z, 0.14), (z + 0.009, 0.163), (z + 0.029, 0.163),
                                (z + 0.04, 0.143)], 16)


def rope(s):
    """Continuous laid line on deck, rising into a loose return at the free end."""
    s.select("Hawser")
    steps, sides = 144, 7
    t = np.linspace(0, 1, steps + 1)
    a = tau * (4.56 * t - 0.018)
    r = 0.123 + 0.192 * t
    radius = 0.020
    x, y = r * np.cos(a), r * np.sin(a) * 0.929
    z = 0.02 + 0.078 * np.exp(-((t - 0.959) / 0.032) ** 2)
    p = np.stack((x, y, z), axis=1)
    tangent = np.gradient(p, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    radial = np.cross(tangent, [0, 0, 1])
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    up = np.cross(radial, tangent)
    points = []
    for i in range(steps + 1):
        for j in range(sides):
            angle = tau * j / sides
            diameter = radius * (1 + 0.061 * cos(3 * angle - i * 2.04))
            pos = p[i] + diameter * (cos(angle) * radial[i] + sin(angle) * up[i])
            points.append(tuple(pos))
    lo = min(pt[2] for pt in points)
    points = [(x, y, z - lo) for x, y, z in points]
    faces = [tuple(range(sides)), tuple(reversed(range(steps * sides, (steps + 1) * sides)))]
    for i in range(steps):
        for j in range(sides):
            a = i * sides + j
            b = i * sides + (j + 1) % sides
            faces.append((a, a + sides, b + sides, b))
    s.mesh("Rope", points, faces)


def barrel(s):
    keg(s, 0, 0, 0.802)
    s.select("Staves")
    for j in range(18):
        theta = tau * j / 18
        path = [(r * cos(theta), r * sin(theta), z)
                for z, r in ((0.007, 0.291), (0.277, 0.344), (0.526, 0.344), (0.798, 0.291))]
        for start, end in zip(path, path[1:]):
            s.rod("Pitch", start, end, 0.004, 4)
    for z in (0, 0.749):
        s.turned("Iron", 0, 0, [(z, 0.3 if z == 0 else 0.307), (z + 0.053, 0.307 if z == 0 else 0.3)], 18)
    s.turned("Cedar", 0, 0, [(0.8, 0.271), (0.809, 0.278)], 18)
    for x in (-0.19, -0.082, 0.021, 0.179):
        length = (0.27 ** 2 - x ** 2) ** 0.5
        s.box("Pitch", x, 0, 0.81, 0.004, 2 * length, 0.002)


def crate(s):
    a, b = 0.33, 0.27
    s.select("Box")
    for i in range(5):
        s.box("Fir" if i % 2 else "Plank", (i - 2) * 0.119, 0, 0.458, 0.114, 0.496, 0.046)
    for side in (-1, 1):
        for i in range(4):
            mat = "Plank" if i % 2 else "Cedar"
            z = 0.08 + i * 0.111
            s.box(mat, 0, side * (b - 0.041), z, 0.613, 0.033, 0.104)
            s.box(mat, side * (a - 0.036), 0, z, 0.043, 0.433, 0.104)
        s.bar("Pitch", (-0.263, 0.048), (0.263, 0.446), side * 0.251, 0.064, 0.038)
        for z in (0.031, 0.459):
            s.box("Pitch", side * 0.273, 0, z, 0.114, 0.539, 0.062)
            s.box("Fir", 0, side * 0.244, z, 0.436, 0.049, 0.062)
        for x in (-0.29, 0.29):
            s.box("Pitch", x, side * 0.232, 0.238, 0.078, 0.069, 0.467)
            for z in (0.075, 0.412):
                s.rod("Iron", (x, side * 0.264, z), (x, side * 0.27, z), 0.011, 7)
        s.box(s.plan.paint, side * 0.322, 0, 0.188, 0.012, 0.42, 0.105)
        s.box("Pitch", side * 0.324, 0, 0.393, 0.012, 0.137, 0.033)
