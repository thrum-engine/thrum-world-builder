"""Editable nozzle, feed manifold and flanged joints for industrial props and vehicles.

The hot end points down local +Z. The annular inner fan is recessed and can take
an emissive finish distinct from the machined outside. The exit radius is one
metre before placing the part with Assembly.join.
"""

from dataclasses import dataclass
from math import cos, sin, tau

import numpy as np

from .assembly import Assembly
from .materials import Finish


@dataclass(frozen=True)
class Metals:
    barrel: Finish
    edge: Finish
    ceramic: Finish
    pipe: Finish
    hot: Finish


def collar(part, finish, z, radius, width, thickness, sides=32):
    """A closed retaining ring with a worn chamfer on both edges."""
    a, b = z - width / 2, z + width / 2
    r = radius + thickness
    bevel = min(width * 0.3, thickness * 0.5)
    part.revolve(
        finish,
        (0, 0, 0),
        [
            (a, radius),
            (a, r - bevel),
            (a + bevel, r),
            (b - bevel, r),
            (b, r - bevel),
            (b, radius),
            (a, radius),
        ],
        sides=sides,
        repeat=(3, 0.24),
    )


def nozzle(metals: Metals, leaves=20, detail=1):
    """An overlapping variable exhaust and the cooled throat behind the iris."""
    if leaves < 6 or leaves > 64 or detail not in (0, 1, 2):
        raise ValueError("use 6 to 64 nozzle leaves and detail 0 to 2")
    m = metals
    part = Assembly("Vector nozzle")
    sides = leaves * 2
    throat = [
        (0.0, 0.84),
        (0.25, 0.82),
        (0.5, 0.67),
        (0.7, 0.62),
        (0.96, 0.68),
        (1.3, 0.8),
        (1.38, 0.86),
    ]
    part.revolve(m.ceramic, (0, 0, 0), throat, sides=sides)
    part.revolve(
        m.ceramic,
        (0, 0, 0),
        [
            (1.37, 0.86),
            (1.36, 0.808),
            (1.1, 0.69),
            (0.85, 0.58),
            (0.58, 0.54),
            (0.55, 0),
        ],
        sides=sides,
    )
    collar(part, m.edge, 0.13, 0.816, 0.14, 0.085, sides)
    collar(part, m.barrel, 0.38, 0.751, 0.16, 0.075, sides)
    collar(part, m.pipe, 0.52, 0.657, 0.09, 0.06, sides)
    collar(part, m.edge, 1.335, 0.826, 0.068, 0.048, sides)
    for r, z in ((0.53, 0.6), (0.58, 0.8), (0.625, 0.98)):
        part.revolve(m.hot, (0, 0, 0), [(z, r), (z - 0.045, r - 0.019)], sides=sides)
    part.revolve(m.hot, (0, 0, 0), [(0.605, 0.5), (0.61, 0)], sides=sides)
    for i in range(leaves):
        a = i * tau / leaves
        b = a + tau / leaves
        outer = m.barrel if i % 3 else m.edge
        z = 1.42 + 0.038 * (i % 2)
        part.revolve(
            outer,
            (0, 0, 0),
            [
                (0.47, 0.77),
                (0.66, 0.72),
                (0.81, 0.737),
                (1.33, 0.91),
                (z, 0.9),
                (z, 0.865),
            ],
            arc=(a + 0.009, b - 0.009),
            sides=3,
        )
        if detail > 0:
            part.revolve(
                m.ceramic,
                (0, 0, 0),
                [(0.58, 0.744), (0.67, 0.732), (0.81, 0.748), (1.31, 0.916)],
                arc=(a - 0.018, a + 0.018),
                sides=2,
            )
            mid = (a + b) / 2
            x, y = cos(mid), sin(mid)
            part.bar(
                m.edge,
                (0.98 * x, 0.98 * y, 0.07),
                (0.755 * x, 0.755 * y, 0.72),
                0.036,
                6,
            )
            part.bar(
                m.ceramic,
                (0.98 * x, 0.98 * y, 0.07),
                (0.87 * x, 0.87 * y, 0.37),
                0.068,
                8,
            )
            part.bar(
                m.edge, (0.95 * x, 0.95 * y, 0.19), (0.95 * x, 0.95 * y, 0.25), 0.079, 8
            )
        if detail == 2:
            for q in (0.95, 1.08, 1.245):
                r = 0.75 + 0.33 * (q - 0.81)
                part.bar(
                    m.edge,
                    (x * r, y * r, q),
                    (x * (r + 0.01), y * (r + 0.01), q),
                    0.021,
                    6,
                )
    return part


def manifold(metals: Metals, ports=8, detail=1):
    """Reinforced pump housing with paired feed and return hoses."""
    if ports < 3 or ports > 24 or detail not in (0, 1, 2):
        raise ValueError("use 3 to 24 ports and detail 0 to 2")
    m = metals
    part = Assembly("Manifold")
    part.revolve(
        m.barrel,
        (0, 0, 0),
        [
            (-1.28, 1.03),
            (-1.0, 0.99),
            (-0.79, 0.84),
            (-0.34, 0.84),
            (-0.16, 0.97),
            (0.0, 0.98),
        ],
        sides=32,
    )
    for k in range(13):
        collar(
            part, m.ceramic if k % 3 else m.edge, -0.83 + k * 0.039, 0.83, 0.029, 0.061
        )
    for z, r in ((-1.08, 1.0), (-0.24, 0.93), (-0.12, 0.98), (-0.04, 0.99)):
        collar(part, m.edge, z, r, 0.052, 0.063)
    for i in range(ports):
        angle = tau * i / ports

        def at(z, r=1.0, twist=0.0, a=angle):
            return np.array([cos(a + twist) * r, sin(a + twist) * r, z])

        part.hose(
            m.pipe if i % 3 else m.edge,
            [
                at(-1.2),
                at(-1.12, 1.095),
                at(-1.0, 1.16),
                at(-0.87, 1.19, 0.025),
                at(-0.54, 1.14, 0.146),
                at(-0.31, 1.02, 0.16),
                at(-0.22, 0.91, 0.16),
            ],
            0.057,
            9,
        )
        part.bar(m.barrel, at(-0.96, 1.052, -0.13), at(-0.18, 1.052, -0.13), 0.096, 10)
        if detail:
            for z in (-0.87, -0.795, -0.42, -0.28):
                part.bar(
                    m.edge, at(z, 1.052, -0.13), at(z + 0.04, 1.052, -0.13), 0.112, 10
                )
            part.hose(
                m.ceramic,
                [
                    at(-1.02, 1.03, -0.12),
                    at(-0.87, 1.13, -0.17),
                    at(-0.8, 1.18, -0.22),
                    at(-0.46, 1.24, -0.21),
                    at(-0.24, 1.17, -0.21),
                    at(-0.17, 0.97, -0.21),
                ],
                0.027,
                7,
            )
        if detail == 2:
            part.bar(m.pipe, at(-0.71, 1.11, -0.13), at(-0.71, 1.22, -0.13), 0.069, 8)
    return part
