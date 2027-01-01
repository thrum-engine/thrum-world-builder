"""Curved, weighted lofts with a shared cloth, plumage or hardware atlas."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from ..export.skinned import Part, Rig, Surface, normals, unit


@dataclass(frozen=True)
class Swatch:
    color: str
    kind: str = "plain"
    rough: float = .73
    metal: float = 0


def rgb(code):
    return np.array(tuple(bytes.fromhex(code)), dtype=float)


def _texture(swatch, n, seed):
    """Tonal variation in fibre space. No light direction in base colour."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(n, n))
    x, y = (np.arange(n) + .5) / n, (np.arange(n)[:, None] + .5) / n
    mottle = gaussian_filter(noise, 4.0)
    width = np.abs(x - .5)
    gain = 1 + .022 * noise + .26 * mottle
    if swatch.kind == "feather":
        # Separate vanes on either side of the lighter rachis.
        strand = y - .21 * np.power(width * 2, 1.18) * (1.25 - .45 * y)
        gain += .038 * np.sin(strand * 470 + mottle * 3)
        gain += .16 * np.exp(-((width / .011) ** 2))
        gain += .12 * (y - .6) - .16 * np.power(width * 2, 3)
    elif swatch.kind == "wool":
        gain += .08 * np.sin(x * 176 + np.cos(y * 135))
        gain += .055 * np.sin(y * 110 + np.cos(x * 176))
    elif swatch.kind == "hair":
        gain += .15 * np.sin(x * 180 + np.cos(y * 5)) + .07 * np.sin(x * 320 + y * 4)
    elif swatch.kind == "canvas":
        gain += .032 * np.sin(x * 295) + .035 * np.sin(y * 345) + .42 * mottle
    elif swatch.kind == "scale":
        gain += .065 * np.cos(y * 151 + 1.3 * np.sin(x * 10)) + .05 * noise
    elif swatch.kind == "smooth":
        gain = 1 + .014 * noise
    elif swatch.kind != "plain":
        raise ValueError(f"Unknown swatch finish {swatch.kind}")
    col = np.clip(gain[..., None] * rgb(swatch.color), 0, 255).astype("uint8")
    orm = np.empty_like(col)
    orm[:, :, 0] = 255
    orm[:, :, 1] = np.clip(swatch.rough * 255 + noise * 3, 0, 255)
    orm[:, :, 2] = int(255 * swatch.metal)
    return col, orm


class Forms:
    """Collect multiple continuous surfaces into one material batch."""

    def __init__(self, rig: Rig, name: str, swatches: dict[str, Swatch]):
        self.rig = rig
        self.name = name
        self.blocks = []
        self.swatches = swatches
        self.side = 1 << (len(swatches) - 1).bit_length() // 2
        if self.side ** 2 < len(swatches):
            self.side *= 2

    def surface(self):
        n = 128
        col = np.zeros((n * self.side, n * self.side, 3), "uint8")
        orm = np.zeros_like(col)
        for i, swatch in enumerate(self.swatches.values()):
            x, y = n * (i % self.side), n * (i // self.side)
            c, o = _texture(swatch, n, 9871 + i)
            col[y:y+n, x:x+n] = c
            orm[y:y+n, x:x+n] = o
        return Surface(self.name, col, 1, orm=orm, two_sided=True)

    def mesh(self, name=None):
        v, f, uv, w, n = zip(*self.blocks)
        offsets = np.cumsum([0] + [len(block) for block in v[:-1]])
        faces = np.vstack([face + start for face, start in zip(f, offsets)])
        return Part(name or self.name, self.name, np.vstack(v), faces,
                    np.vstack(uv), np.vstack(w), np.vstack(n))

    def grid(self, color, points, joint, *, flip=False, seamless=False):
        rows, cols, _ = points.shape
        a = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).reshape(-1)
        f = np.concatenate([np.c_[a, a + 1, a + cols + 1], np.c_[a, a + cols + 1, a + cols]])
        v = points.reshape(-1, 3)
        if flip:
            f = f[:, ::-1]
        if isinstance(joint, str):
            w = self.rig.rigid(joint, len(v))
        else:
            w = np.repeat(joint, cols, axis=0) if len(joint) == rows else joint
        idx = list(self.swatches).index(color)
        uv = np.stack(np.meshgrid(np.linspace(.07, .93, cols), np.linspace(.07, .93, rows)), -1)
        uv = (uv.reshape(-1, 2) + (idx % self.side, idx // self.side)) / self.side
        n = normals(v, f)
        if seamless:
            ring = n.reshape(rows, cols, 3)
            ring[:, 0] = ring[:, -1] = unit(ring[:, 0] + ring[:, -1])
        self.blocks.append((v, f, uv, w, n))

    def loft(self, color, spine, width, joint, depth=None, *, sides=12, across=(1., 0., 0.),
             axis=None):
        """Anatomical profiles in the plane normal to a guide curve."""
        line = np.asarray(spine, dtype=float)
        # A turned hem can double back over its axis. Preserve ring order
        # across the fold by specifying the cylinder's fixed direction.
        tangent = unit(np.gradient(line, axis=0) if axis is None else np.broadcast_to(axis, line.shape))
        ahead = unit(np.cross(across, tangent))
        right = unit(np.cross(tangent, ahead))
        if np.min(np.linalg.norm(ahead, axis=1)) < .99:
            raise ValueError(f"{color} has a singular loft frame")
        theta = np.linspace(0, 2 * np.pi, sides + 1)[None, :, None]
        w = np.asarray(width).reshape(-1, 1, 1)
        h = w if depth is None else np.asarray(depth).reshape(-1, 1, 1)
        ring = line[:, None, :] + np.sin(theta) * w * right[:, None, :]
        ring += np.cos(theta) * h * ahead[:, None, :]
        self.grid(color, ring, joint, seamless=True)

    def oval(self, color, center, radii, joint, *, sides=14, rows=9, tilt=0):
        """A nearly closed ellipsoid, tilted around the horizontal axis."""
        theta = np.linspace(0, np.pi * 2, sides + 1)[None]
        lat = np.linspace(-1.57, 1.57, rows)[:, None]
        x = np.cos(lat) * np.sin(theta) * radii[0]
        y = np.sin(lat) * np.ones_like(x) * radii[1]
        z = np.cos(lat) * np.cos(theta) * radii[2]
        c, s = np.cos(tilt), np.sin(tilt)
        points = np.stack([x, c * y - s * z, c * z + s * y], axis=-1)
        self.grid(color, points + center, joint, seamless=True)


def smooth(t):
    x = np.clip(t, 0, 1)
    return x * x * (3 - 2 * x)
