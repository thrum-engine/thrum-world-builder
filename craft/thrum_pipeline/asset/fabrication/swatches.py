"""Batch constant PBR swatches without sacrificing surface properties."""

from __future__ import annotations

from collections import defaultdict
import math
import numpy as np

from .assembly import Assembly
from .materials import Finish


def batch_swatches(part: Assembly, *, edge: int = 8, minimum: int = 2) -> Assembly:
    """Replace groups of plain materials by constant UVs in a padded grid.

    Groups never mix single- and double-sided finishes. Cutouts, maps and bump
    detail retain their original texture coordinates. Swatch colours are sRGB,
    roughness and metalness linear. Emissive texels convert from linear to sRGB.
    This is an export pass. Authoring still has the independent materials.
    """
    if edge < 2 or edge > 64 or not isinstance(edge, int) or minimum < 2:
        raise ValueError("use an integer swatch edge in 2..64 and at least two samples")
    result = Assembly(part.name)
    groups = defaultdict(list)
    for m, mesh in part.batches():
        if (
            m.opacity < 1
            or m.mask is not None
            or any((m.diffuse, m.normal, m.orm, m.emission))
        ):
            result.mesh(m, *mesh)
        else:
            groups[m.two_sided].append((m, mesh))
    for two_sided, collection in groups.items():
        if len(collection) < minimum:
            for m, mesh in collection:
                result.mesh(m, *mesh)
            continue
        side = math.ceil(math.sqrt(len(collection)))
        cells = np.zeros((side, side, 9), dtype=np.uint8)

        def srgb(rgb):
            q = np.asarray(rgb)
            return np.rint(
                np.where(q <= 0.0031308, 12.92 * q, 1.055 * q ** (1 / 2.4) - 0.055)
                * 255
            )

        for i, (m, _) in enumerate(collection):
            cells[i // side, i % side] = [
                *m.rgb,
                255,
                round(m.roughness * 255),
                round(m.metal * 255),
                *srgb(m.glow),
            ]
        tile = np.repeat(np.repeat(cells, edge, axis=0), edge, axis=1)
        emission = tile[:, :, 6:9]
        lit = bool(emission.any())
        mat = Finish(
            part.name + (" / Two sides" if two_sided else " / Swatches"),
            diffuse=tile[:, :, :3],
            roughness=1.0,
            metal=1.0,
            orm=tile[:, :, 3:6],
            glow=(1.0,) * 3 if lit else (0.0,) * 3,
            emission=emission if lit else None,
            two_sided=two_sided,
        )
        for i, (_, (v, n, _, f)) in enumerate(collection):
            uv = (np.array([i % side, i // side]) + 0.5) / side
            result.mesh(mat, v, n, np.broadcast_to(uv, (len(v), 2)), f)
    return result
