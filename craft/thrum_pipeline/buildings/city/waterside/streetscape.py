"""Retain the silhouette, colour and porch clearance. Seal internal spaces."""

from ....asset.atlas import compact
from ..compile import labels
from .finish import cut_uv
from .structure import construct


def streetscape(p, folder, output, maps):
    from ...master import populate, save
    s = construct(p, compact=True)
    folder.mkdir(parents=True, exist_ok=True)
    populate(s, maps)
    labels(s)
    save(folder, p.rise / p.a, compact=True, finish_uv=cut_uv)
    return compact(folder / "building.glb", output)
