"""Follow measured sections while preserving the joints of an independently made skin."""

from __future__ import annotations

import numpy as np


def conform(
    guide,
    measured,
    *,
    reach,
    confidence=1.0,
    lock=False,
    tension=0.07,
    fair=0.16,
    prior=0.025,
):
    """Fit a curve or small quad patch, one scalar coordinate per vertex.

    The artist supplies the topology and a guide. The measurements can come from
    a Gauge, an open mesh, or physical stations. NaNs, occluded rays further than
    reach from the guide, and zero-confidence samples have no data weight.
    A first and second difference prior on the *offset*, in grid coordinates,
    carries smooth form into missing regions without smoothing out the guide.
    A locked seam keeps its exact coordinate. Fit separate patches at creases.
    """
    base = np.array(guide, dtype=float)
    if base.ndim not in (1, 2) or not base.size or not np.isfinite(base).all():
        raise ValueError("use a non-empty finite curve or grid")
    if base.size > 2048:
        raise ValueError("split a dense surface into smaller control patches")
    if (
        not np.isfinite([reach, tension, fair, prior]).all()
        or reach <= 0
        or min(tension, fair) < 0
        or prior <= 0
    ):
        raise ValueError("use positive reach and prior and non-negative smoothing")
    data = np.broadcast_to(np.asarray(measured, dtype=float), base.shape)
    weight = np.broadcast_to(np.asarray(confidence, dtype=float), base.shape)
    if not np.isfinite(weight).all() or np.any((weight < 0) | (weight > 1)):
        raise ValueError("confidence must be between zero and one")
    move = ~np.broadcast_to(np.asarray(lock, dtype=bool), base.shape).ravel()
    delta = data - base
    hit = np.isfinite(data) & (np.abs(delta) <= reach)
    weight = np.where(hit, weight, 0.0).ravel()
    target = weight * np.where(hit, delta, 0.0).ravel()
    if not np.any(move) or not np.any(target[move]):
        return base.copy()
    # Sparse stencils, dense solve on the free controls only. Restrict after
    # adding the stencil so locked neighbours also influence free controls.
    system = np.diag(weight + prior)
    ids = np.arange(base.size).reshape(base.shape)
    for axis in range(base.ndim):
        rows = np.moveaxis(ids, axis, 0)
        for coeff, values in ((tension, (-1.0, 1.0)), (fair, (1.0, -2.0, 1.0))):
            count = len(rows) - len(values) + 1
            if count < 1 or coeff == 0:
                continue
            for i, a in enumerate(values):
                for j, b in enumerate(values):
                    system[rows[i : i + count], rows[j : j + count]] += coeff * a * b
    offsets = np.zeros(base.size)
    offsets[move] = np.linalg.solve(system[move][:, move], target[move])
    return base + np.clip(offsets.reshape(base.shape), -reach, reach)


def relief_scores(reference, model, *, pitch, band, span=3):
    """How much of two registered depth maps agrees in relief, not just outline?

    Depth agreement counts misses on either side as disagreements. Surface
    direction uses a centred stencil in both maps. Skip holes and depth jumps
    rather than letting an opening appear to be a near-vertical panel.
    """
    a = np.asarray(reference, float)
    b = np.asarray(model, float)
    if a.ndim != 2 or b.shape != a.shape or not a.size:
        raise ValueError("use equal, nonempty depth fields")
    if (
        not isinstance(span, int)
        or span < 1
        or not np.isfinite([pitch, band]).all()
        or min(pitch, band) <= 0
    ):
        raise ValueError("use positive spacing, depth band and integer stencil radius")
    hit = np.isfinite(a) & np.isfinite(b)
    area = int((np.isfinite(a) | np.isfinite(b)).sum())
    d = np.abs(a[hit] - b[hit])
    ok = int((d <= band).sum())
    result = dict(
        area=area,
        shared=int(hit.sum()),
        within=ok,
        coverage=ok / area if area else None,
        p75=float(np.percentile(d, 75)) if len(d) else None,
    )
    if min(a.shape) <= 2 * span:
        return dict(**result, samples=0, tilt=None)

    def normals(table):
        h = table[span:-span, span:-span]
        y = table[2 * span :, span:-span]
        y0 = table[: -2 * span, span:-span]
        x = table[span:-span, 2 * span :]
        x0 = table[span:-span, : -2 * span]
        scale = 2 * pitch * span
        with np.errstate(invalid="ignore"):
            v = np.stack([x - x0, y - y0, np.full(h.shape, scale)], -1)
            use = (
                np.maximum.reduce([np.abs(l - h) for l in [x, x0, y, y0]]) < 1.6 * scale
            )
            return v / np.linalg.norm(v, axis=-1, keepdims=True), use

    na, ca = normals(a)
    nb, cb = normals(b)
    cos = np.sum(na[ca & cb] * nb[ca & cb], axis=1)
    angle = np.rad2deg(np.arccos(np.clip(cos, -1, 1)))
    return dict(
        **result, samples=len(angle), tilt=float(np.mean(angle)) if len(angle) else None
    )


def bend(part, direction, offset, *, step=1.0e-4):
    """Wrap a planar assembly around a crowned panel, keeping its relief.

    `offset` takes the Nx3 positions projected onto the plane through the
    origin perpendicular to direction. Return N signed displacements along
    that unit direction. Fittings can be authored with their back at zero.
    The displacement is shared by all layers. Supply enough edge segments
    to follow the desired curve. Topology, winding, finishes and UVs stay
    unchanged. Returns a new Assembly, leaving the flat source reusable.
    """
    from .assembly import Assembly, unit

    d = np.asarray(direction, dtype=float)
    if d.shape != (3,) or not np.isfinite(d).all() or np.linalg.norm(d) < 1.0e-10:
        raise ValueError("use a non-zero, finite direction")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("use a positive normal difference step")
    d = unit(d)

    def depth(p):
        q = p - (p @ d)[:, None] * d
        z = np.broadcast_to(np.asarray(offset(q), dtype=float), (len(p),))
        if not np.isfinite(z).all():
            raise ValueError("missing displacement on the footprint")
        return z

    result = Assembly(part.name)
    for material, (p, n, uv, f) in part.batches():
        q = p.astype(float)
        # J = I + d (grad h)^T. The projected footprint makes d orthogonal
        # to grad h, so det J=1 and this inverse transpose is exact.
        g = np.column_stack(
            [(depth(q + t) - depth(q - t)) / (2.0 * step) for t in np.eye(3) * step]
        )
        g -= (g @ d)[:, None] * d
        result.mesh(
            material,
            q + depth(q)[:, None] * d,
            unit(n - (n @ d)[:, None] * g),
            uv.copy(),
            f.copy(),
        )
    return result
