"""Transfer the recorded Google head motion through a shared lip chart.

The exposure cameras and the parametric face supply a prediction in actor
millimetres. Validate its visible motion against both images before fitting
the denser surface of the exported character.
"""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix, eye, vstack
from scipy.sparse.linalg import splu

from ..mouth_registration import smooth
from . import aperture, lip_flow

# Fractions across a mouth of nominal width 48 mm. The rolls meet at
# +/- one half-span. Throat and cheek samples can lie outside that range.
WIDTH = 21
MIDDLE = WIDTH//2
RADIUS = 6
LEVELS = np.array([0., 3., 6., 9., 12., 16., 22.])
HEIGHT = len(LEVELS)


def basis(x, y):
    """Bilinear interpolation on two sheets up to the material seam."""
    u = np.clip(RADIUS*x+MIDDLE, 0., WIDTH-1.)
    i = np.minimum(u.astype(int), WIDTH-2)
    t = u-i
    v = np.interp(np.abs(y), LEVELS, np.arange(HEIGHT))
    j = np.minimum(v.astype(int), HEIGHT-2)
    s = v-j
    sign = (y > 0).astype(int)
    a = np.repeat(np.arange(len(x)), 4)
    h = (sign*HEIGHT+j)*WIDTH+i
    ids = h[:, None] + [0, 1, WIDTH, WIDTH+1]
    weight = np.column_stack(((1.-t)*(1.-s), t*(1.-s), (1.-t)*s, t*s))
    return csr_matrix((weight.ravel(), (a, ids.ravel())), (len(x), 2*HEIGHT*WIDTH))


def regularization():
    """Penalise roughness and join the two branches past the corners."""
    size = 2*HEIGHT*WIDTH
    grid = np.arange(size).reshape(2, HEIGHT, WIDTH)
    penalties = []

    def add(idx, coeff):
        k = idx.reshape(-1, len(coeff))
        a = np.repeat(np.arange(len(k)), len(coeff))
        penalties.append(csr_matrix((np.tile(coeff, len(k)), (a, k.ravel())), (len(k), size)))

    x, y = grid[:, :, :-2], grid[:, :-2, :]
    add(np.stack((x, x+1, x+2), -1), [.7, -1.4, .7])
    add(np.stack((y, y+WIDTH, y+2*WIDTH), -1), [.72, -1.44, .72])
    x, y = grid[:, :, :-1], grid[:, :-1, :]
    add(np.stack((x, x+1), -1), [.16, -.16])
    add(np.stack((y, y+WIDTH), -1), [.16, -.16])
    side = np.abs(np.arange(WIDTH)-MIDDLE)
    add(grid[:, 0, side >= RADIUS].T, [8., -8.])
    both = grid[:, 1, side > RADIUS].T
    add(np.column_stack((both[:, 0], both[:, 0]-WIDTH, both[:, 1])), [.78, -1.56, .78])
    return vstack(penalties).tocsr()


def normals(p, triangles):
    result = np.zeros_like(p)
    a, b, c = triangles.T
    normal = np.cross(p[b]-p[a], p[c]-p[a])
    for v in triangles.T:
        np.add.at(result, v, normal)
    return result/np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1.e-9)


@lru_cache(maxsize=1)
def _external():
    from ..face_reader import HEAD
    from ..model import Skin

    skin = Skin()
    head, body = skin.adapter.compute_head_correspondence()
    mapping = np.full(skin.adapter.num_vertices, -1)
    mapping[skin.index] = np.arange(len(skin.index))
    reached = mapping[body]
    valid = np.flatnonzero(reached >= 0)
    selected = head[valid[~skin.cavity[reached[valid]]]]
    with np.load(HEAD, allow_pickle=True) as data:
        template = data["template_vertex_positions"]
        normal = normals(template, data["triangles"].astype(int))
        return (template[selected], data["vertex_identity_basis"][:, selected],
                data["expression_basis"][:, selected], normal[selected])


def _material(track, alignment, rest):
    template, identity, shapes, normal = _external()
    neutral = np.median(track["psi"][rest], axis=0)

    def at_rest(base, beta, expression):
        return base + np.tensordot(track["beta"], beta, 1) + np.tensordot(neutral, expression, 1)

    start = at_rest(template, identity, shapes)
    seam = at_rest(*aperture.rim()).mean(0)
    middle = seam[aperture.CENTRE]
    scale = alignment["actorScale"]*1000.
    axes = np.asarray(alignment["headToActor"])
    xyz = (start-middle) @ axes.T*scale
    edge = (seam-middle) @ axes.T*scale
    x, y, z = xyz.T
    gap = np.interp(x, edge[:, 0], edge[:, 1])-y
    half = .5*(edge[-1, 0]-edge[0, 0])
    if half <= 0. or not np.all(np.diff(edge[:, 0]) >= 0.):
        raise ValueError("Invalid projected lip width")
    chosen = np.flatnonzero((np.abs(x) < half*1.72) & (gap > -25.) & (gap < 30.)
                            & (z > -26.) & (z < 13.))
    # One sample per 1.5 mm cell prevents dense template areas dominating.
    _, ids = np.unique(np.rint(xyz[chosen]/1.5).astype(int), axis=0, return_index=True)
    s = chosen[ids]
    p = start[s]
    moving = p + np.tensordot(track["psi"]-neutral, shapes[:, s], 1)
    u = (x[s]-.5*(edge[0, 0]+edge[-1, 0]))/half
    return u, gap[s]*24./half, normal[s], np.broadcast_to(p, moving.shape), moving


def _projection(track, points, view):
    head = np.einsum("tij,tnj->tni", track["turn"], points) + track["place"][:, None]
    camera = head @ track["cameras"][view].T + track["offsets"][view]
    if np.any(camera[:, :, 2] <= 0):
        raise ValueError("Lip material crossed an exposure camera")
    uv = np.asarray(track["size"])[::-1]/2 + float(track["focal"])*camera[:, :, :2]/camera[:, :, 2:]
    return uv, camera


def _derivative(track, axes, scale, camera, view, pixels_per_mm):
    rotation = track["cameras"][view] @ track["turn"]
    directions = rotation @ axes.T
    depth = camera[:, :, 2:]
    focal = float(track["focal"])/scale
    den = (focal/depth/pixels_per_mm[:, None, None])[:, :, :, None]
    return (directions[:, None, :2] -
            (camera[:, :, :2]/depth)[:, :, :, None]*directions[:, None, 2:]) * den


def grid(track, alignment, panels, pixels_per_mm, rest):
    """Use both projection derivatives to fit the 3-D displacement."""
    x, y, normal, fixed, moving = _material(track, alignment, rest)
    axes = np.asarray(alignment["headToActor"])
    scale = alignment["actorScale"]*1000.
    native = (moving-fixed) @ axes.T*scale
    lhs = np.zeros((*native.shape, 3))
    rhs = np.zeros_like(native)
    for k, (images, offset) in enumerate(panels):
        still, _ = _projection(track, fixed, k)
        prior, camera = _projection(track, moving, k)
        relative, confidence = lip_flow.displacements(
            images, still-offset, prior-offset, pixels_per_mm, rest
        )
        error = relative - (prior-still)/pixels_per_mm[:, None, None]
        rotation = track["cameras"][k] @ track["turn"][0]
        facing = -normal @ rotation[2]
        confidence *= np.clip((facing-.04)/.5, 0., 1.)
        if k:
            near = np.sign(-(rotation @ axes.T)[2, 0])
            confidence *= np.clip((x*near+.1)*4., 0., 1.)
        confidence /= 1. + (error**2).sum(2)/5.
        jac = _derivative(track, axes, scale, camera, k, pixels_per_mm)
        weighted = jac * confidence[:, :, None, None]
        if k:
            weighted[:, :, 1, :] *= .25
        rhs += np.einsum("tnij,tni->tnj", weighted, error)
        lhs += np.einsum("tnij,tnik->tnjk", weighted, jac)
    correction = np.linalg.solve(lhs + np.eye(3)*.10, rhs[..., None])[..., 0]
    target = native + correction
    interp = basis(x, y)
    penalty = regularization()
    w = np.clip(normal[:, 2]+.4, .18, 1.)
    w *= np.clip((1.85-np.abs(x))/.18, .01, 1.) * np.clip((26.-np.abs(y))*.25, .01, 1.)
    weighted = interp.multiply(w[:, None])
    system = interp.T @ weighted + penalty.T @ penalty + 1.e-6*eye(interp.shape[1])
    factor = splu(system.tocsc())
    motion = np.stack([factor.solve(weighted.T @ sample) for sample in target])
    motion = gaussian_filter1d(motion, .46, axis=0, mode="nearest")
    motion -= np.median(motion[rest], axis=0)
    if not np.isfinite(motion).all():
        raise ValueError("Invalid film surface prediction")
    return motion


def initial(patch, rows, motion):
    """Seed skin motion from the chart and the two edges of the aperture."""
    interp = basis(patch.x, patch.y)
    n = len(rows)
    field = (interp @ motion.transpose(1, 0, 2).reshape(interp.shape[1], -1))
    field = field.reshape(len(patch.p), n, 3).transpose(1, 0, 2)
    weight = ((1.-smooth(.25, 5.5, np.abs(patch.y))) * smooth(1.3, 1., np.abs(patch.x)))
    ratio = np.clip(patch.x, -1., 1.)
    for sample, row in zip(field, rows, strict=True):
        down, right = row[1:4], row[76:79]
        dx = row[105] + np.abs(ratio)*np.where(ratio < 0, row[107], row[108])
        x = patch.p @ right + dx - row[105]
        span = np.linspace(row[102], row[103], aperture.COUNT)
        gap = np.interp(x, span, row[10:43])
        height = np.interp(x, span, row[109:142])
        v = height + np.where(patch.lower, .5, -.5)*gap
        inv = np.linalg.inv(np.array([right[:2], down[:2]]))
        error = np.column_stack((dx-sample @ right, v-sample @ down))
        sample[:, :2] += weight[:, None]*(error @ inv.T)
    return field
