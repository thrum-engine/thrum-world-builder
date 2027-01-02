"""Recover the roll of a moving lip from the two registered cameras.

The frontal aperture says where the edges are. It cannot say which way
the surfaces between them are facing. The side view constrains their
envelope but sees only one silhouette. Use changes in diffuse light on
the *same material* as a further observation of those slopes. The
portrait lamp is fixed in the recording. No recorded colours, highlights
or exposure-dependent changes of albedo go into the animation.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix

from . import film, filmed, mouth_motion
from .mouth_folds import dot, kernel, relative, samples, unit
from .mouth_registration import smooth
from .speech import lip_capture, lip_prior


def irradiance(room, n):
    """Log diffuse irradiance and its tangent derivative on unit normals."""
    # Red and green carry most of the diffuse response of the vermilion.
    channels = [.44, .42, .14]
    sky = room.weights * (room.map @ channels)
    key = room.direct @ channels
    d = room.dome
    # Degree 0, 1 and 2 expansion of max(0, dot(light, normal)).
    mean = sky.sum() * .25
    linear = (sky @ d) * .5
    quadratic = (15./32.) * (d.T @ (d*sky[:, None]) - np.eye(3)*sky.sum()/3.)
    u = n @ quadratic
    cosine = n @ room.direction
    width = np.hypot(cosine, max(room.width, 1.e-6))
    diffuse = mean + n @ linear + dot(u, n) + key*.5*(cosine + width)
    grad = linear + 2*u + (key*.5*(1. + cosine/width))[..., None]*room.direction
    value = np.maximum(.05, diffuse)
    grad *= ((diffuse > .05) / value)[..., None]
    return np.log(value), grad - dot(grad, n)[..., None]*n


def chart(patch, pigment):
    x = patch.p[:, 0]
    seam = patch.seam
    height = patch.p[:, 1] - np.interp(x, seam[:, 0], seam[:, 1])
    margin = np.where(patch.lower, *[np.interp(x, seam[:, 0], row) for row in pigment[::-1]])
    return np.where(patch.lower, -height, height), margin


def controls(patch, height, margin):
    """Separate smooth depth fields across the two rolls, in material mm."""
    gate = smooth(1.17, .92, abs(patch.x)) * smooth(margin+7., margin+2., height)
    gate *= np.where(patch.ext, smooth(-6., -1., patch.z), smooth(-4., 0., patch.z))
    u = patch.x[:, None] * 5. - np.arange(-5, 6)
    v = (height[:, None] - np.arange(-2, 20, 3.8)) / 3.8
    field = np.exp(-.5*u[:, :, None]**2 - v[:, None, :]**2) * gate[:, None, None]
    base = field.reshape(len(patch.p), -1)
    q = np.column_stack([base * (patch.lower[:, None] == i) for i in (0, 1)])
    return q[:, q.max(axis=0) > .1]


def derivative(patch, ids, q):
    """Derivative of a normal measurement for shifts along a given ray.

    A triangle has oriented area cross(b-a, c-a). Differentiating it
    before summing at each vertex accounts for oblique, uneven triangles.
    """
    tri = patch.faces[np.any(np.isin(patch.faces, ids), axis=1)]
    a, b, c = tri.T
    size = len(tri)
    spread = csr_matrix((np.ones(size*3), (tri.ravel(), np.repeat(np.arange(size), 3))),
                        shape=(len(patch.p), size))[ids]
    db, dc = q[b]-q[a], q[c]-q[a]

    def rows(points, ray, direction):
        ba, ca = points[b]-points[a], points[c]-points[a]
        normal = spread @ np.cross(ba, ca)
        length = np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.e-8)
        n = normal / length
        grad = (direction - dot(direction, n)[:, None]*n) / length
        # The differential of the summed area is ray cross
        # sum((db-da)*(c-a) - (dc-da)*(b-a)).
        tangent = np.cross(grad, ray)
        return sum(tangent[:, k, None] * (spread @ (ca[:, k, None]*db - ba[:, k, None]*dc))
                   for k in range(3))

    return rows


def observe(patch, height, margin, settled, pixels, camera, panel):
    """Compare radiance at corresponding points away from the contact."""
    ids = np.flatnonzero(patch.ext & (patch.z > -5.) & (abs(patch.x) < 1.17)
                         & (abs(patch.y) < 21.))
    if not len(ids):
        return None
    h, r = height[ids], margin[ids]
    images, offset = panel
    xy = lip_capture.project(camera, patch.p[ids]+patch.center+settled[:, ids]) - offset
    valid = np.all((xy >= 0.) & (xy < np.array(images[0].shape[1::-1])-1), axis=-1)
    valid &= valid[filmed.REST].all(axis=0)
    bgr = samples(images, xy, pixels, sigma=.38)
    light = np.log(film.scene(film.linear(bgr.clip(1., 250.)))) @ [.14, .42, .44]
    chroma = np.log((bgr[:, :, 2]+1)/(bgr[:, :, 1]+1))
    # Downweight the border, wet line, grazing views, shadows and points
    # that appear to have changed material (teeth, tongue or specular).
    kernel_mm = kernel(patch.p[ids], patch.mass[ids], 1.1)
    n = np.stack([unit(kernel_mm @ lip_prior.normals(patch.p+row, patch.faces)[ids])
                  for row in settled])
    facing = dot(n, unit(-camera[:, 2, :3])[:, None])
    w = patch.mass[ids] * smooth(1., .72, abs(patch.x[ids])) * smooth(1.1, 2.4, h)
    w *= smooth(r+1., r-.8, h)
    weight = w * smooth(.16, .60, facing) * smooth(.16, .65, np.median(facing[filmed.REST], 0))
    weight *= smooth(85., 135., bgr[:, :, 2]) * smooth(85., 135., np.median(bgr[filmed.REST, :, 2], 0))
    weight *= valid / (1. + (relative(chroma)/.13)**4)
    seen = weight.max(0) > .0001
    if not np.any(seen):
        return None
    return ids[seen], n[:, seen], relative(light[:, seen]), weight[:, seen]


def fit(patch, pigment, room, measured, panel, camera, track, settled):
    """Refine the visible depth along the frontal rays before final contact."""
    height, margin = chart(patch, pigment)
    evidence = observe(patch, height, margin, settled, measured.pixels_per_mm, camera, panel)
    if evidence is None:
        return np.zeros_like(settled)
    ids, normals, light, weight = evidence
    predicted, grad = irradiance(room, normals)
    target = .28 * np.tanh((light - relative(predicted))/.28)
    q = controls(patch, height, margin)
    jacobian = derivative(patch, ids, q)
    rim = (patch.rim_map @ q).reshape(2, -1, q.shape[1])
    seal = rim[0] - rim[1]
    prior = .0022 * q.T @ (patch.mass[:, None] * q) + .014 * q.T @ (patch.penalty @ q)
    prior += .001 * np.eye(len(prior))
    coeff, rays = [], []
    for i, (row, pose) in enumerate(zip(track, settled, strict=True)):
        exposure = mouth_motion.Exposure(row)
        ray = exposure.inverse[:, 2]
        front = jacobian(patch.p+pose, ray, grad[i])
        h = front.T @ (front * weight[i, :, None]) + prior
        b = front.T @ (target[i] * weight[i])
        edge, gap, scale, trust = mouth_motion.profile(patch, measured, i, exposure, pose)
        side = (edge @ q) * scale[:, None]
        h += .55 * side.T @ (trust[:, None] * side)
        b += .55 * side.T @ (trust * .9 * np.tanh(gap/.9))
        h += .32 * seal.T @ (smooth(1.25, 0., exposure.gap)[:, None] * seal)
        coeff.append(solve(h, b, assume_a="pos"))
        rays.append(ray)
    # Filter only this extra depth observation. Preserve the exposure of
    # a one-frame consonant and the original neutral registration.
    displacement = relative(gaussian_filter1d(np.stack(coeff), .94, axis=0, mode="nearest")) @ q.T
    return displacement[..., None] * np.stack(rays)[:, None]
