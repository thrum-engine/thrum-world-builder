"""Recover the cheek folds made by a speaking mouth.

The cameras are separate observations. A track in a frame is attached
to moving material before taking ratios to its own neutral exposures.
Subtract the changing light on the already solved lip surface. Use the
remaining local contrast to solve for normal displacement, subject to
the lip membrane's boundary, stretching and bending constraints.

Only the part of a fold in shadow after recomputing the normals reaches
the expression shadow channel. Neither camera colours nor the light of
the recording are applied to the live face.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import film, filmed
from .mouth_registration import smooth
from .speech import lip_capture, lip_prior


def unit(v):
    return v / np.maximum(1.e-10, np.linalg.norm(v, axis=-1, keepdims=True))


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def relative(field):
    return field - np.median(field[filmed.REST], axis=0)


def kernel(points, area, sigma):
    """Gaussian neighbourhood in mm, integrated by surface area."""
    tree = cKDTree(points)
    table = tree.sparse_distance_matrix(tree, 2.65*sigma, output_type="coo_matrix")
    table.data = np.exp(-.5*(table.data/sigma)**2)*area[table.col]
    matrix = table.tocsr()
    return diags(1./np.maximum(matrix @ np.ones(len(area)), 1.e-10)) @ matrix


def local(table, field, weight):
    total = (table @ weight.T).T
    return field - (table @ (field*weight).T).T / np.maximum(total, 1.e-6)


def support(patch, pigment):
    """Skin beyond the material border, excluding lip, chin and nose."""
    x = patch.p[:, 0]
    seam = patch.seam
    down = np.interp(x, seam[:, 0], seam[:, 1]) - patch.p[:, 1]
    margins = np.stack([np.interp(x, seam[:, 0], row) for row in pigment])
    outside = np.where(patch.lower, down - margins[1], -down - margins[0])
    distance = np.maximum(outside, np.maximum(seam[0, 0]-x, x-seam[-1, 0]))
    weight = patch.coverage * smooth(.2, 2.4, distance) * smooth(.36, .88, abs(patch.x))
    weight *= smooth(-22., -16., patch.p[:, 1]) * smooth(17., 11., patch.p[:, 1])
    ids = np.flatnonzero(patch.ext & (patch.coverage > .015) & (distance > 0) & (patch.z > -8.))
    return ids, weight[ids]


def samples(images, xy, scales, *, sigma=.60):
    """Resolve the same area per sample even on different-sized masters."""
    values = np.empty((*xy.shape[:2], 3))
    for k, (frame, at, scale) in enumerate(zip(images, xy, scales, strict=True)):
        image = cv2.GaussianBlur(frame.astype(np.float32), (0, 0), sigma*scale)
        values[k] = cv2.remap(image, np.float32(at[None]), None, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)[0]
    return values


def lighting(light, features, weight):
    """Robust fit of the response to facing, elevation and local convexity.

    The columns describe scene log radiance per unit cosine and per mm.
    A weak diffuse prior keeps the fit determined on a nearly still face.
    """
    reliable = weight > .06
    if not reliable.any():
        return None
    y, x, support = light[reliable], features[reliable], weight[reliable]
    prior = np.array([.65, .42, .18])
    w = support
    for _ in range(5):
        reg = np.diag(np.maximum(1., np.sum(w)*np.array([.0008, .0006, .002])))
        beta = np.linalg.solve(x.T @ (x*w[:, None]) + reg, x.T @ (w*y) + reg @ prior)
        error = y - x @ beta
        sigma = 1.4826 * np.median(np.abs(error))
        w = support / (1. + (error/max(.01, 2.*sigma))**2)
    return beta.clip(.06, 1.3)


@dataclass
class View:
    direction: np.ndarray
    weight: np.ndarray
    light: np.ndarray
    response: np.ndarray
    target: np.ndarray


def read_view(frame, directions, visible, normal, crown, nearby):
    """Discard grazing angles and crossings onto a different material."""
    facing = dot(normal, directions[:, None])
    w = visible*smooth(.25, .7, facing)*smooth(.25, .7, facing[0])
    red = frame[..., 2]
    w *= smooth(65., 145., red)*smooth(65., 145., red[0])
    colour = np.log((red+1.)/(frame[..., 1]+1.))
    w /= 1. + (relative(colour)/.12)**4
    rgb = film.scene(film.linear(frame.clip(1., 250.)))
    y = relative(np.log(rgb) @ np.array([.18, .34, .48]))
    # A head turn alone must not count as a fold. Compare both surfaces
    # under the very same direction for each exposure.
    change = relative(normal)
    features = np.stack([dot(change, directions[:, None]), change[..., 1], relative(crown)], axis=2)
    beta = lighting(y, features, w)
    if beta is None:
        return None
    target = local(nearby, y - features @ beta, w)
    return View(directions, w, y, beta, target)


def controls(patch, ids, confidence):
    """Compact displacement basis clamped to zero on the boundary."""
    fixed = patch.p[ids]
    keep = np.flatnonzero(confidence > .02)
    _, knots = np.unique(np.rint(fixed[keep]/2.15), axis=0, return_index=True)
    distances = cdist(fixed, fixed[keep[knots]], "sqeuclidean")
    active = np.zeros(len(patch.p), bool)
    active[ids[confidence > .001]] = True
    edge = cKDTree(patch.p[~active]).query(fixed)[0]
    taper = smooth(0., 3.2, edge)
    basis = np.exp(-.5*distances/1.70**2) * taper[:, None]
    return basis, taper


def estimate(patch, ids, views, medium, nearby):
    """Linearised shape from shading with a common surface for both views."""
    confidence = np.maximum.reduce([view.weight.max(0) for view in views])
    basis, taper = controls(patch, ids, confidence)
    area = patch.mass[ids]
    convexity = basis - medium @ basis
    # Change of normal with height is minus the surface gradient.
    gradient = patch.gradient.tocsr()[:, ids] @ basis
    average = (patch.average @ gradient.reshape(len(patch.tri), -1))[ids]
    tangent = -average.reshape(len(ids), 3, -1).transpose(0, 2, 1)
    count = basis.shape[1]
    lhs = np.zeros((count, count))
    rhs = np.zeros((count, len(views[0].weight)))
    for view in views:
        beta = view.response
        direction = beta[0]*np.median(view.direction, axis=0) + np.array([0., beta[1], 0.])
        # A single factorisation per performance. Missing material at an
        # exposure does not contribute its measured residual to the fit.
        ref = np.maximum(np.median(view.weight, axis=0), .30*view.weight.max(0))
        design = tangent @ direction + beta[2]*convexity
        design = local(nearby, design.T, ref[None]).T
        target = .55*np.tanh(view.target/.55)
        target *= np.minimum(1., view.weight/np.maximum(ref, .01))
        lhs += design.T @ (design*(ref*area)[:, None])
        rhs += design.T @ (target*(ref*area)).T
    # Penalise displacement, ill-conditioned basis combinations, and
    # especially strain across small or thin triangles at the corner.
    lhs += .00095*basis.T @ (area[:, None]*basis) + .003*np.eye(count)
    penalty = patch.penalty.tocsr()[ids, :][:, ids]
    lhs += .011*basis.T @ (penalty @ basis)
    height = (basis @ solve(lhs, rhs, assume_a="pos")).T
    return relative(gaussian_filter1d(height, .72, axis=0, mode="nearest")), taper


def occlusion(views, normal, crown, nearby, taper):
    """Residual light lost in a new valley, after accounting for its tilt."""
    change = relative(normal)
    numerator, denominator = 0., 0.
    for view in views:
        front, up, _ = view.response
        expected = dot(change, view.direction[:, None])*front + change[..., 1]*up
        numerator += local(nearby, view.light-expected, view.weight)*view.weight
        denominator += view.weight
    value = gaussian_filter1d(numerator, .66, axis=0)
    value /= np.maximum(gaussian_filter1d(denominator, .66, axis=0), .09)
    return np.clip(-relative(value), 0., .65)*smooth(.12, -.14, relative(crown))*taper


def recover(patch, pigment, left, measured, panels, poses, free, settled, settle):
    """Fit on the tooth-constrained pose. Reapply contact to the free pose."""
    shade = np.zeros(settled.shape[:2])
    ids, confidence = support(patch, pigment)
    if not len(ids):
        return settled, shade
    fixed, area = patch.p[ids], patch.mass[ids]
    fine, medium, nearby = (kernel(fixed, area, s) for s in (1.3, 2.4, 5.))

    def observe(motion):
        normals = np.stack([unit(fine @ lip_prior.normals(patch.p+row, patch.faces)[ids])
                            for row in motion])
        xyz = fixed + motion[:, ids]
        crown = dot(xyz - np.stack([medium @ p for p in xyz]), normals)
        return normals, crown

    normal, crown = observe(settled)
    confidence *= smooth(.35, .8, normal[0, :, 2])
    px = measured.pixels_per_mm
    views = []
    for k, (images, offset) in enumerate(panels):
        visible = confidence
        if k:
            visible = confidence * smooth(.5, .8, patch.x[ids]*(1 if left else -1))
            shift = (measured.film_contact-measured.actor_contact)*px[0]
            offset = offset - [0., shift]
        camera = poses[:, k]
        xyz = patch.center + fixed + settled[:, ids]
        at = lip_capture.project(camera, xyz) - offset
        size = np.array(images[0].shape[1::-1])
        valid = np.all((at >= 0.) & (at < size-1), axis=-1)
        valid &= valid[filmed.REST].all(axis=0)
        view = read_view(samples(images, at, px), unit(-camera[:, 2, :3]),
                         visible*valid, normal, crown, nearby)
        if view is not None:
            views.append(view)
    if not views or not any(np.any(v.target) for v in views):
        return settled, shade
    height, taper = estimate(patch, ids, views, medium, nearby)
    unconstrained = free.copy()
    unconstrained[:, ids] += normal*height[..., None]
    moved = settle(np.stack([patch.constrain(row) for row in unconstrained]))
    shade[:, ids] = occlusion(views, *observe(moved), nearby, taper)
    return moved, shade
