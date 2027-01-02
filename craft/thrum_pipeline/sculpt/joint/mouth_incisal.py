"""Fit the projected cutting edges of the rigid crowns to visible film pixels.

Each ray ends on an actual mesh segment. The segment may change after
an update. Within one linearisation its two endpoint derivatives give the
normal motion exactly. Translation of a row in one exposure is unobserved
here. Placement in the skull and the jaw angle are measured separately.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mouth_anatomy import ALL, NAMES
from .mouth_edges import LOWER, UPPER, opened, rotated


def silhouette(x, y, edges, samples):
    """Outermost intersection in +y at each ascending sample abscissa.

    A vertical or degenerate edge has no horizontal support. Use half-open
    intervals so two facets meeting on a sampled column do not vote twice.
    """
    u, v = edges
    reverse = x[v] < x[u]
    a, b = np.where(reverse, v, u), np.where(reverse, u, v)
    left, right = np.searchsorted(samples, x[a]), np.searchsorted(samples, x[b])
    seen = (right > left) & (x[b] - x[a] > 1.e-7)
    a, b, left, right = (q[seen] for q in (a, b, left, right))
    count = right - left
    start = np.cumsum(count) - count
    ray = np.arange(count.sum()) + np.repeat(left - start, count)
    a, b = np.repeat(a, count), np.repeat(b, count)
    t = (samples[ray] - x[a]) / (x[b] - x[a])
    height = y[a] + (y[b] - y[a]) * t
    peak = np.full(len(samples), -np.inf)
    np.maximum.at(peak, ray, height)
    first = np.full(len(samples), len(ray), dtype=int)
    np.minimum.at(first, ray, np.where(height == peak[ray], np.arange(len(ray)), len(ray)))
    keep = np.flatnonzero(first < len(ray))
    winners = first[keep]
    a, b = a[winners], b[winners]
    slope = (y[b] - y[a]) / (x[b] - x[a])
    return keep, peak[keep], a, b, t[winners], slope


def remove_shift(system, residual, shift, weight):
    """Eliminate per-exposure vertical and lateral offsets by weighted projection.

    The lateral offset is unobservable on a straight edge. The least-norm
    solve handles that case without tying the whole arch to an image pixel.
    """
    w = np.sqrt(weight)
    basis = shift * w[:, None]
    rhs = np.column_stack((system, residual)) * w[:, None]
    fit = np.linalg.lstsq(basis, rhs, rcond=1.e-6)[0]
    projected = rhs - basis @ fit
    return projected[:, :-1], projected[:, -1]


@dataclass
class View:
    tooth: np.ndarray
    first: np.ndarray
    second: np.ndarray
    fraction: np.ndarray
    axis: np.ndarray
    offset: np.ndarray
    error: np.ndarray
    weight: np.ndarray

    def add(self, jacobian, count, hessian, gradient):
        active, local = np.unique(self.tooth, return_inverse=True)
        size = len(NAMES)
        columns = (active[:, None]*size + np.arange(size)).ravel()
        t = self.fraction[:, None, None]
        interp = (1.-t)*jacobian[self.first] + t*jacobian[self.second]
        response = np.einsum("ni,nij->nj", self.axis, interp)
        matrix = np.zeros((len(response), len(columns)))
        matrix[np.arange(len(response))[:, None], local[:, None]*size+np.arange(size)] = response
        # Neighbouring columns and successive frames share a boundary.
        # Cap their total influence per crown, once for each independent take.
        weight = self.weight * np.minimum(1., 6./count[self.tooth])
        A, b = remove_shift(matrix, self.error, self.offset, weight)
        hessian[np.ix_(columns, columns)] += A.T @ A
        gradient[columns] += A.T @ b


class Arch:
    def __init__(self, teeth, lower):
        self.lower = lower
        self.sign = -1. if lower else 1.
        labels = LOWER if lower else UPPER
        q = teeth.quads[np.isin(teeth.number, labels) & ~teeth.under]
        edges = np.stack((q.ravel(), np.roll(q, 1, 1).ravel()), 1)
        self.edges = np.unique(np.sort(edges, 1), axis=0).T
        self.owner = np.full(teeth.count, -1, dtype=int)
        for k in labels:
            self.owner[teeth.slice(k)] = ALL.index(k)
        # One stable point on each central cutting line, independent of
        # how many other vertices currently lie near its highest point.
        pair = (41, 31) if lower else (11, 21)
        self.centres = [teeth.slice(k).stop - teeth.crowns[k].front//2 - 1 for k in pair]

    def read(self, points, centre, right, down, sample, pixel):
        if sample is None:
            return None
        x, y = sample
        if len(x) < 9:
            return None
        q = points - centre
        i, predicted, a, b, frac, slope = silhouette(
            q @ right, self.sign * (q @ down), self.edges, x
        )
        residual = y[i] - self.sign*predicted
        slope *= self.sign
        middle = (np.abs(x[i]) < 3.5) & (np.abs(slope) < .5) & np.isfinite(residual)
        if middle.sum() < 5:
            return None
        residual -= np.median(residual[middle])
        keep = (np.abs(slope) < 3.) & (np.abs(residual) < 2.4)
        if keep.sum() < 9:
            return None
        residual, slope, a, b, frac = (v[keep] for v in (residual, slope, a, b, frac))
        length = np.hypot(slope, 1.)
        error = residual / length
        offset = np.column_stack((np.ones(len(slope)), -slope)) / length[:, None]
        axis = offset @ np.stack((down, right))
        # One pixel of support and a shared boundary uncertainty. Compute
        # outlier weights on the *normal* distance after removing placement.
        sigma = np.hypot(pixel / np.sqrt(12.), .10)
        miss = error
        for _ in range(3):
            weight = 1. / (sigma**2 + (miss/3.)**2)
            _, miss = remove_shift(np.empty((len(error), 0)), error, offset, weight)
            miss = miss / np.sqrt(weight)
        return View(self.owner[a], a, b, frac, axis, offset, error, weight)

    def exposures(self, points, evidence, top, bottom):
        """Keep a crown only where three distinct exposures support its edge."""
        for take in evidence.takes:
            take = list({edge.index: edge for edge in take}.values())
            if len(take) < 3:
                continue
            down, right = (np.stack([getattr(e, key) for e in take]) for key in ("down", "right"))
            if self.lower:
                angle, valid = opened(down, np.array([e.gap for e in take]), evidence.pivot, top, bottom)
                down, right = rotated(down, angle), rotated(right, angle)
                centre = bottom
            else:
                valid = np.array([e.top is not None for e in take])
                centre = top
            views = []
            for i in np.flatnonzero(valid):
                e = take[i]
                sample = (e.columns, e.heights) if self.lower else e.top
                view = self.read(points, centre, right[i], down[i], sample, 1./e.px)
                if view is not None:
                    views.append(view)
            if len(views) < 3:
                continue
            frames = np.bincount(np.concatenate([np.unique(v.tooth) for v in views]), minlength=len(ALL))
            count = np.bincount(np.concatenate([v.tooth for v in views]), minlength=len(ALL)).astype(float)
            count[frames < 3] = np.inf
            yield views, count

    def add(self, points, jacobian, evidence, top, bottom, hessian, gradient):
        for views, count in self.exposures(points, evidence, top, bottom):
            for view in views:
                view.add(jacobian, count, hessian, gradient)


class Contours:
    def __init__(self, teeth):
        self.upper, self.lower = Arch(teeth, False), Arch(teeth, True)

    def supported(self, points, evidence):
        """Do not unfreeze a hidden tooth using a neighbouring tooth's observations."""
        top, bottom = (points[a.centres].mean(0) for a in (self.upper, self.lower))
        valid = set()
        for arch in (self.upper, self.lower):
            for _, count in arch.exposures(points, evidence, top, bottom):
                valid.update(ALL[i] for i in np.flatnonzero(np.isfinite(count)))
        return valid

    def add(self, points, jacobian, evidence, hessian, gradient):
        top, bottom = (points[a.centres].mean(0) for a in (self.upper, self.lower))
        for arch in (self.upper, self.lower):
            arch.add(points, jacobian, evidence, top, bottom, hessian, gradient)


class Refinement:
    """Update overlapped crowns with the other teeth and cameras locked."""

    def __init__(self, contours, points, active, coatings):
        self.contours = contours
        self.margins = {name: (p, active) for name, p in coatings.items() if p is not None}
        self.columns = np.flatnonzero(np.repeat([k in active for k in ALL], len(NAMES)))
        self.fixed = []
        for arch, pair in ((self.contours.upper, (11, 21)), (self.contours.lower, (41, 31))):
            if any(k in active for k in pair):
                self.fixed.append((pair, arch.centres, points[arch.centres].mean(0)))

    def step(self, hessian, gradient, points, jacobian):
        """A shape measurement cannot independently reseat the whole bite."""
        indices = self.columns
        result = np.zeros_like(gradient)
        a = hessian[np.ix_(indices, indices)]
        b = gradient[indices]
        if self.fixed:
            # The central edge is the origin of each measured row.
            # Enforce its position within the same linear system.
            c = np.zeros((3*len(self.fixed), len(ALL), len(NAMES)))
            residual = []
            for j, (pair, ids, anchor) in enumerate(self.fixed):
                for k, i in zip(pair, ids, strict=True):
                    c[3*j:3*j+3, ALL.index(k)] = .5*jacobian[i]
                residual.append(anchor-points[ids].mean(0))
            c = c.reshape(len(c), -1)[:, indices]
            a = np.block([[a, c.T], [c, np.zeros((len(c), len(c)))]])
            b = np.r_[b, np.concatenate(residual)]
        result[indices] = np.linalg.solve(a, b)[:len(indices)]
        return result


def refinement(teeth, points, pictures, evidence):
    """Match only crowns hidden by the other row in most closed views."""
    from .mouth_margin import obscured
    from .mouth_teeth import enamel, paint

    closed = [s for s in pictures if s.together]
    if not closed or not any(len(t) >= 3 for t in evidence.takes):
        return None
    blocked, coatings = [], {}
    for s in closed:
        uv, depth = s.see(s.placed(points, teeth.lower))
        ids = paint(uv, depth, teeth.quads, *s.img.shape[:2])
        labels = np.r_[np.where(teeth.under, 0, teeth.number), -1][ids]
        scale = s.camera()[2] / depth[teeth.slice(11)].mean()
        blocked.append(obscured(teeth, uv, labels, s.clear, scale))
        inside = s.clear > .25*scale
        coatings[s.name] = enamel(s.img, (labels > 0) & inside, (labels <= 0) & inside,
                                  max(1, round(.7*scale)))
    missing = {k for k in ALL if 2*sum(k in frame for frame in blocked) > len(closed)}
    if not missing:
        return None
    contours = Contours(teeth)
    active = missing & contours.supported(points, evidence)
    return Refinement(contours, points, active, coatings) if active else None
