"""Motion normal to visible contours between successive *observed* exposures."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .follow import merge
from .solve import D


def track(movie, src, estimate):
    """Match small patches using the pose as a search seed, checking the reverse trip."""
    flow, confidence = [], []
    options = dict(winSize=(17,17), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                   criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, .02))
    for image, next_image, points, seeds in zip(movie[:-1], movie[1:], src, estimate):
        a, b = [(v-.5).astype("f") for v in (points, seeds)]
        dest, ok, e = cv2.calcOpticalFlowPyrLK(image, next_image, a, b.copy(), **options)
        back, reverse, error = cv2.calcOpticalFlowPyrLK(next_image, image, dest, a.copy(), **options)
        bad = (ok[:,0] == 0) | (reverse[:,0] == 0)
        err = np.maximum(e[:,0], error[:,0])
        score = 1/(1+(np.linalg.norm(back-a, axis=1)/1.2)**2)/(1+(err/12.)**2)
        score[bad | ~np.isfinite(score)] = 0
        flow.append(np.where((score > 0)[:,None], dest-a, 0))
        confidence.append(score)
    return torch.as_tensor(np.asarray(flow), dtype=D), torch.as_tensor(np.asarray(confidence), dtype=D)


def intervals(rows, frames, step, r, a, b, weight):
    """One displacement per exposure pair. Never constrain a skipped tick.

    The normal equations are stored on three block diagonals. Index each
    diagonal by its earlier frame, even when the next picture is two ticks away.
    """
    if not ((step >= 1) & (step <= 2)).all() or not (frames[1:] > frames[:-1]).all():
        raise ValueError("Expected distinct one- or two-tick intervals")
    following = frames + step
    if not (following[1:] > following[:-1]).all():
        raise ValueError("Intervals must end on distinct exposures")
    wr = (r*weight)[..., None]
    for at, J in ((frames, a), (following, b)):
        rows.H0[at] += J.transpose(1,2) @ (J*weight[..., None])
        rows.g[at] += (J*wr).sum(1)
    for k, band in enumerate((rows.H1, rows.H2), 1):
        use = step == k
        band[frames[use]] += a[use].transpose(1,2) @ (b[use]*weight[use,:,None])
    rows.cost["flow"] = rows.cost.get("flow", 0.) + float((weight*r*r).sum())


class Contours:
    """Track only visible projected points. Motion along an outline is ambiguous."""
    def __init__(self, fit, cam, rgb, p, clock, count=106):
        when = np.flatnonzero(clock.seen)
        self.step = torch.as_tensor(np.diff(when))
        movie = [cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in rgb[clock.index[when]]]
        self.cam, self.m = cam, fit.m
        frame, a, b, t, at, way, deep = fit._rims(p, cam)
        keep = ~fit._behind(p, cam, frame, at, way, deep)
        # Exclude hair and any border where a match would require extrapolation.
        top = np.nan_to_num(fit.seen["pose"][:,11:13,1], nan=np.inf).min(1)
        keep &= (at[:,1].numpy() > top[frame.numpy()])
        w, h = fit.size
        keep &= ((at[:,0] > 10) & (at[:,0] < w-10) & (at[:,1] < h-10)).numpy()
        picks = np.zeros((len(when)-1, count), int)
        usable = np.zeros(picks.shape, bool)
        for i, no in enumerate(when[:-1]):
            k = np.flatnonzero(keep & (frame.numpy() == no))
            if not len(k):
                continue
            cell = (at[k].numpy()//8).astype(int)
            _, loc = np.unique(cell[:,0]*int(h)+cell[:,1], return_index=True)
            take = k[loc[np.linspace(0, len(loc)-1, min(count,len(loc)), dtype=int)]]
            picks[i,:len(take)] = take
            usable[i,:len(take)] = True
        if not usable.any():
            raise ValueError("No visible contour to track in this view")
        self.frames = torch.as_tensor(when[:-1])
        self.f = self.frames[:,None].expand(-1,count)
        aa, bb, u = a[picks], b[picks], t[picks][...,None]
        self.normal = way[picks]
        m = self.m
        self.x = m.v[aa]*(1-u) + m.v[bb]*u
        self.j, self.w = merge(m.j[aa],m.w[aa]*(1-u),m.j[bb],m.w[bb]*u)
        first, _ = self.project(p, 0)
        second, _ = self.project(p, 1)
        displacement, sure = track(movie, first.numpy(), second.numpy())
        self.measure = (displacement*self.normal).sum(-1)
        self.sure = sure * torch.as_tensor(usable, dtype=D)

    def project(self, p, offset):
        x, j, _ = self.m.rows(p, self.f+offset*self.step[:,None], self.x, self.j, self.w)
        q, dx, _ = self.cam.see(x, True)
        d = torch.einsum("fna,fnab->fnb", self.normal, dx)
        return q, torch.einsum("fnb,fnkb->fnk", d, j)

    def add(self, rows, p):
        a, d0 = self.project(p, 0)
        b, d1 = self.project(p, 1)
        r = ((b-a)*self.normal).sum(-1) - self.measure
        confidence = self.sure/(1+(r/2.)**2)**2
        intervals(rows, self.frames, self.step, r, -d0, d1, confidence)
        good = self.sure > .5
        return float(r[good].abs().median()) if good.any() else None

