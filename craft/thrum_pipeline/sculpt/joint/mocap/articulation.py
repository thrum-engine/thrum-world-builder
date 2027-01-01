"""Fit finger articulation in the measured wrist frame.

The four body markers and skeleton determine wrist position. A hand crop
has a common translation error across its 21 landmarks. Eliminate that
translation before fitting any individual digit. Use image space in every
camera so a side view that confuses the palm and the back of the hand
cannot reverse the hand's depth. Retain the full rig's anatomical limits,
tendon coupling, collision terms and shared exposure clock.
"""
from __future__ import annotations

import numpy as np
import torch

from .rig import FINGERS, SIDES
from .solve import D, Rows


def columns(m, visible: list[bool]) -> torch.Tensor:
    """Pronation, wrist swing and digits. Pronation preserves the wrist centre."""
    chosen = []
    for side, ok in zip(SIDES, visible, strict=True):
        if not ok:
            continue
        chosen.append(m.slot[side+"ForeArm turn"])
        chosen.extend(m.slot[f"{side}Hand {axis}"] for axis in "xyz")
        chosen.extend(m.slot[f"{side}{finger} {angle}"] for finger in FINGERS
                      for angle in ("bend 1", "bend 2", "bend 3", "spread"))
    return torch.tensor(chosen, dtype=torch.long)


def centred(predicted, jacobian, observed, pixels_per_m):
    """IRLS rows with one unknown 2-D translation per hand and exposure.

    The weighted mean is the exact least-squares solution for this nuisance
    translation. Remove it from both the residual and its derivatives.
    The wrist association and robust pixel scales are those of the hand
    detector in the full body solve, here projected at each wrist's depth.
    """
    s = pixels_per_m[..., None]
    valid = torch.isfinite(observed).all(-1)
    target = torch.where(valid[..., None], observed, 0.)
    delta = predicted-target[..., :2]
    near = torch.exp(-.5*(delta[..., 0, :].norm(dim=-1, keepdim=True)/(.030*s)).square())
    weight = torch.where(valid, target[..., 2].clamp(0, 1)*near, 0.)

    def shares(w):
        return w/w.sum(-1, keepdim=True).clamp_min(1.e-20)

    # The first centre includes the outliers. Re-estimate after rejecting
    # their leverage so an occluded fingertip cannot bias the whole hand.
    k = weight
    for _ in range(2):
        offset = delta-(delta*shares(k)[..., None]).sum(-2, keepdim=True)
        k = weight/(1+(offset.norm(dim=-1)/(.014*s)).square())
    k = k/(.005*s).square()
    share = shares(k)
    residual = delta-(delta*share[..., None]).sum(-2, keepdim=True)
    derivative = jacobian-(jacobian*share[..., None, None]).sum(-3, keepdim=True)
    return residual, derivative, k


def refine(fit, now, cameras, scans, seen, log=print):
    """Condition the final hand solve on the measured arm, never the reverse."""
    m, frames = fit.m, len(now.th)
    data = torch.as_tensor(np.stack([s.seen["hand"] for s in scans]), dtype=D)
    data[:, ~np.asarray(seen, dtype=bool)] = torch.nan
    usable = torch.isfinite(data).all(-1) & (data[..., 2] > 0)
    # A hand needs a wrist for association and two further landmarks.
    valid = usable[..., 0] & (usable.sum(-1) >= 3)
    data[~valid] = torch.nan
    select = columns(m, valid.any(0).any(0).tolist())
    if not len(select):
        return
    idx = fit.hand_bone.flatten()
    frame = torch.arange(frames)[:, None].expand(-1, len(idx))
    points = m.pivot[idx][None].expand(frames, -1, -1)
    bone = idx[None, :, None].expand(frames, -1, 1)
    one = torch.ones_like(bone, dtype=D)
    previous = None
    for iteration in range(24):
        pose = m.pose(now.th, now.grow)
        # Reuse the physical constraints on the same degrees of freedom.
        full = Rows(frames, m.size, 0)
        fit._habits(full, now, 1.)
        fit.fingers.rows(full, m, pose, .0008)
        fit.apart.rows(full, pose, 0, .5, .006)
        full.smooth("motion", now.th, fit.stiff)
        rows = Rows(frames, len(select), 0)
        rows.H0, rows.H1, rows.H2 = (h[:, select][:, :, select] for h in (full.H0, full.H1, full.H2))
        rows.g = full.g[:, select]
        x, j, _ = m.rows(pose, frame, points, bone, one)
        j = j[:, :, select]
        for cam, h in zip(cameras, data, strict=True):
            uv, dx, _ = cam.see(x, True)
            jac = torch.einsum("fnab,fnkb->fnak", dx, j).reshape(frames, 2, 21, 2, -1)
            depth = ((x[:, [0, 21]]-cam.at)*cam.f).sum(-1)
            if not (depth > 0).all():
                raise ValueError("A hand lies behind a recording camera")
            r, a, k = centred(uv.reshape(frames, 2, 21, 2), jac, h, cam.long/depth)
            rows.add("hand", r.reshape(frames, -1), a.reshape(frames, -1, len(select)),
                     k[..., None].expand_as(r).reshape(frames, -1))
        dx, _ = rows.solve(.3/fit.wide[select].clamp(max=1.)**2 + 1.e-6, torch.zeros(0, dtype=D))
        if not torch.isfinite(dx).all():
            raise ValueError("Non-finite finger fit")
        largest = float(torch.rad2deg(dx.abs().max()))
        # A fingertip contact can switch the active constraint at each
        # iteration. Bisect an opposing step, keeping its shape in time.
        step = min(1., 25/max(largest, .001))
        if previous is not None and (previous*dx).sum() < 0:
            step *= .5
        now.th[:, select] += step*dx
        previous = dx
        if largest < .35:
            break
    else:
        raise ValueError(f"Unsettled finger fit after {iteration+1} iterations ({largest:.2f} degrees)")
    log(f"[plates] hand fit on {int(valid.sum())} visible hands across {len(cameras)} cameras, "
        f"{iteration+1} iterations, last step {largest:.2f} degrees")
