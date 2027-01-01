"""An angle from the profile when the whole face is too small to resolve.

In profile the pose detector may place an occluded ear well forward of its
centre. Use the *change* in the image bearing of the nose from the ears. A
shorter line or a common translation should not read as a different nod.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .solve import D


def on_slate(rest, posed, points):
    """Rigid coordinates from the head and the two eye pivots of the first frame."""
    def basis(p):
        across, forward = p[1] - p[2], (p[1] + p[2]) / 2 - p[0]
        normal = np.cross(across, forward)
        if (not np.isfinite(p).all() or np.linalg.norm(normal) <= 1.e-10):
            raise ValueError("Degenerate head calibration on the first frame")
        x, z = across / np.linalg.norm(across), normal / np.linalg.norm(normal)
        return np.stack((x, np.cross(z, x), z))
    return posed[0] + (points - rest[0]) @ basis(rest).T @ basis(posed)


def direction(points):
    return points[..., 0, :] - (points[..., 1, :] + points[..., 2, :]) / 2


@dataclass
class Bearing:
    angle: torch.Tensor
    variance: torch.Tensor
    valid: torch.Tensor
    length: float
    outline: tuple[torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def fit(cls, first, observations, confidence, length):
        """Calibrate once. Exclude foreshortened views and missing detections."""
        initial = direction(first)
        delta = direction(observations)
        width = np.linalg.norm(delta, axis=-1)
        sure = np.where(np.isfinite(confidence), confidence, 0).min(axis=1).clip(0, 1)
        # Within 45 degrees of a profile, the projected length is at least
        # as large as the depth component of the baseline.
        if (not np.isfinite(initial).all() or not np.isfinite(delta[0]).all()
                or length <= 0 or np.linalg.norm(initial) < length / np.sqrt(2)
                or width[0] <= 2 or sure[0] <= 0 or initial @ delta[0] <= 0):
            return None
        angle = np.arctan2(delta[:, 1], delta[:, 0])
        angle += np.arctan2(initial[1], initial[0]) - angle[0]
        good = np.isfinite(angle) & (width > 2)
        clean = np.nan_to_num(angle)
        # An exposure has at least one pixel of landmark uncertainty.
        # Estimate additional noise from the second difference of the
        # measured direction. An interval crossing a missing mark is unused.
        ok = good & (sure > 0)
        valid = ok[2:] & ok[1:-1] & ok[:-2]
        accel = np.diff(np.unwrap(clean), 2)[valid]
        noise = np.median(np.abs(accel)) / (.67449 * np.sqrt(6)) if len(accel) else 0.
        # One nose minus the mean of two ears has variance 1 + .5.
        var = np.maximum(1.5 / np.maximum(np.where(good, width, 1.), 1.)**2, noise**2)
        T = lambda x: torch.as_tensor(x, dtype=D)
        return cls(T(clean), T(var), T(good * sure), float(length))

    def register(self, frames, index, first, points, log):
        """Use the facial outline on a true side plate, where the ears overlap."""
        if np.linalg.norm(first[1]-first[2]) >= .5*self.length:
            return
        from .silhouette import measure
        turn, error = measure(frames, index, points, self.valid.numpy() > .5)
        ok = np.isfinite(error)
        if ok.any():
            d = direction(first)
            angle = turn+np.arctan2(d[1], d[0])
            self.outline = torch.as_tensor(angle,dtype=D), torch.as_tensor(error**2,dtype=D)
            log(f"[plates] {ok.sum()}/{len(turn)} clear facial outlines, median error "
                f"{np.degrees(np.median(error[ok])):.2f} degrees")

    def rows(self, uv, jac):
        """Angle and its derivative with respect to the current joint angles."""
        v = direction(uv)
        slope = jac[:, 0] - (jac[:, 1] + jac[:, 2]) / 2
        norm2 = (v * v).sum(1)
        perp = torch.stack((-v[:, 1], v[:, 0]), dim=1)
        J = torch.einsum("fi,fik->fk", perp, slope) / norm2.clamp(min=1)[:, None]
        measured = torch.atan2(v[:, 1], v[:, 0])
        def residual(angle):
            d = measured - angle
            return torch.atan2(torch.sin(d), torch.cos(d))

        r = residual(self.angle)
        # Shrink this constraint continuously as the projected axis
        # turns towards the lens. One observation per view per exposure.
        w = self.valid * (norm2 / self.length**2).clamp(max=1.) / (self.variance + (r/3.)**2)
        if self.outline is not None:
            angle, variance = self.outline
            # As the subject turns out of profile, the apparent distance
            # between the ears increases. Go back to landmark directions.
            width = (uv[:,1] - uv[:,2]).square().sum(1)
            use = (1-4*width/self.length**2).clamp(min=0.)*torch.isfinite(variance)
            e = residual(angle)
            # Pseudo-Huber for a directly observed contour. Use either
            # estimate or a mixture, never count a head twice.
            edge = self.valid / variance / torch.sqrt(1+(e/3.)**2/variance)
            combined = (1-use)*w + use*edge
            r = torch.where(combined>0, ((1-use)*w*r+use*edge*e)/combined.clamp(min=1e-12), r)
            w = combined
        return r[:, None], J[:, None, :], w[:, None]
