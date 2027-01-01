"""Calibrate the fixed master portrait cameras against the actor's skull.

All geometry is in the exported head's rest frame. Distances passed to
the surface solver are millimetres. Lens mounting uses the skull observations selected by the face model.
A tracked blink or moving mouth cannot shift the comparison framing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Mount:
    rotation: np.ndarray
    shift: np.ndarray
    size: tuple[int, int]
    focal: float
    error: float

    @property
    def matrix(self) -> np.ndarray:
        """Map [x_mm, y_mm, z_mm, 1] to homogeneous panel pixels."""
        h, w = self.size
        camera = np.array([[self.focal, 0., w / 2], [0., self.focal, h / 2], [0., 0., 1.]])
        return camera @ np.column_stack((self.rotation * .001, self.shift))


@dataclass(frozen=True)
class Skull:
    """Shared origin and change of basis between the fitted head and the actor."""
    fixed: np.ndarray
    motion: np.ndarray
    scale: float
    axes: np.ndarray
    centre: np.ndarray
    anchor: np.ndarray


def skull(data, body, slots, head, first):
    from ..filmed import similar

    identity = head.mean + np.tensordot(data["beta"], head.shape, 1)
    neutral = identity + np.tensordot(np.median(data["psi"][first], axis=0), head.face, 1)
    fixed = head.rigid[slots] & (head.eye[slots] < 0)
    motion = np.linalg.norm(head.face[:, slots], axis=(0, 2))
    if fixed.sum() < 6:
        raise ValueError("Too few skull points for a camera fit")
    if (not np.isfinite(body[fixed]).all() or not np.isfinite(neutral[slots]).all()
            or np.linalg.matrix_rank(np.diff(neutral[slots][fixed], axis=0)) < 2):
        raise ValueError("Degenerate skull registration")
    scale, axes, delta = similar(neutral[slots], body, fixed / np.maximum(motion, 1.e-6)**2)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate skull registration")
    centre = body[fixed].mean(axis=0)
    anchor = axes.T @ (centre - delta) / scale
    return Skull(fixed, motion, float(scale), axes, centre, anchor)


def refine(body, centre, initial, ray, pixels, deviations, size, focal, *, minimum=8, tolerance=2.):
    """Correct an initial camera in SO(3), rejecting underdetermined registrations."""
    if (np.shape(initial) != (3, 3) or not np.allclose(initial @ initial.T, np.eye(3), atol=1e-6)
            or np.linalg.det(initial) <= 0 or np.shape(ray) != (3,) or not np.isfinite(ray).all()
            or np.shape(size) != (2,) or not np.all(np.asarray(size) > 0) or not 0 < tolerance < np.inf):
        raise ValueError("Invalid input camera")
    ok = np.isfinite(pixels).all(1) & np.isfinite(deviations) & (deviations > 0)
    if ok.sum() < minimum or not np.isfinite(focal) or focal <= 0 or ray[2] <= 0:
        raise ValueError("Too few visible skull points or invalid camera")
    skull = body[ok] - centre
    if not np.isfinite(skull).all() or np.linalg.matrix_rank(skull - skull.mean(0)) < 2:
        raise ValueError("Degenerate camera anchors")
    expected = pixels[ok] - np.array(size)[::-1] / 2
    weights = 1 / np.maximum(deviations[ok], np.median(deviations[ok]))
    weights /= weights.mean()

    def camera(v):
        return Rotation.from_rotvec(v[:3]).as_matrix() @ initial, ray + v[3:]

    def offsets(v):
        R, p = camera(v)
        q = skull @ R.T + p
        return q[:, :2] * (focal / np.maximum(q[:, 2:], 1.e-6)) - expected

    def residual(v):
        return (offsets(v) * weights[:, None]).ravel()

    result = least_squares(residual, np.zeros(6), loss="soft_l1", f_scale=tolerance)
    R, p = camera(result.x)
    if not result.success or p[2] <= 0 or (skull @ R[2] + p[2] <= 0).any():
        raise ValueError("Invalid portrait camera")
    median = float(np.median(np.linalg.norm(offsets(result.x), axis=1)))
    return Mount(R, p - R @ centre, tuple(map(int, size)), float(focal), median)


def fit(data, basis, body, slots, head, first):
    """Use a single exposure of each original panel, without following the mouth."""
    from .aperture import checked

    actor_scale, rotation = checked(basis["actorScale"], basis["headToActor"])
    binding = skull(data, body, slots, head, first)
    centre, fixed, motion = binding.centre, binding.fixed, binding.motion
    origin = data["turn"][0] @ binding.anchor + data["place"][0]
    if len(data["cameras"]) < 2 or len(data["offsets"]) != len(data["cameras"]):
        raise ValueError("Expected registered views of the same head")
    turns = data["cameras"] @ data["turn"][0] @ rotation.T
    rays = (data["cameras"] @ origin + data["offsets"]) * actor_scale
    pixels = np.concatenate([data["points"][None, :1], data["other_points"][:, :1]])[:, 0, slots]
    noise = np.concatenate([data["unsure"][None, :1], data["other_sigmas"][:, :1]])[:, 0, slots]
    focal = float(data["focal"])
    out = []
    for R, p, xy, error in zip(turns, rays, pixels, noise, strict=True):
        if not (p[2] > 0):
            raise ValueError("Skull lies behind the camera")
        valid = fixed & (error > 0)
        sigma = np.hypot(error, motion * focal / p[2])
        out.append(refine(body[valid], centre, R, p, xy[valid], sigma[valid], data["size"], focal))
    return out


def calibrated(track: Path, rest: Path, basis: dict):
    from .. import face_reader, filmed
    from .posture import correspondences

    body, slots = correspondences(rest)
    with np.load(track) as data:
        if "capture" not in data or len(data["cameras"]) < 2:
            raise ValueError("Expected a calibrated multi-view exposure")
        return fit(data, basis, body, slots, face_reader.Head(data["index"]), filmed.REST)
