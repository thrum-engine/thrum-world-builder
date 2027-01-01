"""Orient a performance on a fitted skull in the frontal view of the take."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def correspondences(rest: Path):
    """Rigid GLR landmarks on the same actor surface that supplies the jaw."""
    from ...ray_lock_solver import _build_glr_to_body_index_map
    from ..model import Skin

    skin = Skin()
    slots, at = _build_glr_to_body_index_map(skin.adapter, "vit_large")
    remap = np.full(skin.adapter.num_vertices, -1)
    remap[skin.index] = np.arange(len(skin.index))
    keep = remap[at] >= 0
    points = np.load(rest, mmap_mode="r")
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < len(skin.index):
        raise ValueError(f"{rest} is not a fitted character in body order")
    return points[remap[at][keep]].astype(float), slots[keep]


def toward(axis):
    """An off-axis crop is seen along the actor's ray, not the centre of its panel."""
    if not np.isfinite(axis).all() or axis[2] >= 0.:
        raise ValueError("The subject is behind the capture lens")
    return Rotation.align_vectors([0.,0.,-1.], axis)[0]


def placed(views, centre, first):
    """A fixed optical frame. Later nods use the same axes as the opening pose."""
    from ..filmed import axes

    turns = Rotation.from_matrix([axes(c).T for c in views])
    offsets = centre - np.array([v["position"] for v in views])
    aim = toward(turns[first].apply(offsets[first]).mean(0))
    return aim * turns


def register(track, body, slots, head, first, *, travel=False):
    """Align the tracked head to the fitted actor, in the original image.

    The landmark model estimates a new identity along with the performance.
    Its depth is correlated with the focal length. Fitting the projected
    rigid surface of the actor gives us the local image scale needed for
    lip and tooth distances. Use the same registration for every frame.
    """
    from . import registration

    binding = registration.skull(track, body, slots, head, first)
    centre, anchor = binding.centre, binding.anchor
    rigid, mobile = binding.fixed, binding.motion
    size, turn = binding.scale, binding.axes
    focal = float(track["focal"])
    pixels = track["points"][:, slots]
    estimates = []
    for i in np.arange(len(pixels))[first]:
        R, t = track["turn"][i], track["place"][i]
        init, ray = R @ turn.T, R @ anchor + t
        sigma = track["unsure"][i, slots]
        valid = rigid & np.isfinite(pixels[i]).all(1) & np.isfinite(sigma) & (sigma > 0)
        if valid.sum() < 6 or ray[2] <= 0.:
            continue
        y = pixels[i, valid]
        noise = sigma[valid]
        # The uncertainty of the observed point and its mobility under the
        # expression basis are both in image pixels. Limit the leverage of
        # any one point, especially along a lid or a partly occluded edge.
        deviation = np.hypot(noise, mobile[valid] * focal / (size * ray[2]))
        try:
            mount = registration.refine(body[valid], centre, init, size * ray, y, deviation,
                                        track["size"], focal, minimum=6, tolerance=np.median(noise))
        except ValueError:
            continue
        a = mount.rotation
        depth = a[2] @ centre + mount.shift[2]
        estimates.append((depth / ray[2], a.T @ R, mount.error))
    if not estimates:
        raise ValueError("No visible resting skull for the speech camera")
    scales, angles, errors = zip(*estimates)
    rotation = Rotation.from_matrix(angles).mean().as_matrix()
    # The performer looks along -Z in the viewer. Keep the original tilt
    # and later nods while centring the panel only once, at the rest pose.
    axis = np.diag([1., -1., -1.])
    rays = track["turn"] @ anchor + track["place"]
    aim = toward(axis @ np.mean(rays[first], axis=0))
    poses = aim * Rotation.from_matrix(axis @ track["turn"] @ rotation.T)
    scale = float(np.median(scales))
    result = poses, scale, rotation, float(np.median(errors))
    if not travel:
        return result
    # The origin of the parametric head is not the neck joint or the
    # tracked point. Even pure rotation can move that origin. Keep the
    # position of the same rigid patch used for registration, in metres
    # in the actor's forward frame. Use a single scale for the whole take.
    displacement = (aim * Rotation.from_matrix(axis)).apply(scale * (rays - rays[:1]))
    if not np.isfinite(displacement).all():
        raise ValueError("Invalid recorded skull path")
    return *result, (centre, displacement)


def calibrated(track, body, slots, log=print, *, travel=False):
    from .. import filmed
    from ..face_reader import Head

    poses, scale, rotation, miss, *extra = register(track, body, slots, Head(track["index"]), filmed.REST, travel=travel)
    initial = poses[filmed.REST].mean().as_euler("YXZ", degrees=True)
    log(f"[pose] Skull reprojection {miss:.2f} px, actor scale {scale:.4f}, initial yaw, pitch, roll {initial.round(2)} degrees")
    return poses, scale, rotation, *extra


def skull_path(trajectory, frames, at, turns):
    """Use the rotation clock and its temporal support for translation.

    The browser knows the actual head pivot on each skeleton. It removes
    the lever from that pivot to the observed patch at each rotation.
    """
    from scipy.ndimage import gaussian_filter1d

    anchor, raw = trajectory
    xyz = gaussian_filter1d(raw, 0.8, axis=0)[frames]
    if (len(at) < 2 or len(turns) != len(at) or len(xyz) != len(at)
            or not np.isfinite(at).all() or np.any(np.diff(at) <= 0)):
        raise ValueError("Invalid skull exposure times")
    motion = np.column_stack((at, xyz - xyz[:1]))
    return dict(anchor=anchor.round(7).tolist(), first=turns[0].round(5).tolist(),
                rows=motion.round(7).tolist())


def facing(track, body, slots, log=print):
    from .. import filmed

    cameras, _, error = filmed.cameras(track, body, slots)
    result = placed(cameras, body.mean(0), filmed.REST)
    initial = result[filmed.REST].mean().as_euler("YXZ", degrees=True)
    log(f"[pose] Skull alignment {error:.2f} mm, initial yaw, pitch, roll {initial.round(2)} degrees")
    return result
