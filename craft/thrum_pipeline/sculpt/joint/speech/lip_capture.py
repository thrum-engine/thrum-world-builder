"""Measure actor-space tissue motion from the registered master recording."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .. import filmed, mouth_closure
from ..mouth_motion import Observations
from ..mouth_patch import chart, profile_edge
from ..mouth_registration import notch, outline, smooth
from . import aperture, lip_colour, lip_flow, lip_prior, registration


@dataclass
class Source:
    movie: Path
    track: Path
    panels: tuple
    projection: dict
    samples: np.ndarray
    rest: Path


def moving_cameras(track, basis, anchor, centre, cameras):
    """Project material points in the pose that each camera saw.

    The same fixed patch of the skull locates the subject through the
    recording. Rotation about this origin must leave it exactly in place.
    """
    axes = np.asarray(basis["headToActor"])
    turns = track["turn"]
    start = axes @ turns[0].T
    relative = start @ turns @ axes.T
    pivot = turns @ anchor + track["place"]
    shift = (pivot-pivot[:1]) @ (start*basis["actorScale"]*1000.).T
    angles = Rotation.from_matrix(relative).as_rotvec()
    rotation = Rotation.from_rotvec(gaussian_filter1d(angles, .8, axis=0)).as_matrix()
    rotation = rotation[0].T @ rotation
    shift = gaussian_filter1d(shift, .8, axis=0)
    transform = np.zeros((len(turns), 4, 4))
    transform[:, :3, :3] = rotation
    transform[:, :3, 3] = centre - rotation @ centre + (shift-shift[:1])
    transform[:, 3, 3] = 1.
    return cameras[None] @ transform[:, None]


def cameras(track, rest, alignment):
    from ..face_reader import Head
    from .posture import correspondences

    body, slots = correspondences(rest)
    head = Head(track["index"])
    skull = registration.skull(track, body, slots, head, filmed.REST)
    mounts = registration.fit(track, alignment, body, slots, head, filmed.REST)
    if len(mounts) != 2:
        raise ValueError("Expected registered front and profile cameras")
    matrices = np.stack([view.matrix for view in mounts])
    return moving_cameras(track, alignment, skull.anchor, skull.centre*1000., matrices)


def decode(movie, panels, size, fps, projected, px):
    """Decode only the mouth bands. Keep the outside edge of the profile."""
    height, width = map(int, size)
    if (len(panels) != 2 or any(w != width or h != height or x < 0 or y < 0
                                for x, y, w, h in panels)):
        raise ValueError("Invalid mouth panels")
    center = projected[:, :, aperture.CENTRE].mean(1)
    if (not np.isfinite(center).all() or not np.isfinite(px).all() or not len(center)
            or len(center) != len(px) or min(px) <= 0):
        raise ValueError("Invalid mouth projection")
    # Keep both the mouth and adjacent texture throughout a head turn.
    bounds = np.array([57., 45.])*np.median(px)
    low = np.maximum(0, np.minimum([width, height], np.floor(center.min(0)-bounds))).astype(int)
    high = np.minimum([width, height], np.ceil(center.max(0)+bounds)).astype(int)
    x, y = low
    right, bottom = high
    if np.min(high-low) < 16:
        raise ValueError("Mouth outside the master recording")
    front, profile = [], []
    camera = cv2.VideoCapture(str(movie))
    try:
        if not camera.isOpened() or abs(camera.get(cv2.CAP_PROP_FPS)-fps) > .01:
            raise ValueError("Mouth frame rate does not match the capture")
        u, v = panels[0][:2]
        s, t = panels[1][:2]
        for _ in range(len(center)):
            ok, image = camera.read()
            if (not ok or max(v, t)+height > image.shape[0]
                    or max(u, s)+width > image.shape[1]):
                raise ValueError("Mouth exposure missing or cropped")
            front.append(image[v+y:v+bottom, u+x:u+right].copy())
            profile.append(image[t+y:t+bottom, s:s+width].copy())
        if camera.read()[0]:
            raise ValueError("More exposures than registered poses")
    finally:
        camera.release()
    return (front, low), (profile, np.array([0, y]))


def project(cameras, positions):
    v = np.einsum("fij,fvj->fvi", cameras[:, :, :3], positions) + cameras[:, None, :, 3]
    if np.any(v[:, :, 2] <= 0):
        raise ValueError("Mouth point behind a recording camera")
    return v[:, :, :2]/v[:, :, 2:]


def profile(camera, origin, left, image, offset):
    """Measure the outside silhouette in sagittal millimetres."""
    rows, cols = outline(dict(left=left), image)
    keep = np.isfinite(cols)
    pixel = np.column_stack((cols[keep], rows[keep]+offset, np.ones(keep.sum())))
    plane = np.column_stack((-camera[:, 1], camera[:, 2], camera[:, :3] @ origin+camera[:, 3]))
    homogeneous = pixel @ np.linalg.inv(plane).T
    if not len(pixel) or (np.abs(homogeneous[:, 2]) < 1.e-12).any():
        raise ValueError("No visible profile strip")
    y, z = (homogeneous[:, :2]/homogeneous[:, 2:]).T
    order = np.argsort(y)
    good = order[np.isfinite(y[order]+z[order]) & (np.abs(z[order]) < 50.)]
    if len(good) < 10:
        raise ValueError("Insufficient profile contour")
    levels = np.arange(-22., 46.1, .1)
    depth = gaussian_filter1d(np.interp(levels, y[good], z[good]), 3.)
    return levels, depth, np.linalg.solve(plane, camera[:, 0])


def material(data, position, patch, prior, panels, poses, px):
    """Track points on the fitted actor with the registered prediction."""
    x, y, _, origin, _ = chart(data, position)
    normals = lip_prior.normals(position, patch.source)
    chosen = np.flatnonzero(patch.region & ~data["inside"] & (normals[:, 2] > -.1)
                            & (patch.local >= 0))
    _, ids = np.unique(np.rint(position[chosen]/1.3).astype(int), axis=0, return_index=True)
    select = chosen[ids]
    base = position[select]
    field = prior[:, patch.local[select]]
    images, offset = panels[1]
    samples = [profile(camera, origin, data["left"], image, offset[1])
               for camera, image in zip(poses[:, 1], images, strict=True)]
    levels = samples[0][0]
    curve = np.stack([r[1] for r in samples])
    camera = np.stack([r[2] for r in samples])
    film_contact = notch(levels, -np.median(curve[filmed.REST], axis=0), 0., 1.)
    ruler = np.arange(-15., 16., .18)
    line, edge, *_ = profile_edge(camera[0], patch.p, patch.support, ruler)
    actor_contact = notch(ruler[line], -edge, 0., 1.)
    shift = (film_contact-actor_contact)*px[0]
    confidence, delta = [], []
    for k, (images, offset) in enumerate(panels):
        if k:
            offset = offset-[0., shift]
        view = poses[:, k]
        fixed = project(view, np.broadcast_to(base, field.shape))-offset
        estimated = project(view, field+base)-offset
        estimated -= estimated[:1]-fixed[:1]
        measured, weight = lip_flow.displacements(images, fixed, estimated, px, filmed.REST)
        normal = -view[:, 2, :3]
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        facing = normal @ normals[select].T
        weight *= np.clip((facing-.025)/.42, 0., 1.)
        weight *= smooth(.3, 2.4, np.abs(y[select]))
        if k:
            # Exclude texture matches on the occluded side of the mouth.
            near = x[select]*(1 if data["left"] else -1)
            weight *= np.clip((near+.14)*5., 0., 1.)
        delta.append(measured)
        confidence.append(weight)
    return Observations(select, px, tuple(delta), tuple(confidence), camera,
                        levels, curve, film_contact, actor_contact)


def measure(source, data, position, patch, *, enamel=False):
    with np.load(source.track) as file:
        track = {k: file[k] for k in file.files}
    if len(source.samples) != len(track["psi"]):
        raise ValueError("One registered aperture sample required per exposure")
    poses = cameras(track, source.rest, source.projection)
    p, px, *_ = aperture.registered_projection(track, source.projection)
    panels = decode(source.movie, source.panels, track["size"], float(track["fps"]), p, px)
    motion = lip_prior.grid(track, source.projection, panels, px, filmed.REST)
    prior = lip_prior.initial(patch, source.samples, motion)
    measured = material(data, position, patch, prior, panels, poses, px)
    measured.colour = lip_colour.measure(
        data, position, patch, poses, prior, *panels[0], px, source.samples, filmed.REST
    )
    measured.pressure = mouth_closure.pressure(
        panels[0][0], p-panels[0][1], px, source.samples[:, 10:43], source.samples[:, 43:76], filmed.REST
    )
    if enamel:
        from ..mouth_meter import observe
        measured.enamel = observe(source.track, *panels[0], p, px)
    return measured, prior, poses, panels
