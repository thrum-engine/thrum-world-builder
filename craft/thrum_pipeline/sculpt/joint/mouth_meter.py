"""Meter central enamel on the registered face under its own portrait light.

The ratio of a tooth to the cheek confounds two different illuminations.
Here the measured incisor colour is divided by the light admitted by the
posed lips. Only one effective diffuse colour per arch survives the fit.
No exposure times, lights or film pixels are needed for playback.
"""
from __future__ import annotations

import base64
import json

import numpy as np

from . import film, mouth_calibration


def norm(v):
    return v / np.maximum(1e-10, np.linalg.norm(v, axis=-1, keepdims=True))


def smooth(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


class Environment:
    """Incident light in skull axes. Lengths in millimetres, scene-linear RGB."""

    def __init__(self, lamp, axes):
        dome, key = lamp["dome"], lamp["key"]
        height, width = dome["height"], dome["width"]
        image = np.frombuffer(base64.b64decode(dome["half"], validate=True), "<f2").reshape(height, width, 3)
        if height < 2 or width != 2*height or not np.isfinite(image).all():
            raise ValueError("Invalid room illumination")
        axes = np.asarray(axes, float)
        if axes.shape != (3, 3) or not np.allclose(axes @ axes.T, np.eye(3), atol=1e-4):
            raise ValueError("Expected the portrait's orthonormal camera axes")
        az, el = np.deg2rad([key["az"], key["el"]])
        gain = lamp.get("gain", [1., 1.])
        self.direction = np.array([np.sin(az)*np.cos(el), np.sin(el), np.cos(az)*np.cos(el)]) @ axes
        self.direct = np.asarray(key["colour"]) * (key["E"] * gain[0] / np.pi)
        self.width = np.tan(np.deg2rad(key["wide"]))
        # The equirectangular map in light.js starts below and behind
        # the sitter. Weight each cell by its exact solid angle over pi.
        bounds = np.linspace(-np.pi/2, np.pi/2, height+1)
        u = (np.arange(width)+.5)*(2.*np.pi/width)-np.pi
        a, b = np.meshgrid(u, .5*(bounds[:-1]+bounds[1:]))
        self.dome = np.stack([np.sin(a)*np.cos(b), np.sin(b), np.cos(a)*np.cos(b)], axis=2).reshape(-1, 3) @ axes
        self.weights = np.repeat(np.diff(np.sin(bounds))*(2./width), width)
        self.map = image.reshape(-1, 3).astype(float)*gain[1]
        self.diffuse = np.maximum(0., self.dome[:, 2])*self.weights @ self.map
        self.cell = np.pi/height
        if not np.isfinite(np.r_[self.diffuse, self.direct, self.direction, self.width]).all():
            raise ValueError("Non-finite studio light")

    def incident(self, points, normal, weights, rim, cut, lower, bounce):
        """Integrate both scattering lobes of the central pair across the moving slit.

        The sagittal tangent planes contain the visible opening near the
        centre of the bite. This approximation is only used for the central
        incisors. The viewer integrates the full polygon on every crown.
        """
        delta = rim - points[:, None, None, :]
        ray = np.arctan2(delta[..., 1], np.maximum(1e-5, delta[..., 2]))
        high = np.min(ray[:, 0], axis=1)
        low = np.max(ray[:, 1], axis=1)
        upper = cut - points
        if lower:
            high = np.minimum(high, np.arctan2(upper[:, 1], np.maximum(.001, upper[:, 2])))
        angle = np.arctan2(self.dome[:, 1], self.dome[:, 2])
        visibility = np.minimum(high[:, None]-angle, angle-low[:, None])
        mask = np.clip(.5+visibility/self.cell, 0., 1.) * (high > low)[:, None]
        diff = np.maximum(0., normal @ self.dome.T)
        prob = np.sum(weights[:, :, None]*diff, axis=1)
        visible = self.weights*mask*prob
        view = visible.sum(1)
        sky = visible @ self.map
        # The direct lamp must clear both edges of the roll. Use the
        # same enamel diffusion length as the crown transport estimator.
        from .mouth_scatter import SPREAD
        spread = 1.e3*SPREAD
        sun = np.zeros_like(sky)
        if self.direction[2] > .03:
            slope = self.direction[1] / self.direction[2]
            blur = self.width/self.direction[2]
            softness = spread + blur*np.maximum(0., np.mean(delta[:, :, :1, 2], axis=1, keepdims=True))
            shadow = (delta[..., 1]-slope*delta[..., 2])/softness
            through = smooth(.5+.5*shadow[:, 0]).prod(1)*smooth(.5-.5*shadow[:, 1]).prod(1)
            if lower:
                softness = spread+blur*np.maximum(0., upper[:, 2])
                through *= smooth(.5+.5*(upper[:, 1]-slope*upper[:, 2])/softness)
            direct = np.sum(weights*np.maximum(0., normal @ self.direction), axis=1)
            sun = self.direct*(through*direct)[:, None]
        wall = (self.diffuse+max(0., self.direction[2])*self.direct)*bounce*(1.-view[:, None])
        return sky + sun + wall


def contours(pos, x, y):
    """Estimate the inner edge and outer roll on the posed surface.

    Sample the two central incisors and the midline in material coordinates
    so closing lips cannot trade sides. The roll lies at the bisector of
    the front and inner tangent planes, as in Cave.stand().
    """
    sections = []
    for mid in [-.20, 0., .20]:
        lips = []
        for sign in (-1., 1.):
            keep = (abs(x-mid) < .071) & (y*sign > 0.)
            if not np.any(keep):
                raise ValueError("Incomplete lip section in fitted mouth")
            v = pos[:, keep]
            height = -sign*v[:, :, 1]
            depth = v[:, :, 2]
            selected = v[np.arange(len(v)), height.argmin(1)]
            distance = (depth.max(1)[:, None]-depth)-(height-height.min(1)[:, None])
            log_w = -distance**2/.5
            w = np.exp(log_w-log_w.max(1, keepdims=True))
            roll = (v*w[:, :, None]).sum(1)/w.sum(1, keepdims=True)
            lips.append(np.stack([selected, roll], 1))
        sections.append(np.stack(lips, 1))
    spans = np.stack(sections)
    estimated = spans[1].copy()
    estimated[:, :, 1] = estimated[:, :, 0]+np.median(spans[:, :, :, 1]-spans[:, :, :, 0], axis=0)
    return estimated


def return_light(samples):
    """The same diffuse wall and throat area model as Cave.step()."""
    gap = np.maximum(0., samples[:, 26])*.001
    wide = (samples[:, 103]-samples[:, 102])*.001
    wall = np.array([.53, .29, .25])
    area = .003+.1*gap
    throat = gap*wide/(area+gap*wide)
    aperture = np.maximum(0., samples[:, 10:43]).mean(1)*.001*wide
    f = np.minimum(.6, aperture/(area+gap*wide))
    r = wall*(1.-throat[:, None])
    return r*f[:, None]/(1.-r*(1.-f[:, None]))+[.03, .004, .003]


def centre(a, axis, lower):
    """Measure the incisal plane and directional lobes on numbered central crowns."""
    row = "lower" if lower else "upper"
    p = a[row+"_position"]*1000.
    t = a[row+"_tone"]
    names = (41, 31) if lower else (11, 21)
    middle = np.isin(t[:, 3], names) & (abs(p[:, 0]-axis) < 6.) & (t[:, 0] > 230)
    if not middle.any():
        return None
    h = p[:, 1]*(-1 if lower else 1)
    y = h[middle].min()
    z = p[middle & (h-y < 1.), 2].max()
    # Read a patch on the cheek-facing side, avoiding the contact and thin tip.
    face = middle & (p[:, 2] > z-1.6) & (h-y > .7) & (h-y < 2.1)
    if not face.any():
        return None
    bright = np.stack((a[row+"_outer"], a[row+"_inner"]), 1)
    exposed = np.median(bright[face], 0)
    if exposed[:, 3].sum() <= 0.:
        return None
    weight = exposed[:, 3]/np.sum(exposed[:, 3])
    return (np.median(p[face, 2]), norm(exposed[:, :3]), weight,
            np.array([axis, y*(-1 if lower else 1), z]))


def observe(path, images, offset, points, px):
    """Read eroded incisor interiors on the original camera pixels."""
    if not path.name.endswith("_clean.npz"):
        raise ValueError("Expected a calibrated performance")
    path = path.with_name(path.name.removesuffix("_clean.npz")+"_seen.npz")
    with np.load(path) as seen:
        boxes, labels = seen["parts_box"], seen["parts"]
    colours = np.full((2, len(images), 3), np.nan)
    exposures = zip(images, points, px, boxes, labels, strict=True)
    for i, (img, q, scale, box, mask) in enumerate(exposures):
        centre = q[:, 16].mean(0)-offset
        local = box-np.r_[offset, 0.]
        for k in (0, 1):
            where = mouth_calibration.core(mask, local, centre, scale, img.shape[:2], lower=k)
            if where is not None:
                colours[k, i] = np.median(film.scene(film.linear(img[where][:, ::-1])), 0)
    return colours


def combine(takes):
    """Take a median within each film and give independent readings equal weight.

    Use a broader interval than the initial cheek estimate, as the aperture
    separates two populations it previously conflated. The existing enamel
    reference gives one standard deviation on either side of the mean.
    """
    from .mouth_fit import ENAMEL, lab, rgb

    rows = []
    for t in takes:
        valid = np.isfinite(t).all(1) & (t > 0.).all(1) & (t < 1.).all(1)
        if valid.sum() >= 4:
            rows.append(np.median(t[valid], 0))
    if not rows:
        return None
    low, high = np.asarray(ENAMEL).T
    span = .5*(high-low)
    return rgb(np.clip(lab(np.median(rows, 0)), low-span, high+span)).round(5).tolist()


class Meter:
    def __init__(self, room, arches):
        self.room = room
        self.arches = arches
        self.rows = [[], []]

    @classmethod
    def load(cls, actor, root, about, raw, index):
        path = root / "web/public/actors" / actor / "targets.json"
        if not path.is_file() or "enamel_chart" not in about:
            return None
        targets = json.loads(path.read_text())
        shots = [v for k, v in targets.items() if k.endswith("_cast") and v.get("lamp")]
        if len(shots) != 1:
            return None
        camera = shots[0]["camera"]
        room = Environment(shots[0]["lamp"], np.stack([camera[k] for k in ("right", "up", "back")]))
        mesh = {}
        for row in ("upper", "lower"):
            for name in ("position", "tone", "outer", "inner"):
                k = row+"_"+name
                a = index[k]
                mesh[k] = np.frombuffer(raw, a["type"], int(np.prod(a["shape"])), a["at"]).reshape(a["shape"])
        arches = [centre(mesh, 1000.*about["axis"][0], k) for k in (0, 1)]
        return cls(room, arches) if all(arch is not None for arch in arches) else None

    def add(self, patch, pose, contact, samples, colours):
        take = patch.ext & (abs(patch.x) < 1.07) & (abs(patch.y) < 11.) & (patch.z > -4.)
        rim = contours(pose[:, take]+contact.rest[take], patch.x[take], patch.y[take])
        wall = return_light(samples)
        for k, (depth, normal, weight, edge) in enumerate(self.arches):
            heights = samples[:, 4+2*k]
            visible = np.isfinite(colours[k]).all(1) & (samples[:, 5+2*k] > .6) & (heights > 1.2)
            ids = np.flatnonzero(visible)
            if len(ids) < 4:
                continue
            turn = np.stack([contact.hinge(samples[i]) for i in ids]) if k else np.broadcast_to(np.eye(3), (len(ids), 3, 3))
            points = np.broadcast_to(edge, (len(ids), 3)).copy()
            points[:, 1] += (1-2*k)*heights[ids]/2
            points[:, 2] = depth
            guide = contact.pivot + np.einsum("tij,tj->ti", turn, points-contact.pivot)
            n = normal @ turn.transpose(0, 2, 1)
            w = np.broadcast_to(weight, (len(turn), 2))
            light = self.room.incident(guide, n, w, rim[ids], self.arches[0][3], k, wall[ids])
            self.rows[k].append(colours[k, ids]/np.maximum(light, 1.e-6))

    def finish(self, about, log):
        for k, key in enumerate(("enamel_film", "enamel_lower_film")):
            estimate = combine(self.rows[k])
            if estimate is not None:
                about[key] = estimate
                log("Aperture measurement", key, [len(t) for t in self.rows[k]], estimate)
