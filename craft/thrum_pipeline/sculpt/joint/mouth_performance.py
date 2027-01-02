"""Bind recorded speech to the actual lip vertices after seating both arches.

This pass runs in the generator. The browser only needs the measured
material field at the two surrounding exposures and contact with the moving
jaw. The immutable dental atlas uses metres. The fit uses millimetres.
"""
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from . import filmed, mouth_folds, mouth_motion, mouth_roll
from .mouth_membrane import largest_slope
from .mouth_patch import Patch, front_edge
from .speech import aperture, lip_capture, lip_colour


class ArchContact:
    """Distribute contact with the seated teeth through the lip wall."""

    def __init__(self, patch, thickness, about, tables):
        atlas = about["reach"]
        self.height, self.width = atlas["heights"], atlas["angles"]
        self.span = float(about["span"])
        self.axis = 1000.*np.asarray(about["axis"])
        self.base = 1000.*np.asarray(atlas["base"])
        self.step = 1000.*atlas["step"]
        self.radius = [1000.*tables["reach_"+arch].reshape(self.height, self.width)
                       for arch in ("upper", "lower")]
        self.pivot = 1000.*np.asarray(about["pivot"])
        self.cut = []
        for arch in ("upper", "lower"):
            edges = tables["edge_"+arch].reshape(-1, 2)
            centre = len(edges)//2
            y, r = (1000.*edges[centre-1:centre+1].astype(float)).mean(0)
            self.cut.append(np.array([self.axis[0], y, self.axis[1]+r]))
        self.rest = patch.p + patch.center
        self.patch = patch
        self.active = (thickness > 0) & (patch.coverage > .05)
        # A corner must never be driven outward by the rest pose itself.
        self.pad = [np.minimum(thickness, self.room(self.rest, k)[0]) for k in (0, 1)]
        self.weight = 5.*patch.mass
        system = diags(patch.mass+self.weight) + 4.*patch.penalty
        self.factor = splu(system.tocsc())

    def room(self, posed, arch):
        """Uncompressed distance and the local outward direction."""
        dx = posed[:, [0, 2]]-self.axis
        radius = np.linalg.norm(dx, axis=1)
        angle = np.degrees(np.arctan2(dx[:, 0], dx[:, 1]))
        column = (angle+self.span)*.5*self.width/self.span-.5
        row = (posed[:, 1]-self.base[arch])/self.step
        surface = map_coordinates(self.radius[arch], [row-.5, column], order=1, mode="nearest")
        gap = radius - np.where((row >= 0.) & (row <= self.height), surface, 0.)
        return gap, dx/np.maximum(radius[:, None], 1.e-6)

    def hinge(self, row):
        """Pitch of the mandible from the two observed cutting edges.

        The angle here sets the support for the elastic fit. The player
        still has the final say on lateral excursion, slide and bite.
        """
        down = row[1:4]
        fixed, tooth = self.cut
        arm = tooth-self.pivot
        angle = 0.
        for _ in range(4):
            c, s = np.cos(angle), np.sin(angle)
            y, z = c*arm[1]-s*arm[2], s*arm[1]+c*arm[2]
            residual = row[8] - down @ (self.pivot+[arm[0], y, z]-fixed)
            slope = down[2]*y-down[1]*z
            if slope <= 0.:
                raise ValueError("Degenerate incisor projection")
            angle = np.clip(angle + residual/slope, 0., np.deg2rad(34.))
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])

    def settle(self, delta, row):
        """Solve a unilateral radial load on the connected surface.

        Radial displacement leaves the atlas coordinates unchanged. Solve
        the sparse elastic part and the one-sided condition alternately.
        At the exterior, the tissue can still compress locally. Recheck
        orientation here and actual enamel clearance in the player.
        """
        world = self.rest+delta
        distance, normal = self.room(world, 0)
        minimum = self.pad[0]-distance
        if row[9] > 0.:
            rotation = self.hinge(row)
            local = (world-self.pivot) @ rotation + self.pivot
            gap, outward = self.room(local, 1)
            # Convert the lower arch load to the radial coordinate of
            # the patch. A hidden cutting edge supplies no depth cue.
            projection = (outward*normal*[1., rotation[2, 2]]).sum(1)
            lower = row[9]*(self.pad[1]-gap)/np.maximum(projection, .5)
            minimum = np.maximum(minimum, lower)
        if not np.any(minimum[self.active] > 0):
            return delta
        minimum[~self.active] = -np.inf
        field = np.maximum(minimum, 0.)
        multiplier = np.zeros_like(field)
        for _ in range(18):
            load = self.factor.solve(self.weight*(field-multiplier))
            field = np.maximum(minimum, load+multiplier)
            multiplier += load-field
        posed = delta.copy()
        posed[:, [0, 2]] += normal*load[:, None]
        return self.patch.constrain(posed)


def denoise(result, samples):
    """Filter noise only between exposures of similar articulation.

    A single exposure can contain the entire seal between two vowels.
    Smoothing across that event leaves the lips inflated at contact.
    Use the recorded upper and lower boundaries as the range signal.
    """
    boundaries = np.column_stack((samples[:, 109:142] - .5*samples[:, 10:43],
                                  samples[:, 109:142] + .5*samples[:, 10:43]))
    change = np.mean(np.diff(boundaries, axis=0)**2, axis=1)
    weight = np.exp(-.5/.46**2)/(1.+change)
    before, after = np.r_[0., weight], np.r_[weight, 0.]
    mixed = (result + before[:, None, None]*np.roll(result, 1, axis=0)
             + after[:, None, None]*np.roll(result, -1, axis=0))
    return mixed/(1.+before+after)[:, None, None]


def fit(data, position, patch, contact, source, pigment, *, meter=None):
    """Solve in the original camera clock, before any voice retiming."""
    measured, prior, poses, panels = lip_capture.measure(
        source, data, position, patch, enamel=meter is not None
    )
    with np.load(source.track) as file:
        shifts = mouth_motion.registration(
            patch, contact.cut[0], source.samples, measured.pixels_per_mm, float(file["fps"])
        )

    def solve_motion():
        result = np.empty_like(prior)
        for i, sample in enumerate(source.samples):
            result[i] = mouth_motion.solve(
                patch, prior[i], measured, sample, poses[i], i, pigment, shift=shifts[i]
            )
        motion = denoise(result, source.samples)
        motion -= np.median(motion[filmed.REST], axis=0)
        return motion

    motion = solve_motion()
    if measured.colour is not None:
        # The first projected positions are a prior. On a slope, even a
        # small horizontal movement changes the vertical colour target.
        # Measure the original frames again at the recovered positions.
        measured.colour = lip_colour.measure(
            data, position, patch, poses, motion, *panels[0],
            measured.pixels_per_mm, source.samples, filmed.REST
        )
        motion = solve_motion()

    def settle(poses):
        return np.stack([contact.settle(pose, row)
                         for pose, row in zip(poses, source.samples, strict=True)])

    settled = settle(motion)
    if meter is not None:
        depth = mouth_roll.fit(patch, pigment, meter.room, measured, panels[0],
                               poses[:, 0], source.samples, settled)
        motion = np.stack([patch.constrain(row) for row in motion+depth])
        settled = settle(motion)
    motion, shade = mouth_folds.recover(
        patch, pigment, data["left"], measured, panels, poses, motion, settled, settle
    )
    if meter is not None:
        meter.add(patch, motion, contact, source.samples, measured.enamel)
    return motion, measured.pressure, shade


def concealed(labels, box, centre, px):
    """Measure how often the tongue, with no tooth, reaches the lower lip.

    A missing cutting edge alone says nothing. Require a resolved strip
    of interior tissue in contact with the lip, and both lip labels on
    that ray. Sample the same six millimetres as the incisor observation.
    """
    if (labels.ndim != 2 or labels.shape[0] != labels.shape[1] or box[2] <= 0 or px <= 0
            or not np.isfinite(box).all() or not np.isfinite([centre, px]).all()):
        raise ValueError("Invalid segmentation crop for the jaw")
    factor = len(labels)/box[2]
    x = (centre-box[0]+.5)*factor-.5
    scale = px*factor
    a, b = round(x-3*scale), round(x+3*scale)
    if a < 0 or b >= labels.shape[1] or b-a < 3:
        return 0.
    strip = labels[:, a:b+1]
    upper = strip == filmed.UPPER_LIP
    lower = strip == filmed.LOWER_LIP
    top = len(strip)-np.argmax(upper[::-1], axis=0)
    bottom = np.argmax(lower, axis=0)
    width = max(1, int(np.ceil(scale)))
    opened = (bottom-top >= width) & upper.any(0) & lower.any(0)
    if not opened.any():
        return 0.
    above = bottom-1-np.arange(width)[:, None]
    behind = strip[np.maximum(0, above), np.arange(len(opened))]
    none = opened & ~(strip == filmed.LOWER_TEETH).any(0)
    return float(np.mean(none & (behind == filmed.TONGUE).all(0)))


def lower_limit(source, patch, contact, motion):
    """Minimum projected bite separation when the lower crown is hidden.

    The upper edge is rigid in the head even when it too is hidden.
    Derive the bound in that frame from the fitted lower surface. This
    preserves the observed movement of the lip independently of the jaw.
    """
    stem = source.track.name.removesuffix("_clean.npz")
    with np.load(source.track) as f:
        points, px, *_ = aperture.registered_projection(f, source.projection)
    with np.load(source.track.with_name(stem+"_seen.npz")) as f:
        boxes, labels = f["parts_box"], f["parts"]
    result = np.zeros((len(motion), 2), dtype=np.float32)
    centre = points[:, :, aperture.CENTRE, 0].mean(1)
    records = zip(labels, boxes, centre, px, motion, source.samples, strict=True)
    for i, (mask, box, x, scale, pose, row) in enumerate(records):
        if row[7] > 0.:
            continue
        support = concealed(mask, box, x, scale)
        if support <= .5:
            continue
        eye = mouth_motion.Exposure(row)
        samples = eye.dx+np.linspace(-3., 3., 25)
        p = patch.p+pose
        _, edge = front_edge(p @ eye.axes.T, patch.bands[1], samples, True)
        if len(edge) > len(samples)//2:
            fixed = (contact.cut[0]-patch.center) @ eye.down
            result[i] = max(0., np.median(edge)-fixed), support
    return result


def encode(patch, ids, motion):
    """Prefer signed micrometres in the existing uint16 array format.

    Reject quantisation if it removes the local orientation guarantee
    from a thin triangle. The fallback keeps positions in float mm.
    """
    if motion.ndim != 3 or motion.shape[1:] != patch.p.shape or not np.isfinite(motion).all():
        raise ValueError("Invalid recorded lip motion")
    compact = np.rint(motion*1000.)
    if np.max(np.abs(compact)) <= 32767:
        compact = compact.astype(np.int16)
        decoded = compact.astype(float)*.001
        if all(largest_slope(patch.slope @ frame) < 1. for frame in decoded):
            return compact[:, ids].view(np.uint16), decoded
    decoded = motion.astype(np.float32)
    if any(largest_slope(patch.slope @ frame) >= 1. for frame in decoded):
        raise ValueError("Recorded lip field lost local orientation")
    return decoded[:, ids], decoded


def bind(pack, about, data, position, sources, tables, log=print, *, meter=None):
    """Store one contiguous block per archived performance in body order."""
    patch = Patch(data, position)
    thickness = np.maximum(0., data["follow"][patch.v, 3].astype(float)*1000.)
    contact = ArchContact(patch, thickness, about, tables)
    selected = patch.emit[patch.coverage[patch.local[patch.emit]] > .0005]
    ids = patch.local[selected]
    if not len(ids):
        raise ValueError("No body vertices on the filmed mouth")
    pack.add("tissue_vertex", data["vertex"][selected].astype(np.uint32))
    pack.add("tissue_mix", patch.coverage[ids].astype(np.float32))
    # Measure pigment in the pixels of the portrait used for the fit.
    start, end = data["want"][[0, -1], 0]
    width = patch.seam[-1, 0]-patch.seam[0, 0]
    pigment = data["red"] * (width/(end-start))
    index = {}
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        for i, (key, source) in enumerate(sorted(sources.items())):
            motion, pressure, shade = fit(data, position, patch, contact, source, pigment, meter=meter)
            pack.add(f"tissue_contact_{i}", pressure)
            pack.add(f"tissue_shade_{i}", np.rint(255.*shade[:, ids]).astype(np.uint8))
            field, decoded = encode(patch, ids, motion)
            limits = lower_limit(source, patch, contact, decoded)
            if np.any(limits[:, 1]):
                pack.add(f"tissue_limit_{i}", limits)
            rim = np.stack([patch.rim_map @ frame for frame in decoded])
            pack.add(f"tissue_pose_{i}", field)
            pack.add(f"tissue_rim_{i}", rim.astype(np.float32))
            index[key] = dict(slot=i, frames=len(motion))
            log("Recorded lip surface", key, len(motion), "exposures", len(ids), "vertices", field.dtype)
    finally:
        cv2.setNumThreads(threads)
    if meter is not None:
        meter.finish(about, log)
    about["tissue"] = dict(version=1, recordings=index)
