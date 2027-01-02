"""Fit one continuous, actor-specific lip surface to two film panels.

Image observations constrain only the components that the camera can see.
The front supplies timing, right and down. The profile observes depth, with
reduced influence when the two views disagree. Coordinates here are in mm.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from .mouth_patch import between, front_edge, profile_edge
from .mouth_registration import project, smooth
from .speech.lip_colour import ColourTracks
from .speech.aperture import BORDER, CENTRE, COUNT, WITH_MOTION


@dataclass
class Observations:
    # Selected body indices, relative image displacements and reliabilities.
    select: np.ndarray
    pixels_per_mm: np.ndarray
    delta: tuple[np.ndarray, np.ndarray]
    confidence: tuple[np.ndarray, np.ndarray]
    # Profile projection, depth along the visible contour and contact levels.
    camera: np.ndarray
    levels: np.ndarray
    curve: np.ndarray
    film_contact: float
    actor_contact: float
    colour: ColourTracks | None = None
    pressure: np.ndarray | None = None
    enamel: np.ndarray | None = None


class Exposure:
    """One clocked WITH_MOTION row from speech.lip_motion.relative()."""

    def __init__(self, row):
        if (row.shape != (WITH_MOTION+1,) or not np.isfinite(row).all()
                or row[104] != 1 or row[103] <= row[102]):
            raise ValueError("Missing or invalid actor-space mouth observations")
        self.down, self.right = row[1:4], row[76:79]
        depth = np.cross(self.down, self.right)
        if np.linalg.norm(depth) < .25:
            raise ValueError("Degenerate frontal camera frame")
        self.axes = np.stack((self.right, self.down, depth/np.linalg.norm(depth)))
        self.inverse = np.linalg.inv(self.axes)
        self.gap = row[10:10+COUNT]
        self.outer_confidence = row[83]
        self.interval = row[102:104]
        self.dx, self.dy = row[105:107]
        self.span = row[107:109]
        self.line = row[109:109+COUNT]
        self.outer = row[109+COUNT:].reshape(2, BORDER)


def camera_derivative(camera, p):
    pixel = project(camera, p)
    den = p @ camera[2, :3] + camera[2, 3]
    if np.any(den <= 0):
        raise ValueError("Mouth behind the camera")
    return (camera[None, :2, :3] - pixel[:, :, None]*camera[2, :3])/den[:, None, None]


def guides(patch, prior, measured, exposure, cameras, i):
    """Normal equations for sparse surface tracks in the film axes."""
    ids = patch.local[measured.select]
    live = ids >= 0
    ids = ids[live]
    fixed = patch.p[ids] + patch.center
    posed = fixed + prior[ids]
    initial = prior @ exposure.axes.T
    weights = np.zeros_like(initial)
    force = np.zeros_like(initial)
    scale = measured.pixels_per_mm[i]
    for view, camera in enumerate(cameras):
        jac = camera_derivative(camera, posed) @ exposure.inverse / scale
        visible = (project(camera, posed)-project(camera, fixed)) / scale
        error = measured.delta[view][i, live] - visible
        reliability = measured.confidence[view][i, live] / (1. + (error**2).sum(1)/4.)
        if view:
            # Independent generation of the two views can leave a phase
            # discrepancy. Do not average two different vowel onsets.
            reliability /= 1. + (error[:, 1]/1.8)**2
        for axis, component in ((0, 2 if view else 0), (1, 1)):
            valid = np.abs(jac[:, axis, component]) > .55
            gain = jac[valid, axis, component]
            value = reliability[valid] * (.23 if view and axis else 1.)
            np.add.at(weights[:, component], ids[valid], value * gain**2)
            np.add.at(force[:, component], ids[valid], value * gain * error[valid, axis])
    return initial, force, weights


def border(patch, exposure, initial, pigment_mm):
    """The measured vermilion border has motion of its own."""
    x = (patch.p @ exposure.right + initial[:, 0] - exposure.dx - exposure.interval[0])
    x *= (BORDER+1.) / (exposure.interval[1]-exposure.interval[0])
    line = np.interp(patch.p[:, 0], patch.seam[:, 0], patch.seam[:, 1])
    target, weight = np.zeros((2, len(x)))
    for k in (0, 1):
        m = (patch.lower == k) & patch.ext
        height = np.interp(patch.p[m, 0], patch.seam[:, 0], pigment_mm[k])
        distance = (patch.p[m, 1]-line[m]) * (1.-2.*k) - height
        weight[m] = np.exp(-.5*(distance/.8)**2) * smooth(0., 1., np.minimum(x[m], BORDER+1-x[m]))
        target[m] = np.interp(x[m], np.arange(1., BORDER+1.), exposure.outer[k])
    return weight, target


def material_border(patch, height, edge, i):
    """Match the support around a colour transition to the transition itself.

    Confidence belongs to the material stations that could be projected.
    Interpolating confidence times displacement prevents a missing or
    occluded neighbour from pulling this strip toward zero. Unobserved
    strips retain the registered semantic boundary.
    """
    if edge is None or edge.rays is None:
        return height
    confidence = np.zeros(2*COUNT)
    confidence[edge.rays] = edge.weight[i]
    observed = np.zeros_like(confidence)
    observed[edge.rays] = edge.down[i]
    stations = np.arange(2*COUNT)
    chart = np.interp(patch.p[:, 0], patch.seam[:, 0], np.arange(COUNT)) + COUNT*patch.lower
    support = np.interp(chart, stations, confidence)
    return (1.-support)*height + np.interp(chart, stations, confidence*observed)


def profile(patch, measured, i, exposure, field):
    """Follow the outside contour, allowing teeth inside the open interval."""
    camera, curve = measured.camera[i], measured.curve[i]
    levels, origin = measured.levels, measured.actor_contact
    sample = np.arange(-15., 34., .48)
    posed = patch.p + field
    idx, depth, a, b, t, slope = profile_edge(camera, posed, patch.support, sample)
    y = sample[idx]
    line = y - origin + measured.film_contact
    diff = np.interp(line, levels, curve) - depth
    wet = exposure.dy + .5*exposure.gap[CENTRE]*np.array([-1., 1.])
    rim = (patch.rim_map @ field).reshape(2, COUNT, 3)
    wet = (wet-exposure.down[2]*rim[:, CENTRE, 2]) / (-exposure.down[1])
    outside = ((y[:, None]-origin-wet)*np.array([-1., 1.])).max(1)
    lip = smooth(-.3, 1.7, outside)
    weight = smooth(17., 12., outside) * (lip+(1.-lip)*smooth(.25, -.65, diff))
    weight *= smooth(levels[0], levels[0]+1., line) * smooth(levels[-1], levels[-1]-1., line)
    slope = np.clip(slope, -6., 6.)
    # Derivative of visible depth along the front-camera ray.
    ray = exposure.inverse[:, 2]
    den = 1. + camera[2]*(posed[a, 0]*(1.-t)+posed[b, 0]*t)
    jac = (ray[2]+ray[0]*(camera[1]-camera[2]*depth)
           - slope*(-ray[1]+ray[0]*(camera[0]-camera[2]*y))) / den
    weight /= (1.+(diff/3.)**2)*(1.+slope*slope)
    return between(len(field), a, b, t), diff, jac, weight


def rim_targets(patch, exposure, initial):
    """Match material endpoints, even when the two mouths differ in width."""
    neutral = patch.rim @ exposure.axes.T
    mid = neutral.mean(0)
    fraction = (mid[:, 0]-mid[0, 0]) / (mid[-1, 0]-mid[0, 0])
    dx = exposure.dx + (1.-fraction)*exposure.span[0] + fraction*exposure.span[1]
    # The observed strip spans the template projection. A moving crease
    # can extend past its first or last sample. Follow each material station
    # onto the same image ray used in lip_prior and the outer boundary.
    x = mid[:, 0] + dx - exposure.dx
    grid = np.linspace(*exposure.interval, COUNT)
    gap = np.interp(x, grid, exposure.gap, left=0., right=0.)
    gap[[0, -1]] = 0.
    line = np.interp(x, grid, exposure.line)
    overlap = neutral[1, :, 1]-neutral[0, :, 1]
    closed = smooth(1.6, .15, gap)
    down = line + np.array([[-.5], [.5]])*(gap - (1.-closed)*overlap)
    depth = (patch.rim_map @ initial).reshape(neutral.shape)[:, :, 2]
    depth = depth*(1.-closed) + closed*depth.mean(0)
    target = np.stack((np.broadcast_to(dx, down.shape), down, depth), axis=-1)
    return target.reshape(-1, 3), mid[:, 0]+dx, gap, line


def visible_rim(patch, axes, gap, line):
    rest = patch.p @ axes.T
    stations = (patch.rim @ axes.T).mean(0)[:, 0]
    origin = np.empty((2, COUNT))
    for k, band in enumerate(patch.bands):
        rays, h = front_edge(rest, band, stations, k)
        if len(rays) < 2:
            raise ValueError("No visible lip rim in the master")
        origin[k] = np.interp(stations, stations[rays], h)
    # A recorded gap is a visible interval. A tiny overlap at rest must
    # remain sealed even when the inner wall is behind the leading edge.
    opened = smooth(.15, 1.25, gap)
    spread = gap + (origin[1]-origin[0])*(1.-opened)
    goal = origin.mean(0) + line + np.array([[-.5], [.5]])*spread
    return opened, goal


def register_shifts(values, confidence, pixels, fps):
    """Estimate the registration error against the same rigid edge.

    A landmark at a partly covered incisor may jump by the whole
    exposed height. Fit the slowly changing difference between the two
    observations, never filter the articulation itself. The temporal
    prior concerns displacement in the capture clock. In an interval
    with no evidence, return to the measured lip contours alone.
    """
    if not (np.isfinite(fps) and fps > 0. and np.all(pixels > 0.)):
        raise ValueError("Invalid scale or frame rate for incisor registration")
    n = len(values)
    result = np.zeros_like(values)
    clear = np.min(confidence, axis=1) > .8
    if np.count_nonzero(clear) < 3:
        return result
    middle = np.median(values[clear], axis=0)
    scatter = 1.4826*np.median(np.abs(values[clear]-middle), axis=0)
    sigma = np.maximum(1./pixels[:, None], scatter)
    support = confidence / (1. + ((values-middle)/(2.5*sigma))**2)
    d = diags([1., -2., 1.], [0, 1, 2], shape=(n-2, n))
    bending = (.026*fps)**4 * (d.T @ d)
    for k in range(2):
        trust = support[:, k]
        home = (1.-confidence[:, k])**2
        system = diags(trust+home) + bending
        result[:, k] = splu(system.tocsc()).solve(trust*values[:, k])
    return result


def registration(patch, cut, samples, pixels, fps):
    """Place the two observed rolls against the actor's fixed upper teeth."""
    values = np.zeros((len(samples), 2))
    confidence = samples[:, [5, 9]].copy()
    for i, row in enumerate(samples):
        if row[5] <= 0.:
            continue
        eye = Exposure(row)
        _, x, gap, line = rim_targets(patch, eye, np.zeros_like(patch.p))
        centre = eye.dx
        if not (np.all(np.diff(x) > 0.) and x[0] < centre-3. < centre+3. < x[-1]):
            confidence[i] = 0.
            continue
        _, goal = visible_rim(patch, eye.axes, gap, line)
        # Match the median over the same six-millimetre strip used in
        # aperture.observe, even with a small central diastema.
        probes = np.linspace(centre-3., centre+3., 25)
        upper, lower = [np.median(np.interp(probes, x, y)) for y in goal]
        edge = (cut-patch.center) @ eye.down
        values[i, 0] = edge-row[4]-upper
        values[i, 1] = edge+row[8]+row[6]-lower
    shifts = register_shifts(values, confidence, pixels, fps)
    # When no intervening gap can be measured, transport both edges
    # together. A single observed edge says nothing about the jaw.
    shifts[:, 1] = shifts[:, 0] + confidence[:, 1]*(shifts[:, 1]-shifts[:, 0])
    return shifts


def anchor_shift(x, opened, centre, shift):
    """A closed contact and the slope at either corner are invariant."""
    if not (x[0] < centre-3. and centre+3. < x[-1]):
        return np.zeros((2, len(x)))
    weight = smooth(x[0], centre-3., x)*smooth(x[-1], centre+3., x)
    return shift[:, None]*(weight*opened)


def solve(patch, prior, measured, corners, cameras, i, pigment_mm, *, shift=None):
    """Alternate visible edge correspondence and a sparse surface solve."""
    exposure = Exposure(corners)
    axes = exposure.axes
    initial, force, weight = guides(patch, prior, measured, exposure, cameras, i)
    diagonal = .09*patch.mass[:, None] + 1.4*weight
    source = diagonal*initial + 1.4*force
    target, x, gap, line = rim_targets(patch, exposure, initial)
    anchor = np.ones(2*COUNT)
    anchor[[0, COUNT-1, COUNT, -1]] = 2.
    strength = anchor[:, None] * np.array([1.5, 6.5, .15])
    skin, height = border(patch, exposure, initial, pigment_mm)
    height = material_border(patch, height, measured.colour, i)
    load = .52 * exposure.outer_confidence * skin * patch.mass
    diagonal[:, 1] += load
    source[:, 1] += load*height
    rim = patch.rim_map
    matrices = [(patch.penalty + diags(diagonal[:, j])
                 + rim.T @ diags(strength[:, j]) @ rim).tocsc() for j in range(3)]
    if measured.colour is not None:
        edge = measured.colour
        # The semantic mask gives a broad support band. The colour
        # transition locates the actual surface inside it.
        width = (patch.seam[-1, 0]-patch.seam[0, 0]) / (COUNT-1)
        support = edge.weight[i]*width/.50**2
        extra = edge.binding.T @ diags(support)
        matrices[1] = (matrices[1] + extra @ edge.binding).tocsc()
        source[:, 1] += extra @ edge.down[i]
    horizontal, vertical = map(splu, matrices[:2])
    opened, goal = visible_rim(patch, axes, gap, line)
    if shift is not None:
        correction = anchor_shift(x, opened, exposure.dx, shift)
        goal += correction
        target[:, 1] += correction.ravel()
    field = prior.copy()
    baseline = target[:, 1].copy()
    update = np.empty_like(initial)
    for it in range(5):
        rhs = source.copy()
        if it:
            rhs += patch.bending(field+patch.p) @ axes.T
            posed = (patch.p+field) @ axes.T
            for k, band in enumerate(patch.bands):
                rays, h = front_edge(posed, band, x, k)
                error = np.zeros(COUNT)
                error[rays] = goal[k, rays]-h
                change = .9*opened*gaussian_filter1d(error, .82, mode="nearest")
                at = slice(COUNT*k, COUNT*(k+1))
                target[at, 1] = baseline[at] + .93*(target[at, 1]-baseline[at]+change)
        sample, difference, jac, trust = profile(patch, measured, i, exposure, field)
        h = sample.multiply(jac[:, None])
        weights = 2.7*trust
        depth = difference + h @ (field @ axes[2])
        rhs += rim.T @ (strength*target)
        update[:, 0] = horizontal.solve(rhs[:, 0])
        update[:, 1] = vertical.solve(rhs[:, 1])
        matrix = matrices[2] + h.T @ diags(weights) @ h
        update[:, 2] = splu(matrix.tocsc()).solve(rhs[:, 2] + h.T @ (weights*depth))
        field = .06*field + .94*(update @ exposure.inverse.T)
    return patch.constrain(field)
