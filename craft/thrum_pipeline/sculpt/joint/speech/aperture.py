"""What the camera saw of the moving lip edges and incisors of one performance.

Distances are in millimetres in the plane of the face. The camera axes let the
viewer compare those observations with the current three-dimensional mouth.
These measurements accompany the recorded line only. They are never examples
for the model that voices unfilmed text.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import tempfile

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..filmed import KEEP, REST

COUNT = 33
CENTRE = COUNT // 2
FIELDS = ("top", "bottom", "upper", "lower", "upper_high", "lower_high")
# down (3), three (reading, confidence) pairs, opening and centreline
# across the image (33 each), right (3), and two endpoints with confidence.
COLUMNS = 3 + 6 + 2 * COUNT + 3 + 3
# Calibrated films carry the fraction of the central enamel/lip boundary
# in common. Older recordings and films without a calibrated view do not.
WITH_CONTACT = COLUMNS + 1
BORDER = 9
WITH_BORDER = WITH_CONTACT + 1 + 2 * BORDER
# Film strips run between the projected seam endpoints. The separate
# corner tracker can place the visible crease beyond these measurements.
WITH_RAYS = WITH_BORDER + 2
MEASURED = (COLUMNS, WITH_CONTACT, WITH_BORDER, WITH_RAYS)
# Registered displacements are computed after actor scaling, never cached
# with the original measurements. Older and uncalibrated takes still play.
WITH_MOTION = WITH_RAYS + 5 + COUNT + 2 * BORDER
WIDTHS = MEASURED + (WITH_MOTION,)
VERSION = 9


@lru_cache(maxsize=1)
def rim() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Only keep the template vertices and shape bases along the two inner edges."""
    from ..face_reader import HEAD
    from ..model import Skin
    from ..lip_boundary import lip_loop

    skin = Skin()
    head, body = skin.adapter.compute_head_correspondence()
    lookup = dict(zip(body.tolist(), head.tolist()))
    sample = lambda chain: chain[np.rint(np.linspace(0, len(chain) - 1, COUNT)).astype(int)]
    at = np.array([[lookup[int(v)] for v in skin.index[sample(chain)]] for chain in lip_loop(skin)])
    with np.load(HEAD, allow_pickle=True) as data:
        return (data["template_vertex_positions"][at].copy(), data["vertex_identity_basis"][:, at].copy(),
                data["expression_basis"][:, at].copy())


def projection(track: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Image positions, pixels per millimetre and the two local derivatives of projection."""
    base, identity, shapes = rim()
    p = base + np.tensordot(track["beta"], identity, 1) + np.tensordot(track["psi"], shapes, 1)
    turn, focal = track["turn"], float(track["focal"])
    q = np.einsum("tijk,tlk->tijl", p, turn) + track["place"][:, None, None, :]
    if not np.all(np.isfinite(q)) or np.any(q[..., 2] <= 0) or not np.isfinite(focal) or focal <= 0:
        raise ValueError("Invalid mouth projection")
    xy = q[..., :2] / q[..., 2:]
    centre = xy[:, :, CENTRE].mean(1)
    right = turn[:, 0] - centre[:, :1] * turn[:, 2]
    down = turn[:, 1] - centre[:, 1:] * turn[:, 2]
    return xy * focal + np.asarray(track["size"])[::-1] / 2, focal / q[..., 2].mean((1, 2)) / 1000, down, right


def observe(mask: np.ndarray, box: np.ndarray, points: np.ndarray, px: float) -> np.ndarray:
    """One wide reading over the central incisors, then narrow strips left to right."""
    from ..lip_boundary import middle

    left, top, size = box
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1] or not np.isfinite(box).all() or size <= 0 or px <= 0:
        raise ValueError("Invalid segmentation crop")
    scale = len(mask) / size
    p = (points - [left, top] + .5) * scale - .5
    x = p[..., 0].mean(0)
    mm = px * scale
    readings = []
    # Read the actual projected strip. Alternating template vertices are
    # several millimetres apart in the centre and concentrated at the
    # ends. Their interpolated chords used to replace the lip roll.
    rays = np.linspace(x[0], x[-1], COUNT)
    half = max(.5, .5*(rays[-1]-rays[0])/(COUNT-1))
    for i, u in enumerate(np.r_[x[CENTRE], rays]):
        width = half if i else 3 * mm
        if width <= u < len(mask) - width - 1:
            line = middle(mask, u, width)
            readings.append([line[k] for k in FIELDS])
        else:
            readings.append([None] * len(FIELDS))
    marks = np.asarray(readings, dtype=float)
    marks[:, :4] -= p[:, CENTRE, 1].mean() + .5
    return marks / mm


def outer_edges(mask, box, points, px, centre):
    """Where the two outer borders lie relative to the measured aperture.

    Use equal image intervals as for the inner contours. The physical
    corner itself has no exposed ribbon of lip, so sample only inboard.
    Reject incomplete views instead of extrapolating colour over the chin.
    Values are camera-down millimetres. A blank observation has zero weight.
    """
    from ..filmed import UPPER_LIP, LOWER_LIP

    l, t, size = box
    scale = len(mask) / size
    mm = px * scale
    a, b = points[:, (0, -1), 0].mean(0)
    x = np.linspace(a, b, BORDER+2)[1:-1]
    places = (x - l + .5) * scale - .5
    middle = (points[:, CENTRE, 1].mean() - t + .5) * scale
    empty = np.full((2, BORDER), np.nan)
    if a >= b or not np.isfinite(places).all() or mm <= 0:
        return empty
    found = empty.copy()
    for i, u in enumerate(places):
        if not mm <= u < len(mask) - mm - 1:
            continue
        band = mask[:, round(u-mm):round(u+mm)+1]
        for j, label in enumerate((UPPER_LIP, LOWER_LIP)):
            pixels = band == label
            ok = pixels.any(0)
            if ok.sum() <= .6 * band.shape[1]:
                continue
            edge = len(mask)-pixels[::-1].argmax(0) if j else pixels.argmax(0)
            found[j, i] = (np.median(edge[ok]) - middle) / mm - centre
    return found


def outer_track(rows, sigma, gap):
    """Filter lip thickness on the same exposure clock as the inner edges.

    A vowel can open in one exposure. Filtering the two outer positions
    while keeping the measured inner gap then thins both lips on that
    vowel and inflates them on its closed neighbour. Remove the local
    half gap before filtering and put back that frame's exact opening.
    """
    x = np.linspace(0., COUNT-1, BORDER+2)[1:-1]
    widths = np.stack([np.interp(x, np.arange(COUNT), row) for row in gap])
    half = widths[:, None, :] * np.array([-.5, .5])[None, :, None]
    observations = np.asarray(rows, dtype=float) - half
    present = np.isfinite(observations)
    count = present.sum(2)
    # A missing extreme column cannot pull the whole border sideways.
    ok = (count >= BORDER-1).all(1) & present[:, :, 1:-1].all((1,2))
    visible = present & ok[:,None,None]
    filt = lambda x: gaussian_filter1d(x, sigma, axis=0, mode="nearest")
    samples = filt(np.where(visible, observations, 0.))
    weight = filt(visible.astype(float))
    target = np.divide(samples, weight, out=np.zeros_like(samples), where=weight>0)
    # When a single outside column is missing throughout, keep its
    # adjacent height. The measured span tapers to zero at either end.
    for i, j in ((0,1),(-1,-2)):
        target[:,:,i] = np.where(weight[:,:,i] > 0, target[:,:,i], target[:,:,j])
    # A fully supported Gaussian sum can be one ULP above one.
    support = np.clip(filt(ok.astype(float)), 0., 1.)
    target = np.where(support[:,None,None] > 0, target + half, 0.)
    return np.column_stack([support, target.reshape(len(target), -1)])


def incisor_contact(mask, box, centre, px):
    """Fraction of the central strip where upper enamel meets the lower lip.

    This event is distinct from seeing the complete cutting edge. With a
    lip against the tooth its height is censored, even at full contact.
    Measure the shared boundary before interpolating any missing heights.
    """
    from ..filmed import UPPER_LIP, LOWER_LIP, UPPER_TEETH

    left, _, size = box
    scale = len(mask) / size
    x = (centre - left + .5) * scale - .5
    width = 3 * px * scale  # identical central rays to observe()
    if not width <= x < len(mask) - width - 1:
        return 0.
    columns = mask[:, round(x-width):round(x+width)+1]
    valid = (columns == UPPER_LIP).any(0) & (columns == LOWER_LIP).any(0)
    if not valid.any():
        return 0.
    shared = (columns[:-1] == UPPER_TEETH) & (columns[1:] == LOWER_LIP)
    return float(shared.any(0)[valid].mean())


def extend(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Extend across gaps for interpolation. A missing reading still has zero confidence."""
    ids = np.flatnonzero(valid)
    return np.interp(np.arange(len(valid)), ids, values[ids]) if len(ids) else np.zeros(len(valid))


def cutting_edges(image, mask, box, centre, pixels):
    """Read both edges at common, unobstructed columns of the original film.

    The colour of a shadowed lower incisor can resemble the inner lip. Its
    length is still measurable if there is a clear dark gap above it. Use
    the same optical boundaries as the rigid dental fit and require both
    sides of the centre ray. An isolated glint cannot locate the jaw.
    """
    from ..mouth_edges import refine, visible

    from .rim_colour import shadow

    columns = [visible(mask, box, centre, pixels, upper=k) for k in (True, False)]

    def edge(upper):
        x, y = columns[0 if upper else 1]
        keep = abs(x) <= 3.+.5/pixels
        return refine(image, centre, pixels, (x[keep], y[keep]), upper=upper)

    x, top = edge(True)
    if not len(x):
        return shadow(image, centre, pixels, columns)
    y, bottom = edge(False)
    common, a, b = np.intersect1d(x, y, assume_unique=True, return_indices=True)
    gap = bottom[b] - top[a]
    valid = (gap*pixels > 1.) & (abs(common) <= 3.)
    if valid.sum() < max(4, 3*pixels):
        return shadow(image, centre, pixels, columns)
    # More than half the central strip must resolve both edges, including
    # a shared patch on either side of the inter-incisor contact.
    support = common[valid]
    if support.min() >= -1. or support.max() <= 1.:
        return shadow(image, centre, pixels, columns)
    levels = np.stack((top[a[valid]], bottom[b[valid]]))
    mid = np.median(levels, axis=1)
    spread = np.median(abs(levels-mid[:, None]), axis=1)
    if np.max(spread)*pixels > 1. or (mid[1]-mid[0])*pixels <= 1.:
        return shadow(image, centre, pixels, columns)
    return mid


def register_edges(middle, edges, pixels):
    """Place measured tips between the corrected lips. Leave censored rows alone."""
    out = middle.copy()
    for row, tips, px in zip(out, edges, pixels, strict=True):
        if tips is None:
            continue
        top, bottom = row[:2]
        upper, lower = tips
        visible = np.array([upper-top, bottom-lower])
        if np.all(visible*px >= 1.):
            row[2:4] = tips
            row[4:] = visible
    return out


def exposures(centre: np.ndarray) -> np.ndarray:
    """An edge is informative only when it ends inside the mouth. In a slit
    filled by enamel we cannot tell where a hidden tooth actually ends.
    """
    top, bottom, upper, lower, shown_up, shown_low = centre.T
    gap = np.maximum(0, bottom - top)
    up, low = np.maximum(0, upper - top), np.maximum(0, bottom - lower)
    confidence = lambda shown, visible: np.nan_to_num(np.clip(shown, 0, 1) * np.clip(gap - visible, 0, 1))
    u, l = confidence(shown_up, up), confidence(shown_low, low)
    return np.column_stack([extend(up, u > 0), u, extend(low, l > 0), l,
                            extend(np.maximum(0, lower - upper), u*l > 0), u*l])


def profiles(points: np.ndarray, marks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resample the actual image at equal horizontal intervals. Mesh edges
    bunch up at the corners, so equal vertex numbers are not equal distances.
    """
    target = np.linspace(0, 1, COUNT)
    if len(marks) == COUNT:
        x = np.linspace(*points[:, [0, -1], 0].mean(0), COUNT)
    else:
        x = points[:, ::2, 0].mean(0)
    mid = marks[:, :2].mean(1)
    ok = np.flatnonzero(np.isfinite(mid))
    if len(ok) < 4 or x[-1] - x[0] < 1:
        raise ValueError("Too little of the lip contour is visible")
    t = (x - x[0]) / (x[-1] - x[0])
    valid = ok[np.argsort(t[ok])]
    order = np.argsort(t)
    gap = np.maximum(0, np.nan_to_num(marks[:, 1] - marks[:, 0]))
    return np.interp(target, t[order], gap[order]), np.interp(target, t[valid], mid[valid])

def corners(clip: Path, points: np.ndarray, mm: np.ndarray, marks: np.ndarray, fps: float, *, strips=None, boundary=None) -> np.ndarray:
    """Track the crease endpoints in the original frames. Remove a resting
    offset so that neutral does not inherit a detector's width bias.
    """
    from ..lip_boundary import line_end

    mid = points.mean(1)
    estimate = mid[:, [0, -1]].copy()
    ends = np.full((len(mid), 2), np.nan)
    stream = cv2.VideoCapture(str(clip))
    try:
        for i, unit in enumerate(mm):
            ok, image = stream.read()
            if not ok:
                raise ValueError(f"{clip.name} ended before frame {i}")
            if strips is not None:
                from . import rim_colour
                strips.append(rim_colour.strip(image, mid[i, CENTRE], unit, marks[i,0]))
            if boundary is not None:
                boundary(i, image)
            row = marks[i, 1:, :2].mean(1)
            where = np.flatnonzero(np.isfinite(row))
            if len(where) < 2:
                continue
            estimate[i, :, 1] = mid[i, CENTRE, 1] + row[where[[0, -1]]] * unit
            for j, side in enumerate((-1, 1)):
                hit = line_end(image[..., ::-1], estimate[i, j], side, unit)
                if hit is not None:
                    ends[i, j] = side * hit[0]
        if stream.grab():
            raise ValueError(f"{clip.name} is longer than its face track")
    finally:
        stream.release()
    offset = np.array([np.median(k[np.isfinite(k)]) if np.isfinite(k).any() else np.nan for k in ends[REST].T])
    relative = (estimate[..., 0] - mid[:, CENTRE, 0, None]) / mm[:, None] + ends - offset
    valid = np.isfinite(relative).all(1)
    if not valid.any():
        return np.zeros((len(mid), 3))
    span = np.column_stack([extend(k, valid) for k in relative.T])
    return np.column_stack([gaussian_filter1d(span, .022 * fps, axis=0, mode="nearest"), valid])


def ray_interval(points: np.ndarray, mm: np.ndarray) -> np.ndarray:
    """Positions of the first and last sample from profiles(), in mm.

    A head turn moves the middle seam point off the centre of the image
    interval. Keep the two signed distances, not just their difference.
    """
    horizontal = points[..., 0].mean(axis=1)
    interval = (horizontal[:, [0, -1]] - horizontal[:, CENTRE, None]) / mm[:, None]
    if not (np.isfinite(interval).all() and (interval[:, 0] < 0).all() and (interval[:, 1] > 0).all()):
        raise ValueError("The lip contours must span the measured centre")
    return interval


def measure(clip: Path, track: dict, segmented, *, markers=None, tongue=None, heights=None, clearance=None) -> np.ndarray:
    points, mm, down, right = projection(track)
    fps = float(track["fps"])
    boxes, parts = segmented["parts_box"], segmented["parts"]
    if len(points) < 2 or not (len(points) == len(parts) == len(boxes)) or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Mismatched frames or frame rate for {clip.name}")
    marks = np.stack([observe(m, b, p, k) for m, b, p, k in zip(parts, boxes, points, mm)])
    gap, centre = (np.stack(rows) for rows in zip(*(profiles(p, v[1:]) for p, v in zip(points, marks))))
    # The centreline is less stable than the distance between two edges.
    # Preserve the measured peaks of that distance, especially just before a seal.
    sigma = .022 * fps
    line = gaussian_filter1d(centre, sigma, axis=0, mode="nearest")
    strips = [] if "capture" in track else None
    sample = None
    if markers is not None:
        from . import lip_pixels, lingual
        if strips is None:
            raise ValueError("A calibrated multiview performance is required for lip landmarks")
        strips_rgb = [] if clearance is not None else None
        observed = lip_pixels.load(markers, len(gap), track["size"], fps)
        changes, edges, ceiling = [], [], []

        def sample(i, image):
            if tuple(image.shape[:2]) != tuple(track["size"]):
                raise ValueError("Different frontal panel dimensions")
            if tongue is not None:
                x = points[i, :, CENTRE, 0].mean()
                height = lingual.blade(image, parts[i], boxes[i], x, mm[i], strips=strips_rgb)
                tongue.append(height > 0)
                if heights is not None:
                    heights.append(height)
            mid = points[i, :, CENTRE].mean(0)
            edges.append(cutting_edges(image, parts[i], boxes[i], mid, mm[i]))
            ceiling.append(lip_pixels.enamel_ceiling(image, points[i], mm[i], gap[i], centre[i], marks[i,1:]))
            changes.append(lip_pixels.observe(image, points[i], mm[i], observed[i], gap[i], centre[i]))

    tips = corners(clip, points, mm, marks, fps, strips=strips, boundary=sample)
    middle = marks[:, 0]
    if sample is not None:
        if clearance is not None:
            clearance.extend(lingual.clearance(heights, strips_rgb))
        gap, line, middle = lip_pixels.adjust(gap, line, middle, changes, sigma, ceiling=ceiling)
    if strips is not None:
        # The wet edge and the enamel colour both observe the same mixed
        # pixels. The colour strip spans the original label, so it bounds
        # the remaining tooth, never a second loss from the new lip edge.
        from . import rim_colour
        middle = rim_colour.measured(middle, strips)
        if markers is not None:
            middle = register_edges(middle, edges, mm)
    result = np.column_stack([down, exposures(middle), gap, line, right, tips])
    if markers is not None:
        centre_x = points[:, :, CENTRE, 0].mean(1)
        contact = [incisor_contact(*p) for p in zip(parts, boxes, centre_x, mm)]
        outer = [outer_edges(*r) for r in zip(parts, boxes, points, mm, line[:, CENTRE])]
        result = np.column_stack([result, contact, outer_track(outer, sigma, gap), ray_interval(points, mm)])
    width = WITH_RAYS if markers is not None else COLUMNS
    if not np.isfinite(result).all() or result.shape != (len(points), width):
        raise ValueError(f"Bad lip track for {clip.name}")
    return result


def files(clip: Path, folder: Path, parts: Path | None = None):
    prefix = folder / clip.stem
    return (prefix.with_name(prefix.name + "_clean.npz"),
            parts or prefix.with_name(prefix.name + "_seen.npz"),
            prefix.with_name(prefix.name + "_aperture.npz"))


def build(clip: Path, *, folder: Path = KEEP, parts: Path | None = None,
          recover: bool = False, markers: Path | None = None) -> Path:
    clean, segmented, target = files(clip, folder, parts)
    if clean.stat().st_mtime_ns < clip.stat().st_mtime_ns:
        raise ValueError(f"Read the replacement film before measuring {clip.name}")
    tongue = [] if markers is not None else None
    heights = [] if markers is not None else None
    clearance = [] if markers is not None else None
    with np.load(clean) as f:
        if segmented.is_file() and segmented.stat().st_mtime_ns >= clip.stat().st_mtime_ns:
            with np.load(segmented) as s:
                rows = measure(clip, f, s, markers=markers, tongue=tongue, heights=heights, clearance=clearance)
        elif recover:
            from .. import face_reader, film_reader

            boxes = film_reader.squares(f)
            pictures, _ = face_reader.frames([clip])
            labels = film_reader.mouth_parts(pictures, boxes, local=True)
            del pictures
            rows = measure(clip, f, labels, markers=markers, tongue=tongue, heights=heights, clearance=clearance)
        else:
            raise ValueError(f"No current mouth labels for {clip.name}")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        tmp_path = Path(temp) / target.name
        extra = {} if tongue is None else dict(
            tongue=np.asarray(tongue, bool), blade=np.asarray(heights, np.float32),
            clearance=np.asarray(clearance, bool),
        )
        np.savez_compressed(tmp_path, values=rows.astype(np.float32), version=VERSION, **extra)
        # Replace only a completed file. The reader never sees part of a track.
        tmp_path.replace(target)
    return target


def checked(scale, rotation):
    rotation = np.asarray(rotation, dtype=float)
    if (not np.isscalar(scale) or not np.isfinite(scale) or scale <= 0.
            or rotation.shape != (3, 3) or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
            or np.linalg.det(rotation) <= 0.):
        raise ValueError("Invalid actor registration for the lip sample table")
    return float(scale), rotation


def registered_projection(track, basis):
    """Use the same measured millimetres for crown fitting and playback."""
    xy, px, down, right = projection(track)
    if basis is None:
        return xy, px, down, right
    scale, rotation = checked(basis["actorScale"], basis["headToActor"])
    return xy, px / scale, down @ rotation.T, right @ rotation.T


def on_actor(values: np.ndarray, scale: float, rotation: np.ndarray) -> np.ndarray:
    """Transport film-plane millimetres and projection axes together.

    Values do not yet include a time column. The four confidences and
    direction lengths are dimensionless. Keep the cached film unchanged.
    """
    scale, rotation = checked(scale, rotation)
    if values.ndim != 2 or values.shape[1] not in MEASURED:
        raise ValueError("Invalid lip sample table")
    out = values.astype(float, copy=True)
    right = 9 + 2 * COUNT
    for start in (0, right):
        axis = slice(start, start + 3)
        out[:, axis] = values[:, axis] @ rotation.T
    out[:, 3:9:2] *= scale
    out[:, 9:right] *= scale
    out[:, right+3:right+5] *= scale
    if out.shape[1] >= WITH_BORDER:
        out[:, WITH_CONTACT+1:] *= scale
    return out


def pack(values: np.ndarray, times: np.ndarray) -> dict:
    times = np.asarray(times)
    if (times.ndim != 1 or len(times) < 2 or values.shape not in tuple((len(times), width) for width in WIDTHS) or
            any(np.any((values[:, i] < 0) | (values[:, i] > 1)) for i in (COLUMNS, WITH_CONTACT)
                if i < values.shape[1]) or
            (values.shape[1] >= WITH_RAYS and (np.any(values[:, WITH_RAYS-2].round(4) >= 0)
                                               or np.any(values[:, WITH_RAYS-1].round(4) <= 0))) or
            (values.shape[1] == WITH_MOTION and np.any(values[:, WITH_RAYS] != 1.)) or
            not np.isfinite(values).all() or not np.isfinite(times).all() or np.any(np.diff(times.round(4)) <= 0)):
        raise ValueError("Invalid lip samples or clock")
    return {"mouth": np.column_stack([times, values]).round(4).tolist()}


def transfer(source: dict, target: dict, timing: tuple[np.ndarray, np.ndarray]) -> dict:
    """Keep the original samples. Retiming the knots preserves short closures
    and lets the viewer interpolate just once, even on a slow performance.
    """
    from .learn import carry

    if not source.get("mouth") or not source.get("film") or source["film"] != target.get("film"):
        return {}
    other, first = timing
    rows = np.asarray(source["mouth"], dtype=float)
    result = pack(rows[:, 1:], carry(rows[:, 0], first, other))
    if source.get("tongueClear"):
        windows = np.asarray(source["tongueClear"], float)
        result["tongueClear"] = carry(windows, first, other).round(4).tolist()
    if source.get("tongueLow"):
        windows = np.asarray(source["tongueLow"], float)
        result["tongueLow"] = carry(windows, first, other).round(4).tolist()
        if source.get("tongueBlade"):
            blade = np.asarray(source["tongueBlade"], float)
            if (blade.ndim != 2 or blade.shape[1] != 2 or not np.isfinite(blade).all()
                    or np.any((blade[:, 1] <= 0.) | (blade[:, 1] > 1.))):
                raise ValueError("Invalid visible tongue profile")
            times = carry(blade[:, 0], first, other).round(4)
            if np.any(np.diff(times) <= 0.):
                raise ValueError("Invalid clock for visible tongue profile")
            result["tongueBlade"] = np.column_stack((times, blade[:, 1])).tolist()
    return result


def tracking(clip: Path, *, folder: Path = KEEP):
    """Lip contours, blade sightings, heights and clearance evidence."""
    clean, parts, target = files(clip, folder)
    if not target.is_file() or not clean.is_file() or not clip.is_file():
        return None, None, None, None
    if any(f.is_file() and f.stat().st_mtime_ns > target.stat().st_mtime_ns for f in (clip, clean, parts)):
        return None, None, None, None
    with np.load(target) as f:
        if int(f["version"]) not in (1, 2, 4, 5, 6, 7, 8, VERSION):
            return None, None, None, None
        values = f["values"]
        tongue = f.get("tongue")
        if tongue is not None and (tongue.dtype != bool or tongue.shape != (len(values),)):
            raise ValueError(f"{clip.name} has mismatched tongue observations")
        heights = f.get("blade")
        if heights is not None:
            if (tongue is None or heights.shape != tongue.shape or not np.isfinite(heights).all()
                    or np.any((heights < 0.) | (heights > 1.)) or not np.array_equal(heights > 0., tongue)):
                raise ValueError(f"{clip.name} has mismatched visible tongue heights")
        clearance = f.get("clearance")
        if clearance is not None and (
            tongue is None or clearance.dtype != bool or clearance.shape != tongue.shape
            or np.any(tongue & ~clearance)
        ):
            raise ValueError(f"{clip.name} has mismatched tongue clearance")
        return values, tongue, heights, clearance


def observed(clip: Path, *, folder: Path = KEEP):
    return tracking(clip, folder=folder)[:3]


def observations(clip: Path, *, folder: Path = KEEP) -> tuple[np.ndarray | None, np.ndarray | None]:
    return observed(clip, folder=folder)[:2]


def load(clip: Path, *, folder: Path = KEEP) -> np.ndarray | None:
    return observations(clip, folder=folder)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--recover", action="store_true", help="use the cached local segmenter for older recordings missing their labels")
    parser.add_argument("--folder", type=Path, default=KEEP)
    args = parser.parse_args()
    for clip in args.clips:
        print(build(clip, folder=args.folder, recover=args.recover), flush=True)


if __name__ == "__main__":
    main()
