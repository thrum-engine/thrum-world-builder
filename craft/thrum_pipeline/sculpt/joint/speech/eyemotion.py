"""Preserve a filmed squint without turning a turned head into a wink.

The oblique camera gives depth, but its far eyelids are foreshortened.
The normal solve can trade their vertical separation against brow motion.
Use the frontal silhouette for the *difference* of the two openings.
The common squint, blinks and eyebrows still come from the joint fit.
"""
from pathlib import Path

import numpy as np


# Face Landmarker, in anatomical left, right order. The three pairs at
# the middle of each lid avoid the high curvature at the canthi.
UPPER = np.array([[385, 386, 387], [158, 159, 160]])
LOWER = np.array([[380, 374, 373], [153, 145, 144]])


def strokes(delta: np.ndarray, peaks: list[int], lids: np.ndarray | None = None) -> np.ndarray:
    """Recover the closure removed for collision-free blink playback.

    Delta is the change in mean vertical aperture in mm after taking out
    the blinks. Each detected full blink provides its own closed reference.
    Stop on an unchanged exposure so we don't replay ordinary squint or a
    dip belonging to a neighbouring blink. A cropped stroke is left intact.
    """
    delta = np.asarray(delta, float)
    values = np.zeros_like(delta)
    for k, peak in enumerate(peaks):
        if not (0 <= peak < len(delta)) or not delta[peak] > 0:
            continue
        lo = (peaks[k - 1] + peak) // 2 + 1 if k else 0
        hi = (peak + peaks[k + 1]) // 2 if k + 1 < len(peaks) else len(delta) - 1
        i = j = peak
        while i > lo and delta[i - 1] > 0:
            i -= 1
        while j < hi and delta[j + 1] > 0:
            j += 1
        values[i:j + 1] = np.minimum(1, delta[i:j + 1] / delta[peak])
    if lids is not None:
        # A visible strip of eye rules out full closure even when the
        # expression fit would put the two lids on top of each other.
        # Compare each column with its own usual aperture. When the strip
        # vanishes completely, only the reconstructed stroke is available.
        observed = np.ma.masked_invalid(lid_height(lids))
        typical = np.ma.masked_less_equal(np.ma.median(observed, axis=0), 0)
        relative = np.ma.median((observed / typical).reshape(len(delta), -1), axis=1)
        values = np.minimum(values, np.clip(1 - relative.filled(0), 0, 1))
    return values


def lid_height(lids: np.ndarray) -> np.ndarray:
    return np.linalg.norm(lids[:, :, 1:-1, 0] - lids[:, :, 1:-1, 1], axis=-1)


def pack(at, closure) -> dict:
    """Use the same clock as the face, including a retimed second voice."""
    if not len(closure) or not np.any(closure):
        return {}
    if (len(at) != len(closure) or not np.isfinite(at).all() or
            not np.isfinite(closure).all() or np.any(np.diff(at) <= 0)):
        raise ValueError("Invalid blink exposure times or closure")
    return {"blinkTrack": [[round(float(t), 6), round(float(v), 4)] for t, v in zip(at, closure)]}


def gaps(points: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Lid separation in mm, measured across the local line of the eye."""
    if points.ndim != 3 or points.shape[1] < 388 or points.shape[2] < 2:
        raise ValueError("A frontal face track is required")
    if len(points) != len(pixels) or not np.isfinite(pixels).all() or np.any(pixels <= 0):
        raise ValueError("Invalid scale for the lid track")
    p = points[..., :2]
    across = p[:, [263, 133]] - p[:, [362, 33]]
    length = np.linalg.norm(across, axis=2, keepdims=True)
    along = np.divide(across, length, out=np.full_like(across, np.nan, dtype=float), where=length>1)
    down = along[..., ::-1] * [-1, 1]
    between = p[:, LOWER] - p[:, UPPER]
    return np.median((between * down[:, :, None]).sum(-1), axis=-1) / pixels[:, None]


def measured(path: Path, data: dict) -> np.ndarray:
    """Only take measurements from the exact frames used by this solve."""
    with np.load(path) as a:
        if not str(data["source"]).endswith(":" + str(a["source"])):
            raise ValueError("Face and eyelid tracks belong to different captures")
        points = a["points"][:, 0]
    distance = data["place"][:, 2]
    if np.any(distance <= 0):
        raise ValueError("Head behind the camera")
    return gaps(points, float(data["focal"]) / (1000 * distance))


def align(psi, apertures, rest, closed, matrix):
    """Minimum change of the eye coefficients preserving common mode and brow rows."""
    n = len(psi)
    if apertures.shape != (n, 2):
        raise ValueError("Lid and expression clocks differ")
    ok = np.isfinite(apertures).all(1)
    if not ok[rest].any():
        return psi
    # Compare motion about each eye's own rest. Calibrate as a difference
    # so pitch, gaze and a symmetric blink cancel. Keep genuine asymmetry.
    delta = apertures[:, 0] - apertures[:, 1]
    delta -= np.nanmedian(delta[rest])
    # The blink stroke is supplied by the separate lid rig in this interval.
    for i in closed:
        ok[max(0, i-2):i+5] = False
    current = psi @ (matrix[0] - matrix[1])
    correction = np.where(ok, delta - current, 0)
    # The minimum norm lift of one mm of asymmetry into the expression
    # basis. Its projections onto all other observed rows are zero.
    lift = np.linalg.pinv(matrix)
    return psi + correction[:, None] * ((lift[:, 0] - lift[:, 1]) / 2)

