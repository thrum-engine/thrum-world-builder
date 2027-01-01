"""What the face does in a film of a whole person, to go along with the body's clip.

    python -m thrum_pipeline.sculpt.joint.mocap.acting <solved folder> <Clip>

The face is cut out and enlarged, and Google's landmark model reads it as in any other film (face_reader.py): 383 numbers that mean the same on every
character, counted from her own calm face at the start.

A film of a whole person does not show enough for that. With a mouth 30 pixels wide the reading looks right as points and frightening on a face, while the same
reader and a mouth of 170 pixels give a person. So a face goes on the page only from a film whose mouth is at least `MOUTH` pixels wide; head and body do not mind.
For a filmed smile the smaller image can still say when and how far the mouth widens,
lifts and opens. These three measurements blend the actor's own photographic poses.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from .clip import calm
from .look import _image, _task, film
from .rig import HOME

WIDE = 640  # pixels that the cut-out face film has a side
MOUTH = 100  # pixels from corner to corner that a mouth needs before what it does may go on a character
CORNERS = 61, 291  # of the mouth, in the landmark model


def cut(path: Path, face: np.ndarray) -> tuple[list[np.ndarray], float, float]:
    """The head in every picture, always the same window of the film, enlarged. Returns the pictures, how much larger, and pictures a second."""
    rgb, fps = film(path)
    lo, hi = np.nanmin(face, axis=(0, 1)), np.nanmax(face, axis=(0, 1))
    mid, half = (lo + hi) / 2, 0.75 * (hi - lo).max()
    k = WIDE / (2 * half)
    M = np.float32([[k, 0, WIDE / 2 - k * mid[0]], [0, k, WIDE / 2 - k * mid[1]]])
    return [cv2.warpAffine(p, M, (WIDE, WIDE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for p in rgb], k, fps


def read(path: Path, seen: dict, focal: float, log=print) -> dict:
    from .. import face_reader as g

    pictures, k, fps = cut(path, seen["face"])
    at, unsure, index = g.landmarks(pictures, follow=True)
    h, F = g.Head(index), len(at)
    lens = focal * k / WIDE
    keys = np.unique(np.linspace(0, F - 1, 14).astype(int))
    beta, logf, th, R, miss = g.fit(h, at[keys], unsure[keys], (WIDE, WIDE), lens=lens)
    logf = np.log(lens * WIDE)
    near = np.abs(np.arange(F)[:, None] - keys).argmin(1)
    each = [g.fit(h, at[[i]], unsure[[i]], (WIDE, WIDE), rounds=6, known=(beta, logf), start=(th[[near[i]]], R[[near[i]]])) for i in range(F)]
    th, miss = np.concatenate([e[2] for e in each]), np.concatenate([e[4] for e in each])
    log(f"[acting] face {np.ptp(at[:, h.rigid & (h.eye < 0), 0], axis=1).mean() / k:.0f} px wide in the film, read to {miss.mean() / k:.2f} px (worst picture {miss.max() / k:.2f})")
    return {"psi": th[:, : g.FACES], "gaze": th[:, g.FACES + 6 :].reshape(F, 2, 2), "miss": miss / k, "fps": fps, "points": at / k, "index": index}


def mouth(face: np.ndarray) -> float:
    """How wide the mouth is in the film, in pixels."""
    return float(np.nanmedian(np.linalg.norm(face[:, CORNERS[0], :2] - face[:, CORNERS[1], :2], axis=1)))


def smile_marks(points: np.ndarray) -> np.ndarray:
    """Width, corner lift and inner opening in local face coordinates.

    Eye width shortens with yaw, as does mouth width. Vertical distances
    are divided by a vertical length, from the nose to the chin.
    """
    p = np.asarray(points)
    eye = p[..., 263, :] - p[..., 33, :]
    scale = np.linalg.norm(eye, axis=-1).clip(.01)
    horizontal = eye / scale[..., None]
    vertical = horizontal[..., ::-1] * [-1, 1]

    def dot(v, w=vertical):
        return (v * w).sum(-1)

    height = dot(p[..., 152, :] - p[..., 2, :]).clip(.01)
    width = dot(p[..., 291, :] - p[..., 61, :], horizontal) / scale
    gap = dot(p[..., 14, :] - p[..., 13, :]) / height
    lift = dot((p[..., 13, :] + p[..., 14, :] - p[..., 61, :] - p[..., 291, :]) / 2) / height
    return np.stack((width, lift, gap), -1)


def smile_weights(measures: np.ndarray, poses: np.ndarray, fps: float) -> np.ndarray | None:
    """Nearest convex mixture of rest, closed smile and smile with teeth.

    The opening frames give the subject's own starting pose in the film.
    A turn away from the camera leaves no evidence for a new expression.
    """
    from scipy.ndimage import gaussian_filter1d

    if not np.isfinite(poses).all() or len(measures) < 3 or fps <= 0:
        return None
    start = max(3, round(.25 * fps))
    good = np.isfinite(measures).all(axis=1)
    if not good[:start].any():
        return None
    base = np.median(measures[:start][good[:start]], 0)
    edges = poses[1:] - poses[:1]
    if np.linalg.matrix_rank(edges) < 2:
        return None
    y = np.where(good[:, None], measures - base, 0)
    raw = y @ np.linalg.pinv(edges)
    # Interior, then each of the triangle's three edges. The closest of
    # these is the constrained fit, including at the vertices.
    choices = [raw]
    vertices = np.array([[0., 0.], [1., 0.], [0., 1.]])
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        edge = (b - a) @ edges
        t = ((y - a @ edges) @ edge / (edge @ edge)).clip(0, 1)
        choices.append(a + t[:, None] * (b - a))
    trial = np.array(choices)
    cost = np.sum((trial @ edges - y) ** 2, axis=-1)
    cost[0, (raw < 0).any(1) | (raw.sum(1) > 1)] = np.inf
    weights = trial[cost.argmin(0), np.arange(len(y))]
    # A wider mouth alone may be yaw, and a larger opening may be speech.
    # Only use a measured smile when both width and corner lift agree.
    evidence = good & (y[:, :2] > 0).all(1)
    weights[~evidence] = 0
    weights = gaussian_filter1d(weights, max(1., fps / 16), axis=0, mode="nearest")
    if weights.sum(1).max() < .5:
        return None
    return weights


def filmed_smile(home: Path, folder: Path, info: dict, log=print) -> dict | None:
    """The performance supplies the timing. Photographs supply the detail."""
    data = home.parent / "seen.npz"
    if not data.is_file():
        return None
    with np.load(data) as seen:
        face = seen["face"]
    poses = []
    with _task("Face", num_faces=1, min_face_detection_confidence=.3) as detector:
        for expression in ("Calm", "Smile", "SmileTeeth"):
            path = folder / (expression + ".jpg")
            if not path.is_file():
                return None
            image = cv2.imread(str(path))
            if image is None:
                return None
            result = detector.detect(_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            if not result.face_landmarks:
                return None
            poses.append(smile_marks(np.array([[p.x, p.y] for p in result.face_landmarks[0]]) * image.shape[1::-1]))
    weights = smile_weights(smile_marks(face), np.array(poses), info["fps"])
    if weights is None:
        return None
    log(f"[acting] {len(weights)} pictures of a smile, peak {weights.sum(1).max():.2f}")
    return {"from": info["from"], "rate": info["fps"] * info["rate"],
            "values": weights.round(4).tolist(), **({"clock": info["clock"]} if "clock" in info else {})}


def face_of(home: Path, name: str, log=print) -> dict | None:
    """What the page needs of it, or None: the numbers from picture to picture, away from the calm face that the film begins with."""
    f = home / f"{name}_face.npz"
    if not f.is_file():
        return None
    d = np.load(f)
    if (wide := mouth(np.load(home.parent / "seen.npz")["face"])) < MOUTH:
        log(f"[acting] {name}: the mouth is {wide:.0f} pixels wide in this film, too few for a face; the page keeps its own")
        return None
    psi, fps = d["psi"], float(d["fps"])
    psi = calm(psi - np.median(psi[:6], 0), fps, False, 6.0, 10.5)
    top = float(np.abs(psi).max())
    return {"data": np.rint(psi / top * 32767).astype("<i2").tobytes(), "row": {"file": f"{name}.face.bin", "samples": len(psi), "numbers": psi.shape[1], "fps": fps, "scale": top / 32767}}


if __name__ == "__main__":
    home, name = Path(sys.argv[1]), sys.argv[2]
    seen, now = dict(np.load(home.parent / "seen.npz")), np.load(home / "found.npz") if (home / "found.npz").is_file() else None
    path = HOME / home.parent.name.split("_")[0] / f"{home.parent.name}.mp4"
    long = float(np.exp(now["cam"][0])) if now is not None else float(np.load(home.parent / "floor.npy", allow_pickle=True).item().get("focal", 2500))
    np.savez_compressed(home / f"{name}_face.npz", **read(path, seen, long))
