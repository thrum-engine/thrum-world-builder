"""Read faces in pictures or footage as numbers that mean the same on every character.

    python -m thrum_pipeline.sculpt.joint.face_reader clip.mp4 --out read.npz
    python -m thrum_pipeline.sculpt.joint.face_reader neutral.png smile.png laugh.png --out read.npz

Google's landmark model (GLR, Apache 2.0) finds 729 points of its head model in each picture. A least-squares fit then explains
those points: one head shape and one lens for the whole set, and for each picture its expression (383 numbers), pose and gaze.
All pictures of one call must show the same person. A face counts relative to that person's own resting face, never on its own.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ...contract import ROOT

GNM = ROOT / ".cache" / "gnm"
HEAD = GNM / "models" / "gnm_head_v4.npz"
FINDER = GNM / "prediction_models" / "google" / "glr-v4" / "tfLite" / "glr_head_large_v4_0" / "1"
SHAPES, FACES = 253, 383


def frames(paths: list[Path]) -> tuple[list[np.ndarray], float]:
    """Pictures as RGB arrays, and frames per second for footage (0 for stills)."""
    if len(paths) == 1 and paths[0].suffix.lower() in (".mp4", ".mov", ".webm"):
        film, out = cv2.VideoCapture(str(paths[0])), []
        try:
            while (got := film.read())[0]:
                out.append(cv2.cvtColor(got[1], cv2.COLOR_BGR2RGB))
            if not out:
                raise ValueError(f"No readable frames in {paths[0]}")
            return out, float(film.get(cv2.CAP_PROP_FPS))
        finally:
            film.release()
    if not paths:
        raise ValueError("No pictures supplied for the face reader")
    out = []
    for path in paths:
        picture = cv2.imread(str(path))
        if picture is None:
            raise ValueError(f"Cannot read face picture {path}")
        out.append(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
    return [cv2.resize(p, None, fx=(k := 2048 / max(p.shape)), fy=k, interpolation=cv2.INTER_AREA) if max(p.shape) > 2048 else p for p in out], 0.0


def landmarks(pictures: list[np.ndarray], follow: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points in pixels (F, 729, 2), how unsure each is (F, 729), and which head-model vertices they are."""
    if str(GNM) not in sys.path:
        sys.path.insert(0, str(GNM))
    from gnm.prediction.predictors import landmarks as finder
    from gnm.prediction.predictors.backends import tflite

    net = finder.LandmarkModel.from_custom_dir(str(FINDER), backend_options=tflite.TFLiteOptions(accelerator="gpu"))
    at, unsure, window = [], [], None
    for picture in pictures:
        first = window is None or not follow
        found = net.predict_from_rois([picture], [net.full_image_roi(picture) if first else window], refinement_steps=2 if first else 0)
        at.append(found.image_coordinates[0])
        unsure.append(found.image_sigmas[0][:, 0])
        window = net.roi_from_points(at[-1], image_size=(picture.shape[1], picture.shape[0]), clip_to_image=False)
    return np.array(at, np.float64), np.array(unsure, np.float64), np.asarray(net.decoder.metadata.landmark_indices)


class Head:
    """The head model at the landmark vertices only."""

    def __init__(self, index: np.ndarray) -> None:
        d = np.load(HEAD, allow_pickle=True)
        self.index = index
        self.mean = d["template_vertex_positions"].astype(np.float64)[index]
        self.shape = d["vertex_identity_basis"].astype(np.float64)[:, index]
        self.face = d["expression_basis"].astype(np.float64)[:, index]
        self.joint, self.joint_shape = d["template_joint_positions"].astype(np.float64), d["joint_identity_basis"].astype(np.float64)
        w = d["skinning_weights"].astype(np.float64)[:, index]
        self.eye = np.where(w[2] > 0.5, 0, np.where(w[3] > 0.5, 1, -1))
        self.rigid = (w[1] + w[2] + w[3]) > 0.97  # points on the neck move with a pose we do not model


def _step(h: Head, x2: np.ndarray, unsure: np.ndarray, centre: np.ndarray, focal: float, beta: np.ndarray, th: np.ndarray, R: np.ndarray, outlier: float):
    """One picture's residual and derivatives: own numbers (expression, turn, place, gaze) and shared ones (shape, lens)."""
    n = len(h.index)
    psi, tv, gaze = th[:FACES], th[FACES + 3 : FACES + 6], th[FACES + 6 :].reshape(2, 2)
    x = h.mean + np.tensordot(beta, h.shape, 1) + np.tensordot(psi, h.face, 1)
    Je, Jb, Jg = h.face.copy(), h.shape.copy(), np.zeros((4, n, 3))
    for s in (0, 1):
        m = h.eye == s
        pivot = h.joint[2 + s] + np.tensordot(beta, h.joint_shape[:, 2 + s], 1)
        Q = Rotation.from_euler("yx", gaze[s]).as_matrix()
        rel = x[m] - pivot
        x[m] = rel @ Q.T + pivot
        Je[:, m] = Je[:, m] @ Q.T
        lift = h.joint_shape[:, 2 + s][:, None]
        Jb[:, m] = (Jb[:, m] - lift) @ Q.T + lift
        for a in (0, 1):
            d = gaze[s].copy()
            d[a] += 1e-4
            Jg[2 * s + a][m] = (rel @ Rotation.from_euler("yx", d).as_matrix().T - rel @ Q.T) / 1e-4
    turned = x @ R.T
    y = turned + tv
    z = y[:, 2]
    u = focal * y[:, :2] / z[:, None] + centre
    r = u - x2
    w0 = h.rigid / np.maximum(unsure, 0.35) ** 2
    w = np.sqrt(w0) / (1 + (r**2).sum(1) * w0 / outlier**2)  # Geman-McClure: a few badly found points cannot pull the fit
    dp = np.zeros((n, 2, 3))
    dp[:, 0, 0] = dp[:, 1, 1] = focal / z
    dp[:, 0, 2], dp[:, 1, 2] = -focal * y[:, 0] / z**2, -focal * y[:, 1] / z**2
    D = np.einsum("nij,jk->nik", dp, R)
    spin = np.zeros((n, 3, 3))
    spin[:, 0, 1], spin[:, 0, 2], spin[:, 1, 0] = turned[:, 2], -turned[:, 1], -turned[:, 2]
    spin[:, 1, 2], spin[:, 2, 0], spin[:, 2, 1] = turned[:, 0], turned[:, 1], -turned[:, 0]
    own = np.concatenate([np.einsum("nij,mnj->nim", D, Je), np.einsum("nij,njk->nik", dp, spin), dp, np.einsum("nij,mnj->nim", D, Jg)], 2)
    shared = np.concatenate([np.einsum("nij,mnj->nim", D, Jb), (u - centre)[..., None]], 2)
    seen = h.rigid & (unsure < 2)
    miss = float(np.sqrt((r[seen] ** 2).sum(1).mean())) if seen.any() else np.nan
    k = w[:, None, None]
    return (own * k).reshape(2 * n, -1), (shared * k).reshape(2 * n, -1), (r * w[:, None]).ravel(), miss


def fit(h: Head, at: np.ndarray, unsure: np.ndarray, size: tuple[int, int], *, lens: float = 1.25, rounds: int = 14, outlier: float = 6.0, known=None, start=None):
    """Explain a few pictures together. `known` holds an earlier (shape, log focal) to keep; `start` an earlier (numbers, turns)."""
    H, W = size
    centre, K = np.array([W / 2, H / 2]), len(at)
    guess = np.log(lens * max(H, W))
    beta, logf = known if known is not None else (np.zeros(SHAPES), guess)
    if start is None:
        th, R = np.zeros((K, FACES + 10)), np.zeros((K, 3, 3))
        cam = np.array([[np.exp(logf), 0, centre[0]], [0, np.exp(logf), centre[1]], [0, 0, 1.0]])
        for k in range(K):
            m = h.rigid & (h.eye < 0) & (unsure[k] < np.percentile(unsure[k], 60))
            _, turn, place = cv2.solvePnP(h.mean[m], at[k][m], cam, None, flags=cv2.SOLVEPNP_SQPNP)
            R[k], th[k, FACES + 3 : FACES + 6] = cv2.Rodrigues(turn)[0], place[:, 0]
    else:
        th, R = start[0].copy(), start[1].copy()
    prior = np.concatenate([np.ones(FACES), np.zeros(6), np.full(4, 0.5)])  # the model's numbers are spread like a unit normal
    last = np.inf
    for _ in range(rounds):
        S, g, parts, miss = np.zeros((SHAPES + 1, SHAPES + 1)), np.zeros(SHAPES + 1), [], []
        for k in range(K):
            J, Js, r, e = _step(h, at[k], unsure[k], centre, np.exp(logf), beta, th[k], R[k], outlier)
            miss.append(e)
            A = J.T @ J + np.diag(prior + 1e-6)
            b = J.T @ r + prior * np.r_[th[k, :FACES], np.zeros(6), th[k, FACES + 6 :]]
            if known is not None:
                parts.append((np.linalg.solve(A, b), None))
                continue
            C = J.T @ Js
            q = np.linalg.solve(A, np.column_stack([b, C]))
            parts.append((q[:, 0], q[:, 1:]))
            S += Js.T @ Js - C.T @ q[:, 1:]
            g += Js.T @ r - C.T @ q[:, 0]
        shared = None
        if known is None:
            S[np.arange(SHAPES), np.arange(SHAPES)] += 1
            g[:SHAPES] += beta
            S[-1, -1] += 1 / 0.15**2
            g[-1] += (logf - guess) / 0.15**2
            shared = np.linalg.solve(S, g)
            beta, logf = beta - shared[:SHAPES], logf - shared[-1]
        for k, (own, link) in enumerate(parts):
            d = own if link is None else own - link @ shared
            th[k, :FACES] -= d[:FACES]
            R[k] = Rotation.from_rotvec(-d[FACES : FACES + 3]).as_matrix() @ R[k]
            th[k, FACES + 3 :] -= d[FACES + 3 :]
        now = float(np.mean(miss))
        if abs(last - now) < 1e-4:
            break
        last = now
    return beta, logf, th, R, np.array(miss)


def read(paths: list[Path], log=print) -> dict:
    """Everything a set of pictures or a clip of one person says about their face."""
    t = time.monotonic()
    pictures, fps = frames(paths)
    if len({p.shape for p in pictures}) > 1:
        raise ValueError("All pictures of one person must have the same size")
    size = pictures[0].shape[:2]
    at, unsure, index = landmarks(pictures, follow=fps > 0)
    log(f"[faces] {len(at)} pictures, points found in {time.monotonic() - t:.0f}s")
    h, F = Head(index), len(at)
    # The points come from a window of 448 pixels, so work at that size whatever the picture's own.
    scale = min(1.0, 448 / np.ptp(at[:, h.rigid & (h.eye < 0)], axis=1).max())
    at, unsure, view = at * scale, unsure * scale, (size[0] * scale, size[1] * scale)
    keys = np.unique(np.linspace(0, F - 1, min(F, 12)).astype(int))
    beta, logf, th, R, miss = fit(h, at[keys], unsure[keys], view)
    if len(keys) < F:
        near = np.abs(np.arange(F)[:, None] - keys).argmin(1)
        each = [fit(h, at[[i]], unsure[[i]], view, rounds=6, known=(beta, logf), start=(th[[near[i]]], R[[near[i]]])) for i in range(F)]
        th, R, miss = np.concatenate([e[2] for e in each]), np.concatenate([e[3] for e in each]), np.concatenate([e[4] for e in each])
    wide = float(np.ptp(at[:, h.rigid & (h.eye < 0), 0], axis=1).mean())
    log(f"[faces] fitted in {time.monotonic() - t:.0f}s, off by {miss.mean():.2f} px on a face {wide:.0f} px wide (worst picture {miss.max():.2f})")
    return {"names": np.array([p.stem for p in paths] if fps == 0 else [f"{paths[0].stem}:{i}" for i in range(F)]), "psi": th[:, :FACES], "gaze": th[:, FACES + 6 :].reshape(F, 2, 2),
            "turn": R, "place": th[:, FACES + 3 : FACES + 6], "beta": beta, "focal": np.exp(logf) / scale, "miss": miss, "miss_mm": miss / np.exp(logf) * np.abs(th[:, FACES + 5]) * 1e3,
            "wide": wide, "fps": fps, "size": np.array(size), "points": at / scale, "unsure": unsure / scale, "index": index}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pictures", type=Path, nargs="+", help="One clip, or several pictures of one person")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **read(a.pictures))
