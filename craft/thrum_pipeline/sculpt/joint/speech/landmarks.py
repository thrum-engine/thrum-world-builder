"""Track a single facial performance through each camera independently.

Each panel has its own MediaPipe VIDEO tracker. Store original frame times and
panel-local pixels. The z channel is learned relative depth, never stereo depth.
Missing faces stay missing. A one-panel read is useful for a control or review,
but cannot pass as a multi-camera capture.

    python -m thrum_pipeline.sculpt.joint.speech.landmarks take.mp4 output --slate angles.json
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from ....contract import ROOT
from ..mocap.recording import current, digest, writing

MODEL = ROOT / ".cache/face_landmarker.task"
COUNT, SHAPES = 478, 52


def rectangles(size, slate=None):
    """Panel selection comes from capture metadata, never face ordering."""
    w, h = size
    if slate is None:
        return [[0, 0, w, h]]
    if slate["size"] != [w, h] or slate.get("version") != 1:
        raise ValueError("The clip has a different frame or slate version")
    views = slate["views"]
    if len(views) < 2 or views[0]["yaw"] != 0 or len({v["yaw"] for v in views}) != len(views):
        raise ValueError("Use a front view and distinct additional angles")
    panels = []
    for view in views:
        if not all(isinstance(q, int) for q in view["panel"]):
            raise ValueError("Calibration must use integer pixels")
        x, y, a, b = view["panel"]
        if min(x, y) < 0 or min(a, b) <= 0 or x+a > w or y+b > h:
            raise ValueError("Face panel outside the capture")
        for u, v, c, d in panels:
            if x < u+c and x+a > u and y < v+d and y+b > v:
                raise ValueError("Face panels overlap")
        panels.append([x, y, a, b])
    return panels


def frame(result, width, height):
    """Retain the exact 478 marker indices and names used by Google's tools."""
    if not result.face_landmarks:
        return None
    xyz = np.asarray([[p.x*width, p.y*height, p.z*width] for p in result.face_landmarks[0]], np.float32)
    scores = result.face_blendshapes[0]
    names = tuple(q.category_name for q in scores)
    shape = np.array([q.score for q in scores], np.float32)
    pose = np.asarray(result.facial_transformation_matrixes[0], np.float32).copy()
    if xyz.shape != (COUNT, 3) or pose.shape != (4, 4) or len(set(names)) != SHAPES:
        raise ValueError("Expected 478 landmarks, 52 unique expression scores and a 4x4 pose")
    if not all(np.isfinite(a).all() for a in (xyz, pose, shape)):
        return None
    return names, xyz, shape, pose


def track(movie: Path, rects, fps, model: Path, *, video=True):
    import cv2
    import mediapipe as mp

    v = mp.tasks.vision
    opts = v.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=v.RunningMode.VIDEO if video else v.RunningMode.IMAGE,
        num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    capture = cv2.VideoCapture(str(movie))
    points, scores, matrices, stamps, names = [], [], [], [], None
    with ExitStack() as stack:
        stack.callback(capture.release)
        detectors = [stack.enter_context(v.FaceLandmarker.create_from_options(opts)) for _ in rects]
        while True:
            ok, image = capture.read()
            if not ok:
                break
            ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if not np.isfinite(ms) or ms < 0 or (stamps and round(ms) <= round(stamps[-1])):
                raise ValueError("Missing or repeated frame timestamps")
            stamps.append(ms)
            xyz = np.full((len(rects), COUNT, 3), np.nan, np.float32)
            pose = np.full((len(rects), 4, 4), np.nan, np.float32)
            shape = np.full((len(rects), SHAPES), np.nan, np.float32)
            for i, ((x, y, w, h), detector) in enumerate(zip(rects, detectors)):
                rgb = cv2.cvtColor(image[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)
                im = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(im, round(ms)) if video else detector.detect(im)
                sample = frame(result, w, h)
                if sample is None:
                    continue
                order, xyz[i], shape[i], pose[i] = sample
                if names is not None and names != order:
                    raise ValueError("Expression order changed during capture")
                names = order
            points.append(xyz)
            scores.append(shape)
            matrices.append(pose)
        expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not stamps or expected > 0 and expected != len(stamps):
        raise ValueError("Incomplete face recording")
    if names is None:
        raise ValueError("No visible face in recording")
    return dict(seconds=np.asarray(stamps)*.001, fps=fps, rects=rects, names=names,
                points=np.asarray(points), scores=np.asarray(scores), poses=np.asarray(matrices))


def read(movie: Path, folder: Path, slate: Path | None, *, model=MODEL, video=True):
    import cv2
    import mediapipe as mp

    capture = cv2.VideoCapture(str(movie))
    try:
        if not capture.isOpened():
            raise ValueError("Cannot decode facial capture")
        size = tuple(int(capture.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    config = json.loads(slate.read_text()) if slate else None
    rects = rectangles(size, config)
    if not 0 < fps <= 500 or config and abs(fps-config.get("fps", fps)) > .01:
        raise ValueError("Unexpected frame rate")
    mode = "video" if video else "image"
    def source():
        return ":".join(("face-track-1", mode, mp.__version__, digest(movie), digest(model),
                         digest(slate) if slate else "single"))
    stamp = source()
    out = folder / (movie.stem + "." + mode + ".npz")
    if not current(out, "source", stamp):
        data = track(movie, rects, fps, model, video=video)
        if stamp != source():
            raise ValueError("The capture, model or slate changed while tracking")
        with writing(out) as f:
            np.savez_compressed(f, source=stamp, **data)
    with np.load(out) as f:
        return dict(f)


def measures(d):
    """Head-relative measurements, expressed in units of orbital width.

    Only compare a measurement's timing between cameras. The apparent width
    in the second camera depends on head angle.
    """
    p = d["points"][..., :2]
    base = p[:, :, 263] - p[:, :, 33]
    span = np.maximum(1., np.linalg.norm(base, axis=-1))
    u = base / span[..., None]
    v = np.stack([-u[..., 1], u[..., 0]], -1)
    def along(a,b,axis=v):
        return np.sum((p[:,:,a]-p[:,:,b])*axis,axis=-1) / span
    right = (along(145,159)+along(144,160)+along(153,158))/3
    left = (along(374,386)+along(380,385)+along(373,387))/3
    return dict(opening=along(14,13), width=along(291,61,u), upper=along(13,2), lower=along(14,2),
                chin=along(152,2), lidLeft=left, lidRight=right,
                browLeft=along(263,334), browRight=along(33,105),
                cornerLeft=along(291,2), cornerRight=along(61,2))


def summary(data):
    good = np.isfinite(data["points"]).all((-2,-1))
    print("Detected",good.sum(0).tolist(),"of",len(good),"at",float(data["fps"]),"fps")
    for cam in range(good.shape[1]):
        if good[:,cam].any():
            for name in ("jawOpen","eyeBlinkLeft","eyeBlinkRight","mouthSmileLeft","browInnerUp"):
                values = data["scores"][:, cam, list(data["names"]).index(name)]
                print(cam,name,np.nanpercentile(values,[5,50,95]).round(3),"peak",round(data["seconds"][np.nanargmax(values)],3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("movie", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--slate", type=Path)
    p.add_argument("--image", action="store_true", help="Compare stateless detections against the temporal tracker")
    a = p.parse_args()
    summary(read(a.movie, a.output, a.slate, video=not a.image))

