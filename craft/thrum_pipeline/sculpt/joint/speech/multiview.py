"""Motion capture from calibrated face panels.

Google GLR gives vertex correspondences on the GNM head. MediaPipe supplies
an independent articulation/visibility check. All cameras see a single
identity and a single expression, gaze and rigid head pose per instant.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from . import agreement, landmarks
from .. import face_reader as gnm
from ..mocap.recording import current, digest, writing

N = gnm.FACES
SPIN, PLACE = slice(N, N+3), slice(N+3, N+6)


def marks(movie: Path, rects, folder: Path, log=print):
    """GLR's image index follows each camera, even if the other view loses tracking."""
    out = folder / (movie.stem + ".glr.npz")
    def source():
        return ":".join(("glr-plates-1", digest(movie), digest(gnm.HEAD), json.dumps(np.asarray(rects).tolist())))
    stamp = source()
    if not current(out, "source", stamp):
        images, fps = gnm.frames([movie])
        views, noise, index = [], [], None
        for x,y,w,h in rects:
            samples = [np.ascontiguousarray(im[y:y+h, x:x+w]) for im in images]
            pos, sigma, known = gnm.landmarks(samples, follow=True)
            if index is not None and not np.array_equal(index, known):
                raise ValueError("GLR vertex indices changed between panels")
            if not np.isfinite(pos).all() or not np.isfinite(sigma).all() or (sigma < 0.).any():
                raise ValueError("Invalid GLR observations")
            views.append(pos)
            noise.append(sigma)
            index = known
            log(f"[face] Camera {len(views)} has {pos.shape[1]} marks on {len(pos)} frames, "
                f"median uncertainty {np.median(sigma):.2f}px")
        if source() != stamp:
            raise ValueError("Input changed during GLR tracking")
        with writing(out) as f:
            np.savez_compressed(f, points=views, unsure=noise, index=index,
                                sizes=np.asarray(rects)[:,[3,2]], fps=fps, source=stamp)
    with np.load(out) as d:
        return dict(d)


def camera_fit(th, turn):
    """Map the first camera frame into each other camera's coordinates.

    Estimate rigid extrinsics only once. Independent tracking is a calibration
    and a diagnostic, never a second expression or separate animation clock.
    """
    rotations, offsets, errors = [], [], []
    for pose, rotation in zip(th,turn):
        relative = rotation @ turn[0].transpose(0,2,1)
        rot = Rotation.from_matrix(relative).mean().as_matrix()
        delta = pose[:, PLACE] - th[0,:,PLACE] @ rot.T
        offset = np.median(delta,axis=0)
        degrees = np.rad2deg(Rotation.from_matrix(relative @ rot.T).magnitude())
        err = np.linalg.norm(delta-offset,axis=1)*1e3
        rotations.append(rot)
        offsets.append(offset)
        errors.append(np.column_stack([degrees,err]))
    rotations[0] = np.eye(3)
    offsets[0] = np.zeros(3)
    return np.stack(rotations), np.stack(offsets), np.stack(errors)


def rotation_check(points, noise, residual, keys):
    """Can these fixed cameras have observed a single turn of the head?

    The orientation fit for each view is independent. Express the regressor's
    pixel uncertainty as an angle at the median radius of the rigid marks.
    The two cameras contribute separate uncertainties to a relative pose.
    This also works for a profile without a visible far eye.
    """
    p = np.asarray(points, dtype=float)
    u = np.asarray(noise, dtype=float)
    error = np.asarray(residual, dtype=float)
    if (p.ndim != 4 or p.shape[-1] != 2 or u.shape != p.shape[:-1] or
            p.shape[1] == 0 or p.shape[2] == 0 or
            error.shape != (*p.shape[:2], 2) or p.shape[1] != len(keys) or p.shape[0] < 2):
        raise ValueError("Mismatched camera calibration samples")
    radii = np.linalg.norm(p - np.median(p, axis=2, keepdims=True), axis=-1)
    radius = np.median(radii, axis=2)
    sigma = np.median(u, axis=2)
    if (not np.isfinite(radius + sigma).all() or not np.isfinite(error).all() or
            np.any(radius <= 0.) or np.any(sigma <= 0.) or np.any(error < 0.)):
        raise ValueError("Unreliable independent skull markers")
    angle = np.arctan2(sigma, radius)
    joint = np.rad2deg(np.hypot(angle, angle[:1]))
    checks = []
    for j in range(1, len(p)):
        degree = error[j, :, 0]
        ratio = degree / joint[j]
        i = int(ratio.argmax())
        checks.append(dict(panel=j+1, frame=int(keys[i]), degrees=round(float(degree[i]), 3),
                           uncertainty=round(float(joint[j, i]), 3), usable=bool(ratio[i] <= 3.)))
    return checks


def calibrated_frames(frames):
    return np.unique(np.linspace(0, frames-1, min(frames, 12)).astype(int))


def check_pose(data, residual, *, head=None):
    keys = calibrated_frames(data["points"].shape[1])
    if head is None:
        head = gnm.Head(data["index"])
    rigid = head.rigid & (head.eye < 0)
    return rotation_check(data["points"][:, keys][:, :, rigid],
                          data["unsure"][:, keys][:, :, rigid], residual, keys)


def move_to_camera(th, turn, a, b):
    q = th.copy()
    q[PLACE] = a @ th[PLACE] + b
    return q, a @ turn


def joint_step(head, measured, sigma, centre, focal, beta, th, turn, rotations, offsets, outlier=6.):
    """Stack measured rays in the common front-camera frame.

    A left incremental rotation is a vector under rotations of the coordinate
    system. This is also the chain rule for the translation columns.
    """
    prior = np.r_[np.ones(N),np.zeros(6),np.full(4,.5)]
    hessian = np.diag(prior + 1.e-6)
    gradient = prior * th
    misses = []
    for at, uncertainty, a, b in zip(measured, sigma, rotations, offsets):
        own, r = move_to_camera(th, turn, a, b)
        j, _, residual, miss = gnm._step(head, at, uncertainty, centre, focal, beta, own, r, outlier)
        j[:,SPIN] = j[:,SPIN] @ a
        j[:,PLACE] = j[:,PLACE] @ a
        hessian += j.T @ j
        gradient += j.T @ residual
        misses.append(miss)
    delta = np.linalg.solve(hessian,gradient)
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite common head fit")
    return delta, np.asarray(misses)


def refine(head, measured, sigma, centre, focal, beta, th, turn, rotations, offsets, rounds):
    th = th.copy()
    prev = np.inf
    for _ in range(rounds):
        step, err = joint_step(head, measured, sigma, centre, focal, beta, th, turn, rotations, offsets)
        score = np.nanmean(err)
        if abs(prev-score) < .0001:
            break
        prev = score
        th[:N] -= step[:N]
        th[N+3:] -= step[N+3:]
        turn = Rotation.from_rotvec(-step[SPIN]).as_matrix() @ turn
    return th, turn, err


def solve(data, log=print, *, head=None):
    points, uncertainty, sizes = (data[k] for k in ("points","unsure","sizes"))
    views, frames = points.shape[:2]
    if views < 2 or not (sizes == sizes[0]).all() or frames < 12:
        raise ValueError("Use simultaneous equal-sized panels with at least twelve pictures")
    if head is None:
        head = gnm.Head(data["index"])
    rigid = head.rigid & (head.eye < 0)
    scale = min(1.,448./np.ptp(points[:,:,rigid],axis=2).max())
    at, unsure, view = points*scale, uncertainty*scale, sizes[0]*scale
    keys = calibrated_frames(frames)
    def select(a):
        return a[:,keys].reshape((-1,*a.shape[2:]))
    beta, logf, start, turns, initial = gnm.fit(head, select(at),select(unsure),view)
    th = start.reshape(views,len(keys),-1)
    r = turns.reshape(views,len(keys),3,3)
    rotations, offsets, residual = camera_fit(th,r)
    angles = np.rad2deg(Rotation.from_matrix(rotations).magnitude())
    if (angles[1:] < 12.).any():
        raise ValueError("The supposed second angle is too close to the front camera")
    log(f"[face] Calibrated separations {angles.round(1)} degrees. Median camera disagreement "
        f"{np.median(residual,axis=1).round(2).tolist()} (degrees, mm)")
    focal = np.exp(logf)
    centre = view[::-1]/2
    nearest = np.abs(np.arange(frames)[:,None]-keys[None]).argmin(1)
    answers = [refine(head,at[:,i],unsure[:,i],centre,focal,beta,th[0,k],r[0,k],rotations,offsets,6)
               for i,k in enumerate(nearest)]
    fit, turn, error = (np.stack(a) for a in zip(*answers))
    log(f"[face] Shared expression median reprojection errors {np.nanmedian(error/scale,axis=0).round(2)} px")
    wide = float(np.mean(np.ptp(at[0,:,rigid,0].T,axis=1)))
    return dict(psi=fit[:,:N], gaze=fit[:,N+6:].reshape(frames,2,2), turn=turn,
                place=fit[:,PLACE], beta=beta, focal=focal/scale, miss=error[:,0],
                miss_mm=error[:,0]/focal*abs(fit[:,N+5])*1e3, wide=wide, fps=data["fps"], size=sizes[0],
                points=points[0], unsure=uncertainty[0], index=data["index"],
                cameras=rotations, offsets=offsets, separation=angles, residual=residual, pixel_errors=error/scale)


def observed_opening(data, *, head=None, with_sigma=False):
    """The actual central wet-edge pixels, before fitting a common expression."""
    from . import aperture

    base, _, _ = aperture.rim()
    if head is None:
        head = gnm.Head(data["index"])
    mean = head.mean
    distance = np.linalg.norm(mean[None] - base[:, aperture.CENTRE, None], axis=-1)
    u, l = np.argmin(distance, axis=1)
    if u == l or max(distance[0, u], distance[1, l]) > 1e-5:
        raise ValueError("This GLR index does not observe both central lip margins")
    p = data["points"]
    gap = (p[:, :, l, 1] - p[:, :, u, 1]).T
    if with_sigma:
        return gap, np.hypot(data["unsure"][:, :, l], data["unsure"][:, :, u]).T
    return gap


def process(movie, slate, folder, *, inspect=False, log=print, recorded=False):
    # A recorded solve still passes the current timing and camera checks.
    # No model or tracking cache can silently replace a recorded signal.
    def saved(suffix):
        with np.load(folder/(movie.stem+"."+suffix+".npz")) as f:
            return dict(f)

    track = saved("video") if recorded else landmarks.read(movie,folder,slate)
    report = agreement.comparison(track)
    data = head = None
    layout = json.loads(slate.read_text())
    side = abs(layout["views"][-1]["yaw"]) == 90
    if side:
        from . import profile
        if profile.use_profile(track, layout):
            data = saved("glr") if recorded else marks(movie, track["rects"], folder, log)
            head = gnm.Head(data["index"])
            gap, sigma = observed_opening(data, head=head, with_sigma=True)
            report = profile.review(report, track, data, gap, margin_sigma=sigma)
    if data is None and report["reviews"]:
        data = saved("glr") if recorded else marks(movie, track["rects"], folder, log)
        head = gnm.Head(data["index"])
        report = agreement.comparison(track, central=observed_opening(data, head=head))
    def record():
        with writing(folder / (movie.stem + ".timing.json")) as f:
            f.write((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    record()
    agreement.readout(report)
    if "profile" in report:
        log(f"[face] Independent GLR profile, {report['profile']['visibleEye']} eye, "
            f"{report['profile']['tracked']} exposures")
    if not report["usable"] and not inspect:
        raise ValueError("Face views disagree. Inspect the panel timing before fitting")
    if data is None:
        data = saved("glr") if recorded else marks(movie,track["rects"],folder,log)
    if len(track["seconds"]) != data["points"].shape[1]:
        raise ValueError("The Google trackers decoded different frame counts")
    if inspect:
        return
    if head is None:
        head = gnm.Head(data["index"])
    out = folder / (movie.stem + ".head.npz")
    stamp = ":".join(("face-joint-1", str(data["source"]), str(track["source"])))
    def verify(values):
        if side:
            profile.validate_axis(values["cameras"], layout)
        checks = report["rotation"] = check_pose(data, values["residual"], head=head)
        for check in checks:
            if not check["usable"]:
                report["reasons"].append(
                    f"Panel {check['panel']} changes angle by {check['degrees']} degrees "
                    f"at exposure {check['frame']} relative to the front camera")
                report["usable"] = False
        record()
        if not report["usable"]:
            raise ValueError("The head turns differently in the camera views. " + report["reasons"][-1])

    if not current(out,"source",stamp):
        if recorded:
            raise ValueError(f"Recorded fit does not match the two marker tracks for {movie.name}")
        values = solve(data, log, head=head)
        verify(values)
        with writing(out) as f:
            np.savez_compressed(f, **values, source=stamp, names=[f"{movie.stem}:{i}" for i in range(len(track["seconds"]))])
    else:
        with np.load(out) as fitted:
            verify(fitted)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("movie",type=Path)
    p.add_argument("slate",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--inspect",action="store_true",help="Save separate GLR and MediaPipe observations only")
    opt = p.parse_args()
    process(opt.movie,opt.slate,opt.folder,inspect=opt.inspect)

