"""Fit one fixed skeleton to simultaneous front and side views of a marked performance.

The camera pair and the initial pose are known. The actor exports its own
pivot locations, limb lengths, support patches and hand topology. No future
pose or character-specific corrections enter the objective.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from . import follow, multiview, paired, plates
from .contours import Contours
from .joints import Extension
from .solve import Camera, D, Rows


def tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=D)


def camera(view):
    cam = Camera(view.size, torch.zeros(4, dtype=D))
    cam.at = tensor(view.eye)
    cam.long = tensor(view.focal)
    cam.r, cam.u, cam.f = (tensor(q) for q in (view.world[:,0], view.world[:,1], -view.world[:,2]))
    return cam


def pelvis(views, pose, observed):
    """Initialise the pelvis from both hip detections. Gaps only affect the seed."""
    left, right = views[:2]
    hips, _ = multiview.triangulate(left, pose[0][:,23:25,:2], right, pose[1][:,23:25,:2])
    good = np.isfinite(hips).all((1,2)) & observed
    if not good.any():
        raise ValueError("The two views never resolve the pelvis")
    centre = hips[good].mean(1)
    return np.column_stack([np.interp(np.arange(len(hips)), np.flatnonzero(good), x) for x in centre.T])


def cuffs(body, meta, pose, marks, views):
    """Measure fixed bone-local marker heights in the known first pose.

    Use the most nearly perpendicular pair that can see each band, at
    each instant. A hidden band can be located with the extra camera.
    """
    axes = pose[:,:,[13,14,25,26]].copy()
    axes[axes[...,2] < .4] = np.nan
    for i, cam in enumerate(meta["cameras"]):
        axes[i,0,:,:2] = [cam["joints"][j] for j in ("LeftForeArm","RightForeArm","LeftLeg","RightLeg")]
    centres = np.full_like(marks[..., :2], np.nan)
    confidence = np.zeros(marks.shape[:-1])
    first = np.full((len(multiview.BANDS),3), np.nan)
    best = np.zeros(len(first))
    for i, a in enumerate(views):
        for j in range(i+1, len(views)):
            b = views[j]
            u, v = multiview.band_centres(a,marks[i],b,marks[j],axes[i,...,:2],axes[j,...,:2])
            cross = np.linalg.norm(np.cross(a.rays(u), b.rays(v)),axis=-1)
            for k, uv in ((i,u),(j,v)):
                pick = cross > confidence[k]
                centres[k,pick] = uv[pick]
                confidence[k,pick] = cross[pick]
            xyz, _ = multiview.triangulate(a, u[0], b, v[0])
            pick = cross[0] > best
            first[pick] = xyz[pick]
            best[pick] = cross[0,pick]
    # The rendered calibration includes the band's world centre. Older
    # captures only had a pair of views, so triangulate the initial instant.
    for i,name in enumerate(multiview.BANDS):
        if name in meta.get("bands3d", {}):
            first[i] = meta["bands3d"][name]
    ends = [body.at[n] for n in multiview.BANDS]
    start = [body.parent[n] for n in ends]
    where = np.array([meta["pose"][n] for n in multiview.BANDS])
    length = np.linalg.norm(body.pivot[ends]-body.pivot[start], axis=1)
    reach = np.linalg.norm(first-where, axis=1)/length
    if not np.isfinite(reach).all() or np.any(reach >= 1):
        raise ValueError("Cannot locate all four calibration bands between their joints")
    rest = body.pivot[ends] + reach[:,None]*(body.pivot[start]-body.pivot[ends])
    return tensor(rest), torch.as_tensor(start), centres


class Landmarks:
    """Projection rows in metres so panel resolution never determines which view wins."""
    def __init__(self, fit, meta, views, pose, marks, clock, panels, log):
        rest, parent, centres = cuffs(fit.body, meta, pose, marks, views)
        self.point = torch.cat([fit.mark_at, rest])
        self.bone = torch.cat([fit.mark_bone, parent])
        ref = pose[:,:,fit.marks]
        centres, good, variance = multiview.band_observations(centres, marks)
        self.cuff_variance = tensor(variance)
        visible = np.where(np.isfinite(ref).all(-1), ref[...,2], 0).clip(0,1)
        self.confidence = tensor(np.concatenate([visible**2, good], axis=2))
        self.confidence[:, ~clock.seen] = 0.
        self.target = tensor(np.nan_to_num(np.concatenate([ref[...,:2], centres], axis=2)))
        self.spread = tensor([.02 if j in (11,12,23,24) else .012 for j in fit.marks] + [.008]*4)
        self.m = fit.m
        self.axes = [None] * len(views)
        skull = ("Head", "EyeLeft", "EyeRight")
        if all(n in meta["pose"] for n in skull):
            from .cranial import Bearing, direction, on_slate
            self.profile = [fit.marks.index(k) for k in (0, 7, 8)]
            rest = fit.body.pivot[[fit.body.at[n] for n in skull]]
            first = on_slate(rest, np.array([meta["pose"][n] for n in skull]), self.point[self.profile].numpy())
            for i, view in enumerate(views):
                # Full projected baseline in pixels if the head were in profile.
                depth = (first.mean(0) - view.eye) @ (-view.world[:, 2])
                projected = np.linalg.norm(direction(first)) * view.focal / depth
                start = view.project(first)
                points = self.target[i][:,self.profile].numpy()
                self.axes[i] = Bearing.fit(start, points, self.confidence[i][:,self.profile].numpy(), projected)
                if self.axes[i] is not None:
                    self.axes[i].register(panels[i], clock.index, start, points, log)

    def add(self, rows, current, cameras, scale):
        n, F = len(self.point), len(rows.g)
        x, jac, _ = self.m.rows(current, torch.arange(F)[:,None].expand(-1,n),
                                self.point[None].expand(F,-1,-1), self.bone[None,:,None].expand(F,-1,1),
                                torch.ones(F,n,1,dtype=D))
        errors = []
        for i, cam in enumerate(cameras):
            uv, slope, _ = cam.see(x, True)
            to_metres = ((x-cam.at) @ cam.f)/cam.long
            r = (uv-self.target[i])*to_metres[...,None]
            J = torch.einsum("fnab,fnkb->fnak", slope*to_metres[...,None,None], jac)
            if self.axes[i] is not None:
                pix = J[:, self.profile] / to_metres[:, self.profile, None, None]
                rows.add("head direction", *self.axes[i].rows(uv[:, self.profile], pix))
            error = r.norm(dim=-1)
            variance = self.spread.square().expand_as(error).clone()
            variance[:, -4:] += self.cuff_variance[i] * to_metres[:, -4:].square()
            w = self.confidence[i] / variance / (1 + (error/scale)**2)
            rows.add("project", r.flatten(1), J.flatten(1,2), w.repeat_interleave(2,dim=1))
            good = self.confidence[i] > .5
            if not good.any():
                raise ValueError("No visible landmarks in a panel")
            errors.append(round(float(error[good].median())*1000, 2))
        return errors


def detail(fit, rows, now, pose, cam, first, foot):
    """Finger detections share one crop, orientation and scale per hand."""
    F, m = fit.F, fit.m
    frame = torch.arange(F)[:,None]
    px = fit.tall / 1000
    h = tensor(np.nan_to_num(fit.seen["hand"])).reshape(F,42,3)
    wrist = cam.see(pose["P"][:,fit.hand_bone[:,0]])
    q = h.view(F,2,21,3)
    reliable = torch.exp(-.5*((q[:,:,0,:2]-wrist)/(30*px)).square().sum(-1))
    q[...,2] *= reliable[:,:,None]
    idx = fit.hand_bone.flatten()
    # Do not let 21 correlated votes overpower a measured wrist or a contour.
    fit._seen_points(rows, "hands", now, pose, cam, frame.expand(-1,42),
                     m.pivot[idx][None].expand(F,-1,-1), idx[None,:,None].expand(F,-1,1),
                     torch.ones(F,42,1,dtype=D), h[...,:2], .6*h[...,2]/21,
                     5*px, (22 if first else 14)*px, foot=foot)
    fit._curls(rows, now, .5/21)
    if fit.face_at is None:
        return
    q = fit.seen["face"][:,fit.firm]
    sure = tensor(np.isfinite(q).all(-1))
    if sure.any():
        n = len(fit.firm)
        fit._seen_points(rows, "face", now, pose, cam, frame.expand(-1,n),
                         fit.face_at[None].expand(F,-1,-1), torch.full((F,n,1),fit.body.at["Head"]),
                         torch.ones(F,n,1,dtype=D), tensor(np.nan_to_num(q)), sure/6,
                         2.5*px, (15 if first else 9)*px, foot=foot)


class Gait:
    """One pose for each exposure tick, linked through velocity and acceleration."""
    def __init__(self, body, meta, data, frames, clock, scans, log=print, *, belt=True):
        if meta["model"] != body.sha:
            raise ValueError("Calibrate the marked take on its own exported body before retargeting")
        views = paired.cameras(meta)
        marks = data["marks"][:,clock.index]
        pose = plates.limbs(data["pose"][:,clock.index], marks, views)
        self.log, self.clock = log, clock
        self.fps = float(data["fps"])
        self.frames = np.split(frames,len(views),axis=2)
        self.cameras = [camera(v) for v in views]
        self.F = len(clock.seen)
        source = dict(size=views[0].size, fps=self.fps, pose=pose[0],
                      deep=data["deep"][0,clock.index], edge=np.empty((0,7)))
        f = self.fit = follow.Follow(body,source,belt=belt,log=log)
        self.m = f.m
        self.now = f.start()
        self.now.th[:] = f.mid
        self.now.th[:,:3] = tensor(pelvis(views, pose, clock.seen))
        self.now.th[:,3] = 0.
        self.now.thick.zero_()
        self.landmarks = Landmarks(f,meta,views,pose,marks,clock,self.frames,log)
        self.extension = Extension(self.m)
        self.scans = []
        f.may = torch.full_like(f.may,1 << follow.SKIN)
        for i, marks in enumerate(scans):
            scan = copy.copy(f)
            scan.seen = dict(source, **marks)
            scan.seen["pose"] = pose[i]
            scan._outline(200)
            self.scans.append(scan)
        self.zero = torch.zeros(self.F, 2, dtype=D)

    def phase(self, stage, steps):
        """Refine the geometry, then follow visible edges and enforce support."""
        f, m, now = self.fit, self.m, self.now
        flows = []
        for iteration in range(steps):
            pose = m.pose(now.th, now.grow)
            rows = Rows(self.F, m.size, 0)
            errors = self.landmarks.add(rows, pose, self.cameras, .18 if stage == 0 else .045)
            if stage >= 1:
                # The calibrated camera, proportions, and skin thickness are
                # fixed. Only the local pose blocks contribute to this step.
                image = Rows(self.F, m.size, f.shared)
                for cam, scan in zip(self.cameras, self.scans):
                    scan._outlines(image, now, pose, cam, 22 if stage == 1 else 12,
                                   5 if stage == 1 else 3.5, .25, self.zero)
                    detail(scan,image,now,pose,cam,stage == 1,self.zero)
                rows.H0 += image.H0
                rows.g += image.g
                del image
            if stage >= 2:
                if not flows:
                    flows = [Contours(scan,cam,panel,pose,self.clock) for scan,cam,panel in
                             zip(self.scans,self.cameras,self.frames)]
                for flow in flows:
                    flow.add(rows,pose)
            f._habits(rows, now, 1.)
            f.knees.rows(rows, pose, .004)
            if stage >= 1:
                f.fingers.rows(rows, m, pose, .0008)
                f.apart.rows(rows, pose, 0, .5, .006)
            rows.smooth("motion", now.th, f.stiff)
            if stage >= 2:
                f.feet.rows(rows,pose,f.planted,now.belt,self.fps,.20 if stage == 2 else 1.,0)
                f.balance.rows(rows,pose,f.planted,self.fps*f.rate,1.,0)
            dx, _ = rows.solve(.3/f.wide.clamp(max=1.)**2 + 1e-6,
                               torch.zeros(0,dtype=D), **self.extension.step(now.th))
            largest = np.rad2deg(float(torch.max(abs(dx[:,3:]))))
            if not np.isfinite(largest) or not torch.isfinite(dx).all():
                raise ValueError("Non-finite pose while fitting the cameras")
            now.th += min(1.,25/max(largest,.001))*dx
            if largest < .35:
                break
        self.log(f"[plates] phase {stage}, median projection errors {errors} mm, largest step {largest:.2f} degrees")

    def fit_motion(self):
        for stage, steps in enumerate((20,13,6,9)):
            self.phase(stage,steps)
            if stage in (1,2):
                pose = self.m.pose(self.now.th,self.now.grow)
                f = self.fit
                if stage == 1:
                    # Once constrained, a false flat-footed landing appears to
                    # confirm itself. Read the contact clock before that solve.
                    leaps = not f.belt and f.feet.leaps(pose, self.fps)
                    f.planted, belt = f.feet.plant(pose, self.fps, f.belt, .012, leaps=leaps, last=True)
                    if not f.planted.any() or not np.isfinite(belt).all():
                        raise ValueError("No reliable support measurements for this performance")
                    self.now.belt = tensor(belt)
                    # Inspect the measured path before imposing a physical
                    # acceleration. The source clock still indexes all views.
                    if not f.belt:
                        fall = f.balance.slow(pose, f.planted, self.fps)
                        if fall:
                            self.log(f"[plates] measured flight {fall}")
                            f.rate = fall["rate"]
                f.stir = f.balance.stir(pose,self.fps)
                f.balance.bounce(f.stir * f.rate**2)
        from . import articulation
        articulation.refine(self.fit, self.now, self.cameras, self.scans, self.clock.seen, self.log)
        return dict(th=self.now.th.numpy(), belt=self.now.belt.numpy(),
                    planted=self.fit.planted, stands=self.fit.feet.when, fps=self.fps, rate=self.fit.rate)


def span(body):
    """Mean femur plus shank length, measured between the fitted pivots."""
    legs = []
    for side in ("Left", "Right"):
        chain = [body.at[side + n] for n in ("UpLeg", "Leg", "Foot")]
        legs.append(np.linalg.norm(np.diff(body.pivot[chain],axis=0),axis=1).sum())
    length = float(np.mean(legs))
    if not np.isfinite(length) or length <= 0.:
        raise ValueError("Invalid calibrated leg span")
    return length


def transfer(data, labels, leg):
    """Carry measured joint angles and support over to the receiving rig.

    Root travel and treadmill distance begin in units of measured leg length.
    Limb lengths, twist axes, foot patches, skin and hand contacts are always
    supplied by the receiving body in pack(), including its final IK solve.
    """
    if not np.array_equal(data["channels"],labels):
        raise ValueError("Incompatible joint motion channels")
    scale = leg / float(data["leg"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid relative stride")
    th = data["th"].copy()
    if th.ndim != 2 or th.shape[1] != len(labels) or not np.isfinite(th).all():
        raise ValueError("Invalid calibrated motion track")
    th[:, :3] *= scale
    return dict(data, th=th, belt=data["belt"]*scale, scale=scale)


def fingerprint(sheet, movie, kind, rig):
    from .recording import digest
    return ":".join(("plate-9", multiview.BAND_VERSION, kind, rig, digest(sheet), digest(movie)))


def solution(body, movie: Path, sheet: Path, folder: Path, *, fresh=False, log=print, kind="cycle", track_sha256=None):
    """Read the recorded performer once. Share the motion, never the rig."""
    from .recording import writing
    from .solve import Moves

    if track_sha256 is not None:
        from .archive import replay
        if fresh:
            raise ValueError("A fresh solve needs the original capture library, not the frozen recording")
        if sheet != movie.with_suffix(".json"):
            raise ValueError("Frozen film and calibration need the same basename")
        result = replay(movie, kind, track_sha256)
        log(f"[plates] {movie.stem}: measured track {track_sha256[:12]} on {body.who}")
    else:
        result = measure(body, movie, sheet, folder, fresh=fresh, log=log, kind=kind)
    own = transfer(result, Moves(body).names, span(body))
    own["target"] = body.sha
    with writing(folder / body.who / "gait.npz") as f:
        np.savez(f, **own)
    return own


def measure(body, movie, sheet, folder, *, fresh, log, kind):
    from .recording import current, writing
    meta = plates.first(sheet)
    stamp = fingerprint(sheet, movie, kind, meta["model"])
    path = folder / "performance.npz"
    if not fresh and current(path, "source", stamp):
        with np.load(path) as d:
            result = dict(d)
        if (meta.get("prop") or {}).get("shape") == "sphere" and "grasp" not in result:
            from . import grip
            result["grasp"] = grip.recorded(movie, meta, folder, result)
    else:
        source = body
        if body.sha != meta["model"]:
            from .rig import Body
            from .faces import know
            import re
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", meta.get("id","")):
                raise ValueError("Missing or invalid source actor")
            source = Body(meta["id"])
            if source.sha != meta["model"]:
                raise ValueError("Rebuild the original capture track on its own rig before retargeting")
            know(source, log)
        meta, data, frames, clock, scans, report = plates.read(movie, sheet, folder, log, kind=kind)
        fit = Gait(source,meta,data,frames,clock,scans,log,belt=kind == "cycle")
        result = fit.fit_motion() | dict(source=stamp, ticks=clock.ticks, index=clock.index,
                    retained=report.get("retained", list(range(len(meta["cameras"])))),
                    projected=report["joints"].get("median_mm", np.nan), channels=fit.m.names, leg=span(source))
        if (meta.get("prop") or {}).get("shape") == "sphere":
            from . import grip
            result["grasp"] = grip.recorded(movie, meta, folder, result)
        if stamp != fingerprint(sheet, movie, kind, source.sha):
            raise ValueError("The calibrated inputs changed during the solve")
        with writing(path) as f:
            np.savez(f, **result)
    return result


def playback_rate(kind, data, requested=None):
    """Only retime a measured flight by default. Keep other exposure clocks."""
    from .balance import flights

    if requested is None:
        rate = float(data["rate"]) if kind == "act" and flights(data["planted"]) else 1.
    else:
        rate = requested
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Rate must be positive")
    return rate


def pack(body, movie: Path, sheet: Path, home: Path, name: str, *, fresh=False, kind="cycle", hold=0.,
               rate: float | None = None, cycles: int | None = None, log=print, track_sha256=None):
    """Pack a calibrated performance on the normal rig and contact path.

    Default to the original clock outside measured flights. Output cameras
    are rotated with the skeleton and the sampled source times kept for review.
    """
    import json
    from scipy.spatial.transform import Rotation
    from . import make
    from .recording import writing
    from .solve import GROW, Moves

    if rate is not None and (not np.isfinite(rate) or rate <= 0):
        raise ValueError("Rate must be positive")
    if kind not in ("cycle", "act", "still") or not np.isfinite(hold) or hold < 0:
        raise ValueError(f"Unknown kind or duration for {name}")
    data = solution(body, movie, sheet, home.parent, fresh=fresh, log=log, kind=kind, track_sha256=track_sha256)
    views = paired.cameras(plates.first(sheet))
    rate = playback_rate(kind, data, rate)
    fps = float(data["fps"])
    m = Moves(body)
    feet, apart = make.Feet(body,m), make.Apart(body,m)
    balance = make.Balance(body,m,feet)
    original = m.pose(tensor(data["th"]), torch.zeros(len(GROW),dtype=D))
    time_map, touch = None, None
    if kind == "cycle":
        speed = float(np.linalg.norm(data["belt"]))
        head = np.arctan2(-data["belt"][0], -data["belt"][1])
        origin = np.mean(data["th"][:, [0,2]], axis=0)
        turn = make.turned(data["th"], -head, origin)
        one, stand, notes = make.loop(turn, data["planted"], fps, rate=rate, cycles=cycles,
                                      when=data["stands"], log=log)
        mid = one[:, [0,2]].mean(0)
        one[:, [0,2]] -= mid
        balance.bounce(balance.stir(original, fps)*rate**2)
        take = make.Take(one,make.RATE,stand,np.array([0.,-speed*rate]),True,notes)
        got = make.settle(m,take,feet,apart,balance,log=log)
    else:
        mid = np.zeros(2)
        got, notes, head, origin, rate, time_map, touch = make.action(
            m, feet, apart, balance, data["th"], data["planted"], fps, data["stands"],
            kind, rate, hold, data, original, log)
        origin = np.asarray(origin)
    got = make.finish_take(m, feet, apart, balance, got, touch if kind == "act" else None, log)
    make.keep(home,name,got)
    cameras = []
    R = Rotation.from_euler("y", -head).as_matrix()
    for v in views:
        axes = R @ v.world
        centre = R @ (v.eye * data["scale"] - [origin[0],0,origin[1]]) - [mid[0],0,mid[1]]
        cameras.append(dict(position=centre.tolist(), right=axes[:,0].tolist(),
                            up=axes[:,1].tolist(), back=axes[:,2].tolist(),
                            fov_y=float(np.degrees(2*np.arctan(v.size[1]/(2*v.focal)))),
                            aspect=v.size[0]/v.size[1]))
    info = {"paired":True, "target":body.sha, "scale":float(data["scale"]), "rate":rate, "fps":fps, "from":notes.get("from", 0.),
            "to":notes.get("from", 0.)+notes.get("length", len(data["th"])-1), "head":float(head), "loop":got.loop,
            "notes":got.notes, "camera":cameras[0], "cameras":cameras,
            "ticks":data["ticks"].tolist(), "source":str(data["source"]),
            "retained":np.asarray(data.get("retained", np.arange(len(views)))).tolist(),
            "origin":origin.tolist(), "mid":mid.tolist()}
    if track_sha256 is not None:
        info["track_sha256"] = track_sha256
    if "grasp" in data:
        info["grasp"] = data["grasp"].tolist()
    if time_map is not None:
        info["clock"] = time_map.round(3).tolist()
    with writing(home / f"{name}.json") as f:
        f.write((json.dumps(info, allow_nan=False)+"\n").encode())
    log("[plates]", got.notes)
    return got

