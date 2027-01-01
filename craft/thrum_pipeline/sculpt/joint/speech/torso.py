"""Motion of a photographed shoulder line, relative to the slate.

Find the shoulders with Pose Landmarker. Follow stable points on fabric,
collar and both outside contours. Fit the joints to the whole recording.
The first exposure fixes the origin. Adjacent exposures preserve the
timing through a reach, even where individual cloth marks go missing.
"""
from __future__ import annotations

import numpy as np

PATCH = .09  # tracking window in shoulder widths


def patches(gray, middle, span):
    import cv2

    y, x = np.indices(gray.shape)
    dx, dy = (x-middle[0])/span, (y-middle[1])/span
    # Keep the collar below the neck. At either end include the upper
    # sleeve against the background but exclude any free lengths of hair.
    zone = (abs(dx) < .72) & (abs(dy) <= PATCH)
    zone &= (abs(dx)<.19) | (abs(dx)>.45)
    pts = cv2.goodFeaturesToTrack(gray, 150, .0007, max(4.,span*.023), mask=zone.astype('u1'), blockSize=7)
    if pts is None:
        return np.empty((0,2),dtype="f4")
    return pts[:,0]


def fit(ref, delta, centre, span):
    """Estimate translation and change of the line joining both shoulders.

    Displacements and weights are in units of shoulder breadth. Points
    at opposite ends of the line should have comparable influence.
    """
    loc = (ref-centre)/span
    A = np.concatenate([np.broadcast_to(np.eye(2),(len(loc),2,2)),
                  np.stack([loc,loc[:,::-1]*[-1,1]],axis=-1)],axis=2)
    d = delta/span
    bins = np.clip(np.floor(loc*4+3).astype(int),0,5)
    _, group, counts = np.unique(bins,axis=0,return_inverse=True,return_counts=True)
    wt = 1/counts[group.ravel()]
    w = wt.copy()
    for _ in range(5):
        e = np.sqrt(w)[:,None]
        params = np.linalg.lstsq((e[...,None]*A).reshape(-1,4),(d*e).ravel(),rcond=None)[0]
        errors = np.linalg.norm(A@params-d,axis=1)
        w = wt/(1+(errors/max(1.0/span,1.4826*np.median(errors)))**2)
    return params, np.median(errors)


def line_pose(pose, ends, span):
    """Changes of the two detected arm joints, in widths of the shoulder line."""
    from scipy.ndimage import median_filter

    direction = ends[0]-ends[1]
    basis = np.stack((direction, direction[::-1]*[-1,1]),axis=1)
    movement = (pose-ends)/span
    line = (movement[:,0]-movement[:,1])@(basis/span)
    measured = np.c_[movement.mean(1),line]
    for column in measured.T:
        good = np.isfinite(column)
        column[:] = np.interp(np.arange(len(column)),np.flatnonzero(good),column[good])
    centre = median_filter(measured, size=(5,1), mode="nearest")
    # Estimate the joint detector's repeatability from each take.
    sigma = 1.4826 * np.median(abs(measured-centre),axis=0)
    return centre-centre[0], np.maximum(np.sqrt(2)*sigma, 1/span)


def observe(ref, delta, centre, span):
    """Motion and standard error of one shoulder line in one camera."""
    x,y = ((ref-centre)/span).T
    # Loose sleeves can travel in a different direction to the arm
    # joints. A strong crease below this band is not a shoulder mark.
    band = abs(y)<=PATCH
    p,d,x = ref[band],delta[band],x[band]
    # Points on only one side cannot separate translation from turning.
    if len(p)<3 or np.ptp(x)<.5:
        return np.full(4,np.nan), np.full(4,np.inf)
    cloth, _ = fit(p,d,centre,span)
    x,y = ((p-centre)/span).T
    error = (d/span-cloth[:2]-np.c_[x,y]*cloth[2]-np.c_[-y,x]*cloth[3])
    # Each region can contain several corners on one edge.
    weight = max(1,len(np.unique(np.floor(x/.25)))-2)
    spread = np.maximum(1./span,np.sqrt(np.mean(error**2,axis=0)/weight))
    return cloth, np.r_[spread,spread*2/np.ptp(x)]


def combine(positions, uncertainty, absolute, relative):
    """Fit the whole sequence. Each pair of neighbours constrains velocity,
    each pair with the slate constrains position and each visible arm joint
    provides an independent estimate when the fabric does not move rigidly.
    """
    from scipy.linalg import solve_banded

    n = len(positions)
    track = np.zeros((n,4))
    # With one slate and adjacent pairs this is a tridiagonal system.
    # An observation of delta from i-1 to i adds +delta to the later
    # right hand side and -delta to the earlier one.
    a, sa = absolute
    r, sr = relative
    for j in range(4):
        wa,wr = 1/sa[:,j]**2,1/sr[:,j]**2
        w = 1/uncertainty[j]**2
        diag = w+wa+wr
        diag[:-1]+=wr[1:]
        rhs = w*positions[:,j] + wa*np.nan_to_num(a[:,j])
        v = wr*np.nan_to_num(r[:,j])
        rhs += v
        rhs[:-1] -= v[1:]
        bands = np.zeros((3,n-1))
        bands[1] = diag[1:]
        bands[0,1:] = bands[2,:-1] = -wr[2:]
        track[1:,j] = solve_banded((1,1),bands,rhs[1:])
    return track


def links(gray, points, centre, span):
    """Measure optical flow back to the slate and across each successive pair."""
    import cv2

    values = np.full((2,len(gray),4),np.nan)
    noise = np.full_like(values,np.inf)
    width = max(11,int(span*PATCH))|1
    flow = dict(winSize=(width,width),maxLevel=3, minEigThreshold=1e-5)
    for i in range(1,len(gray)):
        for k,j in enumerate((0,i-1)):
            source, frame, p = gray[j], gray[i], points[j]
            if len(p)<3:
                continue
            q, ok, _ = cv2.calcOpticalFlowPyrLK(source, frame, p, None, **flow)
            r, good, _ = cv2.calcOpticalFlowPyrLK(frame, source, q, None, **flow)
            keep = (ok[:,0] & good[:,0]).astype(bool) & (np.linalg.norm(r-p,axis=1)<1.)
            keep &= np.linalg.norm(q-p,axis=1)<span*.25
            values[k,i], noise[k,i] = observe(p[keep], (q-p)[keep], centre[j], span)
    return values, noise


def follow(gray, pose):
    p = pose[:,[11,12]]
    visible = np.isfinite(p).all((1,2)) & (p[:,:,2].min(1)>.55)
    if len(gray) != len(p) or len(p) < 3 or visible.mean()<.9:
        raise ValueError("The two shoulders are not visible")
    k = np.flatnonzero(visible)[:6]
    ends = np.median(p[k,:,:2],0)
    centre = ends.mean(0)
    span = np.linalg.norm(ends[1]-ends[0])
    if span<60 or not 0<=centre[1]<gray.shape[1]:
        raise ValueError("Shoulders outside this panel")
    joints, sigma = line_pose(np.where(visible[:,None,None],p[:,:,:2],np.nan),ends,span)
    centres = centre+joints[:,:2]*span
    points = [patches(g,c,span) for g,c in zip(gray,centres)]
    x, s = links(gray,points,centres,span)
    if np.isfinite(x[:,1:,0]).any(0).mean()<.9:
        raise ValueError("Shoulder texture lost during recording")
    track = combine(joints,sigma,(x[0],s[0]),(x[1],s[1]))
    # Preserve a per-frame error in units of shoulder breadth in the cache.
    spread = np.minimum(s[0,:,:2],s[1,:,:2])
    return np.c_[track,np.minimum(spread,sigma[:2]).max(1)], float(span), centre


def motion(tracks, cameras, fps):
    """Measure one 3D displacement in shoulder widths and two rotations.

    Fit changes of position and horizontal scale in the source images.
    The two projected end points can spread because the shoulders turn
    or because they approach a camera. Solve apparent scale as a nuisance
    variable. Do not send changes of bone length to the player.
    """
    from scipy.ndimage import gaussian_filter1d

    tracks, cameras = np.asarray(tracks), np.asarray(cameras)
    if tracks.ndim != 3 or tracks.shape[2] != 5 or len(tracks) < 2:
        raise ValueError("Shoulder capture needs two views")
    if len(cameras) != len(tracks) or not np.isfinite(cameras).all() or not 0 < fps <= 500:
        raise ValueError("Invalid shoulder calibration")
    # Camera one looks through the negative Z axis, down its negative Y.
    axes = cameras[:, :2] @ np.diag([1.,-1.,-1.])
    if np.linalg.matrix_rank(axes.reshape(-1,3),tol=.1)<3:
        raise ValueError("No shoulder parallax")
    unit = np.linalg.norm(axes[:,:,0],axis=1)
    if np.min(unit)<.25:
        raise ValueError("Shoulders overlap in profile")
    p = []
    for track in tracks:
        valid = np.isfinite(track).all(1)
        if valid.mean()<.9:
            raise ValueError("Shoulders lost during recording")
        samples = np.arange(len(track))
        keep = samples[valid]
        full = np.stack([np.interp(samples,keep,column[valid]) for column in track.T],1)
        p.append(full)
    data = np.asarray(p)
    # The slate is the first exposure. Each measurement already returns
    # to this image. Nearby frames are not treated as fresh rest poses.
    translation = data[:,:,:2]*unit[:,None,None]
    x = axes[:,None,:,0]
    change = data[:,:,2:3]*x + data[:,:,3:4]*x[:,:,::-1]*[-1,1]
    A = axes.reshape(-1,3)
    def solve(rhs):
        return np.linalg.lstsq(A,rhs.transpose(0,2,1).reshape(len(A),-1),rcond=None)[0].T
    pos = solve(translation)
    stretch, roll, negative_yaw = solve(change).T
    # A translated shoulder line and a rigid turn must explain both panels.
    projection = np.einsum("nik,tk->nti",axes,pos)
    residual = np.linalg.norm(translation-projection,axis=-1)
    if np.quantile(residual,.90) > .035 or np.max(np.abs(pos))>.25 or np.quantile(abs(stretch),.95)>.1:
        raise ValueError("Shoulder movement disagrees between panels")
    if max(np.max(abs(roll)), np.max(abs(negative_yaw)))>.35:
        raise ValueError("Use full-body capture for a large torso turn")
    rows = np.column_stack((pos, -negative_yaw, roll))
    return gaussian_filter1d(rows,.045*fps,axis=0,mode="nearest")


def measure(movie, config, head, directory, log=print, *, recorded=False):
    """Extract once per recording and calibration, including the Pose task version."""
    import cv2
    from ..mocap import look
    from ..mocap.recording import current, digest, writing
    from .landmarks import rectangles

    meta = np.load(head)
    fps, frames = float(meta["fps"]), len(meta["turn"])
    cameras = meta["cameras"]
    # The shoulders overlap in a true profile. The calibrated front and
    # oblique pair can still determine rotation and translation together.
    profile = len(cameras) == 3 and abs(config["views"][-1]["yaw"]) == 90
    if profile:
        cameras = cameras[:2]
    base = directory / "shoulders.npz"
    prefix = ("torso-pair-2:" if profile else "torso-2:")+digest(head)+":"
    if recorded:
        if not base.is_file():
            raise ValueError("No shoulder marks in this recording")
        with np.load(base) as f:
            if not str(f["source"]).startswith(prefix):
                raise ValueError("Recorded shoulders refer to a different camera solution")
    elif not current(base, "source", source := prefix+digest(look.MODELS / "body83/pose_landmarker_full.task")):
        rgb, rate = look.film(movie)
        if abs(rate-fps)>.01 or len(rgb)!=frames:
            raise ValueError("Shoulder and expression clocks differ")
        rects = rectangles(list(rgb.shape[1:3][::-1]),config)
        result = []
        for x,y,w,h in rects[:len(cameras)]:
            images = rgb[:,y:y+h,x:x+w]
            pose = look.body(images,log=log)["pose"]
            gray = np.stack([cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in images])
            result.append(follow(gray, pose)[0])
        with writing(base) as target:
            np.savez(target,source=source,flow=np.stack(result))
    with np.load(base) as f:
        rows = motion(f["flow"], cameras, fps)
    if len(rows)!=frames:
        raise ValueError("Missing shoulder samples")
    log(f"[pose] Shoulder range in widths and radians {np.ptp(rows,axis=0).round(3)}")
    return np.column_stack([np.arange(frames)/fps-config["before"],rows]).round(6).tolist()


def transfer(ref, timing):
    from .learn import carry

    if not ref.get("shoulders"):
        return {}
    other, first = timing
    rows = np.array(ref["shoulders"])
    rows[:,0] = carry(rows[:,0],first,other)
    if np.any(np.diff(rows[:,0])<=0):
        raise ValueError("Shoulder clock reverses")
    return {"shoulders":rows.round(6).tolist()}
