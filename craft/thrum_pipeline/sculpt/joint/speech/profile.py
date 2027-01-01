"""An independently observed profile for a calibrated multi-camera film.

A full profile can put the far eye entirely out of view. If the face
landmarker returns too few detections for any timing estimate, use the independent
Google landmark regressor on the visible eye and the central lip edges.
The remaining cameras still require all the normal face and timing checks.
Never fill in projected samples from the shared expression solution.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from . import agreement


def validate_axis(rotations, slate):
    """Make sure a nominal side panel is a profile of the requested side.

    Oblique slates go up to 60 degrees. The measured optical axis must
    be closer to the specified profile than to that outer oblique limit.
    A page with the right timestamps but a repeated frontal face cannot pass.
    """
    yaw = slate["views"][-1]["yaw"]
    if abs(yaw) != 90:
        return
    r = np.asarray(rotations)
    if len(slate["views"]) not in (2, 3) or r.shape != (len(slate["views"]), 3, 3) or not np.isfinite(r).all():
        raise ValueError("Missing profile camera calibration")
    axis = (r[-1] @ r[0].T)[2]
    off = np.rad2deg(np.arccos(np.clip(-np.sign(yaw) * axis[0], -1, 1)))
    if off >= (90 - 60) / 2:
        raise ValueError(f"Calibrated side view is {off:.1f} degrees off the requested profile")


def use_profile(track, slate):
    """Only a declared profile without enough samples for even one lag.

    An isolated detection at 90 degrees is still counted in the report.
    Never replace a measurable track that disagrees with the other views.
    """
    p = track["points"]
    if (p.shape[1] not in (2, 3) or len(slate["views"]) != p.shape[1]
            or abs(slate["views"][-1]["yaw"]) != 90):
        return False
    # The zero-lag score in agreement.lag is computed on an interior
    # interval shared by every offset. Edge detections cannot contribute to
    # that score. A temporal detector can also lose every new track
    # immediately after a one-frame detection. Such scattered snapshots
    # observe no velocity and cannot substitute for continuous tracking.
    margin = agreement.lag_radius(len(p), float(track["fps"])) if "fps" in track else 0
    side = p[margin:len(p)-margin, -1]
    hits = np.isfinite(side).all((-2, -1))
    if hits.sum() < agreement.MIN_LAG_PAIRS:
        return True
    # Keep any continuous fragment, even when it would be too short
    # to score the full movie. Also keep every possible zero-lag test,
    # including one on alternating exposures. Never select by its score.
    return hits.sum() < agreement.required_pairs(len(hits)) and not (hits[1:] & hits[:-1]).any()


def pair(track):
    return {k: (v[:, :-1] if k in ("points", "scores", "poses") else v[:-1] if k == "rects" else v)
            for k, v in track.items()}


def bands(index):
    """Identify skin points nearest the central third of each eyelid rim."""
    from .. import film_reader, face_reader

    head = face_reader.Head(index)
    with np.load(face_reader.HEAD) as d:
        template = d["template_vertex_positions"]
    result = []
    for side, rims in film_reader.rims().items():
        edges = []
        for rim in rims:
            band = rim[len(rim)//3: -len(rim)//3]
            distance = np.linalg.norm(template[band, None] - head.mean[None], axis=-1)
            distance[:, head.eye >= 0] = np.inf
            ids = np.unique(distance.argmin(axis=1))
            if len(ids) < 2 or not np.isfinite(distance[:, ids]).all():
                raise ValueError(f"No independent measurements of the {side} eyelids")
            edges.append(ids)
        if np.intersect1d(*edges).size:
            raise ValueError("Upper and lower lids need distinct measured points")
        result.append((side, edges))
    return result


def near_eye(data):
    """Use one eye for the whole clip. Never switch as the lids close."""
    scores = []
    for side, edges in bands(data["index"]):
        xy, error = data["points"][-1], data["unsure"][-1]
        top, bottom = [np.median(xy[:, ids, 1], axis=1) for ids in edges]
        sigma = np.mean([np.median(error[:, ids], axis=1) for ids in edges], axis=0)
        scores.append((np.median(sigma), side, bottom-top, sigma))
    _, side, vertical, sigma = min(scores, key=lambda a: a[0])
    return side, vertical, sigma


def profile_samples(gap, sigma, peaks, fps):
    """Check each independent observation in units of its own camera.

    A sustained opening can have its highest sample at opposite ends in
    two views. A split near the prominence cut is also unstable. For a
    calibrated pair require an actual summit in both tracks and compare
    every exposure in both directions. No signal is retimed or repaired.
    """
    if gap.shape != sigma.shape or gap.ndim != 2 or gap.shape[1] != 2:
        raise ValueError("Expected two simultaneous lip margin measurements")
    if not np.all(np.isfinite(sigma) & (sigma > 0)):
        raise ValueError("Invalid uncertainty on measured lip margins")
    low, high = np.percentile(gap, [5, 95], axis=0)
    span = high - low
    if np.any(span <= 0):
        return dict(usable=False, reason="Insufficient profile movement")
    y = (gap - low) / span
    noise = sigma / span
    # Each camera needs enough resolution to distinguish a complete
    # prominence from uncertainty in its two edge observations.
    if np.any(3 * np.median(noise, axis=0) >= .25):
        return dict(usable=False, reason="Unresolved central lip edges")
    crest = [find_peaks(g, distance=max(1., fps*.12))[0] for g in y.T]
    at = np.arange(len(gap))
    # Clipping the sample index at the ends never creates a new exposure.
    near = np.clip(at[:, None] + [-1, 0, 1], 0, len(at)-1)
    report = []
    for i, j in ((0, 1), (1, 0)):
        difference = np.abs(y[:, i, None] - y[near, j])
        sigma_ab = np.hypot(noise[:, i, None], noise[near, j])
        residual = difference / np.minimum(.25, 3 * sigma_ab)
        worst = int(np.argmax(residual.min(1)))
        matched = []
        for p in peaks[i]:
            # Even a flat-topped vowel has a summit in each view.
            # A neighbouring shoulder alone cannot stand in for one.
            match = crest[j][np.abs(crest[j]-p) <= 2]
            if not len(match):
                return dict(usable=False, reason=f"No corresponding lip peak for panel {i+1} exposure {p}")
            q = int(match[np.argmin(np.abs(match-p))])
            if matched and q <= matched[-1][1]:
                return dict(usable=False, reason="Repeated lip peak")
            if abs(y[p,i]-y[q,j]) >= min(.25, 3*np.hypot(noise[p,i], noise[q,j])):
                return dict(usable=False, reason=f"Different lip openings at exposures {p} and {q}")
            matched.append([int(p), q])
        report.append(dict(panel=i+1, peaks=matched, worst=worst,
                           error=float(residual[worst].min()),
                           discordant=np.flatnonzero(residual[:,1] >= 1).tolist()))
    return dict(usable=all(r["error"] < 1 for r in report), panels=report)


def time_profile(seconds, fps, gap, lids, uncertainty, blink, *, opened=None, margin_sigma=None):
    """Check lip timing globally and over each word, plus the single visible lid."""
    reasons = []
    if (gap.shape not in ((len(seconds), 2), (len(seconds), 3)) or len(seconds) < 12 or
            lids.shape != seconds.shape or uncertainty.shape != seconds.shape or
            not all(np.isfinite(a).all() for a in (seconds, gap, lids, uncertainty))
            or np.any(uncertainty < 0.) or not np.isfinite(fps) or fps <= 0):
        raise ValueError("Missing or invalid profile measurements")
    front, profile = gap[:, 0], gap[:, -1]
    others = gap.T[:-1]
    timing = [agreement.lag(a, profile, fps) for a in others]
    if not all(q and q["together"] >= .8 and abs(q["lag"]) <= 1 for q in timing):
        reasons.append("Profile lip opening does not follow the other cameras")

    # A rise or a fall on its own can give a misleading correlation lag.
    # Require peaks on the same exposures as well as local correlation.
    peaks = []
    for g in gap.T:
        amplitude = np.percentile(g, 95)-np.percentile(g, 5)
        p = find_peaks(g, prominence=max(1., amplitude*.25), distance=max(1., fps*.12))[0]
        peaks.append(p)
    if not all(len(p) for p in peaks):
        reasons.append("Insufficient independent profile articulation")
    samples = None
    if gap.shape[1] == 2 and margin_sigma is not None:
        samples = profile_samples(gap, margin_sigma, peaks, fps)
        if not samples["usable"]:
            reasons.append(samples.get("reason", "Profile and front lip observations disagree"))
    else:
        for p in peaks[-1]:
            if not any((abs(seq-p)<=2).any() for seq in peaks[:-1]):
                reasons.append(f"Unmatched profile vowel at {seconds[p]:.2f}s")
        for p in peaks[0]:
            if all((abs(seq-p)<=1).any() for seq in peaks[1:-1]) and not (abs(peaks[-1]-p)<=2).any():
                reasons.append(f"Missing profile vowel at {seconds[p]:.2f}s")
    for i in range(0, len(seconds)-round(fps)+1, max(1, round(.5*fps))):
        sl = slice(i, i+round(fps))
        if np.ptp(front[sl]) < .25*np.ptp(front):
            continue
        # A word can start in a margin that local lag discards. Compare
        # those actual exposures using neighbours from the full movie.
        # All independent views must confirm the onset on the same beat.
        margin = agreement.lag_radius(len(front[sl]), fps)
        interior = front[i+margin:sl.stop-margin]
        if np.ptp(interior) < .25*np.ptp(front):
            onset = [agreement.lag(a, profile, fps, window=sl) for a in others]
            if all(q and q["together"] >= .8 and abs(q["lag"]) <= 1 for q in onset):
                continue
        else:
            result = agreement.lag(front[sl], profile[sl], fps)
            if result and result["together"] >= .55:
                continue
        reasons.append(f"Check local speech in profile near {seconds[i]:.2f}s")

    if opened is not None and (opened.shape != seconds.shape or opened.dtype.kind != "b"):
        raise ValueError("Check exposure times for the open lids")
    baseline = np.median(lids[opened] if opened is not None and opened.sum() >= 3 else lids)
    closures = []
    if baseline <= 0 or np.mean(uncertainty < baseline*.5) < .95:
        reasons.append("Cannot resolve the visible eyelids in profile")
    else:
        fraction = lids / baseline
        # A profile supports one eye. A closure needs two actual samples.
        for at in agreement.peak_times(seconds, -fraction, fps, prominence=.30, low=-.5):
            close = (np.abs(seconds-at)*fps<=1.01) & (fraction<=.7)
            if close.sum() >= 2:
                closures.append(float(at))
        for a,b in [(blink,closures),(closures,blink)]:
            for event in a:
                if not any(abs(event-other)*fps<=1.01 for other in b):
                    reasons.append(f"Profile blink disagreement at {event:.2f}s")
    return dict(tracker="GLR", tracked=len(seconds), timing=timing, blinks=closures,
                openings=[seconds[k].tolist() for k in peaks], reasons=reasons,
                **({"samples": samples} if samples is not None else {}))


def review(report, track, data, gap, *, margin_sigma=None):
    """Retain the raw detector coverage as well as the separate observations."""
    if len(track["seconds"]) != len(gap) or float(data["fps"]) != float(track["fps"]):
        raise ValueError("Different camera clocks for profile checks")
    # Face Landmarker often sees nothing at 90 degrees. Report the native
    # coverage separately, even on a take rejected by the other panels.
    # Otherwise one genuine timing error is buried under a page of spurious
    # "missing marks" and the independent profile measurements disappear.
    if gap.shape != track["points"].shape[:2]:
        raise ValueError("The profile observations do not cover the same cameras")
    principal = pair(track)
    if gap.shape[1] == 3:
        base = agreement.comparison(principal, central=gap[:, :-1])
    else:
        # The front-only record is evidence, never a successful comparison.
        # This take still needs independently observed lips and the near eye.
        base = agreement.front_evidence(principal)
    score = np.minimum(agreement.score(principal, "eyeBlinkLeft"),
                       agreement.score(principal, "eyeBlinkRight"))
    opened = ((score < .4) & np.isfinite(principal["points"]).all((-2, -1))).all(1)
    eye, lids, sigma = near_eye(data)
    result = time_profile(track["seconds"], float(track["fps"]), gap, lids, sigma,
                          base["blinks"][0], opened=opened, margin_sigma=margin_sigma)
    result["visibleEye"] = eye
    base["tracked"] = report["tracked"]
    base["profile"] = result
    base["reasons"].extend(result["reasons"])
    base["usable"] = base.get("usable", True) and not base["reasons"]
    return base
