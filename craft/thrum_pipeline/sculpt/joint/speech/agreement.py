"""Motion measurements from matching tracks. Scores stay evidence, in their own units."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from .landmarks import measures


MIN_LAG_PAIRS = 6


def score(d, name):
    return d["scores"][:, :, list(d["names"]).index(name)]


def peak_times(t, signal, fps, *, prominence, low=-np.inf):
    """Report observed peaks, ignoring missing frames and duplicate maxima."""
    ok = np.isfinite(signal)
    if not ok.any():
        return np.array([])
    y = np.interp(t, t[ok], signal[ok])
    maxima = find_peaks(y, height=low, distance=max(1.,.12*fps), prominence=prominence)[0]
    return t[maxima[ok[maxima]]]


def lag_radius(samples, fps):
    return min(int(round(fps*.25)), samples//5)


def required_pairs(count):
    """Minimum support on the common interval of a timing comparison."""
    return max(MIN_LAG_PAIRS, count//2)


def lag(a, b, fps, *, window=None):
    """Compare equal interior ranges, without shifting the capture."""
    if len(a) != len(b) or len(a) < 12:
        raise ValueError("Both panels need a common sequence of at least 12 samples")
    start, stop = (0, len(a)) if window is None else (window.start, window.stop)
    half = lag_radius(stop-start, fps)
    idx = np.arange(max(start, half), min(stop, len(a)-half))
    result = []
    for i in range(-half, half+1):
        x, y = a[idx], b[idx+i]
        use = np.isfinite(x) & np.isfinite(y)
        if use.sum() < required_pairs(len(idx)):
            continue
        x, y = x[use], y[use]
        if min(np.ptp(x), np.ptp(y)) < 1.e-6:
            continue
        result.append((i, float(np.corrcoef(x, y)[0, 1])))
    zero = dict(result).get(0)
    if zero is None:
        return None
    peak, value = max(result, key=lambda row: (row[1], -abs(row[0])))
    return dict(lag=peak, peak=value, together=zero)


def stroke_times(a, b, fps):
    """Match individual opening and closing strokes around shared peaks.

    Overlapping windows let a fast release in one camera precede the
    other while the vowel peak itself still coincides. Each camera
    measures three fractions of its own rise, in exposure units. Only
    compare prominent peaks with an unambiguous counterpart.
    """
    distance = max(1., .12*fps)
    peaks = [find_peaks(x, distance=distance, prominence=.045, height=.05)[0] for x in (a, b)]
    if not all(map(len, peaks)):
        return
    for i, p in enumerate(peaks[0]):
        j = int(np.argmin(abs(peaks[1]-p)))
        q = peaks[1][j]
        if abs(q-p) > distance or np.argmin(abs(peaks[0]-q)) != i:
            continue
        for direction in (-1, 1):
            boundary = 0 if direction < 0 else len(a)-1
            prev = [marks[n+direction] if 0 <= n+direction < len(marks) else boundary
                    for marks, n in zip(peaks, (i, j))]
            to = max(prev) if direction < 0 else min(prev)
            if (to-p)*direction <= 0 or (to-q)*direction <= 0:
                continue
            brackets = []
            for x, high in zip((a, b), (p, q)):
                part = np.arange(high, to+direction, direction)
                y = x[part]
                if not np.isfinite(y).all() or y[0] - y.min() < .07:
                    break
                brackets.append((int(part[y.argmin()]), int(high)))
            if len(brackets) == 2:
                yield brackets


def offsets(gap, brackets):
    """Time six crossings in two views, starting at each low point."""
    times = []
    for x, (low, high) in zip(gap, brackets):
        step = 1 if high > low else -1
        idx = np.arange(low, high + step, step)
        y = x[idx]
        if not np.isfinite(y).all() or y[-1] <= y[0]:
            return
        u = (y-y[0])/(y[-1]-y[0])
        # Crossings nearest the summit, so a preceding small rise does not trigger a word.
        times.append(np.interp([.2,.5,.8], np.minimum.accumulate(u[::-1])[::-1], idx))
    return times[1]-times[0]


def stroke_review(t, fps, gap, central, cam, reviews, reasons):
    """Call out local differences even when the phrase has zero lag.

    Cameras change the apparent shape of a vowel. A delay is decisive
    when one view precedes the other throughout the same stroke (early,
    middle and late) by more than one exposure in both independent
    measurements. Preserve lesser disagreements for visual review.
    """
    mp = gap[:, [0, cam]].T
    for marks in stroke_times(*mp, fps):
        video = offsets(mp, marks)
        if video is None or abs(np.median(video)) <= 1.01:
            continue
        wet = offsets(central[:, [0, cam]].T, marks) if central is not None else None
        sign = np.sign(np.median(video))
        time = float(t[min(marks[0])])
        confirmed = bool(wet is not None and np.all(wet*sign > 1.01))
        required = bool(np.all(video*sign > 1.01))
        reviews.append(dict(panel=cam+1, start=time, stroke=marks, offsets=video.tolist(),
                            central=None if wet is None else wet.tolist(),
                            confirmed=confirmed and required))
        if required and (wet is None or confirmed):
            reasons.append(f"Check lip stroke in panel {cam+1} near {time:.2f}s")


def passage(a, b):
    """Lag in frames on a single rise or fall, where correlation has no peak.

    For monotone observations compare when the two cameras cross the same
    fractions of their own stroke. A view can project a different amplitude.
    Multiple strokes, occlusion and flat views still need the peak test.
    """
    times = []
    for y in (a, b):
        if not np.isfinite(y).all() or y[-1] == y[0]:
            return None
        u = (y-y[0])/(y[-1]-y[0])
        if np.any(np.diff(u) < 0):
            return None
        times.append(np.interp([.2,.5,.8], u, np.arange(len(y))))
    if np.sign(a[-1]-a[0]) != np.sign(b[-1]-b[0]):
        return None
    return float(np.max(np.abs(times[0]-times[1])))


def lid_rest(eyes, scores, common=None):
    """Measure each eye on exposures where both cameras still see open lids.

    A sustained downward gaze can occupy most of the recording. The same
    eye then looks shut in front and half open in the oblique image.
    Use common exposures for the scale only. Events remain independent.
    """
    valid = np.isfinite(eyes).all(1)
    if not valid.any():
        return np.zeros(2)
    opened = valid & (scores < .4)
    if common is not None and (common & opened).sum() >= 3:
        opened &= common
    return np.median(eyes[opened if opened.sum() >= 3 else valid], axis=0)


def blink_times(t, fps, scores, eyes, *, rest=None):
    """Use a bilateral closure even if the oblique blendshape is weak.

    On an angled face both lid gaps can collapse while the lower of the
    two classifier scores stays below its usual trigger. Measure the mean fraction of
    each eye's normal gap, with bilateral support on two exposures. A wink or isolated tracking error will not
    qualify. The two measurements refer to the same event within one frame.
    """
    threshold = .40
    times = peak_times(t, scores, fps, prominence=.25, low=threshold).tolist()
    valid = np.isfinite(eyes).all(1)
    if not valid.any() or not fps > 0:
        return times
    if rest is None:
        rest = lid_rest(eyes, scores)
    if (rest <= 0).any():
        return times
    relative = eyes / rest
    gaps = relative.mean(axis=1)
    for event in peak_times(t, -gaps, fps, prominence=.3, low=-.5):
        neighbours = (np.abs(t-event)*fps <= 1.01) & valid
        if np.count_nonzero((relative[neighbours] <= .7).all(1)) < 2:
            continue
        if not any(abs(event-q)*fps <= 1.01 for q in times):
            times.append(float(event))
    # A classifier can fire again in the middle of a long downward look.
    # Check whether there is an open lid on either side of this event,
    # within the same local stroke. Retain the start and end of a long
    # closure, and do not infer missing data from the ends of the clip.
    def inside_closure(event):
        local = np.abs(t-event) <= .25
        return (local.sum() >= round(.45*fps) and valid[local].all()
                and np.all(gaps[local] < .5))
    return sorted(event for event in times if not inside_closure(event))


def comparison(data, *, central=None):
    result = _measurements(data, central=central)
    if len(result["tracked"]) < 2:
        result["reasons"].append("A second simultaneous view is missing")
    result["usable"] = not result["reasons"]
    return result


def front_evidence(data):
    """Check a frontal track before pairing it with a separately measured profile."""
    if data["points"].shape[1] != 1:
        raise ValueError("Expected the front camera on its own")
    return _measurements(data)


def _measurements(data, *, central=None):
    """Test articulation and blink agreement before a common geometry solve.

    These checks can refuse an incompatible recording. Passing them never
    certifies visual quality or the physical accuracy of a reconstruction.
    """
    t, fps = data["seconds"], float(data["fps"])
    good = np.isfinite(data["points"]).all((-2, -1))
    seen = good.mean(0)
    m = measures(data)
    scores = {name: score(data,name) for name in
              ("jawOpen", "mouthSmileLeft", "mouthSmileRight", "eyeBlinkLeft", "eyeBlinkRight", "browInnerUp")}
    peaks, blinks, drifts, reasons, reviews = [], [], [], [], []
    if central is not None and central.shape != m['opening'].shape:
        raise ValueError('GLR lip observations have a different clock or camera layout')
    if len(t) < 12 or not 0 < fps or np.any(abs(np.diff(t)*fps - 1.) > .05):
        reasons.append("Unequal or insufficient frame intervals")
    blink = np.minimum(scores["eyeBlinkLeft"], scores["eyeBlinkRight"])
    eyes = np.stack((m["lidLeft"], m["lidRight"]), axis=-1)
    common = ((blink < .4) & good).all(1)
    rest = [lid_rest(eyes[:,cam], blink[:,cam], common) for cam in range(len(seen))]
    for cam, count in enumerate(seen):
        if count < .95:
            reasons.append(f"Panel {cam+1} tracks {count:.1%} of frames")
        opening = m["opening"][:,cam]
        peaks.append(peak_times(t, opening, fps, prominence=.045, low=.05).tolist())
        blinks.append(blink_times(t, fps, blink[:,cam], eyes[:,cam], rest=rest[cam]))
        if not cam or len(t)<12:
            continue
        delta = {key: lag(a[:,0],a[:,cam], fps) for key,a in (m|scores).items()}
        drifts.append(delta)
        j = delta["opening"]
        if j is None or j["together"] < .8 or abs(j["lag"]) > 1:
            reasons.append(f"Panel {cam+1} does not follow the frontal mouth")
        # A generated two-panel take can invent a complete blink on just one
        # side. Check both directions. An oblique detector may be less certain,
        # so also accept measured lid closure relative to that panel's own gap.
        gaps = (m["lidLeft"] + m["lidRight"]) * .5
        for eye, other in ((0, cam), (cam, 0)):
            for event in blinks[eye]:
                if any(abs(event - q) * fps <= 1.01 for q in blinks[other]):
                    continue
                close = (np.abs(t - event) * fps <= 1.01) & good[:, other]
                baseline = rest[other].mean()
                if (not close.any() or baseline <= 0 or
                        np.min(gaps[close, other]) > .7 * baseline):
                    reasons.append(f"Panel {eye+1} blinks without panel {other+1} at {event:.2f}s")
        stroke_review(t, fps, m["opening"], central, cam, reviews, reasons)
        # A global score can hide a word that moved to another time.
        for start in range(0,len(t)-round(fps)+1,max(1,round(.5*fps))):
            sl = slice(start, start+int(round(fps)))
            a, b = m["opening"][sl,0], m["opening"][sl,cam]
            if np.isfinite(a).sum() < fps*.8 or np.isfinite(b).sum() < fps*.8:
                reasons.append(f"Missing facial marks near {t[start]:.2f}s")
                continue
            if np.nanmax(a)-np.nanmin(a) < .07:
                continue
            j = lag(a,b,fps)
            if j is not None and j["together"] >= .55 and abs(j["lag"]) <= 2:
                continue
            # A local correlation drops margins to test the same samples
            # at every lag. A word can begin inside that discarded strip.
            # In that case compare the window against the uncut movie,
            # retaining only frames with real neighbours at every offset.
            # Both detectors must locate the same event, even if the
            # other camera projects a different amplitude.
            margin = lag_radius(len(a), fps)
            if np.ptp(a[margin:-margin]) < .07 and np.isfinite(a).all() and np.isfinite(b).all():
                full = lag(m["opening"][:,0], m["opening"][:,cam], fps, window=sl)
                if full and abs(full["lag"]) <= 1 and full["together"] >= .8:
                    other = lag(central[:,0], central[:,cam], fps, window=sl) if central is not None else None
                    reviews.append(dict(panel=cam+1, start=float(t[start]), video=full,
                                        margin=margin, glr=other))
                    if (other and abs(other["lag"]) <= 1 and other["together"] >= .8
                            and abs(other["lag"] - full["lag"]) <= 1):
                        continue
            ramp = passage(a, b)
            # On one monotone fall the peak of a normalised correlation need
            # not locate the event. An independent detector must confirm the
            # centre margins move at the same time. Never waive a reversal,
            # missing observations, or disagreement at the actual frame time.
            if ramp is not None and j is not None and j["together"] >= .8:
                other = lag(central[sl, 0], central[sl, cam], fps) if central is not None else None
                reviews.append(dict(panel=cam+1, start=float(t[start]), video=j,
                                    crossings=ramp, glr=other))
                if other and abs(other["lag"]) <= 1 and other["together"] >= .8:
                    continue
            reasons.append(f"Check local speech timing near {t[start]:.2f}s")
    return dict(frames=len(t), fps=fps, tracked=good.sum(0).tolist(),
                openings=peaks, blinks=blinks, timing=drifts, reviews=reviews, reasons=reasons)


def readout(report):
    print("tracked", report["tracked"], "of", report["frames"], "openings",
          [np.round(v,2).tolist() for v in report["openings"]], "blinks",
          [np.round(v,2).tolist() for v in report["blinks"]])
    for delta in report["timing"]:
        print({k: (v["lag"],round(v["together"],3)) if v else None for k,v in delta.items()
               if k in ("opening","jawOpen","eyeBlinkRight","browInnerUp","width","upper","lower")})
    print("Needs review",report["reasons"] if report["reasons"] else "compare against rig")


if __name__ == "__main__":
    import sys
    for path in map(Path,sys.argv[1:]):
        with np.load(path) as d:
            report = comparison(dict(d))
        path.with_suffix(".json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        readout(report)

