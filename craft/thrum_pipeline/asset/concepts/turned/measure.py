"""Use mirror agreement to distinguish a useful turner's section from a bad premise."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from ..geometry.isolate import bounds, read_subject


def silhouette(path, crop=None):
    rgb, alpha, info = read_subject(path, crop, max_edge=3072)
    mask = alpha > .49
    x, y, u, v = bounds(mask)
    if x < 1 or y < 1 or u >= mask.shape[1] or v >= mask.shape[0]:
        raise ValueError("The subject touches the frame. Use a full silhouette on a clear background.")
    if min(v-y, u-x) < 45:
        raise ValueError("Provide at least 45 px across each axis of the object")
    rows = mask[y:v]
    left = np.argmax(rows, axis=1)
    right = rows.shape[1] - np.argmax(rows[:, ::-1], axis=1)
    mid = (left + right) / 2
    centre = float(np.median(mid))
    extents = right - left
    inside = np.maximum(0, extents - rows.sum(axis=1)).sum() / extents.sum()
    skew = float(np.quantile(abs(mid-centre), .95) / (u-x))
    if not rows.any(axis=1).all() or inside > .04 or skew > .066:
        raise ValueError("This outline has large voids or is asymmetric. Isolate the body and build the "
                         "attachments separately, or use a different family.")
    # Estimate subpixel crossings at 50% coverage; keep rolled lips and narrow grooves.
    indices = np.arange(v-y)
    def edge(edge, side):
        inner = alpha[y:v][indices, edge]
        outer = alpha[y:v][indices, edge+side]
        return edge + .5 + side * np.clip((inner-.5) / np.maximum(inner-outer, .01), 0, 1)
    lw, rw = edge(left, -1), edge(right-1, 1)
    radii = (rw-lw)*.5
    radii = ndi.gaussian_filter1d(ndi.median_filter(radii, size=3), sigma=.77)
    # A canted lip can finish on a single row of anti-aliasing. Do not construct a needle on it.
    edge_rows = max(1, round(.0025*len(radii)))
    for end in (radii, radii[::-1]):
        end[:edge_rows] = np.maximum(end[:edge_rows], .83 * np.median(end[edge_rows:edge_rows+3]))
    description = dict(info, bounds_px=[x,y,u,v], axis_px=round(centre, 3),
                       asymmetry_p95=round(skew, 5), void_fraction=round(float(inside), 5))
    return rgb[y:v], mask[y:v], description, radii, (lw+rw)/2


def reduce_profile(profile, tolerance):
    # Simplify the *metric* section, not the camera-space radius samples.
    path = cv2.approxPolyDP(np.asarray(profile, dtype="f"), tolerance, False).reshape(-1, 2)
    return path.astype(float)


def solve(task, out):
    opt = task.options
    if not set(task.views) <= {"back", "top", "base"}:
        raise ValueError("Use a level back view or a square-on lid or base beside the main profile")
    if task.options.get("hollow") and "top" in task.views:
        raise ValueError("A hollow rim is open. Supply a lid image only for a closed vessel.")
    rgb, mask, observed, radius, mid = silhouette(task.primary, opt.get("crop"))
    height = opt.get("height_m") or (task.size_m and task.size_m[1])
    width = task.span_m or (task.size_m and task.size_m[0])
    if not width and not height:
        raise ValueError("Supply the widest physical span_m or options.height_m. A photograph has no metric scale.")
    ratio = len(radius) / (2 * radius.max())
    width = float(width or height / ratio)
    height = float(height or width * ratio)
    if min(width, height) < .005 or max(width,height) > 200:
        raise ValueError("This profile is outside the 5 mm–200 m working range")
    if task.size_m and abs(task.size_m[2]-width) > .05*width:
        raise ValueError("A round body needs the same depth and width")
    review = []
    if abs(height / width / ratio - 1) > .03:
        review.append("The two specified dimensions change the measured aspect ratio by over 3%.")
    if observed["asymmetry_p95"] > .012:
        review.append("The axis wanders. Check for perspective or small accessories absorbed into the body.")
    outliers = np.abs(mid-observed["axis_px"]) > .042 * radius.max()
    if outliers.mean() > .005 and observed["asymmetry_p95"] <= .012:
        review.append("A small off-axis part becomes concentric. Check stoppers and the contact end against a top view.")
    if observed["matte"] == "border":
        review.append("The backdrop supplied the silhouette. Check the foot for remnants of the contact shadow.")
    if min(len(radius),2*radius.max()) < 220:
        review.append("The input gives fewer than 220 pixels across an axis. Fine engraved detail is unmeasured.")
    if "back" in task.views:
        _, _, back, back_r, _ = silhouette(task.views["back"])
        u = np.linspace(0,1,128)
        def resample(r):
            return np.interp(u, np.linspace(0,1,len(r)), r/r.max())
        diff = float(np.quantile(abs(resample(radius)-resample(back_r)),.9))
        if diff > .095 or abs(len(back_r) / (2 * back_r.max()) / ratio - 1) > .07:
            raise ValueError("The opposed view changes the profile. Recheck that both images show the same object.")
        observed.update(back=back, back_delta_p90=round(diff, 5))
    nominal = width / (2 * radius.max())
    y = np.linspace(0, height, len(radius))
    profile = np.stack([y, radius[::-1]*nominal], axis=-1)
    hollow = opt.get("hollow", False)
    wall = opt.get("wall_m", min(.012, width * .022, height * .09))
    if opt.get("wall_m") and not hollow:
        raise ValueError("Set hollow to use a wall thickness")
    if hollow and (wall >= .8 * profile[:,1].min() or wall >= .33 * height):
        raise ValueError("The chosen wall closes the vessel. Supply a thinner wall_m.")
    if not (profile[:, 1] > 1e-5).all():
        raise ValueError("Empty or split profile. Isolate one intact object.")
    outside = reduce_profile(profile, min(height,width)*.0002)
    draft = Image.fromarray(np.uint8(rgb * 255 + .5))
    paint = ImageDraw.Draw(draft, mode="RGBA")
    paint.line([(observed["axis_px"], 0), (observed["axis_px"], len(radius))], fill=(255,190,73,170), width=2)
    for sign in (-1, 1):
        paint.line([(observed["axis_px"] + sign*r/nominal, (1-h/height)*(len(radius)-1))
                    for h,r in outside], fill=(64,237,209,220), width=2)
    draft.save(out / "section.png")
    Image.fromarray(mask.astype("uint8")*255).save(out / "silhouette.png")
    np.savez(out / "profile.npz", radius=radius.astype("f"), mid=mid.astype("f"))
    material = opt.get("material", "paint")
    for band in opt.get("bands", []):
        if band["from"] >= band["to"]:
            raise ValueError("Band 'from' must be below 'to'")
    return dict(observations=observed, assumptions=[
        "The camera is level and the object has a circular cross section.",
        "The two images supply the opposed surfaces." if "back" in task.views else
        "The back repeats a feathered continuation of the visible surface.",
        f"The rim and inner wall are inferred at {wall*1000:.1f} mm." if hollow else
        ("The ends use square-on images where supplied, otherwise sampled body colours and an inferred finish."),
        f"{material.title()} finish and microrelief are material priors, not measured reflectance.",
    ], review=review, profile=outside.round(8).tolist(), height_m=height, width_m=width,
        material=material, hollow=hollow, wall_m=wall, section="section.png")
