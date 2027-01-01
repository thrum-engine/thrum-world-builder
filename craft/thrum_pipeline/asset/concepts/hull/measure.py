"""Infer a consistent real-world frame. Record conflicting views before meshing."""
from __future__ import annotations

import numpy as np
from PIL import Image

from ..geometry.isolate import bounds, read_subject
from .views import CHARTS, images, index
from .volume import carve, compare, surface


def silhouette(path):
    _, alpha, meta = read_subject(path)
    mask = alpha > .5
    x, y, r, b = bounds(mask)
    if min(x, y, mask.shape[1]-b, mask.shape[0]-r) == 0:
        raise ValueError("A view touches the frame. Include the whole object and a little empty space.")
    if min(r-x, b-y) < 20:
        raise ValueError("The subject is too small to measure on one axis.")
    return mask[y:b, x:r], dict(meta, bounds_px=[x, y, r, b])


def calibration(masks, task):
    options = task.options
    width = task.span_m or (task.size_m and task.size_m[0])
    if not width:
        raise ValueError("Specify the front width with span_m, or the full size_m [width, height, depth].")
    ratios = {name: m.shape[1] / m.shape[0] for name, m in masks.items()}
    height = task.size_m[1] if task.size_m else width / ratios["front"]
    estimates = []
    for name in ratios:
        if name in {"profile", "left"}:
            estimates.append(height * ratios[name])
        if name in {"top", "base"}:
            estimates.append(width / ratios[name])
    depth = task.size_m[2] if task.size_m else options.get("depth_m")
    if depth is None and not estimates:
        raise ValueError("Add a right profile or a plan, or give the cutout an explicit depth_m.")
    depth = depth or float(np.median(estimates))
    size = [float(width), float(height), float(depth)]
    if task.size_m and abs(width - task.size_m[0]) > 1e-6:
        raise ValueError("Choose the same width in size_m and span_m")
    if "depth_m" in options and abs(depth - options["depth_m"]) > 1e-6:
        raise ValueError("Choose the same depth in size_m and depth_m")
    if not .005 <= min(size) <= max(size) <= 1000:
        raise ValueError("Use a prop between 5 mm and 1 km in each dimension")
    error = {}
    for view, ratio in ratios.items():
        right, down, _ = CHARTS[view]
        target = size[index(right)] / size[index(down)]
        drift = abs(ratio / target - 1)
        if drift > options.get("tolerance", .065):
            raise ValueError(f"{view} proportions differ by {drift:.1%}. Check scale, top orientation and camera drift.")
        error[view] = round(drift, 6)
    return size, error


def solve(task, out):
    masks, observations = {}, {}
    for view, path in images(task):
        masks[view], observations[view] = silhouette(path)
    size, drift = calibration(masks, task)
    pitch = max(size) / task.options.get("resolution", 144)
    if min(size) < 5 * pitch:
        raise ValueError("Fewer than five cells across the thinnest extent. Increase resolution or choose a thicker part.")
    bevel = task.options.get("bevel_m", min(size)*.034)
    if bevel > min(size)*.35:
        raise ValueError("Choose a bevel no greater than 35% of the thinnest extent")
    data, coordinates = carve(masks, size, pitch, bevel)
    points, faces, info = surface(data, coordinates)
    projection = compare(points, faces, masks, size, out)
    for name in masks:
        observations[name].update(aspect_error=drift[name], overlap=projection[name])
        Image.fromarray(masks[name]).save(out/(name + ".png"))
    Image.fromarray(masks["front"]).save(out/"silhouette.png")
    low = [f"{name} {score:.1%}" for name,score in projection.items()
           if score < task.options.get("min_overlap", .9)]
    if low:
        raise ValueError("Views disagree after carving (" + ", ".join(low) +
                         "). Check the profile direction and remove distracting silhouettes.")
    np.savez(out/"surface.npz", points=points, faces=faces)
    missing = [v for v in CHARTS if v not in masks]
    assumptions = ["Level orthographic views of one stationary subject, aligned by their physical bounds.",
                   "The visual hull fills hidden cavities. Relief smaller than the grid uses the surface maps."]
    if missing:
        assumptions.append("Inferred surface for " + ", ".join(missing) + ".")
    if all(k in {"front", "back"} for k in masks):
        assumptions.append("This is an extrusion. Only front and back outlines constrain the depth.")
    return dict(observations=observations, size_m=size, pitch_m=pitch, bevel_m=bevel,
                surface=info, assumptions=assumptions, review=[
                    "Check the comparison masks, thin parts and through holes before approving the fit.",
                    "Inspect the reloaded side and underside for projected paint and coverage.",
                    "Check a further angle that was not selected for construction."])
