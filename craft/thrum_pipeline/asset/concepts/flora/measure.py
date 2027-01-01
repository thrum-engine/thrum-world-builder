"""An inspectable construction record. No generation model or implicit units."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..api import Task
from . import OPTIONS
from .matte import read_subject, orient, isolate, crown
from .surface import extract, linear


def measure(task: Task, out: Path) -> dict:
    settings = {k: v["default"] for k, v in OPTIONS["properties"].items() if "default" in v}
    settings.update(task.options)
    form = settings["form"]
    assumptions = [
        "Primary view shows one blade face. span_m is its maximum width without the petiole.",
        "The underside shares the blade cuticle. Normal relief and roughness are estimates from one image.",
        "The four foliage states share one cuticle. Flush tint, senescence and insect damage are inferred.",
        "Branch depth, phyllotaxis, fold, curl and wind response come from the growth recipe.",
    ]
    review = [
        "Check the cutout around the stalk and any lower lobes in source.png.",
        "Check the blade crease, fine veins and baked shadows in the opposed lights.",
        "Inspect the root, fork collars and crown density in the whole plant and lower detail tiers.",
    ]
    rgb, alpha, evidence = read_subject(task.primary, settings.get("crop"))
    rgb, alpha, tip = orient(rgb, alpha, settings["tip"])
    width = task.span_m
    if width is None:
        width = {"tree": .076, "shrub": .065, "rosette": .09}[form]
        assumptions.append(f"No scale supplied. Blade width assumed to be {width:g} m.")
    if not .005 <= width <= .72:
        raise ValueError("span_m is the blade width in metres, supported from 0.005 to 0.72.")
    tex, blade = isolate(rgb, alpha, width, settings["texture"]//2)
    if not blade["petiole_px"]:
        assumptions.append("No distinct petiole detected. Attach a short stem to the basal margin.")
    if blade["petiole_srgb"] is None:
        assumptions.append("Stalk too fine to sample opaque tissue. Use an olive petiole.")
    pigment = np.asarray(blade["petiole_srgb"] or [.64, .62, .31])
    blade["petiole_linear_rgb"] = linear(pigment).round(6).tolist()
    finish = extract(tex, blade, out, strength=settings["delight"],
                     roughness=settings["roughness"], seed=settings["seed"])
    specimen = crown(task.views["specimen"]) if "specimen" in task.views else None
    if not specimen:
        assumptions.append("Crown shape is inferred from form. A specimen construction view can constrain it.")
    fallback = {"tree": 3.2, "shrub": .76, "rosette": blade["length_m"] * 1.16}[form]
    if task.size_m and "height_m" in settings and abs(task.size_m[1]-settings["height_m"]) > .001:
        raise ValueError("Keep size_m height and height_m consistent, or supply only size_m.")
    height = task.size_m[1] if task.size_m else settings.get("height_m", fallback)
    span = height * (specimen["width_height"] if specimen else {"tree": .79, "shrub": 1.18, "rosette": 1.86}[form])
    size = task.size_m or (span, height, span)
    if not (.06 <= height <= 16 and min(size) >= .02 and max(size) <= 24):
        raise ValueError("Plant size in metres must include a height between 0.06 and 16.")
    if form != "rosette" and blade["length_m"] > .72*height:
        raise ValueError("Leaf length exceeds 72% of plant height. Check span_m or select a rosette.")
    if form == "rosette" and blade["length_m"] < .43*height:
        raise ValueError("This rosette cannot reach the requested height. Check the blade width or height.")
    if not task.size_m and "height_m" not in settings:
        assumptions.append(f"No target height supplied. Assumed {height:.3f} m for this growth form.")
    if blade["width_px"] < 100:
        review.append("The source offers less than 100 pixels across the blade. Inspect close-up texture softness.")
    if set(task.views) - {"specimen"}:
        review.append("Only the optional specimen construction view is used alongside the primary blade.")
    return {
        "observations": {**evidence, "tip": tip, "blade": blade, "surface": finish, "crown": specimen},
        "assumptions": assumptions, "review": review, "size_m": list(size), "options": settings,
        "constrain_width": bool(task.size_m or specimen),
        "maps": {"blade": "blade.png", "normal": "blade-normal.png", "orm": "blade-orm.png",
                 "gain": "gain.png", "isolated": "source.png"},
    }
