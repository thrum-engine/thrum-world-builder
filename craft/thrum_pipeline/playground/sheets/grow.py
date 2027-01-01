"""Sheet 6: every view of the accepted sheet of body and head drawn once more, much larger, so that skin shows its pores.

A view is cut out of the sheet, enlarged, covered with noise up to the middle of the drawing and drawn on from there, from the character's own casting words and without any reference. What is broad
outlasts that much noise: outline, build, features and the places of things stay, so the cameras and the sculpt that were fitted to the sheet still hold. What is finer than some millimetres is drawn
new, as finely as in a picture from words alone. Drawn from a reference instead, the same skin comes back retouched: a third of the detail below a millimetre (forehead .27 / .36 / .59 % against
1.39 / 1.43 / 1.39 % in bands from .15 to 1.2 mm; grown again .30 / .61 / .88, and .5 to 1.1 / 1.0 / 1.4 on cheek and nose), and enlarging it brings none at all.

The new detail is another one in every view, so the skin takes each place from one view alone (sculpt/joint/skin_sheets.py). Views that show nothing but the shaved scalp are left out.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .closeups import Accepted
from .sheets import GROWN, LCM, SEEN, Field, Order

SIGMAS = (1.0, .9677, .8877, .75, .5336, .2326, 0.0)  # the six steps of the drawing model
FIRST = 3  # the step it is drawn on from. One earlier the face becomes somebody else's (likeness .71 against .87), one later nothing new comes in
PIXELS = {"head": 61e6, "body": 24e6}  # a head at .036 mm a pixel, a whole figure at .15 to .27: as fine as the map of the body can hold
LONGEST = 12032
SKIN = "It shows real skin that has not been retouched, with pores, fine lines and fine down, no make-up. "
LIGHT = ("She is inside a round white tent that glows evenly from all sides, like under a white overcast sky: the left and the right half of her face and body are equally bright. "
         "Plain white background without anything in it, no lettering.")
WORDS = {
    "head": "Unretouched colour studio close-up photograph of the head and the neck of {who}. Her head is shaved clean for a scan, she keeps a calm neutral face with closed lips. " + SKIN +
            "Taken by an experienced photographer on a medium-format camera with a 120 mm macro lens at f/16, everything in sharp focus from edge to edge, straight from the camera. " + LIGHT,
    "body": "Unretouched colour studio photograph of the whole figure of {who}. Her head is shaved clean for a scan, she stands upright with a calm neutral face, arms held away from the body, fingers apart. "
            "{worn} " + SKIN + "Taken by an experienced photographer on a medium-format camera with an 85 mm lens at f/11, everything in sharp focus from head to toe, straight from the camera. " + LIGHT}
BARE = "Bare unobstructed natural skin across the entire body with bare feet, zero clothing or jewelry."
HAIR = re.compile(r"\b(?:hair|haired|haircut|bob|braids?|plaits?|ponytail|bangs|fringe|curls?|locks|bun|beard|moustache|stubble)\b", re.I)
KEPT = re.compile(r"\b(?:eye ?brows?|brows?|lash(?:es)?|freckl\w*)\b", re.I)
OF_HAIR = re.compile(r"(?:very|long|short|medium|(?:shoulder|waist|chin)-length|thick|thin|fine|dense|full|loose|loosely|soft|softly|curly|wavy|straight|silky|shiny|glossy|messy|natural|naturally|flowing|big|voluminous|and|\s)+", re.I)
LIMITS = {"place": .95, "colour": 5.0, "moved": .85, "person": .65, "lines": .5, "blown": .5}


def without_hair(said: str) -> str:
    """The description as it is, less what it says about the hair of the head: brows, lashes and freckles stay."""
    out: list[str] = []
    for part in re.findall(r"[^,.;]+[,.;]?", said):
        if not HAIR.search(part) or KEPT.search(part):
            out.append(part)
            continue
        first = re.split(r"\s+(?:with|and|has|having|wearing)\s+", part, maxsplit=1)[0]
        if first != part and not HAIR.search(first):  # "a man with a short beard"
            out.append(first + ("," if part[-1] in ",.;" else ""))
            continue
        while out and OF_HAIR.fullmatch(out[-1].rstrip(",.;")):  # "long, thick," stood for the hair as well
            out.pop()
    return re.sub(r"\s+", " ", "".join(out)).strip(" ,;.")


def words(said: str, group: str, worn: str = BARE) -> str:
    return WORDS[group].format(who=without_hair(said) or "one adult", worn=worn)


def size_for(w: float, h: float, pixels: float) -> tuple[int, int]:
    k = min(math.sqrt(pixels / (w * h)), LONGEST / max(w, h))
    return max(64, int(w * k / 64) * 64), max(64, int(h * k / 64) * 64)


def views(size: str) -> list[str]:
    """A draft is one picture of the face: it shows whether the words and the accepted sheet get along."""
    return ["head_front"] if size == "draft" else [f"{g}_{v}" for g, ids in GROWN.items() for v in ids]


def skin_orders(size: str, seed: int, inputs: dict, folder: Path) -> list[Order]:
    a, out = Accepted(inputs["body"]["body"]), []
    said, worn = inputs.get("said") or a.order.get("prompt", ""), inputs.get("worn") or BARE
    for id_ in views(size):
        f = a.fields[id_]
        part = folder / f"{id_}_part.png"
        im = a.view(id_)
        Image.fromarray(im).save(part, compress_level=3)
        w, h = size_for(im.shape[1], im.shape[0], 16.8e6 if size == "draft" else PIXELS[f["group"]])
        k = math.sqrt(w * h / (im.shape[0] * im.shape[1]))
        one = Field(id_, f["label"], f["group"], 0, 0, w, h, f["mm_per_px"] / k, f["yaw"], f["pitch"], f.get("roll", 0.0), (f["cx"] - f["x"]) * w / im.shape[1], (f["cy"] - f["y"]) * h / im.shape[0], tuple(f["at"]))
        out.append(Order("skin", id_, w, h, seed, words(said, f["group"], worn),
                         [{"label": "part", "path": str(part), "why": f"the same view of the accepted sheet, seen {SEEN[id_.split('_', 1)[1]]}, enlarged and drawn on from the middle"}], {**LCM, "grown_from": FIRST}, [one]))
    return out


def graph(order: dict, name: str) -> dict:
    """What the picture program is sent: the enlarged part instead of pure noise, and only the later steps."""
    from ..providers import MiniMaxH3RunPodProvider

    s, k, w, h = order["settings"], order["settings"]["grown_from"], order["width"], order["height"]
    g = MiniMaxH3RunPodProvider._build_api_graph(None, prompt_text=order["prompt"], uploaded_names=[], width=w, height=h, seed=order["seed"], steps=len(SIGMAS) - 1, sampler_kind="lcm", s_noise=s["s_noise"], s_noise_end=s["s_noise_end"],
                                                 scheduler="simple")
    noise = s["s_noise"] + (s["s_noise_end"] - s["s_noise"]) * k / (len(SIGMAS) - 2)
    g["42"] = {"class_type": "LoadImage", "inputs": {"image": name}}
    g["43"] = {"class_type": "ImageScale", "inputs": {"image": ["42", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "disabled"}}
    g["44"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["43", 0], "vae": ["3", 0]}}
    g["23"] = {"class_type": "SamplerLCM", "inputs": {"s_noise": noise, "s_noise_end": s["s_noise_end"], "noise_clip_std": 0.0}}
    g["46"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": ", ".join(f"{v:.4f}" for v in SIGMAS[k:])}}
    g["25"]["inputs"].update(latent_image=["44", 0], sigmas=["46", 0], sampler=["23", 0])
    return g


def check(order, picture: str | Path):
    """Is it still the picture it was grown from? Outline, colour, everything in its place, the same face, and none of the lines that a drawing model can weave in."""
    from .checks import Check, Report, face, lab, lines, load, overlap, plain, solid

    o, rgb, out = plain(order), load(picture), []
    f, old = o["fields"][0], load(o["references"][0]["path"])
    name, high, wide = f["label"], *old.shape[:2]
    new = cv2.resize(rgb, (wide, high), interpolation=cv2.INTER_AREA)
    mm = f["mm_per_px"] * math.sqrt(rgb.shape[0] * rgb.shape[1] / (high * wide))

    def say(id_: str, title: str, value: float, ok: bool, meaning: str) -> None:
        out.append(Check(id_, title, f["id"], round(float(value), 4), LIMITS[id_], bool(ok), f"{name}: {meaning}"))

    a, b = solid(new, high * wide / 4)[0], solid(old, high * wide / 4)[0]
    v = overlap(a, b)
    say("place", "The same outline", v, v >= LIMITS["place"], f"{100 * v:.1f} % of the outline lies where it was.")
    m = cv2.erode((a & b).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    d = np.median((cv2.GaussianBlur(lab(new), (0, 0), 1.5) - cv2.GaussianBlur(lab(old), (0, 0), 1.5))[m], 0) if m.sum() > 250 else np.full(3, 99.0)
    v = float(np.linalg.norm(d))
    say("colour", "The same colour", v, v <= LIMITS["colour"], f"{abs(d[0]):.1f} {'lighter' if d[0] > 0 else 'darker'} than there, and {np.hypot(*d[1:]):.1f} off in colour.")
    band = [(lambda g: cv2.GaussianBlur(g, (0, 0), 1.3 / mm) - cv2.GaussianBlur(g, (0, 0), 6 / mm))(lab(x)[..., 0]) for x in (new, old)]  # folds, features and shade between 3 and 15 mm wide
    v = float(np.corrcoef(band[0][m], band[1][m])[0, 1]) if m.sum() > 250 else 0.0
    say("moved", "Everything where it was", v, v >= LIMITS["moved"], f"folds and features agree to {100 * v:.0f} %. The same picture gives 100.")
    if f["group"] == "head" and abs(f["yaw"]) < 60 and abs(f["pitch"]) < 20:
        p, q = face(new), face(old)
        v = float(p["who"] @ q["who"]) if p and q else 0.0
        say("person", "The same face", v, v >= LIMITS["person"], f"the face is {v:.2f} like the one on the accepted sheet. The same picture gives 1, somebody else 0.1 to 0.5.")
    k = min(1.0, 3072 / max(rgb.shape[:2]))
    on = cv2.resize(a.astype(np.uint8), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    inner = cv2.erode(cv2.resize(on.astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8)) > 0
    white = cv2.resize((rgb.min(2) >= 250).astype(np.float32), inner.shape[::-1], interpolation=cv2.INTER_AREA)
    v = 100 * float(white[inner].mean()) if inner.any() else 100.0
    say("blown", "Nothing blown out", v, v <= LIMITS["blown"], f"{v:.1f} % of the skin is pure white and has lost its colour.")
    v = lines(rgb, on, 0, 0)
    say("lines", "No straight lines", v, v <= LIMITS["lines"], f"lines 16 pixels apart make {v:.2f} % of the light.")
    return Report(all(c.ok for c in out), [c.__dict__ for c in out])
