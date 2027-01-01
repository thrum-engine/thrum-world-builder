"""What hands and teeth look like closer than any other picture shows them: the truth for the folds of a closing hand, and for teeth and gums.

    details hands <person> [half fist hanging] [--seeds 0,1]                         the left hand from words alone: as if it held a cup, as a tight fist, and hanging at rest
    details smile <person> [--film <name>] [--at front=100,three_quarters=52] [--seeds 0,1]
                                                                                     the mouth out of the film in which a smile is held while the head turns, drawn once more at 16 megapixels.
                                                                                     Without --at the two pictures of the film are found by where the head looks
    details check <person>                                                           how far the teeth of every try lie from the film, in millimetres
    details keep <person> <try> [<try> ...]                                          the chosen ones under their final names

All of it lies in <person>/hands/: tries in drafts/, start pictures in start/, and index.json says what is what. A hand is drawn from nothing but words, so each view shows a hand of this kind and not the very same one.
A smile is the film's own, only sharper: `check` says by how much a tooth has moved, and more than .3 mm is too much. `keep` bends what is left of that back and gives it the film's colours.
"""
from __future__ import annotations

import json
import subprocess as sp
import sys

import cv2
import numpy as np
from PIL import Image

from . import PICTURES, ask, copy, crops, graft, sharpen
from . import queue_ as q
from .ways import SHOWN, SQUARE, WIDE, WORDS

FOLDER = "hands"
UP = "The hand is held up, the wrist at the bottom edge of the picture and the knuckles at the top. "
DOWN = "The arm hangs straight down: the forearm comes in from the top edge of the picture, and the hand hangs below it. "
FIST = ("It is closed to a tight fist: all four fingers are rolled in completely, side by side and without gaps, until their tips press into the palm, and the bent thumb lies firmly across the front of the forefinger and the middle finger. The skin is stretched smooth over the knuckles, "
        "where it is a little paler, and pressed together to short, deep folds where the fingers meet the palm. ")
HANDS = {  # which way things point in the picture is for a left hand
    "half_front": UP + "It is half closed, as if it loosely held a cup that is not there: the four fingers lie side by side, all bent halfway in a soft, even curve, the thumb stands opposite to them, and between thumb and fingers there is a wide, empty gap. The hand is empty and relaxed. "
        "Seen from the palm side: the palm faces the camera, the thumb is on the left of the picture, and the four fingertips curl forward towards the lens, so that the creases across the palm, the pads below the fingers and the folds inside every finger joint are in full view.",
    "half_thumb": UP + "It is half closed, as if it loosely held a cup that is not there: the four fingers lie side by side, all bent halfway in a soft, even curve, the thumb stands opposite to them, and between thumb and fingers there is a wide, empty gap. The hand is empty and relaxed. "
        "Seen from the side of the thumb: the thumb is nearest to the camera, and behind it the forefinger curves round in one clear, open C, with the folds inside its three joints in full view. The back of the hand is on the left of the picture; the palm is on the right, and the fingertips curl towards the right edge.",
    "fist_little": UP + FIST + "Seen from the side of the little finger: the outer edge of the hand faces the camera, and the rolled-in little finger is nearest to the lens. Its first section runs level from the knuckle to the middle joint, the second section lies folded back under it, and its tip is hidden in the palm, so that the finger forms "
        "one small, tight roll. Under it the soft outer edge of the hand is pushed up into a bulge with two or three short, deep creases, and runs down to the wrist. The back of the hand is on the right of the picture; the curled fingers are on the left. The thumb is hidden behind the fingers.",
    "fist_back": "The arm hangs straight down: the forearm comes in from the top edge of the picture, and below the straight wrist the back of the hand faces the camera, broad and smooth, as one sees one's own hand when the arm hangs and one looks at its back. The hand is clenched to a tight fist, so that the four knuckles stand out round and firm "
        "in one row at its lower end, with shallow dips between them, the skin over them stretched smooth and a little paler. Below the knuckles the short first sections of the four fingers bend away from the camera, side by side. The side of the thumb lies along the left edge of the hand. The tendons are only faintly seen under the skin.",
    "fist_thumb": UP + "It is clenched to a tight fist and seen exactly from its narrow side, the side of the thumb, as one sees one's own fist when one holds it up in front of the face. The flat back of the hand runs straight up along the left edge of the fist to the knuckle of the forefinger. From there the first section of the forefinger lies level across the top "
        "to the middle joint at the right, the second section runs down along the right edge, and the last one is tucked in, so that the forefinger forms one tight roll. The thumb locks the fist: it is bent at both joints and pressed flat across the second sections of the forefinger and the middle finger, level and low, so that it covers the lower part of the roll "
        "and its tip points to the right, away from the wrist. The skin is stretched smooth over the knuckle, where it is a little paler, and pressed together to short, deep folds between the thumb and the forefinger.",
    "hanging_thumb": DOWN + "It is completely at rest, without any tension: the wrist is loose and straight, the four fingers are loosely bent, the forefinger least and each following finger a little more, and the thumb hangs loosely beside the forefinger, a little away from it. The hand is empty. "
        "Seen from the side of the thumb: the thumb is nearest to the camera, the forefinger is right behind it, and the other fingers are half hidden behind the forefinger. The back of the hand is on the right of the picture; the palm is on the left, and the fingertips point down and a little to the left.",
}
SEEN = {"front": "seen from the front", "three_quarters": "seen from three quarters"}


def hands(p: str, poses: list[str], seeds: list[int]) -> list[dict]:
    """From words alone. All views of one pose share a seed, which makes them alike."""
    w, a, out = ask.WHO[p], sharpen.ABOUT[p], []
    for view, pose in HANDS.items():
        kind = view.split("_")[0]
        if kind not in poses:
            continue
        pads = "the knuckles a little pinker, with visible pores and the finest skin lines" if view.endswith("_back") else "the finger pads a little pinker, with visible pores, the finest skin lines and faint fingerprint ridges"  # what is named gets drawn: no word about nails and pads where they are on the far side
        t = (f"An unretouched colour close-up photograph, straight from the camera, of the bare left hand of {a['who']}, with the wrist and a short piece of the forearm, in front of a plain white background. {pose} {w['hands'][0].upper() + w['hands'][1:]}{'' if view.endswith('_back') else ', short clean natural nails'}.\n\n"
             f"Taken with a medium-format camera and a 120 mm macro lens at f/16; everything is in sharp focus from edge to edge. Soft, even daylight that still models every form with fine shading. {a['skin'][0].upper() + a['skin'][1:]}, dry and matte, bare, without make-up, even in colour, {pads}. Natural colour.")
        out += [{"name": f"{p}_left_hand_{view}" + (f"_s{n + 1}" if n else ""), "person": p, "folder": f"{p}/{FOLDER}/drafts", "study": "hands", "answers": f"{FOLDER}/left_hand_{view}", "prompt": t, "sources": [], "size": SQUARE, "seed": ask.seed(f"{p}_left_hand_{kind}", n), "base": None, "face": False, "how": dict(WORDS)} for n in seeds]
    return out


# ---------------------------------------------------------------- the smile
def frames(film: str, which: str) -> np.ndarray:
    """`which`: what ffmpeg's select filter should let through."""
    w, h = map(int, sp.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", film], capture_output=True, text=True, check=True).stdout.strip().split(","))
    raw = sp.run(["ffmpeg", "-v", "error", "-i", film, "-vf", f"select='{which}'", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def frame(film: str, n: int) -> np.ndarray:
    return frames(film, f"eq(n,{n})")[0].copy()


def looks(pts: np.ndarray) -> float:
    """Which way a head looks, from its face points: 0 into the camera, 1.1 for three quarters, below zero towards the right edge of the picture."""
    nose, a, b = pts[1, 0], pts[234, 0], pts[454, 0]
    return float((a + b - 2 * nose) / (b - a))


def moments(film: str) -> dict[str, int]:
    """The pictures of a turning film in which the head looks into the camera and to three quarters, the expression being held."""
    ims = frames(film, "not(mod(n,4))")
    seen = {4 * i: looks(p) for i in range(10, len(ims) - 1) if (p := crops.face(ims[i].copy())) is not None}
    return {"front": min(seen, key=lambda n: abs(seen[n])), "three_quarters": min(seen, key=lambda n: abs(seen[n] - 1.1))}


def smile(p: str, film: str, at: dict[str, int], seeds: list[int]) -> list[dict]:
    """The start pictures are cut out of the film as they are; the words say what a sharper lens would show and that nothing may move."""
    w, home, out = ask.WHO[p], PICTURES / p / FOLDER, []
    clip = str(PICTURES / p / f"{film}.mp4")
    at = at or moments(clip)
    (home / "start").mkdir(parents=True, exist_ok=True)
    bald = json.loads((PICTURES / p / "head/index.json").read_text())["bald"]["front"]
    eyes = lambda im: float(np.linalg.norm(np.subtract(*crops.face(im)[[468, 473]])))
    apart = eyes(np.asarray(Image.open(PICTURES / bald["file"]).convert("RGB"))) * bald["mm_per_px"]
    px = eyes(frame(clip, at["front"])) / apart
    for view, n in at.items():
        im = frame(clip, n)
        lips = crops.face(im)[[61, 291, 0, 17, 37, 267, 84, 314, 40, 270, 91, 321, 185, 409, 146, 375]]
        (x0, y0), (x1, y1) = lips.min(0), lips.max(0)
        wide = round((x1 - x0) * (1.25 if view == "front" else 1.3) / 6) * 6
        tall = round(wide * WIDE[1] / WIDE[0])
        x, y = round((x0 + x1 - wide) / 2), round((y0 + y1 - tall) / 2)
        Image.fromarray(im[y:y + tall, x:x + wide]).save(home / "start" / f"smile_{view}.png")
        with q.opened(home / "start/index.json", {}) as ix:
            ix[view] = {"film": f"{p}/{film}.mp4", "picture": n, "box": [x, y, x + wide, y + tall], "px_per_mm": round(px, 3)}
        t = (f"<Picture 1> is a soft photograph, without fine detail, of <Subject 1>: the mouth of {w['who']}, from just below the nose to the chin, {SEEN[view]}. {w['they']} smiles broadly: the lips are parted and show the upper teeth, a narrow band of gum above them, and a part of the lower teeth behind them.\n"
             f"The target image is the very same photograph in perfect focus and at very high resolution: a single sharp unretouched colour photograph at the same instant from the same camera, framed exactly as <Picture 1>. The outline of both lips, every single tooth, every gap between two teeth, the edge of the gum, the light, and the position and size "
             f"of all of them in the frame are exactly those of <Picture 1>. No tooth is added, left out, straightened, closed up or whitened, and the small unevenness from tooth to tooth stays.\n"
             f"What the sharper lens reveals is the quiet, real surface of a healthy mouth. The enamel is smooth and of an even, light ivory; its gloss is soft, with a small highlight only where <Picture 1> has one, and the biting edges are thin and slightly see-through. "
             f"The gum is healthy, smooth and pale pink, moist, with a fine, clean edge around every tooth. The lower teeth stand in the shade behind the upper ones and are darker. Towards the corners of the mouth it gets dark. The lips are bare, soft and smooth, a little moist, with a few fine upright creases. The skin around them is smooth and matte, "
             f"with very fine pores. The colours of teeth, gum, lips and skin are exactly those of <Picture 1>.\n"
             f"Taken by an experienced photographer on a medium-format camera with a 120 mm macro lens at f/16, everything in sharp focus from edge to edge, straight from the camera and not retouched. Natural colour.")
        out += [{"name": f"{p}_mouth_{view}" + (f"_s{k + 1}" if k else ""), "person": p, "folder": f"{p}/{FOLDER}/drafts", "study": "teeth", "answers": f"{FOLDER}/smile_{view}", "prompt": t, "sources": [{"file": f"{p}/{FOLDER}/start/smile_{view}.png", "as_it_is": True}], "size": WIDE,
                 "seed": ask.seed(f"{p}_mouth_{view}", k), "base": None, "face": False, "how": dict(SHOWN)} for k in seeds]
    return out


FINER = 4  # the film's pixels are divided so often before anything is measured
INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]  # the inner edge of the lips
LUMA = np.array([.2126, .7152, .0722], np.float32)


def edges(im: np.ndarray, to: tuple[int, int], soft: float = 0) -> np.ndarray:
    """A picture reduced to what is lighter or darker than its surroundings, so that two of them can be laid over each other whatever their light."""
    im = cv2.resize(im, to, interpolation=cv2.INTER_AREA if im.shape[1] > to[0] else cv2.INTER_CUBIC)
    g = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), soft) if soft else g
    wide = to[0] / 60
    low = cv2.GaussianBlur(g, (0, 0), wide)
    return np.clip(128 + 45 * (g - low) / np.sqrt(cv2.GaussianBlur((g - low) ** 2, (0, 0), wide) + 9), 0, 255).astype(np.uint8)


class Pair:
    """A start picture out of the film and the picture that was drawn from it, both reduced to their edges. `inside`: the inner edge of the lips in pixels of the start picture. `px`: its pixels in a millimetre."""

    def __init__(self, start: np.ndarray, made: np.ndarray, inside: np.ndarray, px: float):
        self.start, self.made, self.mm, self.size = start, made, px * FINER, (start.shape[1] * FINER, start.shape[0] * FINER)
        self.film, self.new = edges(start, self.size), edges(made, self.size, .55 * FINER)
        self.mouth = cv2.fillPoly(np.zeros(self.film.shape, np.uint8), [np.round(inside * FINER).astype(np.int32)], 1)
        g = cv2.GaussianBlur(self.film.astype(np.float32), (0, 0), FINER * .5)
        self.slope = np.dstack([cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)])
        self.steep = np.hypot(*np.moveaxis(self.slope, 2, 0))
        self.firm = float(np.quantile(self.steep[self.mouth > 0], .7))  # what is steeper than this is an outline

    def way(self, back: bool = False) -> np.ndarray:
        """Where each place of the film lies in the new picture; `back`: where each place of the new picture lies in the film."""
        f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        f.setFinestScale(0)
        return f.calc(self.new, self.film, None) if back else f.calc(self.film, self.new, None)

    def at(self, way: np.ndarray, im: np.ndarray, how: int) -> np.ndarray:
        """A picture of any size, read at the places that `way` leads to."""
        h, w = im.shape[:2]
        x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        far = cv2.resize(way, (w, h), interpolation=cv2.INTER_LINEAR) * (w / self.size[0])
        return cv2.remap(im, x + far[..., 0], y + far[..., 1], how, borderMode=cv2.BORDER_REPLICATE)

    def moved(self) -> dict:
        """How far the outlines of teeth and gums lie from where the film has them, square to each outline, in millimetres."""
        on = (self.mouth > 0) & (self.steep > self.firm)
        off = np.abs((self.way() * self.slope).sum(2) / np.maximum(self.steep, 1e-6))[on] / self.mm
        return {"moved_mm": round(float(np.median(off)), 3), "moved_mm_worst_twentieth": round(float(np.quantile(off, .95)), 3)}

    def laid(self, smooth: float = 1.6, rim: float = 2) -> np.ndarray:
        """The new picture with its teeth and gums exactly where the film has them. The outlines lead, everything between follows evenly over `smooth` millimetres; from the lips outwards it ends within `rim` millimetres."""
        out = cv2.distanceTransform(1 - self.mouth, cv2.DIST_L2, 5) / self.mm
        end = np.clip(1 - out / rim, 0, 1)
        hold = np.where(out < rim, self.steep ** 2 / (self.steep ** 2 + self.firm ** 2), 0).astype(np.float32)
        wide = lambda a: cv2.GaussianBlur(a, (0, 0), smooth * self.mm)
        way = self.way()
        return self.at(np.dstack([wide(way[..., i] * hold) / (wide(hold) + .01) * end * end * (3 - 2 * end) for i in (0, 1)]).astype(np.float32), self.made, cv2.INTER_LANCZOS4)

    def as_filmed(self, light: float = .7, colour: float = .35) -> np.ndarray:
        """The new picture in the film's light and colours: whatever is broader than about a millimetre is the film's, everything finer is new. The words alone make teeth too yellow and gums too red. Glints stay white."""
        film = self.at(self.way(back=True), cv2.resize(self.start, self.size, interpolation=cv2.INTER_CUBIC), cv2.INTER_LINEAR)
        small = cv2.resize(self.made, self.size, interpolation=cv2.INTER_AREA)
        low = lambda im, mm: np.log(cv2.GaussianBlur(np.exp(graft.light(im)), (0, 0), mm * self.mm) + .01)  # means of light, not of its logarithm: else the dark gaps between the teeth tint everything beside them
        full = lambda a: cv2.resize(a, self.made.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        lighter, tinted = (low(film, light) - low(small, light)) @ LUMA, low(film, colour) - low(small, colour)
        logs = graft.light(self.made)
        glint = np.clip((np.log(np.exp(logs) @ LUMA) - full(np.log(np.exp(low(small, colour)) @ LUMA)) - .25) / .5, 0, 1)
        return graft.picture(logs + full(lighter)[..., None] + full(tinted - (tinted @ LUMA)[..., None]) * (1 - glint)[..., None])


def pair(j: dict, at: dict, made: np.ndarray) -> Pair:
    """`j`: the job that drew it. `at`: what start/index.json says about its start picture."""
    return Pair(np.asarray(Image.open(PICTURES / j["sources"][0]["file"]).convert("RGB")), made, crops.face(frame(str(PICTURES / at["film"]), at["picture"]))[INNER] - at["box"][:2], at["px_per_mm"])


def check(p: str) -> None:
    home = PICTURES / p / FOLDER
    at = json.loads((home / "start/index.json").read_text())
    for name, j in q.read(q.JOBS, {}).items():
        if j["person"] != p or j.get("study") != "teeth" or j["state"] != "made" or not (file := home / "drafts" / f"{name}.png").is_file():
            continue
        two = pair(j, at[j["answers"].rpartition("smile_")[2]], np.asarray(Image.open(file).convert("RGB")))
        seen, (h, w) = two.moved(), (n // 2 for n in two.made.shape[:2])
        laid = cv2.resize(two.made, (w, h), interpolation=cv2.INTER_AREA)
        laid[cv2.Canny(cv2.resize(two.film, (w, h), interpolation=cv2.INTER_CUBIC), 60, 140) > 0] = 0, 255, 255
        Image.fromarray(laid).save(home / "drafts" / f"{name}_laid.jpg", quality=90)
        with q.opened(q.INDEX, {"pictures": []}) as ix:
            next(x for x in ix["pictures"] if x["name"] == name).update(seen)
        print(f"{name}: outlines {seen['moved_mm']} mm from the film's, one in twenty more than {seen['moved_mm_worst_twentieth']}", flush=True)


def keep(p: str, tries: list[str]) -> None:
    home, J = PICTURES / p / FOLDER, q.read(q.JOBS, {})
    with q.opened(home / "index.json", {"about": "", "pictures": {}}) as ix:
        ix["about"] = ("Written by `details keep`. Hands: drawn from words alone, each view for itself, so no two of them show the very same hand. Smiles: a picture of a film, drawn once more; `box` is where it was cut out of the film, `px_per_mm` counts pixels of the finished picture. "
                       "Its light and colours are the film's, whatever is finer than about a millimetre is new. Teeth and gums were bent to where the film has them: `moved_mm` is how far their outlines still lie from the film's, `moved_mm_worst_twentieth` what one in twenty places exceeds, "
                       "and `as_drawn` the same before. Of what the film shows only as a blur (the far end of the row, folds of the gum) the new picture has invented the details.")
        for name in tries:
            j = J[name]
            final = j["answers"].rpartition("/")[2]
            e = {"file": f"{p}/{FOLDER}/{final}.png", "made_as": name, "size": j["size"], "seed": j["seed"]}
            if j["study"] == "teeth":
                s = q.read(home / "start/index.json", {})[final.removeprefix("smile_")]
                two = pair(j, s, np.asarray(Image.open(home / "drafts" / f"{name}.png").convert("RGB")))
                drawn, two = two.moved(), pair(j, s, two.laid())
                im = two.as_filmed()
                Image.fromarray(im).save(home / f"{final}.png", compress_level=4)
                Image.fromarray(cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)).save(home / f"{final}_half.png", compress_level=4)
                e |= {"film": s["film"], "picture": s["picture"], "box": s["box"], "px_per_mm": round(s["px_per_mm"] * j["size"][0] / (s["box"][2] - s["box"][0]), 2), **two.moved(), "as_drawn": drawn}
            else:
                for tail in ("", "_half"):
                    copy(home / "drafts" / f"{name}{tail}.png", home / f"{final}{tail}.png")
            ix["pictures"][final] = e
            print(f"{p}/{FOLDER}/{final}.png" + (f": outlines {e['moved_mm']} mm from the film's, one in twenty more than {e['moved_mm_worst_twentieth']}" if "moved_mm" in e else ""), flush=True)


def main() -> None:
    what, p, *rest = sys.argv[1:]
    opt = {a: b for a, b in zip(rest, rest[1:]) if a.startswith("--")}
    words = [a for i, a in enumerate(rest) if not a.startswith("--") and (i == 0 or not rest[i - 1].startswith("--"))]
    seeds = [int(n) for n in opt.get("--seeds", "0,1").split(",")]
    if what in ("hands", "smile"):
        jobs = hands(p, words or ["half", "fist", "hanging"], seeds) if what == "hands" else smile(p, opt.get("--film", f"{p}_turn_smile"), {k: int(n) for k, n in (e.split("=") for e in opt["--at"].split(","))} if "--at" in opt else {}, seeds)
        jobs = [{"priority": 0, "order": i, **j} for i, j in enumerate(sorted(jobs, key=lambda j: "_s" in j["name"][-3:]))]
        if "--dry" in rest:
            for j in jobs:
                print(j["name"], j["size"], j["seed"], "\n", j["prompt"], "\n")
            return
        print(q.add(jobs), "added:", " ".join(j["name"] for j in jobs))
    elif what == "check":
        check(p)
    elif what == "keep":
        keep(p, words)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
