"""Is a drawn sheet good enough? Every check is a number against a limit, so that nobody has to judge by eye.

`check(order, picture, inputs)` compares each field with the clay it was drawn from (places, directions, clothing), with her own picture (face, build) and with
the other fields (skin, light, cloth), and looks at the picture itself (sharpness, blown spots, straight lines). Limits are set from sheets that were looked at:
the worst good one still passes, the best bad one doesn't. tests/test_sheets.py makes bad sheets out of a good one and checks that each is caught by its own check.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import cover
from .clay import axes, clay as figure_of
from .parts import FABRIC, IS

Image.MAX_IMAGE_PIXELS = None
CRAFT = Path(__file__).resolve().parents[3]
LIPS = (IS["upper_lip"], IS["lower_lip"])
MIRROR = np.arange(256)
for _n, _i in IS.items():
    if _n.startswith("left_"):
        MIRROR[_i], MIRROR[IS["right" + _n[4:]]] = IS["right" + _n[4:]], _i
LIMBS = [i for n, i in IS.items() if n.split("_")[0] in ("left", "right") and not n.endswith(("shoe", "sock"))]
SKINS = [IS[n] for n in ("torso", "face_neck")] + LIMBS
LEVELS = {"chest": 0.17, "waist": 0.262, "hips": 0.40, "thighs": 0.52, "calves": 0.78}  # below the chin, in parts of the way from the chin to the soles

LIMITS = {"place": 0.86, "shape": 2.5, "direction": 0.80, "mouth": 15.0, "turned": 12.0, "person": 0.50, "bald": 0.08, "bare": 0.04, "covered": cover.LEAST, "cloth": 6.0, "tress": 9.0, "skin": 6.0, "skin_bent": 15.0, "lamp": 6.0, "blown": 0.5,
          "colour": 5.0, "moved": 0.1, "freckles": 0.5, "clear": 0.35, "lines": 0.5, "tone": 12.0, "height": 1.5, "build": 6.0, "ground": 97.0}
# A draft shows whether places, words and references work, no more: drawn at full size the same order is another picture, and a better one. A sheet that then lay 94 % in its place and had 2 of light
# from one side had 90 % and 5 as a draft. So a draft may miss by more, and what it is refused for is a real fault.
DRAFT = {"place": 0.78, "lamp": 12.0, "blown": 2.0}
# What nobody asks of a portrait that is held in a sheet (hold.py): it is the picture the character was chosen by, and no other try would change it.
OWN = ("person", "shape", "turned", "hairy", "lamp", "blown", "sharp")
# How strong the finest detail of the skin has to be against detail four times as large, by pixels a millimetre. What a photograph has there; an enlarged picture stays below.
SHARP = {"body": ((.45, .5), (.89, 1.08), (1.5, 1.3)), "head": ((1.3, .7), (2.6, 1.32), (4.4, 1.35))}


@dataclass
class Check:
    id: str
    title: str
    field: str | None
    value: float | None
    limit: float | None
    ok: bool
    meaning: str


@dataclass
class Report:
    ok: bool
    checks: list

    def json(self) -> dict:
        return asdict(self)


def load(p) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"))


def plain(order) -> dict:
    return order if isinstance(order, dict) else asdict(order)


def lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


@lru_cache(maxsize=1)
def reader():
    from .parts import Parts
    return Parts()


def solid(rgb: np.ndarray, area: float) -> tuple[np.ndarray, list[int]]:
    """Everything that is not white ground, and how large its pieces are, the largest first. `area`: about how much there should be."""
    on = ((rgb.min(2) < 243) | (np.ptp(rgb.astype(np.int16), axis=2) > 12)).astype(np.uint8)
    n, l, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    size = st[1:, cv2.CC_STAT_AREA]
    return np.isin(l, 1 + np.flatnonzero(size > .004 * area)), sorted((int(s) for s in size if s > .02 * area), reverse=True)


class Look:
    """One field of the picture beside its clay, both at the size of the layout."""

    def __init__(self, f: dict, rgb: np.ndarray, k: float, clay: dict[str, np.ndarray], read: bool) -> None:
        self.f = f
        x, y, w, h = (int(round(f[c])) for c in ("x", "y", "w", "h"))
        self.native = rgb[y:y + h, x:x + w]
        lw, lh = max(8, round(w / k)), max(8, round(h / k))
        lx, ly = round(x / k), round(y / k)
        self.rgb = cv2.resize(self.native, (lw, lh), interpolation=cv2.INTER_AREA if k >= 1 else cv2.INTER_CUBIC)
        part = lambda a: cv2.resize(a[ly:ly + lh, lx:lx + lw], (lw, lh), interpolation=cv2.INTER_NEAREST)
        self.want, self.cloth = part(clay["parts"]), part(clay["fabric"]) > 127
        self.mm = f["mm_per_px"] * k
        self.lab = lab(self.rgb)
        self.on, self.pieces = solid(self.rgb, (self.want > 0).sum())
        # Where the layout is made of photographs, that is what the field looked like before.
        self.before = cv2.resize(clay["layout"][ly:ly + lh, lx:lx + lw], (lw, lh), interpolation=cv2.INTER_AREA) if "layout" in clay else None
        self.parts = reader().read(self.rgb, fine=False) if read else np.zeros(self.on.shape, np.uint8)

    @property
    def id(self) -> str:
        return self.f["id"]


def clay_of(order: dict) -> dict[str, np.ndarray]:
    said = order["settings"]["clay"]
    return {k: np.asarray(Image.open(said[k])) for k in ("parts", "fabric")} | ({"layout": load(said["layout"])} if "cut_from" in said else {})


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def same_side(got: np.ndarray, want: np.ndarray) -> float | None:
    """Of the limbs seen where the clay has limbs: the share whose left and right agree. A front in place of a back gives 0."""
    core = np.isin(want, LIMBS) & np.isin(got, LIMBS)
    same, turned = int((got[core] == want[core]).sum()), int((got[core] == MIRROR[want[core]]).sum())
    return same / (same + turned) if same + turned > 200 else None


def lips(look: Look) -> tuple[float | None, int]:
    """How far the lips lie from where the clay has them, in mm; None where the clay shows none. And how many pixels of lips there are."""
    got, want = np.isin(look.parts, LIPS), np.isin(look.want, LIPS)
    if want.sum() < 30:
        return None, int(got.sum())
    if got.sum() < 15:
        return 999.0, int(got.sum())
    c = lambda m: np.array(np.nonzero(m)).mean(1)
    return float(np.linalg.norm(c(got) - c(want)) * look.mm), int(got.sum())


# ---- the face: which way it looks and whose it is

@lru_cache(maxsize=1)
def face_tools():
    import mediapipe as mp
    from mediapipe.tasks import python as tasks
    from mediapipe.tasks.python import vision
    find = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=tasks.BaseOptions(model_asset_path=str(CRAFT / ".cache/face_landmarker.task")), num_faces=1, min_face_detection_confidence=.2, min_face_presence_confidence=.2,
        output_facial_transformation_matrixes=True, output_face_blendshapes=True))
    return mp, find, cv2.FaceRecognizerSF.create(str(CRAFT / ".cache/body83/face_recognition_sface_2021dec.onnx"), "")


def face(rgb: np.ndarray) -> dict | None:
    """Points in pixels, turn and nod in degrees (as the fields give them), expression, and the numbers by which SFace knows a person."""
    mp, find, know = face_tools()
    s = 1024 / max(rgb.shape[:2])
    im = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    r = find.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im)))
    if not r.face_landmarks:
        return None
    p = np.array([[a.x * im.shape[1], a.y * im.shape[0]] for a in r.face_landmarks[0]])
    R = np.asarray(r.facial_transformation_matrixes[0])[:3, :3]
    f = (R / np.linalg.norm(R, axis=0)) @ np.array([0, 0, 1.0])
    said = float(np.degrees(np.arctan2(f[0], f[2])))
    yaw = -np.sign(said) * np.interp(abs(said), [0, 14.5, 26, 33, 38, 42, 46.5, 49], [0, 15, 30, 40, 45, 50, 60, 70])  # what it says of clay heads whose turn is known
    five = np.array([p[k] for k in (468, 473, 4, 61, 291)], np.float32)
    t = 400 / max(np.ptp(p[:, 1]), 1)
    q = five * t
    box = np.array([[p[:, 0].min() * t, p[:, 1].min() * t, np.ptp(p[:, 0]) * t, np.ptp(p[:, 1]) * t, *q.ravel(), .99]], np.float32)
    small = cv2.resize(im, None, fx=t, fy=t, interpolation=cv2.INTER_AREA if t < 1 else cv2.INTER_CUBIC)
    who = know.feature(know.alignCrop(small[..., ::-1].copy(), box)).ravel()
    return {"points": p / s, "yaw": float(yaw), "pitch": float(np.degrees(np.arcsin(np.clip(f[1], -1, 1)))), "who": who / np.linalg.norm(who),
            "shapes": {b.category_name: b.score for b in r.face_blendshapes[0]} if r.face_blendshapes else {}}


ACROSS = ((234, 454), (172, 397), (136, 365), (127, 356))  # temples, cheekbones and jaw, from one side to the other


def broader(now: np.ndarray, first: np.ndarray) -> float:
    """How much broader one face is than another, in per cent of the distance between its pupils. Only across: a nod shortens a face, but does not make it narrower."""
    of = lambda p: np.array([np.linalg.norm(p[a] - p[b]) for a, b in ACROSS]) / np.linalg.norm(p[468] - p[473])
    return float(100 * np.median(np.log(of(now) / of(first))))


@lru_cache(maxsize=1)
def hand_tool():
    import mediapipe as mp
    from mediapipe.tasks import python as tasks
    from mediapipe.tasks.python import vision
    return mp, vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=tasks.BaseOptions(model_asset_path=str(CRAFT / ".cache/body83/hand_landmarker.task")), num_hands=1, min_hand_detection_confidence=.2, min_hand_presence_confidence=.2))


def whose_hand(rgb: np.ndarray) -> float | None:
    """How sure it is a left hand, 0 to 1. The palm of a right hand and the back of a left one have the same outline, so a back drawn in place of a palm shows here."""
    mp, find = hand_tool()
    r = find.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not r.handedness:
        return None
    h = r.handedness[0][0]
    return h.score if h.category_name == "Left" else 1 - h.score


def head_box(rgb: np.ndarray) -> tuple[int, int, int]:
    from ...sculpt.joint.pictures import crops
    x, y, s = crops.face_box(rgb)
    return max(x, 0), max(y, 0), s


def head_of(rgb: np.ndarray) -> np.ndarray:
    """The head out of a standing figure; a portrait stays as it is."""
    if rgb.shape[0] < 1.2 * rgb.shape[1]:
        return rgb
    x, y, s = head_box(rgb)
    return rgb[y:y + s, x:x + s]


@lru_cache(maxsize=4)
def master_of(path: str) -> dict:
    """What a sheet is measured against: her face, and how wide she is at a few heights."""
    rgb = load(path)
    f = face(head_of(rgb))
    small = cv2.resize(rgb, (round(rgb.shape[1] * 1024 / rgb.shape[0]), 1024), interpolation=cv2.INTER_AREA) if rgb.shape[0] >= 1.2 * rgb.shape[1] else None
    return {"face": f, "widths": widths(small, reader().read(small, fine=False)) if small is not None else None}


def widths(rgb: np.ndarray, parts: np.ndarray) -> dict[str, float] | None:
    """How wide she is from the front, in parts of the way from the chin to the soles. Arms and hair don't count."""
    ys = np.flatnonzero(np.isin(parts, [IS["left_foot"], IS["right_foot"]]).sum(1) > 2)
    f = face(head_of(rgb))
    if not len(ys) or f is None:
        return None
    chin, sole = head_box(rgb)[1] + f["points"][152][1], float(ys[-1])
    tall = sole - chin
    trunk = np.isin(parts, [IS[n] for n in ("torso", "upper_clothing", "lower_clothing", "apparel", "left_upper_leg", "right_upper_leg", "left_lower_leg", "right_lower_leg")])
    out = {}
    for name, a in LEVELS.items():
        rows = trunk[round(chin + (a - .006) * tall):round(chin + (a + .006) * tall) + 1]
        out[name] = float(np.median(rows.sum(1)) / tall)
    return out


# ---- the picture itself

def skin_shows_it(sheet: str, f: dict) -> bool:
    """Whether the skin of a view says if the picture is sharp. No skin is read from the sheet with the hair: there the face from in front and from the side speaks for the whole
    picture. From above it slants away and is softer even where every hair is sharp (Ciara, 1 January 2027: 1.30 where 1.35 was wanted)."""
    return f["group"] in SHARP and (sheet != "hair" or abs(f["pitch"]) < 45 and abs(f["yaw"]) <= 90)


def sharpness(rgb: np.ndarray, skin: np.ndarray) -> float | None:
    """How much of the skin's detail is as fine as the pixels allow: the finest octave against the next but one, away from edges. A picture that was only enlarged, or is out
    of focus, has little of it."""
    if skin.sum() < 1500:
        return None
    y = np.log(np.maximum((rgb.astype(np.float32) @ np.float32([.2126, .7152, .0722]) / 255) ** 2.2, 2e-3))
    g = [y] + [cv2.GaussianBlur(y, (0, 0), s) for s in (0.8, 1.6, 3.2)]
    band = lambda a, b: float(np.median(np.abs((a - b)[skin])))
    return band(g[0], g[1]) / max(band(g[2], g[3]), 1e-6)


def lines(rgb: np.ndarray, on: np.ndarray, x0: int, y0: int, period: int = 16) -> float:
    """Straight lines `period` pixels apart, in per cent of the light: what the same phase adds up to over the whole field, less what chance gives."""
    y = np.log(np.maximum((rgb.astype(np.float32) @ np.float32([.2126, .7152, .0722]) / 255) ** 2.2, 2e-3))
    m = cv2.erode(on.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if m.sum() < 4000:
        return 0.0
    w = m.astype(np.float32)
    d = np.clip(y - cv2.GaussianBlur(y * w, (0, 0), 10) / np.maximum(cv2.GaussianBlur(w, (0, 0), 10), 1e-3), -.05, .05) * w
    worst = 0.0
    for ax, o in ((0, x0), (1, y0)):
        prof, n = d.sum(ax), w.sum(ax)
        t = np.arange(len(prof)) + o
        amp = lambda p: 2 * abs(np.sum(prof * np.exp(-2j * np.pi * t / p))) / max(n.sum(), 1)
        beside = np.median([amp(period * q) for q in (.80, .85, .90, 1.11, 1.17, 1.25)])
        worst = max(worst, 100 * (amp(period) - beside))
    return max(worst, 0.0)


# ---- faces that move: expressions, eyes, teeth, mouth

def moved(rgb: np.ndarray) -> dict | None:
    """What a face does, in numbers: the strength of its movements, 0 to 1, how far the lips are apart, how wide the mouth is, and how much of the teeth shows, in mm."""
    f = face(rgb)
    if f is None:
        return None
    s, q = f["shapes"], f["points"]
    mm = 62 * max(np.cos(np.radians(f["yaw"])), .5) / np.linalg.norm(q[468] - q[473])
    parts = reader().read(rgb, fine=False)
    both = lambda n: (s.get(n + "Left", 0) + s.get(n + "Right", 0)) / 2
    return {"smile": both("mouthSmile"), "one_smile": s.get("mouthSmileLeft", 0) - s.get("mouthSmileRight", 0), "blink": both("eyeBlink"), "brow_up": both("browOuterUp"),
            "one_brow": s.get("browOuterUpLeft", 0) - s.get("browOuterUpRight", 0), "brow_down": both("browDown"), "jaw": s.get("jawOpen", 0), "pucker": s.get("mouthPucker", 0),
            "chin": s.get("mouthShrugLower", 0) + both("mouthFrown"), "lip_up": both("mouthUpperUp"), "apart": float(np.linalg.norm(q[13] - q[14]) * mm), "wide": float(np.linalg.norm(q[61] - q[291]) * mm),
            "upper": float((parts == IS["upper_teeth"]).sum() * mm * mm), "lower": float((parts == IS["lower_teeth"]).sum() * mm * mm)}


# What has to be seen, and how strongly at least (a minus: at most). About half of what the same movements measured on single photographs of one woman.
ASKED = {"neutral": {"smile": -.3, "jaw": -.12, "blink": -.5}, "smile_soft": {"smile": .4, "apart": -4}, "smile_teeth": {"smile": .4, "upper": 120}, "laugh": {"smile": .35, "jaw": .15, "upper": 120},
         "surprise": {"brow_up": .35, "apart": 4}, "sad": {"chin": .3}, "worry": {"apart": 2.5, "smile": -.3}, "anger": {"brow_down": .1, "smile": -.3, "apart": -4}, "disgust": {"lip_up": .25, "brow_down": .12},
         "doubt": {"one_brow": .2}, "smirk": {"one_smile": .15}, "pucker": {"pucker": .7, "wide": -42},
         "eyes_open": {"blink": -.45}, "eyes_shut": {"blink": .5}, "eyes_shut_left": {"blink": .35}, "teeth": {"upper": 120, "lower": 100, "jaw": -.25}, "mouth_open": {"apart": 18, "lower": 60},
         "mouth_open_left": {"apart": 14}, "mouth_open_right": {"apart": 14}}  # from the side the tongue lies over the lower teeth; the bared rows show them
NAMED = {"smile": "the corners of the mouth", "one_smile": "the left corner above the right one", "blink": "the closing of the eyes", "brow_up": "the lifting of the brows", "one_brow": "the left brow above the right one",
         "brow_down": "the lowering of the brows", "jaw": "the dropping of the jaw", "pucker": "the lips pushed forward", "chin": "the lower lip pushed up and the corners down", "lip_up": "the raising of the upper lip",
         "apart": "mm between the lips", "wide": "mm width of the mouth", "upper": "mm2 of upper teeth", "lower": "mm2 of lower teeth"}


def asked_of(id_: str) -> dict:
    name = id_.removeprefix("feel_")
    return next((ASKED[k] for k in sorted(ASKED, key=len, reverse=True) if name == k or name.startswith(k + "_") and name.removeprefix(k + "_") in ("left", "right")), {})


def as_asked(got: dict, want: dict) -> tuple[str, float]:
    """The movement that falls shortest of what was asked for, and how much of it there is: 1 is enough."""
    how = {n: got[n] / need if need > 0 else 2 - got[n] / -need for n, need in want.items()}
    n = min(how, key=how.get)
    return n, how[n]


# ---- all of it

def limits_of(said: dict, draft: bool) -> dict[str, float]:
    """The limits for one sheet: its own before the usual ones, and for a draft the looser of the two."""
    lim = {**LIMITS, **said.get("limits", {})}
    return {**lim, **{k: min(lim[k], v) if k == "place" else max(lim[k], v) for k, v in DRAFT.items()}} if draft else lim


def check(order, picture, inputs: dict) -> Report:
    from . import sheets
    o = plain(order)
    sheet = sheets.SHEETS[o["sheet"]]
    said = sheet.checks
    lim = limits_of(said, o["width"] * o["height"] <= 1.05 * np.prod(sheet.sizes["draft"]))
    rgb = load(picture)
    clay = clay_of(o)
    k = rgb.shape[1] / clay["parts"].shape[1]
    looks = [Look(f, rgb, k, clay, said.get("read", True)) for f in o["fields"]]
    label = {l.id: l.f["label"] for l in looks}
    held = (o["settings"].get("held") or {}).get("places", ())
    if held:
        from . import hold
        own = load(o["settings"]["held"]["picture"])
    out: list[Check] = []

    def say(id_, title, field_, value, limit, ok, meaning):
        if field_ in held and id_ in OWN:
            return
        out.append(Check(id_, title, field_, None if value is None else round(float(value), 3), limit, bool(ok), meaning))

    if "bare" in said:
        for l in looks:
            if l.f["group"] not in said["bare"] or not l.on.any():
                continue
            # Sapiens Parts can label smooth skin-toned clay torsos as fabric; require actual non-skin colour
            # (different LAB colour from limb skin, or achromatic grey cloth) so true bare skin passes cleanly.
            limb_skin = l.on & np.isin(l.parts, LIMBS)
            ref_skin = limb_skin if limb_skin.sum() >= 200 else (l.on & np.isin(l.parts, SKINS))
            cloth_px = l.on & np.isin(l.parts, FABRIC)
            if ref_skin.sum() >= 100 and cloth_px.any():
                skin_med = np.median(l.lab[ref_skin], 0)
                not_skin = (np.linalg.norm(l.lab[..., 1:] - skin_med[1:], axis=2) > 12.0) | cover.grey(l.rgb)  # colour alone: skin in the shade is darker and still skin
                cloth_px = cloth_px & not_skin
            v = float(cloth_px.sum() / max(int(l.on.sum()), 1))
            say("bare", "Bare skin (no clothing)", l.id, v, lim["bare"], v <= lim["bare"],
                f"{label[l.id]}: {100 * v:.1f} % of the figure shows clothing. Must be unobstructed bare skin so cloth is not baked into normals and depth.")
    if "covered" in said:
        for l in looks:
            core = cv2.erode(l.cloth.astype(np.uint8), np.ones((max(3, round(14 / l.mm)) | 1,) * 2, np.uint8)) > 0
            if l.f["group"] not in said["covered"] or core.sum() < 200:
                continue
            named = float(np.isin(l.parts[core], FABRIC).mean())
            v = float(cover.grey(l.rgb)[core].mean())
            v = min(v, named) if named < 0.6 else v
            say("covered", "Dressed", l.id, v, lim["covered"], v >= lim["covered"], f"{label[l.id]}: {100 * v:.0f} % of the places the underwear has to cover are covered.")
    for l in looks:
        before = l.before if l.id not in held else cv2.resize(own[hold.place(l.f)], l.rgb.shape[1::-1], interpolation=cv2.INTER_AREA)  # the portrait itself, whatever hair the clay has
        v = overlap(l.on, l.want > 0 if before is None else solid(before, (l.want > 0).sum())[0])
        one = len(l.pieces) == 1 or (len(l.pieces) > 1 and l.pieces[1] < .08 * l.pieces[0])
        say("place", "In its place", l.id, v, lim["place"], v >= lim["place"] and one,
            f"{label[l.id]}: {100 * v:.0f} % of the outline lies where the layout has it" + ("." if one else f", and there are {len(l.pieces)} separate figures in the field."))
    if "direction" in said:
        direction(looks, lim, say, label)
    her = master_of(str(inputs["master"])) if inputs.get("master") else None
    if "person" in said and her and her["face"]:
        for l in looks:
            if l.id in said["person"]:
                f, limit = face(l.rgb), said["person"][l.id]
                v = float(f["who"] @ her["face"]["who"]) if f else 0.0
                say("person", "The same person", l.id, v, limit, v >= limit, f"{label[l.id]}: the face is {v:.2f} like the locked picture. The same picture gives 1, somebody else 0.1 to 0.3.")
    if "shape" in said and inputs.get("body"):
        from .closeups import Accepted
        first = Accepted(inputs["body"]["body"])
        for l in looks:
            if l.id in said["shape"] and said["shape"][l.id] in first.fields:
                a, b = face(l.native), face(first.view(said["shape"][l.id]))
                v = broader(a["points"], b["points"]) if a and b else None
                say("shape", "The same face shape", l.id, v, lim["shape"], v is not None and abs(v) <= lim["shape"],
                    f"{label[l.id]}: " + ("no face is found." if v is None else f"beside the distance of the eyes the face is {abs(v):.1f} % {'broader' if v > 0 else 'narrower'} than on the first sheet. Hair and head are built into one, so they have to fit."))
    for l in looks:
        if l.f["group"] != "head" or not ({"bald", "hairy"} & set(said)):
            continue
        hairy, whole = l.parts == IS["hair"], np.isin(l.parts, [IS["hair"], IS["face_neck"], *LIPS])
        if "bald" in said:  # a shaved scalp is often read as hair; hair has another colour than the skin beside it. Short hair is sometimes read as a cap
            hairy = np.isin(l.parts, [IS["hair"], IS["apparel"]]) & (l.want == IS["face_neck"])
            face_, scalp = l.lab[(l.parts == IS["face_neck"]) & l.on], cv2.GaussianBlur(l.lab, (0, 0), 1.5)
            hairy &= np.linalg.norm(scalp - np.median(face_, 0), axis=2) > 16 if len(face_) > 100 else True
        v = float(hairy.sum() / max(whole.sum(), 1))
        if "bald" in said:
            say("bald", "No hair", l.id, v, lim["bald"], v <= lim["bald"], f"{label[l.id]}: hair on {100 * v:.0f} % of the head.")
        else:
            say("hairy", "Hair is there", l.id, v, said["hairy"], v >= said["hairy"], f"{label[l.id]}: hair on {100 * v:.0f} % of the head.")
    if "moves" in said:
        for l in looks:
            want = asked_of(l.id)
            if not want:
                continue
            got = moved(l.rgb if l.f["group"] == "feel" else in_the_head(o, l))
            if got is None:
                say("moves", "The movement that was asked for", l.id, 0, 1, False, f"{label[l.id]}: no face is found.")
                continue
            n, v = as_asked(got, want)
            say("moves", "The movement that was asked for", l.id, v, 1, v >= 1,
                f"{label[l.id]}: {NAMED[n]} {got[n]:.2f}, wanted {'at least' if want[n] > 0 else 'at most'} {abs(want[n]):g}.")
    for l in looks:
        if l.before is not None:
            as_before(o, l, said, lim, say, label[l.id])
    tones(looks, said, lim, {**clay, "said": o["settings"]["clay"]}, say, label)
    if held:
        hold.there(o, picture, say)
        hold.alike(o, looks, say)
    for l in looks:
        big = lambda m: cv2.resize(m.astype(np.uint8), l.native.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        on = big(l.on)
        full = np.zeros(l.on.shape, np.uint8)  # a blown spot is as white as the ground: it lies inside her outline, where the clay is
        cv2.drawContours(full, cv2.findContours(l.on.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, 1, -1)
        on_, on = on, big((full > 0) & ((l.want > 0) | l.on))
        skin = on & ~big(l.cloth)
        deep = skin & (cv2.erode(on.astype(np.uint8), np.ones((2 * round(2.5 / l.f["mm_per_px"]) + 3,) * 2, np.uint8)) > 0)  # the rim mixes with the white ground
        v = 100 * float((l.native[deep].min(1) >= 250).mean()) if deep.any() else 0.0
        say("blown", "Nothing blown out", l.id, v, lim["blown"], v <= lim["blown"], f"{label[l.id]}: {v:.1f} % of the skin is pure white and has lost its colour.")
        if skin_shows_it(o["sheet"], l.f):
            m = np.isin(l.parts, SKINS) & l.on
            v = sharpness(l.native, big(cv2.erode(m.astype(np.uint8), np.ones((max(3, round(12 / l.mm)) | 1,) * 2, np.uint8))))
            ppm = 1 / l.f["mm_per_px"]
            least = round(float(np.interp(ppm, *zip(*SHARP[l.f["group"]]))), 2)
            if v is not None:
                say("sharp", "Sharp", l.id, v, least, v >= least, f"{label[l.id]}: at {ppm:.1f} pixels a millimetre the finest detail of the skin is {v:.2f} times as strong as detail four times as large; a sharp picture has at least {least:.2f}.")
        v = lines(l.native, on_, int(l.f["x"]), int(l.f["y"]))
        say("lines", "No straight lines", l.id, v, lim["lines"], v <= lim["lines"], f"{label[l.id]}: lines 16 pixels apart make {v:.2f} % of the light.")
    build(looks, said, lim, her, say, label)
    sent = next((r["path"] for r in o["references"] if r["label"] == "her"), None)
    if "tone" in said and sent:
        l = next(l for l in looks if l.id == said["tone"])
        rgb_ = load(sent)
        rgb_ = cv2.resize(rgb_, (round(rgb_.shape[1] * 1024 / rgb_.shape[0]), 1024), interpolation=cv2.INTER_AREA)
        a, b = pieces(l.lab, l.parts), pieces(lab(rgb_), reader().read(rgb_, fine=False))
        off = {n: a[n] - b[n] for n in a if n in b}
        mean = np.mean([v[0] for v in off.values()]) if off else 0  # the whole sheet may be lighter than her picture
        for n, v in off.items():
            v = v - [mean, 0, 0]
            say("tone", "The skin tone of the locked picture", l.id, np.linalg.norm(v), lim["tone"], np.linalg.norm(v) <= lim["tone"],
                f"{n.capitalize()}: {abs(v[0]):.0f} {'lighter' if v[0] > 0 else 'darker'}, {abs(v[1]):.0f} {'redder' if v[1] > 0 else 'paler'} and {abs(v[2]):.0f} {'yellower' if v[2] > 0 else 'bluer'} than in the locked picture, beside the other parts.")
    small, there = cv2.resize(rgb, clay["parts"].shape[::-1], interpolation=cv2.INTER_AREA), clay["parts"] > 0
    if "layout" in clay:  # an open mouth takes the chin with it
        there = solid(clay["layout"], there.size)[0] | solid(small, there.size)[0]
    gap = cv2.dilate(there.astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
    if gap.sum() > 1000:
        v = float(np.percentile(lab(small)[..., 0][gap], 5))
        say("ground", "Plain white background", None, v, lim["ground"], v >= lim["ground"], f"The darkest twentieth of the background has lightness {v:.0f} of 100.")
    return Report(all(c.ok for c in out), [asdict(c) for c in out])


def in_the_head(order: dict, l: Look) -> np.ndarray:
    """A drawn part of the face laid back into the head it was cut from: a face reader wants a whole face."""
    src = order["settings"]["clay"]["cut_from"][l.id]
    x, y, w, h = src["view"]
    head = load(src["picture"])[y:y + h, x:x + w].copy()
    x, y, w, h = (round(v) for v in src["at"])
    part = cv2.resize(l.native, (w, h), interpolation=cv2.INTER_AREA if w < l.native.shape[1] else cv2.INTER_CUBIC)
    a, b, c, d = max(y, 0), min(y + h, head.shape[0]), max(x, 0), min(x + w, head.shape[1])
    head[a:b, c:d] = part[a - y:b - y, c - x:d - x]
    return head


def as_before(order: dict, l: Look, said: dict, lim: dict, say, name: str) -> None:
    """Against the piece of the accepted sheet it was drawn from: the same colour, and where nothing should have changed, everything in its place and the freckles as they were."""
    from ...sculpt.joint.pictures import agrees
    m = cv2.erode((l.on & solid(l.before, l.on.size)[0]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    d = np.median((cv2.GaussianBlur(l.lab, (0, 0), 1.5) - cv2.GaussianBlur(lab(l.before), (0, 0), 1.5))[m], 0) if m.sum() > 250 else np.zeros(3)
    v = float(np.linalg.norm(d))
    say("colour", "The colour of the accepted sheet", l.id, v, lim["colour"], v <= lim["colour"], f"{name}: {abs(d[0]):.1f} {'lighter' if d[0] > 0 else 'darker'} than there, and {np.hypot(*d[1:]):.1f} off in colour.")
    if "same" not in said:
        return
    src = order["settings"]["clay"]["cut_from"][l.id]
    own = src["at"][2] / (l.f["w"] * l.f["mm_per_px"])  # pixels a millimetre of the accepted sheet
    to = min(own, agrees.FINEST)
    size = tuple(max(16, round(l.f[n] * l.f["mm_per_px"] * to)) for n in ("w", "h"))
    new, old = (agrees.Skin(im, size, to) for im in (l.native, l.before))
    far = agrees.moved(new, old)
    if len(far) > 5:
        v = float((far > max(agrees.MOVED, .75 / to)).mean())
        say("moved", "Everything where it was", l.id, v, lim["moved"], v <= lim["moved"], f"{name}: {100 * v:.0f} % of all edges and folds have moved by more than {max(agrees.MOVED, .75 / to):.1f} mm; half of them by {np.median(far):.2f} mm or more.")
    if "freckles" in said and to > 3:
        both, side, got = new.on & old.on, 16.0, []
        for y in np.arange(side * to / 2, size[1], side * to):
            for x in np.arange(side * to / 2, size[0], side * to):
                a, b = new.at(x, y, side, both), old.at(x, y, side, both)
                if a and b and b["dark"] < agrees.BLACK:
                    got.append((a["marks"], b["marks"]))
        if len(got) >= 6:
            a, b = np.mean(got, 0)
            if l.id.endswith("_clear"):
                v = a / max(b, agrees.FEW)
                say("freckles", "Clear skin", l.id, v, lim["clear"], v <= lim["clear"], f"{name}: {a:.1f} freckles a square centimetre are left, of {b:.1f} on the accepted sheet.")
            else:
                v = abs(a - b) / max(b, agrees.FEW)
                say("freckles", "As freckled as before", l.id, v, lim["freckles"], v <= lim["freckles"], f"{name}: {a:.1f} freckles a square centimetre; the accepted sheet has {b:.1f}.")


def direction(looks: list[Look], lim: dict, say, label: dict) -> None:
    for l in looks:
        yaw, pitch, name = l.f["yaw"], l.f["pitch"], label[l.id]
        if l.f["group"] == "hand":
            left = whose_hand(l.rgb)
            side = None if left is None else left if l.id.startswith("left") else 1 - left
            say("direction", "Right way round", l.id, side, .5, side is not None and side >= .5,
                f"{name}: " + ("no hand is found." if side is None else f"it is the {'left' if left >= .5 else 'right'} hand, or the wrong side of the other one; that is {100 * max(left, 1 - left):.0f} % sure."))
            continue
        side = same_side(l.parts, l.want)
        if side is not None:
            say("direction", "Right way round", l.id, side, lim["direction"], side >= lim["direction"], f"{name}: left and right agree with the layout for {100 * side:.0f} % of arms and legs.")
        if l.f["group"] != "head":
            continue
        far, n = lips(l)
        if far is None:
            say("mouth", "The face where it belongs", l.id, n, 60, n < 60, f"{name}: " + ("no face is seen, as it should be." if n < 60 else "a face is seen where the back of the head belongs."))
        else:
            say("mouth", "The face where it belongs", l.id, min(far, 99), lim["mouth"], far <= lim["mouth"], f"{name}: " + ("no mouth is found." if far > 900 else f"the mouth is {far:.0f} mm from where the layout has it."))
        if abs(yaw) <= 45:
            f = face(l.rgb)
            off = max(abs(f["yaw"] - yaw), abs(f["pitch"] + .62 * pitch)) if f else 99.0  # it sees only .62 of a nod
            say("turned", "Turned as far as asked", l.id, off, lim["turned"], off <= lim["turned"], f"{name}: " + (f"the head is turned by {f['yaw']:.0f} degrees, asked were {yaw:.0f}." if f else "no face is found."))


def tones(looks: list[Look], said: dict, lim: dict, clay: dict, say, label: dict) -> None:
    """Skin, light and cloth between the views, and the light from side to side."""
    def middle(l: Look, m: np.ndarray, least: int = 250):
        m = cv2.erode((m & l.on).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        return np.median(l.lab[m], 0) if m.sum() >= least else None
    if "skin" in said:
        by_id = {l.id: l for l in looks}
        for i, (v, points) in same_points(looks, clay).items():
            worst, limit = float(np.linalg.norm(v)), lim["skin"] if by_id[i].f["pitch"] == 0 else lim["skin_bent"]
            say("skin", "The same skin and light", i, worst, limit, worst <= limit,
                f"{label[i]}: the same places of the skin are {abs(v[0]):.1f} {'lighter' if v[0] > 0 else 'darker'} than in the other views and differ by {np.hypot(*v[1:]):.1f} in colour ({points} places compared).")
    if "cloth" in said:
        d = {l.id: t for l in looks if l.f["group"] in said["cloth"] and (t := middle(l, l.cloth)) is not None}
        mid = np.median(list(d.values()), 0) if d else None
        for i, t in d.items():
            v = float(np.linalg.norm(t - mid))
            say("cloth", "The same underwear", i, v, lim["cloth"], v <= lim["cloth"], f"{label[i]}: the colour of the cloth differs by {v:.1f} from the other views.")
    if "hairy" in said:
        d = {l.id: t for l in looks if (t := middle(l, l.parts == IS["hair"], 600)) is not None}
        mid = np.median(list(d.values()), 0) if d else None
        for i, t in d.items():
            v = float(np.linalg.norm(t - mid))
            say("tress", "The same hair", i, v, lim["tress"], v <= lim["tress"], f"{label[i]}: the colour of the hair differs by {v:.1f} from the other views.")
    if "lamp" in said:
        for l in looks:
            if l.f["yaw"] not in (0, 180):
                continue
            pairs = []
            if l.f["group"] == "body":
                for n in ("upper_arm", "lower_arm", "upper_leg", "lower_leg"):
                    a, b = (middle(l, l.parts == IS[f"{s}_{n}"]) for s in ("left", "right"))
                    if a is not None and b is not None:
                        pairs.append(float(a[0] - b[0]))
            elif l.f["group"] == "head":
                m, right = np.isin(l.parts, [IS["face_neck"], IS["hair"]]), np.zeros(l.on.shape, bool)
                right[:, round((l.f["cx"] - l.f["x"]) * l.f["mm_per_px"] / l.mm):] = True  # of the picture
                a, b = middle(l, m & right), middle(l, m & ~right)
                if a is not None and b is not None:
                    pairs.append(float(a[0] - b[0]))
            if pairs:
                v = abs(float(np.mean(pairs)))
                say("lamp", "No lamp from one side", l.id, v, lim["lamp"], v <= lim["lamp"], f"{label[l.id]}: one side is {v:.1f} brighter than the other.")


def same_points(looks: list[Look], clay: dict) -> dict[str, tuple]:
    """How much every view differs from the others in lightness and colour, at the same points of the skin. The clay knows which points those are."""
    c = figure_of(clay["said"].get("figure"), clay["said"].get("frame"), clothed=bool((clay["fabric"] > 127).any()))
    depth = np.load(clay["said"]["depth"], mmap_mode="r")
    pick = np.flatnonzero((c.cloth[:c.eyes] < -.012) & ~np.isin(c.part[:c.eyes], LIPS))[::2]
    p, n = c.v[pick], c.n[pick]
    got, seen = np.full((len(looks), len(pick), 3), np.nan, np.float32), []
    for i, l in enumerate(looks):
        f = l.f
        k = f["mm_per_px"] / l.mm  # picture pixels to layout pixels
        right, up, toward = axes(f["yaw"], f["pitch"], f.get("roll", 0))
        q = p - np.array(f["at"])
        x, y = (f["cx"] + q @ right * 1000 / f["mm_per_px"]) * k, (f["cy"] - q @ up * 1000 / f["mm_per_px"]) * k
        x0, y0 = round(f["x"] * k), round(f["y"] * k)
        xi, yi = np.rint(x).astype(int), np.rint(y).astype(int)
        h, w = l.on.shape
        ok = (xi >= x0 + 2) & (yi >= y0 + 2) & (xi < x0 + w - 2) & (yi < y0 + h - 2) & (n @ toward > .55)
        j = np.flatnonzero(ok)
        j = j[np.abs(depth[yi[j], xi[j]] - q[j] @ toward * 1000) < 5]
        s = 4.0 / l.mm  # four millimetres of skin count together
        m = (l.on & np.isin(l.parts, SKINS)).astype(np.float32)
        soft = cv2.GaussianBlur(l.lab * m[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)[..., None]
        a, b = yi[j] - y0, xi[j] - x0
        inside = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8))[a, b] > 0
        got[i, j[inside]] = soft[a[inside], b[inside]]
    out = {}
    many = np.isfinite(got[..., 0])
    for i, l in enumerate(looks):
        others = many.copy()
        others[i] = False
        j = np.flatnonzero(many[i] & (others.sum(0) > 0))
        if len(j) >= 40:
            rest = np.nanmean(np.where(others[:, j, None], got[:, j], np.nan), 0)
            out[l.id] = (np.median(got[i, j] - rest, 0), len(j))
    return out


PIECES = {"upper arms": "upper_arm", "forearms": "lower_arm", "thighs": "upper_leg", "shins": "lower_leg"}


def pieces(colour: np.ndarray, parts: np.ndarray) -> dict[str, np.ndarray]:
    out = {}
    for n, p in PIECES.items():
        m = cv2.erode(np.isin(parts, [IS[f"left_{p}"], IS[f"right_{p}"]]).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if m.sum() > 60:
            out[n] = np.median(colour[m], 0)
    return out


def build(looks: list[Look], said: dict, lim: dict, her: dict | None, say, label: dict) -> None:
    """The figure: as tall in every view, and as wide as in her picture."""
    if "height" in said:
        for l in looks:
            if l.f["group"] == "body" and l.on.any():
                tall, want = (float(np.ptp(np.flatnonzero(m.any(1)))) * l.mm for m in (l.on, l.want > 0))
                off = 100 * abs(tall / want - 1)
                say("height", "As tall in every view", l.id, off, lim["height"], off <= lim["height"], f"{label[l.id]}: {tall:.0f} mm tall, the layout has {want:.0f}.")
    if "build" in said and her and her.get("widths"):
        l = next((l for l in looks if l.id == said["build"]), None)
        w = widths(l.rgb, l.parts) if l else None
        for n in LEVELS if w else ():
            off = 100 * (w[n] / her["widths"][n] - 1)
            say("build", "The build of the locked picture", l.id, off, lim["build"], abs(off) <= lim["build"], f"{n.capitalize()}: {abs(off):.0f} % {'wider' if off > 0 else 'narrower'} than in the locked picture.")


def told(report: Report) -> str:
    """What failed, in one line for a log."""
    bad = [c for c in report.checks if not c["ok"]]
    return "good" if not bad else "; ".join(f"{c['id']} {c['field'] or ''} {c['value']}" for c in bad)
