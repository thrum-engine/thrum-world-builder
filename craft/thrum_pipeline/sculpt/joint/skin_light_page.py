"""What light a portrait was taken in, measured with the page itself.

    python -m thrum_pipeline.sculpt.joint.skin_light_page ciara-v8 <pictures or names of portraits> --apply              the pipeline's way: the lamps go into the person's targets.json
    python -m thrum_pipeline.sculpt.joint.skin_light_page ciara-v8 dressed_full --book controls --figure --apply        a picture from head to foot, into controls.json
    ... --out lamps.json [--skin <a baked skin>] [--look <folder>]                                                      to try something

`skin_light.py` works the light out from a bare head under a clean theory of skin. The page then draws hair that shades the temples, ears that light comes through, a shirt that throws
light under the chin, light that spreads in the skin: with all that in the picture the same lamp left a neck a third too dark. So here nothing is modelled. The page draws the person as
they stand in the photograph once under each of some forty soft lamps from all around and under a few hard ones, and because light adds up, the photograph can be put together from these
pictures. How much of each lamp it takes is the light it was taken in. The shirt counts as a grey card if both wear one. What falls from above and behind no skin in a portrait sees; hair
does, so where both wear theirs it is asked as well: not how light it is, for its own colour is fitted under this light later on, but how the light lies on it from place to place.
A picture from head to foot is read along the bones (`Figure`), in base underwear, and there one thing more is looked for: how much of the light is left at the feet (`fall`, see lens.js).

What comes out has the form of `lamp` in targets.json. The colour that the lamps of all portraits have in common is not the lamps': run white.py afterwards.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import signal
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import film, finished
from .portrait import TO_Y, WALL, ways
from .skin import to_srgb
from .skin_light import FROM_FLOOR
from .skin_tone import undone

SOFT, PATCH, HARD = 40, 9.0, 3.0  # how many soft lamps; how bright one is, so that alone it lights a face about as an even room of 1 does; and how strong a hard one is
AROUND = ((0, 0), (-18, 0), (18, 0), (0, -15), (0, 15), (-38, 0), (38, 0))  # where the hard ones stand about the lamp that is there already: degrees round and up
WIDE = (4.0, 7.0, 9.0)  # how wide the hard one may be, as the page counts it
W, H = 48, 24  # the page's picture of a room
UNDER = 1.0  # a portrait may be lit from below as strongly as from above: photographers put a reflector there. On a whole figure it is what the floor gives back, FROM_FLOOR
RARE = 3.0  # how much more than another a place may count because few others face its way
HAIR, HAIR_SAYS, HAIR_LOOSE = 4, 0.4, 0.3  # the number of hair among the places; how much all of it says, against the face; and how far off, natural log, a place of it may be and still count
DIGITS = (1.0, 32.0, 1024.0)  # how often the layout is cut up when the skin writes down where it is
OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
HOLES = ((33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7), (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249), (70, 63, 105, 66, 107, 55, 65, 52, 53, 46),
         (300, 293, 334, 296, 336, 285, 295, 282, 283, 276), (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146), (98, 97, 2, 326, 327, 294, 1, 64))  # eyes, brows, lips, nostrils


def patches(count: int = SOFT) -> tuple[np.ndarray, np.ndarray]:
    """Directions all around, and how much each of them has of every place in the page's picture of a room. At every place they add up to one."""
    D = ways(count)
    v, u = np.meshgrid((np.arange(H) + 0.5) / H * np.pi - np.pi / 2, (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi, indexing="ij")
    G = np.stack([np.cos(v) * np.sin(u), np.sin(v), np.cos(v) * np.cos(u)], -1).reshape(-1, 3)
    share = np.exp((G @ D.T - 1) * count / 3.2)
    return D, share / share.sum(1, keepdims=True)


def wall_behind(page: "Page", name: str, D: np.ndarray, lamp: dict) -> tuple[np.ndarray, float]:
    """How far each direction lies in the wall behind the person, 0 to 1, and how bright that wall is.

    Skin that one sees hardly says anything about light from behind it, and hair is lit by just that. But the wall is in the picture."""
    back = np.array(page.page.evaluate("n=>beside.book[n].camera.back", name), float)
    far = np.clip((D @ -back / np.linalg.norm(back) - WALL[0]) / (WALL[1] - WALL[0]), 0, 1)
    return far * far * (3 - 2 * far), float(np.asarray(lamp["backdrop"], float) @ TO_Y)


def coded(room: np.ndarray) -> dict:
    return {"width": W, "height": H, "half": base64.b64encode(np.broadcast_to(np.asarray(room, float).reshape(H, W, -1), (H, W, 3)).astype(np.float16).tobytes()).decode()}


def soft_lamp(room: np.ndarray, like: dict) -> dict:
    return {"key": {**like["key"], "E": 0.0, "colour": [1, 1, 1]}, "backdrop": [0, 0, 0], "dome": coded(room)}


def hard_lamp(az: float, el: float, wide: float) -> dict:
    return {"key": {"az": az, "el": el, "colour": [1, 1, 1], "E": HARD, "wide": wide}, "backdrop": [0, 0, 0], "dome": coded(np.zeros((H, W, 1)))}


def there(ours: np.ndarray) -> np.ndarray:
    """A picture of the page, unless it is black or holds what lay in memory before, where no two pixels go together. Then the browser has lost the graphics card, which happens when this Mac is short
    of memory, and with it what was set on the page."""
    rough = np.abs(np.diff(ours[::4].astype(np.float32), axis=1)).mean() / max(float(ours.std()), 1e-6)
    if ours.std() < 0.5 or rough > 0.6:
        raise RuntimeError("The page has drawn an empty picture: this Mac was short of memory. The step has to run once more.")
    return ours


class Page:
    """The page beside a photograph, asked for one picture after the other."""

    extra = ""  # more for its address

    def __init__(self, who: str, skin: str | None, book: str, high: int, first: str) -> None:
        from playwright.sync_api import sync_playwright

        exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)
        self.play = sync_playwright().start()
        self.browser = self.play.chromium.launch(headless=True, executable_path=str(exe) if exe else None, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        self.page, self.high, self.who = self.browser.new_page(viewport={"width": 1400, "height": 1000}, device_scale_factor=1), high, who
        self.page.goto(f"http://127.0.0.1:5173/lab/beside.html?c={who}&photo={first}&light=Photograph&high={high}&keep=1&book={book}" + (f"&skin={skin}" if skin else "") + self.extra + ("" if film.OLD else "&film=hers"), wait_until="domcontentloaded")
        self.page.wait_for_function("document.title.endsWith('beside the photograph')", timeout=200_000)
        self.page.evaluate("()=>{beside.hold(true);const e=beside.stage.others?.eyes;if(e)e.still=true}")  # nobody blinks while pictures are taken

    def own(self, tint: np.ndarray | None) -> None:
        """The skin's own colour times this, until told otherwise."""
        self.page.evaluate("t=>{const f=[...beside.features.list.values()].find(f=>f.topic==='skin'),u=(f.uniforms??f.api?.uniforms??f.made?.uniforms??Object.values(f).find(v=>v?.uniforms?.skinOwn)?.uniforms).skinOwn.value;window.own0??=u.toArray();u.set(...window.own0.map((v,i)=>v*(t?t[i]:1)))}", None if tint is None else [float(v) for v in tint])

    def draw(self, name: str, lamp: dict, wait: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
        got = self.page.evaluate("async([n,l,w,h])=>{beside.book[n].lamp=l;await beside.show(n,{light:'Photograph',wait:w});const q=beside.pair(h);return [q.photo.toDataURL('image/png'),q.ours.toDataURL('image/png')]}", [name, lamp, wait, self.high])
        photo, ours = (np.asarray(Image.open(io.BytesIO(base64.b64decode(x.split(",")[1]))).convert("RGB")) for x in got)
        return photo, there(ours)

    def where(self) -> np.ndarray:
        """Which place of the skin's layout every pixel of the last picture shows, u and v as the maps are read (v down); not a number where there is no bare skin of the body.

        The skin writes its place in place of its colour, three times, each finer than the last, and without lens. The down of the skin is left out: as fine as it is, over half a cheek
        it changed the numbers, and all that is laid on the skin afterwards, freckles first, was missing there."""
        got = self.page.evaluate("""([ks,h])=>{const s=beside.stage,e=beside.renderer.toneMappingExposure.toFixed(6),was=s.lens.on,out=[],down=beside.features.list.get('hair')?.part?.short?.meshes?.down,grown=down?.visible;s.lens.on=false;if(grown)down.visible=false
          try{for(const k of ks){const off=s.patch(s.body,'where',q=>{q.fragmentShader=q.fragmentShader.replace('#include <opaque_fragment>',`#include <opaque_fragment>\ngl_FragColor=vec4((.04+.3*fract(vSkinUv*${k.toFixed(1)}))/${e},.1/${e},1.);`)})
            out.push(beside.pair(h).ours.toDataURL('image/png'));off()}}finally{s.lens.on=was;if(grown)down.visible=true}
          return out}""", [list(DIGITS), self.high])
        at, ok = None, None
        for k, url in zip(DIGITS, got):
            v = undone(np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB")))
            digit, sure = (v[..., :2] - 0.04) / 0.3, np.abs(v[..., 2] / 0.1 - 1) < 0.06
            if at is None:
                at, ok = digit / k, sure
            else:
                whole = np.round(at * k - digit)
                ok = ok & sure & (np.abs(at * k - digit - whole) < 0.35).all(-1)
                at = (whole + digit) / k
        return np.where(ok[..., None], at, np.nan)

    def close(self) -> list:
        said = self.page.evaluate("()=>beside.features.said")
        self.browser.close()
        self.play.stop()
        return said


class Places:
    """Where photograph and page both show skin or shirt, the photograph laid onto the page: the few millimetres by which features differ must not count as light."""

    floor, hair = UNDER, None

    def __init__(self, photo: np.ndarray, ours: np.ndarray, finder) -> None:
        from scipy.interpolate import RBFInterpolator

        high, wide = photo.shape[:2]
        p, q = finished.points(photo, finder), finished.points(ours, finder)
        self.size = size = float(np.linalg.norm(p[10] - p[152]))
        k, frame = list(range(0, 468, 4)), np.array([[a * wide / 2, b * high / 2] for a in range(3) for b in range(3) if (a, b) != (1, 1)], float)
        warp = RBFInterpolator(np.vstack([q[k], frame]), np.vstack([p[k] - q[k], 0 * frame]), kernel="thin_plate_spline", smoothing=30.0)
        gy, gx = np.mgrid[0:high:8, 0:wide:8]
        s = cv2.resize(warp(np.column_stack([gx.ravel(), gy.ravel()]).astype(float)).reshape(*gx.shape, 2).astype(np.float32), (wide, high), interpolation=cv2.INTER_LINEAR)
        y, x = np.mgrid[:high, :wide].astype(np.float32)
        self.photo = cv2.remap(photo, x + s[..., 0], y + s[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        low = q[152, 1] + size * 0.55
        shirt, face = (f(self.photo, q) & f(ours, q) for f in (self._shirt, self._face))
        skin = self._skin(self.photo, q) & self._skin(ours, q, 4.0)  # where the page is far too dark it must be asked too, or the light never learns of it
        skin &= np.arange(high)[:, None] < low
        self.names = ("face", "neck", "ears", "shirt")
        under = np.arange(high)[:, None] > q[152, 1] - size * 0.12  # an ear ends above the chin
        oval = np.zeros((high, wide), np.uint8)
        cv2.fillPoly(oval, [np.rint(q[list(OVAL)]).astype(np.int32)], 1)
        self.areas = (skin & face, skin & ~face & under, skin & ~face & ~under & (cv2.dilate(oval, np.ones((round(size * 0.05) | 1,) * 2, np.uint8)) == 0), shirt)
        self.settled()

    def settled(self) -> None:
        """The places that are asked, picked from `areas`."""
        rng, self.pick, self.weight, self.of = np.random.default_rng(0), [], [], []
        for i, (there, count, w) in enumerate(zip(self.areas, (3500, 1800, 700, 1500), (1.0, 1.0, 1.0, 0.6))):
            at = np.flatnonzero(there)
            if len(at) > 60:
                got = rng.choice(at, min(count, len(at)), replace=False)
                self.pick.append(got)
                self.weight.append(np.full(len(got), np.sqrt(w * count / len(got))))
                self.of.append(np.full(len(got), i))
        self.pick, self.weight, self.of = (np.concatenate(v) for v in (self.pick, self.weight, self.of))
        self.seen = self.read(self.photo)

    def read(self, im: np.ndarray) -> np.ndarray:
        """The light at each of the places, a little blurred: what the page's film did to it is undone. The photograph is read the same way, because it is the page's picture that shall look like it."""
        v = undone(im).astype(np.float32)
        out = cv2.GaussianBlur(v, (0, 0), self.size * 0.008).reshape(-1, 3)[self.pick]
        if self.hair is not None:  # no strand lies where hers does: of hair only the mean over some five millimetres can be compared
            broad = lambda a: cv2.GaussianBlur(a, (0, 0), self.size * 0.045)
            at = self.of == HAIR
            out[at] = (broad(v * self.hair[..., None]) / np.maximum(broad(self.hair), 0.02)[..., None]).reshape(-1, 3)[self.pick[at]]
        return out

    def with_hair(self, there: np.ndarray, count: int = 1500) -> None:
        """Hair says something too, where both pictures show it."""
        k = round(self.size * 0.02) | 1
        inside = np.flatnonzero(cv2.erode(there.astype(np.uint8), np.ones((k, k), np.uint8)))
        if len(inside) < 400:
            return
        got = np.random.default_rng(1).choice(inside, min(count, len(inside)), replace=False)
        self.hair, self.names, self.areas = there.astype(np.float32), (*self.names, "hair"), (*self.areas, there)
        self.pick, self.of = np.concatenate([self.pick, got]), np.concatenate([self.of, np.full(len(got), HAIR)])
        self.weight = np.concatenate([self.weight, np.full(len(got), np.sqrt(HAIR_SAYS * 3500 / len(got)))])
        self.seen = self.read(self.photo)

    def apart(self, ours: np.ndarray) -> str:
        """How far the page is from the photograph in Lab, ours less the photograph, place by place: the middle of it, and how large it is without its sign."""
        soft = lambda im: cv2.cvtColor(cv2.GaussianBlur(im.astype(np.float32) / 255, (0, 0), self.size * 0.008), cv2.COLOR_RGB2LAB)
        d, out = soft(ours) - soft(self.photo), []
        for k, there in zip(self.names, self.areas):
            if there.sum() > 60:
                v = d[there]
                one = lambda a: "[" + ", ".join(f"{q:.1f}" for q in a) + "]"
                out.append(f"{k} {one(np.median(v, 0))} (size {one(np.median(np.abs(v), 0))}, whole {np.mean(np.minimum(np.linalg.norm(v, axis=1), 15)):.2f})")
        return "; ".join(out)

    def _face(self, im, q):
        m = np.zeros(im.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.rint(q[list(OVAL)]).astype(np.int32)], 1)
        m = cv2.erode(m, np.ones((round(self.size * 0.03) | 1,) * 2, np.uint8))
        for h in HOLES:
            hole = np.zeros_like(m)
            cv2.fillPoly(hole, [cv2.convexHull(np.rint(q[list(h)]).astype(np.int32))], 1)
            m[cv2.dilate(hole, np.ones((round(self.size * 0.035) | 1,) * 2, np.uint8)) > 0] = 0
        return m > 0

    @staticmethod
    def _lab(im):
        lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.2).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        return lab[..., 0], np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))

    def _skin(self, im, q, least=18.0):
        """Face, ears and neck as far as they have the colour of the face, in one piece with it, and a little away from every edge."""
        light, strong, hue = self._lab(im)
        f = self._face(im, q)
        like = (np.abs(hue - np.median(hue[f])) < 24) & (strong < 1.75 * np.median(strong[f])) & (strong > 0.3 * np.median(strong[f])) & (light > least)
        _, name = cv2.connectedComponents(cv2.erode(like.astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=4)
        like = name == np.bincount(name[f & (name > 0)]).argmax()
        for h in HOLES:
            hole = np.zeros(im.shape[:2], np.uint8)
            cv2.fillPoly(hole, [cv2.convexHull(np.rint(q[list(h)]).astype(np.int32))], 1)
            like &= cv2.dilate(hole, np.ones((round(self.size * 0.03) | 1,) * 2, np.uint8)) == 0
        return cv2.erode(like.astype(np.uint8), np.ones((round(self.size * 0.02) | 1,) * 2, np.uint8)) > 0

    def _shirt(self, im, q):
        light, strong, _ = self._lab(im)
        like = (strong < 9) & (light > 25) & (light < 90) & (np.arange(im.shape[0])[:, None] > q[152, 1] + self.size * 0.25)
        return cv2.erode(like.astype(np.uint8), np.ones((round(self.size * 0.05) | 1,) * 2, np.uint8)) > 0


class Figure:
    """The same for a picture from head to foot. The two stand a little differently, so a place is so far along a bone and so far across the limb, in each of the two pictures; besides these
    there are a few on face, neck and chest. `high`: how far up from the ground each lies, as a share of the whole person."""

    names, REST = ("face", "arms", "legs", "shirt", "neck and chest", "feet"), {"face": 0, "neck": 4, "chest": 4}
    # Points of the pose finder, whose places those are, from where to where, and how far from the limb's middle. Legs stand alike in both pictures. Of the arms only the middle of the
    # upper arm counts, which looks at the camera however the arm is held; forearms are turned and lifted.
    BONES = ((11, 13, 1, (0.3, 0.8), (-0.25, 0.0, 0.25)), (23, 25, 2, (0.5, 0.95), (-0.6, -0.3, 0.0, 0.3, 0.6)), (25, 27, 2, (0.05, 0.9), (-0.6, -0.3, 0.0, 0.3, 0.6)), (27, 31, 5, (0.25, 0.75), (-0.25, 0.0, 0.25)))

    def __init__(self, photo: np.ndarray, ours: np.ndarray, finder) -> None:
        from . import skin_tone

        there, here = (self._find(im, finder, skin_tone.places) for im in (photo, ours))
        both = [k for k in here if k in there]
        self.photo, self.of = photo, np.array([k[0] for k in both])
        self.at_photo, self.at_ours = (np.array([v[k] for k in both]) for v in (there, here))
        # Places side by side across one limb: between them the lit side and the shaded one are told apart, whatever the limb as a whole has of the light.
        self.slices = np.unique([f"{k[0]} {k[1]} {k[2]}" for k in both], return_inverse=True)[1]
        self.loose = 0.25  # how far off a place may be and still count in full
        many = np.bincount(self.of, minlength=6)
        self.pick, self.weight = np.arange(len(both)), np.sqrt(np.array([1.0, 0.5, 1.5, 1.0, 1.0, 0.5])[self.of] * 300 / many[self.of])
        q = finished.joints(ours)
        ground, nose = (q[29, 1] + q[30, 1]) / 2, q[0, 1]  # the heels; a nose is at 93% of anybody's height
        self.high = np.clip((ground - self.at_ours[:, 1]) / ((ground - nose) / 0.93), 0, 1)
        self.seen = self._read(photo, self.at_photo)

    def _find(self, im: np.ndarray, finder, places) -> dict:
        got, q = places(im, finder), finished.joints(im)
        if got is None or q is None:
            raise SystemExit("no person from head to foot in this picture")
        where, mm = got
        self.mm = mm
        full = cv2.cvtColor(cv2.GaussianBlur(im.astype(np.float32) / 255, (0, 0), 1.0), cv2.COLOR_RGB2LAB)
        skin = (np.hypot(full[..., 1], full[..., 2]) > 8) & (full[..., 1] > 4) & (full[..., 0] > 15)
        out = {(self.REST[k], k, i, 0): p for k, at in where.items() if k in self.REST for i, p in enumerate(at)}
        for a, b, of, (t0, t1), across in self.BONES:
            for s in (0, 1):
                way = q[b + s] - q[a + s]
                side = np.array([-way[1], way[0]]) / np.linalg.norm(way)
                for i, t in enumerate(np.linspace(t0, t1, 14)):
                    line = q[a + s] + way * t + side * np.arange(-90, 91)[:, None] * (1.0 / mm)
                    r, c = np.clip(np.rint(line[:, 1]).astype(int), 0, im.shape[0] - 1), np.clip(np.rint(line[:, 0]).astype(int), 0, im.shape[1] - 1)
                    on = skin[r, c]
                    mid = np.flatnonzero(on[70:111])
                    if not len(mid):
                        continue
                    mid = 70 + mid[np.abs(mid - 20).argmin()]
                    lo, hi = mid, mid
                    while lo > 0 and on[lo - 1]:
                        lo -= 1
                    while hi < 180 and on[hi + 1]:
                        hi += 1
                    if 30 < hi - lo < 175:  # millimetres; else it is a hand in front of something, or two legs in one
                        for j, u in enumerate(across):
                            out[of, (a, s), i, j] = line[0] + (line[-1] - line[0]) * ((lo + hi) / 2 + u * (hi - lo) / 2) / 180
        return out

    def _read(self, im: np.ndarray, at: np.ndarray) -> np.ndarray:
        soft = cv2.GaussianBlur(undone(im).astype(np.float32), (0, 0), 5.0 / self.mm)
        return cv2.remap(soft, at[None, :, 0].astype(np.float32), at[None, :, 1].astype(np.float32), cv2.INTER_LINEAR)[0]

    def read(self, im: np.ndarray) -> np.ndarray:
        return self._read(im, self.at_ours)

    def falls(self, much: float, band: tuple[float, float] = (0.1, 0.88)) -> np.ndarray:
        """What lens.js leaves of the light at each of the places when so much of it is left at the feet. band: where on the way up it begins to rise, and where all of it is there, as shares of
        the whole person."""
        t = np.clip((self.high - band[0]) / (band[1] - band[0]), 0, 1)
        return much + (1 - much) * t * t * (3 - 2 * t)

    def apart(self, ours: np.ndarray) -> str:
        lab = lambda v: cv2.cvtColor(to_srgb(np.clip(film.shown(np.maximum(v, 1e-5)), 0, 1))[None].astype(np.float32), cv2.COLOR_RGB2LAB)[0]
        d = lab(self.read(ours)) - lab(self.seen)
        one = lambda a: "[" + ", ".join(f"{q:.1f}" for q in a) + "]"
        return "; ".join(f"{k} {one(np.median(d[self.of == i], 0))} (size {one(np.median(np.abs(d[self.of == i]), 0))})" for i, k in enumerate(self.names) if (self.of == i).any())


def evenly(soft: np.ndarray, most: float = RARE) -> np.ndarray:
    """What a place counts besides its share of the picture, so that every way skin can face has about the same say.

    Hardly four places in a hundred of a portrait face down, and with each counting alike the underside of chin, jaw and nose came out a fifth too dark in all of Ciara's portraits, for no
    gain elsewhere. Two places face alike when they answer the soft lamps alike; the fewer do, the more each of them counts."""
    from scipy.spatial import cKDTree

    y = (soft @ TO_Y).T
    way = np.sqrt(y / np.maximum(y.sum(1, keepdims=True), 1e-6))
    near = cKDTree(way)
    many = np.array([len(i) for i in near.query_ball_point(way, 0.12)], float)
    return np.sqrt(np.clip(np.median(many) / many, 1 / most, most))


def shares(at: Places, soft: np.ndarray, hard: np.ndarray, D: np.ndarray, smooth: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How much of each lamp the photograph takes, all lamps being white; and the one tint by which the skin and the one by which the shirt differ from the photograph's.

    soft, hard: what every place looks like under each of them. Every place counts by its own brightness, so the shade says as much as the light. What no place knows anything about is a
    room as bright as the rest of it; only the wall behind the person is known from the picture itself (at.wall). Gives back the shares, what is left over at every place in log light, and the tints by place."""
    from scipy.optimize import nnls
    from scipy.spatial import cKDTree

    n, B, X = len(soft), np.concatenate([soft, hard]).astype(float), np.maximum(at.seen, 1e-4).astype(float)
    k, near = len(B), cKDTree(D).query(D, k=6)[1][:, 1:]
    S = np.zeros((5 * n, k))
    S[np.arange(5 * n), np.repeat(np.arange(n), 5)], S[np.arange(5 * n), near.ravel()] = 1, -1
    even = np.hstack([np.eye(n) - 1 / n, np.zeros((n, k - n))])
    floor = np.concatenate([np.maximum(-D[:, 1], 0) - getattr(at, "floor", FROM_FLOOR) * np.maximum(D[:, 1], 0), np.zeros(k - n)])[None]
    stuff = np.where(at.of == 3, 1, np.where(at.of == HAIR, 2, 0))  # skin, cloth and hair: each has a colour of its own
    w, loose = at.weight[:, None] * np.ones(3), np.where(stuff == 2, HAIR_LOOSE, getattr(at, "loose", 0.10))[:, None]
    side_by_side, beside = getattr(at, "slices", None), []
    sure, bright = getattr(at, "wall", (np.zeros(n), 0.0))
    wall = np.hstack([np.diag(sure), np.zeros((n, k - n))])
    tint, u, held, r = np.zeros((3, 3)), w.copy(), False, None
    for _ in range(14):
        A = (B * np.exp(tint[stuff])[None] / X[None]).reshape(k, -1).T
        unit = np.sqrt((A[:, :n] ** 2).sum(0).mean())
        held = held or (r is not None and float((floor @ r)[0]) > 0)
        more = [0.1 * np.sqrt(3 * len(X)) * floor / max(float(np.abs(D[:, 1]) @ r[:n]), 1e-6)] if held else []
        if side_by_side is not None:  # besides each place by itself: how a place differs from those next to it across the limb
            each, many = A.reshape(len(X), 3, n + len(hard)), np.maximum(np.bincount(side_by_side), 1)
            mean = np.stack([np.stack([np.bincount(side_by_side, each[:, c, j]) for j in range(each.shape[2])], 1) for c in range(3)], 1) / many[:, None, None]
            beside = [1.5 * ((each - mean[side_by_side]) * u[..., None]).reshape(-1, each.shape[2])]
        rows = np.vstack([A * u.reshape(-1)[:, None], unit * wall, smooth * unit * S, 0.04 * unit * even, *more, *beside])
        aim = np.concatenate([u.reshape(-1), unit * sure * bright / PATCH, np.zeros(len(rows) - u.size - n)])
        Q = rows.T @ rows
        C = np.linalg.cholesky(Q + 1e-9 * np.trace(Q) * np.eye(k)).T  # the same question, asked in as many rows as there are lamps
        r = nnls(C, np.linalg.solve(C.T, rows.T @ aim), maxiter=5000)[0]
        q = np.log(X / np.maximum(np.tensordot(r, B, 1), 1e-6))
        for i in range(3):
            if (m := stuff == i).any():
                tint[i] += [np.average(np.clip(q[m, c] - tint[i, c], -0.4, 0.4), weights=u[m, c] ** 2) for c in range(3)]
        tint[0] -= tint[0] @ TO_Y
        off = q - tint[stuff]
        u = w / np.sqrt(1 + (off / loose) ** 2)
    return r, -off, tint


class Side(Places):
    """The same where no face is found: which part of the head a pixel shows, the page says itself."""

    def __init__(self, photo: np.ndarray, ours: np.ndarray, where: np.ndarray, cam: dict) -> None:
        from .close_ups import AREAS, areas_on, read

        self.photo = photo
        mm = 2000 * cam["metres_away"] * np.tan(np.radians(cam["fov_y_deg"]) / 2) / photo.shape[0]
        self.size = 118.0 / mm
        part = np.nan_to_num(read(areas_on(), where, how=cv2.INTER_NEAREST), nan=0).astype(int)
        of = lambda *names: np.isin(part, [AREAS.index(n) + 1 for n in names])
        clear = lambda m, r: cv2.erode(m.astype(np.uint8), np.ones((round(r / mm) | 1,) * 2, np.uint8)) > 0
        white = cv2.dilate((photo.min(2) > 246).astype(np.uint8), np.ones((round(3 / mm) | 1,) * 2, np.uint8)) > 0
        face = clear(cv2.morphologyEx(of("forehead", "cheeks", "nose", "above the lip", "chin", "jaw").astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0, 3.0)
        self.names = ("face", "neck", "ears", "shirt")
        self.areas = tuple(m & ~white for m in (face, clear(of("neck"), 3.0), clear(of("ears"), 1.0), np.zeros(part.shape, bool)))
        self.settled()


def hair_in_both(page: Page, name: str, lamp: dict, ours: np.ndarray) -> np.ndarray | None:
    """Where the portrait shows hair and the page does, too; nothing for a shaved head, or as long as nobody has read the strokes of her hair (hair_lay.py)."""
    from .hair_shine import shown

    if page.page.evaluate("n=>!!beside.book[n].bald||!beside.stage.others.hair?.long?.uniforms", name):
        return None
    try:
        hers = shown(page.who, name, ours.shape[:2])
    except (OSError, StopIteration, KeyError):
        return None
    skin = np.isfinite(page.where()[..., 0])
    page.page.evaluate("n=>{beside.book[n].bald=true}", name)
    try:
        without = page.draw(name, lamp, 0.6)[1]
    finally:
        page.page.evaluate("n=>{beside.book[n].bald=false}", name)
    lab = lambda im: cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.0).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    return hers & (np.linalg.norm(lab(ours) - lab(without), axis=2) > 8) & ~skin  # on skin only the shade of the hair goes


def measure(page: Page, name: str, lamp: dict, finder, say=print, keep: Path | None = None) -> dict:
    """The light of one portrait."""
    D, share = patches()
    page.own(None)
    photo, ours = page.draw(name, lamp, 1.2)
    try:
        at = Places(photo, ours, finder)
    except (RuntimeError, IndexError, TypeError, ValueError, AttributeError):  # from the side nobody finds a face; the camera of a sheet's head is good enough without
        at = Side(photo, ours, page.where(), page.page.evaluate("n=>beside.book[n].camera", name))
    at.wall = wall_behind(page, name, D, lamp)
    if (there := hair_in_both(page, name, lamp, ours)) is not None:
        at.with_hair(there)
    y = at.seen @ TO_Y
    told = lambda v: f"half of all places within {np.median(np.abs(v)):.1%}, nine in ten within {np.quantile(np.abs(v), 0.9):.1%}; ours over the photograph: " + ", ".join(f"{k} {1 + np.median(v[at.of == i]):.2f}" for i, k in enumerate(at.names) if (at.of == i).any())
    say(f"[light] {name}: {len(at.pick)} places. The lamp it had: {told(at.read(ours) @ TO_Y / y - 1)}")
    soft = np.stack([at.read(page.draw(name, soft_lamp(share[:, j] * PATCH, lamp))[1]) for j in range(SOFT)])
    skin = at.of < 3
    at.weight[skin] *= evenly(soft[:, skin])
    az0, el0 = lamp["key"]["az"], lamp["key"]["el"]
    where = [(az0 + a / max(np.cos(np.radians(el0)), 0.4), float(np.clip(el0 + e, -5, 80))) for a, e in AROUND]
    toward = lambda az, el: np.array([np.cos(np.radians(el)) * np.sin(np.radians(az)), np.sin(np.radians(el)), np.cos(np.radians(el)) * np.cos(np.radians(az))])
    hard = np.stack([at.read(page.draw(name, hard_lamp(az, el, WIDE[1]))[1]) for az, el in where])
    r, off, tint = shares(at, soft, hard, D)
    if r[SOFT:].sum() * HARD > 0.1:
        # Several lamps of the first round are one lamp between them. It is looked for once more round there, and how wide it is.
        for step in (9, 0):
            aim = (r[SOFT:, None] * np.array([toward(*q) for q in where])).sum(0)
            aim /= np.linalg.norm(aim)
            az, el = float(np.degrees(np.arctan2(aim[0], aim[2]))), float(np.degrees(np.arcsin(aim[1])))
            if step:
                where = [(az, el), (az - step, el), (az + step, el), (az, el - step), (az, el + step)]
                hard = np.stack([at.read(page.draw(name, hard_lamp(a, e, WIDE[1]))[1]) for a, e in where])
                r, off, tint = shares(at, soft, hard, D)
        tried = []
        for wide in WIDE:
            one = at.read(page.draw(name, hard_lamp(az, el, wide))[1])[None]
            r, off, tint = shares(at, soft, one, D)
            tried.append((float(np.mean(np.minimum(np.abs(off), 0.3) * at.weight[:, None] ** 2)), wide, r, off, tint))
        _, wide, r, off, tint = min(tried, key=lambda t: t[0])
    else:
        az, el, wide = az0, el0, WIDE[1]
        r, off, tint = shares(at, soft, hard[:1] * 0, D)
    say(f"[light] {name}: put together from the page's pictures: {told(np.exp(off @ TO_Y) - 1)}")
    room = share @ (r[:SOFT] * PATCH)
    new = {"key": {"az": round(az, 2), "el": round(el, 2), "colour": [1, 1, 1], "E": round(float(r[SOFT:].sum() * HARD), 3), "wide": wide}, "dome": coded(room[:, None]), "backdrop": lamp["backdrop"], "behind": True}
    page.own(np.exp(tint[0]))
    after = page.draw(name, new, 1.2)[1]
    page.own(None)
    got = at.read(after)
    v, t = got @ TO_Y / y - 1, np.log(np.maximum(at.seen, 1e-4) / np.maximum(got, 1e-4))
    t -= (t @ TO_Y)[:, None]
    skin = at.of < 3
    dark, bright = skin & (y < np.quantile(y[skin], 0.25)), skin & (y > np.quantile(y[skin], 0.75))
    mid = lambda m: [round(float(q), 3) for q in np.median(t[m], 0)]
    down = np.zeros(len(at.of), bool)
    down[np.flatnonzero(skin)] = np.argmax(np.stack([soft[D[:, 1] < -0.6].sum(0) @ TO_Y, soft[D[:, 1] >= -0.6].sum(0) @ TO_Y * (D[:, 1] < -0.6).sum() / (D[:, 1] >= -0.6).sum()]), 0)[skin] == 0
    say(f"[light] {name}: drawn with the new lamp: {told(v)}" + (f"; skin lit most from below {1 + np.median(v[down]):.2f}" if down.sum() > 30 else ""))
    say(f"[light] {name}: L a b off, with the lamp it had: {at.apart(ours)}")
    say(f"[light] {name}: L a b off, with the new lamp:    {at.apart(after)}")
    say(f"[light] {name}: lamp from {az:.0f} round and {el:.0f} up, E {new['key']['E']}, wide {wide}; the skin's one tint for this portrait, log red green blue {tint[0].round(3).tolist()}, taken in for the picture; after that skin in the light still wants "
        f"{mid(bright)}, in the shade {mid(dark)}" + (f", the shirt {mid(at.of == 3)}" if (at.of == 3).any() else ""))
    if keep is not None:
        keep.mkdir(parents=True, exist_ok=True)
        mark = at.photo.copy()
        there = np.zeros(mark.shape[0] * mark.shape[1], bool)
        there[at.pick] = True
        there = cv2.dilate(there.reshape(mark.shape[:2]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        mark[~there] = mark[~there] // 3
        Image.fromarray(np.hstack([photo, ours, after, mark])).save(keep / f"{name}.jpg", quality=92)
    return new | {"left_over": round(float(np.median(np.abs(v))), 3), "measured": "on the page", "skin_tint": tint[0].round(4).tolist()}


def chosen(book: dict, asked: list[str]) -> list[str]:
    """Names of portraits out of pictures' paths or names, as far as the book has a camera for them."""
    has = [k for k, v in book.items() if isinstance(v, dict) and "camera" in v and "lamp" in v]
    names = [Path(n).stem for n in asked] or has
    if missing := [n for n in names if n not in has]:
        print(f"[light] no camera for {', '.join(missing)}: left out (portrait.py finds cameras)")
    return [n for n in names if n in has]


def shared(lamps: dict[str, dict]) -> dict[str, dict]:
    """Whose is the tint that a portrait's skin wants? What all portraits of a person want in common belongs to the skin and stays noted there.
    What only one of them wants is that picture's own light, for she has one skin: it goes into its lamp and its room, never onto the wall."""
    asked = {n: np.array(q["skin_tint"]) for n, q in lamps.items() if q.get("skin_tint") is not None}
    common = np.mean(list(asked.values()), 0) if len(asked) > 2 else np.zeros(3)
    out = dict(lamps)
    for n, tint in asked.items():
        own, q = np.exp(tint - common), lamps[n]
        room = np.frombuffer(base64.b64decode(q["dome"]["half"]), np.float16).reshape(q["dome"]["height"], q["dome"]["width"], 3).astype(float)
        out[n] = q | {"key": {**q["key"], "colour": (np.array(q["key"]["colour"]) * own).round(4).tolist()}, "dome": coded(room * own), "skin_tint": common.round(4).tolist()}
    return out


def put(shelf: Path, name: str, lamp: dict) -> None:
    """One lamp into the book as it is by now: somebody else may have written to it meanwhile. Whole or not at all."""
    book = json.loads(shelf.read_text())
    book[name]["lamp"] = lamp
    fresh = shelf.with_suffix(".new")
    fresh.write_text(json.dumps(book))
    fresh.replace(shelf)


FALLS = (0.45, 0.55, 0.65, 0.75, 0.85, 0.95)  # how much of the light may be left at the feet
BANDS_ = ((0.1, 0.88), (0.3, 0.85), (0.4, 0.8), (0.45, 0.72))  # and over which part of the body it is lost, as shares of the whole person
LAMP = 0.9  # a lamp of its own has to bring what is left over down to so much of it, or the room alone it is: a hard side that a photograph does not have is seen at once


def measure_figure(page: Page, name: str, lamp: dict, finder, say=print, keep: Path | None = None) -> dict:
    """The light of a picture from head to foot, and how much of it is left at the feet. A lamp that is not there is not looked for: the hard ones stand all around."""
    D, share = patches()
    page.own(None)
    plain = {k: v for k, v in lamp.items() if k != "fall"}
    photo, ours = page.draw(name, plain, 1.2)
    at = Figure(photo, ours, finder)
    at.wall = wall_behind(page, name, D, lamp)
    y = at.seen @ TO_Y
    told = lambda v: f"half of all places within {np.median(np.abs(v)):.1%}, nine in ten within {np.quantile(np.abs(v), 0.9):.1%}; ours over the photograph: " + ", ".join(f"{k} {1 + np.median(v[at.of == i]):.2f}" for i, k in enumerate(at.names) if (at.of == i).any())
    say(f"[light] {name}: {len(at.pick)} places from head to foot. The lamp it had: {told(at.read(ours) @ TO_Y / y - 1)}")
    soft = np.stack([at.read(page.draw(name, soft_lamp(share[:, j] * PATCH, plain))[1]) for j in range(SOFT)])
    where = [(az, el) for el in (15, 45) for az in range(-150, 181, 60)]
    hard = np.stack([at.read(page.draw(name, hard_lamp(az, el, WIDE[2]))[1]) for az, el in where])

    def miss(off: np.ndarray) -> float:
        """What is left over: at each place, and between places side by side."""
        v = off @ TO_Y
        side = v - (np.bincount(at.slices, v) / np.maximum(np.bincount(at.slices), 1))[at.slices]
        return float(np.average(np.minimum(np.abs(v), 0.4) + 1.5 * np.minimum(np.abs(side), 0.4), weights=at.weight**2))

    toward = lambda az, el: np.array([np.cos(np.radians(el)) * np.sin(np.radians(az)), np.sin(np.radians(el)), np.cos(np.radians(el)) * np.cos(np.radians(az))])

    def best(hard_: np.ndarray, falls=FALLS, bands=BANDS_) -> tuple:
        rows = []
        for band in bands:
            for f in falls:
                k = at.falls(f, band)[None, :, None]
                got = shares(at, soft * k, hard_ * k, D)
                rows.append((miss(got[1]), f, band, *got))
        return min(rows, key=lambda t: t[0]), [(f, b, round(m, 4)) for m, f, b, *_ in sorted(rows, key=lambda t: t[0])[:5]]

    none = hard[:1] * 0
    room_only, tried = best(none)
    left, fall, band, r, off, tint = room_only
    az, el, one, lamp_too = 0.0, 45.0, none, best(hard, (fall,), (band,))[0]
    say(f"[light] {name}: how much light is left at the feet, where it is lost, and what the best guesses leave over: {tried}; with lamps as well {lamp_too[0]:.4f}")
    if lamp_too[0] < LAMP * left and lamp_too[3][SOFT:].sum() * HARD > 0.1:
        aim = (lamp_too[3][SOFT:, None] * np.array([toward(*q) for q in where])).sum(0)
        aim /= max(np.linalg.norm(aim), 1e-6)
        az, el = float(np.degrees(np.arctan2(aim[0], aim[2]))), float(np.clip(np.degrees(np.arcsin(aim[1])), 5, 75))
        one = at.read(page.draw(name, hard_lamp(az, el, WIDE[2]))[1])[None]
        with_it = best(one, [f for f in (fall - 0.1, fall, fall + 0.1)])[0]
        if with_it[0] < LAMP * left:
            left, fall, band, r, off, tint = with_it
    say(f"[light] {name}: put together from the page's pictures: {told(np.exp(off @ TO_Y) - 1)}")
    up, down = (float(np.abs(D[m][:, 1]) @ r[:SOFT][m]) for m in (D[:, 1] > 0, D[:, 1] < 0))
    say(f"[light] {name}: from below the horizon comes {down / max(up, 1e-6):.2f} of what comes from above it")
    new = {"key": {"az": round(az, 2), "el": round(el, 2), "colour": [1, 1, 1], "E": round(float(r[SOFT:].sum() * HARD), 3), "wide": WIDE[2]}, "dome": coded((share @ (r[:SOFT] * PATCH))[:, None]), "backdrop": lamp["backdrop"], "behind": True, "fall": round(float(fall), 3), "fall_over": list(band)}
    # The page as it is loses light over 10 to 88% of a person's height. Until it knows `fall_over`, what it makes of the light is put right here by the difference of the two.
    after = page.draw(name, new, 1.2)[1]
    apart_ = at.falls(fall, band) / at.falls(fall)
    say(f"[light] {name}: drawn with the new lamp: {told(at.read(after) @ TO_Y * apart_ / y - 1)}")
    legs = at.of == 2
    ratio = lambda v: [round(float(np.median([np.quantile(v[at.slices == s], q) / np.median(v[at.slices == s]) for s in np.unique(at.slices[legs])])), 2) for q in (0.0, 1.0)]
    say(f"[light] {name}: across a leg, the darkest and the lightest place against its middle: photograph {ratio(y)}, with the lamp it had {ratio(at.read(ours) @ TO_Y)}, with the new one {ratio(at.read(after) @ TO_Y)}")
    say(f"[light] {name}: L a b off, with the lamp it had: {at.apart(ours)}")
    say(f"[light] {name}: L a b off, with the new lamp:    {at.apart(after)}")
    say(f"[light] {name}: lamp from {az:.0f} round and {el:.0f} up, E {new['key']['E']}; the skin's one tint, log red green blue {tint[0].round(3).tolist()}")
    if keep is not None:
        keep.mkdir(parents=True, exist_ok=True)
        mark = [photo.copy(), after.copy()]
        for im, p in zip(mark, (at.at_photo, at.at_ours)):
            for x, y_ in p:
                cv2.circle(im, (int(x), int(y_)), 2, (0, 90, 255), -1)
        Image.fromarray(np.hstack([photo, ours, after, *mark])).save(keep / f"{name}.jpg", quality=92)
        np.savez(keep / f"{name}.npz", soft=soft, hard=hard, seen=at.seen, of=at.of, high=at.high, D=D, r=r, at_photo=at.at_photo, at_ours=at.at_ours)
    return new | {"left_over": round(float(np.median(np.abs(at.read(after) @ TO_Y / y - 1))), 3), "measured": "on the page", "skin_tint": tint[0].round(4).tolist()}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id")
    a.add_argument("portraits", nargs="*", help="pictures or names of portraits that the book has a camera for; without any, all of them. Each takes about a minute")
    a.add_argument("--names", help="the same, joined by commas")
    a.add_argument("--skin", help="a baked skin that is not live yet")
    a.add_argument("--book", default="targets")
    a.add_argument("--out", type=Path, help="lamps by portrait; what the file holds of others stays in it")
    a.add_argument("--apply", action="store_true", help="put the lamps into the book")
    a.add_argument("--look", type=Path, help="a folder for pictures: photograph, page before, page after, and which places counted")
    a.add_argument("--high", type=int, default=800)
    a.add_argument("--figure", action="store_true", help="these pictures show somebody from head to foot")
    o = a.parse_args()
    from .skin import _faces

    if not o.out and not o.apply:
        a.error("--out or --apply: where shall the lamps go?")
    shelf, finder = Path(f"web/public/actors/{o.id}/{o.book}.json"), _faces()[1]
    book = json.loads(shelf.read_text())
    names = chosen(book, o.names.split(",") if o.names else o.portraits)
    signal.alarm(120 + 120 * len(names))
    if o.figure:
        Page.extra = finished.WHOLE
    page = Page(o.id, o.skin, o.book, o.high, names[0])
    for name in names:
        lamp = (measure_figure if o.figure else measure)(page, name, book[name]["lamp"], finder, lambda t: print(t, flush=True), o.look)
        if o.out:
            found = json.loads(o.out.read_text()) if o.out.is_file() else {}
            o.out.write_text(json.dumps(found | {name: lamp}))
        if o.apply:
            put(shelf, name, lamp)
    said = page.close()
    if said:
        print("[light] the page complains:", said)


if __name__ == "__main__":
    main()
