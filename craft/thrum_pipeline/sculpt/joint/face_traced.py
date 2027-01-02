"""What the picture somebody was cast with shows of the face finer than a few millimetres, put where it is there: freckles, fine lines, the lids, every stroke of the brows.

    python -m thrum_pipeline.sculpt.joint.face_traced <id> [--rounds 3] [--check] [--look folder] [--only brows|skin]

Once a face has been laid onto that picture (onto_cast.py), the page drawn in the picture's own camera and light shows every place of the skin in the very pixel where the picture shows it. So nothing has
to be looked for or laid over: what a pixel of the picture has more or less of than the page's goes onto the skin that this pixel shows. It is asked again with the result until nothing is left.

    skin     between FINE and COARSE mm, as melanin and blood, in the face's own map. What is finer than a pixel of the picture comes from the large heads, as before. The freckles of a head that was drawn
             again lie somewhere else: they go out as hers come in
    hue      what is broader than COARSE, of its hue alone: how light a broad place is, is the business of light (skin_light_page.py) and of skin_meter.py. Every sheet that was drawn from that picture is
             tinted, and skin_meter.py gives the face back its colour where the picture sees it squarely. Here ears, outer cheeks, neck and shoulders are asked too, and what they say is carried on over the
             rest of the body, or she has a pale face in a pink frame
    brows    all of it, as the stain of brows.png: how much of each colour is left where a stroke lies on the skin. The hairs that stand on it are drawn as they were read, and the stain is asked for with
             them in place, so together they are as dark as the picture, and the gaps between the strokes stay gaps
    lids     all of it too, in the same stain: the colour of the lids and of the skin right round the eyes, the crease, the shade beneath. Lashes stand before them in the picture, and would be painted onto
             the skin they only hide: so what counts there is the skin one sees between them, and the page is asked without its lashes. What the open lid keeps tucked away gets the colour of the rest

Left alone: eyes and lashes (settle_face.py), hair, glints, and whatever the picture sees at a slant. Needs the page (npm run dev) and the lamp of that picture in targets.json. About 20 seconds a
round. The picture is read by the program alone; --look writes the face from its brows to its chin, beside the page. --check changes nothing and ends with 1 if page and picture are less alike than LIMIT.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import brow_skin
from . import close_ups as C
from .settle_face import known, replaced
from .skin import Table
from .skin_spots import no_hair
from .skin_tone import undone

FINE, COARSE = 0.2, 7.0  # mm: what lies between belongs to this step
GLINT = 0.18  # natural logarithm of light: more than that beyond its surroundings is shine, in the picture or on the page, and no colour
LIGHTER, DARKER = 0.35, 1.4  # the most that one place may change in a round
TURNED = 0.25, 0.6  # cosine: how squarely the picture has to see a place to be asked, and to be believed
PER_MM = 10.0  # texels to a millimetre of the brows
AROUND = 7.0  # mm round the brow's skin within which single hairs of it may still lie
EYES = 3.5, 0.5  # mm beyond the lids: no longer, and entirely, read as they are
LASH = 0.5  # mm round a place of the lids within which there is skin between the lashes
BETWEEN = 0.5, 0.9  # which share of what is seen there, from the darkest to the lightest, is that skin: what is darker is lash, and what is lighter a wet glint
DENSE = 0.25, 0.35, 0.6  # natural logarithm: as much darker than round about, over more than this many mm, is a row of lashes; with its edge of so many mm
CREASE = 0.7, 1.5  # mm from where the skin of the lid goes in under its fold, and from the open eye: there it is dark without any lashes
YELLOW = 0.12, 0.35  # natural logarithm: how much less blue beside red than the skin round it sends back what has hair on it, hardly any and plenty
SHADED = 0.10, 0.28  # natural logarithm: how much darker than the same place of a bald head the picture is where hair stands or throws its shade
LINE = 9.0, 16.0  # mm behind the hairline: as far as the scalp is read all of it, and where that ends
TEMPLE = 8.0  # mm below the middle of the brows as far as the hairline goes down beside them
SLANT = 0.05, 0.35  # cosine: the hue of a place shows at a slant as well, for hue hardly changes with the light
CLOTH = 0.35, 2.2  # of how red skin is (natural log of red over green) on the face: less is cloth, more is hair
DEEP = 0.12  # of the usual light of the face: what is darker has no hue to speak of
NEAR, WIDER = 5.0, 0.6  # mm: how far round a place one looks for its hue where the picture shows it, and how much further for every mm that it is away from there
REACH = 4.5, 6.0  # mm from the open eye: as far as lashes hang over the skin in a picture from the front
ROOTS = 0.45, 0.2  # mm from the open eye, above and below, where roots of lashes, rim and eyeball lie too close to each other to be told apart
TOP = 2.0  # how many times as light the stain can make the skin it lies on
LIGHT = np.float32([0.2126, 0.7152, 0.0722])
LIMIT = {"brows": (0.85, 0.8, 1.2), "skin": (0.75, 0.75, 1.25)}  # how alike, and how strong beside the picture, at least and at most, between half a millimetre and two
HUE = 0.05  # natural logarithm: the same for the broad hue of all the skin one sees
LIDS = 0.1  # natural logarithm: how far the lids may be off from place to place, on the mean
SHORT = "(on)=>{const m=beside.features.list.get('hair')?.part?.short?.meshes??{};for(const k of ['brow','lash'])if(m[k])m[k].visible=on}"

OWN = "(on)=>{const o=beside.stage.others.hair?.long?.own;if(o)o.mesh.material.visible=on;return !!o}"  # its shade stays


class Front(C.Close):
    extra = "&only=skin,eyes,hair&fine=1"


def soft(a: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """A mean of what lies round every place, of those alone that count."""
    k = w if a.ndim == 2 else w[..., None]
    return cv2.GaussianBlur((a * k).astype(np.float32), (0, 0), sigma) / np.maximum(cv2.GaussianBlur(w.astype(np.float32), (0, 0), sigma), 1e-3)[(...,) + (None,) * (a.ndim - 2)]


def ramp(a, lo: float, hi: float) -> np.ndarray:
    t = np.clip((np.asarray(a, np.float32) - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def filled(a: np.ndarray, w: np.ndarray, mm: float) -> np.ndarray:
    """What is known, and where nothing is, what is known nearest to it."""
    out = soft(a, w, 4.0 / mm)
    for reach in (1.3, 0.4, 0.12):
        near = ramp(cv2.GaussianBlur(w.astype(np.float32), (0, 0), reach / mm), 0.1, 0.5)[..., None]
        out = out * (1 - near) + near * soft(a, w, reach / mm)
    return out


def between(a: np.ndarray, ok: np.ndarray, on: np.ndarray, r: int) -> np.ndarray:
    """For the places `on`: the mean of those round each, no further than r pixels, whose lightness lies between the shares BETWEEN of them all."""
    dy, dx = (v[np.hypot(*np.mgrid[-r : r + 1, -r : r + 1]) <= r + 0.3] for v in np.mgrid[-r : r + 1, -r : r + 1])
    y, x = np.nonzero(on)
    i = np.clip(y[:, None] + dy, 0, on.shape[0] - 1) * on.shape[1] + np.clip(x[:, None] + dx, 0, on.shape[1] - 1)
    light = np.where(ok, a @ LIGHT, np.inf).ravel()[i]
    order = np.argsort(light, 1)
    share = (np.arange(i.shape[1]) + 0.5) / np.maximum(np.isfinite(light).sum(1), 1)[:, None]
    some = ((share > BETWEEN[0]) & (share < BETWEEN[1])).astype(np.float32)
    out = np.zeros_like(a)
    out[on] = np.einsum("nkc,nk->nc", a.reshape(-1, a.shape[-1])[np.take_along_axis(i, order, 1)], some) / np.maximum(some.sum(1), 1)[:, None]
    return out


def leaps(at: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Pixels whose neighbour to the right or below shows a place far away on the layout: between the two the skin folds, and some of it is hidden."""
    out = np.zeros(ok.shape, bool)
    for axis, one, next_ in ((0, np.s_[:-1, :], np.s_[1:, :]), (1, np.s_[:, :-1], np.s_[:, 1:])):
        d = np.linalg.norm(np.diff(np.nan_to_num(at), axis=axis), axis=-1) * (ok[one] & ok[next_])
        out[one] |= d > 5 * np.median(d[d > 0]) if (d > 0).any() else False
    return out


def laid_down(at: np.ndarray, v: np.ndarray, w: np.ndarray, box: tuple, size: tuple[int, int], finer: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """What pixels say, on a map: `box` is the corner and the width and height of it on the layout, `size` how many texels wide and high. Every pixel speaks for the skin between it and the next."""
    ok = (np.isfinite(at).all(-1) & (w > 0)).astype(np.float32)
    y, x = np.nonzero(ok)
    if not len(y):
        return np.zeros((size[1], size[0], v.shape[-1]), np.float32), np.zeros((size[1], size[0]), np.float32)
    cut = np.s_[max(0, y.min() - 2) : y.max() + 3, max(0, x.min() - 2) : x.max() + 3]
    big = lambda a: cv2.resize(a.astype(np.float32), None, fx=finer, fy=finer, interpolation=cv2.INTER_LINEAR)
    all_ = big(ok[cut]) > 0.999  # only between pixels that all know their place
    # And only on one piece of skin: between two sides of a fold lies what nobody sees.
    near, leap = np.nan_to_num(at[cut]), leaps(at[cut], ok[cut] > 0).astype(np.uint8)
    cell = [np.clip(np.floor((np.arange(n * finer) + 0.5) / finer - 0.5).astype(int), 0, n - 1) for n in leap.shape]
    torn = (leap + np.pad(leap[:, 1:], ((0, 0), (0, 1))) + np.pad(leap[1:], ((0, 1), (0, 0)))) > 0
    all_ &= ~torn[np.ix_(*cell)]
    place, v, w = big(near), big(v[cut]), big(w[cut])
    i = ((place - np.float32(box[:2])) / np.float32(box[2:]) * np.float32(size)).astype(int)
    all_ &= (i >= 0).all(-1) & (i < np.array(size)).all(-1)
    i, v, w = i[all_][:, 1] * size[0] + i[all_][:, 0], v[all_], w[all_]
    n = size[0] * size[1]
    weight = np.bincount(i, w, n).reshape(size[1], size[0]).astype(np.float32)
    out = np.stack([np.bincount(i, w * v[:, c], n) for c in range(v.shape[1])], -1).reshape(size[1], size[0], -1).astype(np.float32)
    weight, out = (cv2.GaussianBlur(a, (0, 0), 0.6) for a in (weight, out))
    return out / np.maximum(weight, 1e-6)[..., None], np.clip(weight / max(1e-6, 0.5 * float(np.median(weight[weight > 0]))), 0, 1)


def as_pigment(want: np.ndarray, melanin: np.ndarray, blood: np.ndarray, table: Table) -> tuple[np.ndarray, np.ndarray]:
    """How much more melanin and blood (natural logarithms) change skin of so much of both by `want`, natural logarithm of red, green and blue light; the nearest the two of them can come."""
    out = np.zeros((len(want), 2), np.float32)
    for a in range(0, len(want), 400_000):
        s = np.s_[a : a + 400_000]
        m, b = melanin[s], blood[s]
        step = np.zeros((len(m), 2))
        for _ in range(2):  # what skin sends back is no straight line in either
            now = np.log(table(m + step[:, 0], b + step[:, 1]))
            J = np.stack([(np.log(table(m + step[:, 0] + 0.05, b + step[:, 1])) - now) / 0.05, (np.log(table(m + step[:, 0], b + step[:, 1] + 0.05)) - now) / 0.05], -1)
            left = np.log(table(m, b)) + want[s] - now
            step += np.linalg.solve(np.einsum("nki,nkj->nij", J, J) + 1e-3 * np.eye(2), np.einsum("nki,nk->ni", J, left)[..., None])[..., 0]
        out[s] = np.clip(step, -2.0, 2.0)
    return out[:, 0], out[:, 1]


@functools.lru_cache(maxsize=1)
def zones(who: str) -> tuple[np.ndarray, np.ndarray]:
    """On the layout: 1 where the brows are and round them, as far as single hairs of them may lie, fading; never on the lids. And 1 on the lids, fading round them."""
    label = C.areas_on(2048)
    mm = 2048 * 0.62 / 2048  # of skin a texel, near enough on a face
    brow = brow_skin.on(who, 2048).astype(np.uint8)
    lid = cv2.distanceTransform((label != C.AREAS.index("eyes") + 1).astype(np.uint8), cv2.DIST_L2, 5) * mm
    brows = (ramp(cv2.distanceTransform(1 - brow, cv2.DIST_L2, 5) * mm, AROUND, AROUND - 3) * np.maximum(ramp(lid, -0.1, 1.0), brow)).astype(np.float32)
    return brows, ((1 - brows) * (1 - ramp(lid, EYES[1], EYES[0]))).astype(np.float32)


class Shot:
    """Picture and page, pixel by pixel, in natural logarithms of light, and which skin each pixel shows."""

    def __init__(self, page: C.Close, name: str, about: dict):
        self.photo, self.ours = page.draw(name, about["lamp"], 0.8)
        page.page.evaluate(SHORT, False)
        try:
            bare, self.at = page.draw(name, about["lamp"], 0.8)[1], page.where()
            scalp, self.under = bare, self.at
            if page.page.evaluate(OWN, False):
                scalp, self.under = page.draw(name, about["lamp"], 0.4)[1], page.where()
        finally:
            page.page.evaluate(SHORT, True)
            page.page.evaluate(OWN, True)
        cam, high = about["camera"], self.ours.shape[0]
        self.mm = mm = 2000 * cam["metres_away"] * np.tan(np.radians(cam["fov_y_deg"]) / 2) / high * (cam["window"][3] if "window" in cam else 1)
        b = C.body()
        n = b.paint(b.n, 1024).astype(np.float32)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        place = np.nan_to_num(self.at)
        facing, self.leans = (np.nan_to_num(C.read(n, np.nan_to_num(at))) @ np.asarray(cam["back"], np.float32) for at in (self.at, self.under))
        skin = known(self.at).astype(np.float32)
        self.open = no_hair(self.photo, skin, mm, 3.0)  # the shade of a lock, and the single strands beside it
        skin *= no_hair(self.photo, skin, mm, 1.0) * no_hair(self.ours, skin, mm, 1.0)
        self.skin, self.aslant = skin * ramp(facing, *TURNED), skin * ramp(facing, *SLANT)
        self.log = [np.log(np.maximum(undone(im).astype(np.float32), 2e-3)) for im in (self.photo, self.ours)]
        self.bare, self.scalp = (np.log(np.maximum(undone(im).astype(np.float32), 2e-3)) for im in (bare, scalp))
        self.zone, self.around = (np.nan_to_num(C.read(z, place)) * known(self.at) for z in zones(page.who))
        self.brows = np.nan_to_num(C.read(brow_skin.on(page.who, 2048).astype(np.float32), place, how=cv2.INTER_NEAREST))
        label = C.areas_on(2048)
        self.area = np.nan_to_num(C.read(label, place, how=cv2.INTER_NEAREST)).astype(int)
        self.lids = cv2.dilate((self.area == C.AREAS.index("eyes") + 1).astype(np.uint8), np.ones((3, 3)), iterations=round(0.5 / mm)) > 0

    def fine(self) -> tuple[np.ndarray, np.ndarray]:
        """What the picture has more of than the page, between FINE and COARSE, where it is the colour of skin; and where that is known."""
        # Shine is broad on a forehead and a point on a lip; either way it is lighter than what lies round it, in all colours alike.
        w = self.skin * (1 - self.zone) * (1 - self.around) * ~self.lids * (1 - self.line[1])
        for log in self.log:
            y = log @ LIGHT
            w = w * ramp(y - soft(y, w, 2.5 / self.mm), GLINT * 1.5, GLINT)
        d = self.log[0] - self.log[1]
        out = soft(d, w, FINE / 2.35 / self.mm) - soft(d, w, COARSE / 2.35 / self.mm)
        return np.clip(out, -DARKER, LIGHTER), w

    @functools.cached_property
    def line(self) -> tuple[np.ndarray, np.ndarray]:
        return self.hairline()

    def hairline(self) -> tuple[np.ndarray, np.ndarray]:
        """What the picture has more of than the bare scalp, where hair begins. No head of hair hides the skin it grows from in its first centimetre: what shines through there has to be as dark as what one sees
        in the picture, hair and its shade together, or a pink rim lies round the face and single strands stand on it like bristles."""
        ok, brows = known(self.under), np.nonzero(self.zone > 0.5)[0]
        sure = no_hair(self.photo, (ok & (self.area > 0)).astype(np.float32), self.mm, 1.0)
        face = (ok & (self.area > 0) & (sure > 0.5)).astype(np.float32)
        if not len(brows) or not face.any():
            return np.zeros_like(self.bare), np.zeros_like(self.zone)
        # Light hair over skin is no darker than skin, but yellower than the skin beside it. Short hair in the shade of the rest is as grey as the shade, but darker than that place of a bald head.
        smooth = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), 0.5 / self.mm)
        signs = (smooth(self.log[0][..., 0] - self.log[0][..., 2]), YELLOW), (smooth((self.scalp - self.log[0]) @ LIGHT), SHADED)
        hair = np.zeros_like(face)
        for _ in range(2):
            hair = np.maximum(*(ramp(v - soft(v, face * (1 - hair), 10 / self.mm), *limits) for v, limits in signs))
        seen = cv2.morphologyEx((hair > 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((round(1.5 / self.mm) | 1,) * 2, np.uint8))  # and not freckles
        n, piece = cv2.connectedComponents(seen)
        of_it = np.isin(piece, np.unique(piece[(sure < 0.5) & (seen > 0)])) & (seen > 0)
        edge = cv2.distanceTransform((~of_it).astype(np.uint8), cv2.DIST_L2, 5) * self.mm
        # How far behind the hairline: behind the open face, and not behind a bald spot among the hair.
        open_ = (cv2.distanceTransform((ok & (sure > 0.5) & ~of_it).astype(np.uint8), cv2.DIST_L2, 5) * self.mm > 1.0).astype(np.uint8)
        _, piece, size, _ = cv2.connectedComponentsWithStats(open_)
        open_ = piece == 1 + int(size[1:, 4].argmax()) if len(size) > 1 else open_ > 0
        far = np.maximum(cv2.distanceTransform((~open_).astype(np.uint8), cv2.DIST_L2, 5) * self.mm - 1.0, 0)
        # Above the brows, and beside them a little further: there too it grows out of the skin. Further down it only hangs before the temple and the cheek, and strands cover it (hair_traced.py).
        beside = np.nonzero((self.zone > 0.5).any(0))[0]
        low = brows.mean() + np.interp(np.arange(ok.shape[1]), [beside.min() - 2 / self.mm, beside.min() + 8 / self.mm, beside.max() - 8 / self.mm, beside.max() + 2 / self.mm], [TEMPLE, 0, 0, TEMPLE]) / self.mm
        above = ramp(np.arange(ok.shape[0], dtype=np.float32)[:, None] - low[None], 0.0, -8 / self.mm).astype(np.float32)
        w = ok * np.maximum(hair * ramp(edge, 1.0, 0.0), ramp(far, 0.5, 2.0)) * above * ramp(far, LINE[1], LINE[0]) * ramp(self.leans, *SLANT) * (self.area != C.AREAS.index("ears") + 1)  # hair before an ear does not grow on it
        return np.clip(soft(self.log[0] - self.scalp, w, FINE / 2.35 / self.mm), -3.0, LIGHTER), w

    def hue(self) -> tuple[np.ndarray, np.ndarray]:
        """How much redder and bluer the picture is than the page, broadly, all over the skin one sees; lips, lids and brows have been seen to."""
        y = [log @ LIGHT for log in self.log]
        w = self.aslant * self.open * (1 - self.zone) * (1 - self.around) * ~self.lids * (self.area != C.AREAS.index("lips") + 1) * (1 - self.line[1])
        for v in y:
            w = w * (v > np.median(v[self.skin > 0.5]) + np.log(DEEP))
        d = self.log[0] - self.log[1] - np.subtract(*y)[..., None]
        for v in self.log:  # cloth is grey, and a strand that nobody took for one is far redder
            red = v[..., 0] - v[..., 1]
            usual = np.median(red[self.skin > 0.5])
            w = w * (red > usual * CLOTH[0]) * (red < usual * CLOTH[1])
        return np.clip(soft(d, w, COARSE / 2.35 / self.mm), -0.35, 0.35), w

    def brow(self) -> tuple[np.ndarray, np.ndarray]:
        """What the picture has more of than the page within the brows, beside the same for the bare skin round them."""
        d = self.log[0] - self.log[1]
        bare = self.skin * (self.zone < 0.5) * ~self.lids * (cv2.dilate((self.zone > 0).astype(np.uint8), np.ones((3, 3)), iterations=round(8 / self.mm)) > 0)
        return np.clip(d - np.clip(soft(d, bare, 6 / self.mm), -0.2, 0.2), -DARKER, DARKER), self.zone

    def lid(self) -> tuple[np.ndarray, np.ndarray]:
        """What the picture has more of than the page on the lids and right round the eyes, as far as it is their skin and not the lashes before it."""
        out, mm = np.zeros_like(self.bare), self.mm
        y, x = np.nonzero(self.around > 0)
        if not len(y):
            return out, self.around
        more = round(3 / mm)
        cut = np.s_[max(0, y.min() - more) : y.max() + more, max(0, x.min() - more) : x.max() + more]
        ok, a, b = known(self.at)[cut], self.log[0][cut], self.bare[cut]
        # The open eye, and nothing smaller that has lost its place.
        eye = cv2.morphologyEx((~ok).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        off = (cv2.distanceTransform(1 - eye, cv2.DIST_L2, 5) * mm).astype(np.float32)
        above = cv2.Sobel(cv2.GaussianBlur(off, (0, 0), 0.3 / mm), cv2.CV_32F, 0, 1) < 0
        r = max(1, round(LASH / mm))
        on = ok & (self.around[cut] > 0)
        hers, ours = between(a, ok, on, r), between(b, ok, on, r)
        d = hers - ours
        y = d @ LIGHT
        free = on & (off > np.where(above, *ROOTS))
        crease = (cv2.distanceTransform(1 - leaps(self.at[cut], ok).astype(np.uint8), cv2.DIST_L2, 5) * mm < CREASE[0]) & (off > CREASE[1])
        for _ in range(2):
            dark = (y < soft(y, free.astype(np.float32), 4 / mm) - DENSE[0]).astype(np.uint8) * free
            k = lambda v: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(v / mm)) + 1,) * 2)
            free &= (cv2.dilate(cv2.morphologyEx(dark, cv2.MORPH_OPEN, k(DENSE[1])), k(DENSE[2])) == 0) | (crease & on)
        w = free * cv2.GaussianBlur(free.astype(np.float32), (0, 0), 0.25 / mm)  # without a line where the one ends
        # Finer than that the page shows nothing but skin here, for its lashes are hidden: every dark speck it has is wrong if she has none. In her picture what is much darker is a lash.
        plain = (ok & (abs((a - hers) @ LIGHT) < 0.12)).astype(np.float32)
        here = (on & (off > np.where(above, *ROOTS))).astype(np.float32)
        fine = (a - soft(a, plain, LASH / 2 / mm)) * (plain * w)[..., None] - np.minimum(b - ours, 0.15) * here[..., None]
        near = filled(d, w, mm) + fine
        free_ = ramp(off, *REACH)[..., None]  # and where no lash reaches she is read as she is
        out[cut] = np.clip(cv2.GaussianBlur((near * (1 - free_) + (a - b) * free_).astype(np.float32), (0, 0), FINE / 2.35 / mm), -DARKER, np.log(TOP))
        return out, self.around

    def alike(self) -> dict:
        """Between half a millimetre and two: how alike the two are, and how strong the page's is beside the picture's."""
        y = [log @ LIGHT for log in self.log]
        out = {}
        for name, w in (("brows", self.zone * self.brows), ("skin", self.fine()[1])):
            a, b = ((soft(v, w, 0.5 / 2.35 / self.mm) - soft(v, w, 2.0 / 2.35 / self.mm))[w > 0.9] for v in y)
            out[name] = [round(float(np.corrcoef(a, b)[0, 1]), 2), round(float(b.std() / max(a.std(), 1e-6)), 2), round(float((np.subtract(*y))[w > 0.9].mean()), 3)]
        t, w = self.hue()
        out["hue"] = round(float(np.sqrt((t[w > 0.3] ** 2).sum(-1).mean())), 3)
        d, w = self.lid()
        out["lids"] = [round(float(np.sqrt((d[w > 0.9] ** 2).mean())), 3), *np.round(d[w > 0.9].mean(0), 3).tolist()]
        return out


def everywhere(at: np.ndarray, t: np.ndarray, w: np.ndarray) -> np.ndarray:
    """What pixels say of the skin they show, for every point of the body: where the picture shows it, what is seen right there, and further away more and more the mean of all that is seen nearest to it."""
    from scipy.spatial import cKDTree

    b = C.body()
    v, sure = laid_down(at, t, w, (0, 0, 1, 1), (1024, 1024))
    rc, quad, share = b.texels(1024)
    i, much = b.skin.quads[quad].ravel(), (share * sure[rc[:, 0], rc[:, 1]][:, None])
    k = np.bincount(i, much.ravel(), len(b.x))
    at_points = np.stack([np.bincount(i, (much * v[rc[:, 0], rc[:, 1], c][:, None]).ravel(), len(b.x)) for c in range(v.shape[-1])], 1) / np.maximum(k, 1e-9)[:, None]
    on = k > 0.1 * np.median(k[k > 0])
    x = np.asarray(b.x, np.float32) * 1000
    reach = (NEAR + WIDER * cKDTree(x[on]).query(x)[0]).astype(np.float32)
    out, seen, told, weight = np.zeros((len(x), v.shape[-1]), np.float32), x[on], at_points[on].astype(np.float32), np.minimum(k[on], np.median(k[on])).astype(np.float32)
    for a in range(0, len(x), 2000):
        q = x[a : a + 2000]
        d2 = (q**2).sum(1)[:, None] + (seen**2).sum(1)[None] - 2 * q @ seen.T
        g = np.exp(-0.5 * np.maximum(d2, 0) / reach[a : a + 2000, None] ** 2) * weight
        out[a : a + 2000] = g @ told / np.maximum(g.sum(1), 1e-12)[:, None]
    return out


def put_on_hue(who: str, shot: Shot) -> None:
    from .skin_meter import N, repaint

    repaint(who, C.body().paint(everywhere(shot.at, *shot.hue()), N))


def saved(im: np.ndarray, path: Path) -> None:
    new = path.with_name(path.stem + ".new.webp")
    Image.fromarray(im).save(new, "WEBP", lossless=True, quality=60, method=2, exact=True)
    os.replace(new, path)


def put_on_skin(who: str, shot: Shot) -> None:
    maps, table, a = C.Maps(who), Table(), json.loads((C.WEB / "lab/skin" / who / "skin.json").read_text())
    left, top, wide = maps.window
    n = maps.face.shape[0]
    want, sure = laid_down(shot.at, *shot.fine(), (left, top, wide, wide), (n, n))
    on = sure > 0.02
    (ml, mh), (bl, bh) = a["melanin_log_range"], a["blood_log_range"]
    f = maps.face[on].astype(np.float64)
    more = as_pigment((want * sure[..., None])[on], ml + f[:, 0] / 255 * (mh - ml), bl + f[:, 1] / 255 * (bh - bl), table)
    grain, face = np.random.default_rng(5), maps.face.copy()
    for c, (m, span) in enumerate(zip(more, (mh - ml, bh - bl))):
        new = face[..., c].astype(np.float32)
        new[on] += m * 255 / span
        face[..., c] = np.clip(np.floor(new + grain.random(new.shape, np.float32) * on), 0, 255).astype(np.uint8)
    saved(face, maps.home / a["face"])


def through_hair(left: np.ndarray) -> np.ndarray:
    """The stain of a scalp seen through hair, natural log: brown, never gold. A place as yellow as hair is as dark as hair in the shade, for the gloss of hair is not on the skin."""
    line = np.minimum(left, 0.0)
    y = (line @ LIGHT)[..., None]
    line = y + 0.6 * (line - y)
    return line + np.minimum(0.0, -0.6 * (line[..., 0] - line[..., 2]) - line @ LIGHT)[..., None]


def put_on_brows(who: str, shot: Shot) -> None:
    home = C.WEB / "lab/eyes" / who
    about = json.loads((home / "lashes.json").read_text())
    im = (np.asarray(Image.open(home / "brows.png").convert("RGB")) / 255.0).astype(np.float32)
    was, zone = about["stain"], np.maximum(*zones(who))
    y, x = np.nonzero(zone > 0)
    n = len(zone)
    ends = [np.array([x.min(), y.min()]) / n, np.array([x.max() + 1, y.max() + 1]) / n]
    # Her hairline lies in the same stain: pigment of skin knows brown and red only, and with it the hair that shines through there came out as red as a burn.
    (c, line), lined = shot.line, bool(about.get("hairline"))
    if (line > 0.05).any():
        there = shot.under[line > 0.05]
        ends = [np.minimum(ends[0], np.percentile(there, 0.05, axis=0) - 0.002), np.maximum(ends[1], np.percentile(there, 99.95, axis=0) + 0.002)]
    if lined:
        ends = [np.minimum(ends[0], was[:2]), np.maximum(ends[1], np.add(was[:2], was[2:]))]
    box = [float(v) for v in (*ends[0], *(ends[1] - ends[0]))]
    # On the layout a width of 1 is so many millimetres of this skin.
    y, x = np.nonzero(shot.zone > 0.5)
    step = np.nanmedian(np.linalg.norm(np.diff(shot.at, axis=1)[y, np.minimum(x, shot.at.shape[1] - 2)], axis=-1))
    size = tuple(int(round(v * shot.mm / step * PER_MM)) for v in box[2:])
    u, v = np.meshgrid(box[0] + (np.arange(size[0]) + 0.5) / size[0] * box[2], box[1] + (np.arange(size[1]) + 0.5) / size[1] * box[3])
    there = [((a - was[k]) / was[k + 2] * im.shape[1 - k] - 0.5).astype(np.float32) for k, a in enumerate((u, v))]
    left = np.log(np.maximum(cv2.remap(im, *there, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(about.get("stain_top", 1.0) ** -0.5,) * 3), 0.05)) * np.float32(about.get("stain_depth", [2, 2, 2])) + np.log(about.get("stain_top", 1.0))
    place = np.dstack([u, v]).astype(np.float32)
    brow, lid = (C.read(z, place) for z in zones(who))
    left *= ((brow + lid > 0) | lined)[..., None]
    (a, hers), (b, round_) = shot.brow(), shot.lid()
    want, sure = laid_down(shot.at, a * hers[..., None] + b * round_[..., None], hers + round_, tuple(box), size)  # the two zones are shares of one whole
    left += want * sure[..., None] * (sure > 0.02)[..., None]
    want, sure_ = laid_down(shot.under, c, line, tuple(box), size)
    left += want * (sure_ * (sure_ > 0.02) * (brow + lid <= 0))[..., None]
    # Scalp in the shade of her hair would have to be made as bright as straw to look as light as the strands before it. That is their business, and it shone out at the temples as soon as she turned.
    left = np.where(((sure_ > 0.02) & (brow + lid <= 0))[..., None], through_hair(left), left)
    # Skin of the lids that is tucked away now shows when they close.
    label = C.read(C.areas_on(2048), place, how=cv2.INTER_NEAREST) == C.AREAS.index("eyes") + 1
    seen = ramp(sure, 0.1, 0.5)[..., None]
    left = np.where(label[..., None], left * seen + (1 - seen) * soft(left, seen[..., 0] * (lid > 0.5), 1.5 * PER_MM), left)
    code = 255 * np.sqrt(np.clip(np.exp(left), 0.01, TOP) / TOP)
    code += (np.random.default_rng(5).random(code.shape) - 0.5) * (np.abs(left).max(-1) > 0)[..., None]  # without steps between one value and the next
    Image.fromarray(np.clip(np.rint(code), 0, 255).astype(np.uint8)).save(home / "brows.png")
    about |= {"stain": [round(v, 6) for v in box], "stain_top": TOP, "stain_depth": [2.0, 2.0, 2.0], "picture": hashlib.sha256((home / "brows.png").read_bytes()).hexdigest()[:12]}
    about["brows"]["traced"] = about["hairline"] = True
    new = home / "lashes.json.new"
    new.write_text(json.dumps(about, separators=(",", ":")))
    os.replace(new, home / "lashes.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("who")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--only", choices=("brows", "skin"), help="brows and lids, or the rest")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--look", type=Path)
    a = ap.parse_args()
    from .eyes_make import PICTURES, locked, origin, person

    ws, tag = origin(a.who)
    who = person(a.who)
    picture = PICTURES / who / f"{who}_cast.png"
    if not locked(ws / tag) or not picture.is_file():
        raise SystemExit("[face] the face has to be laid onto the picture she was cast with first (onto_cast.py)")
    book = json.loads((C.WEB / "actors" / a.who / "targets.json").read_text())
    high, name = cv2.imread(str(picture)).shape[0], picture.stem
    lids = C.WEB / "lab/eyes" / a.who / "lids.json"
    if not a.check and a.only != "skin" and lids.is_file() and (form := json.loads(lids.read_text())).get("crease"):
        form["crease"] = 0.0  # the page's own line of the fold is as wide everywhere; hers is in the stain
        replaced(lids, json.dumps(form).encode())
    for round_ in range(1 if a.check else a.rounds + 1):
        page = Front(a.who, None, "targets", high, name)
        try:
            shot = Shot(page, name, book[name])
        finally:
            page.close()
        told = shot.alike()
        print(f"[face] {'now' if a.check or round_ == a.rounds else f'before round {round_ + 1}'}: " + "; ".join(f"{k} alike {v[0]:.2f}, {v[1]:.2f} times as strong, {100 * v[2]:+.1f} % of light to go" for k, v in told.items() if k in LIMIT)
              + f"; lids {100 * told['lids'][0]:.0f} % off from place to place; hue {100 * told['hue']:.1f} % off", flush=True)
        if a.look and round_ in (0, a.rounds):
            a.look.mkdir(parents=True, exist_ok=True)
            y, x = np.nonzero(shot.skin * (shot.area > 0) > 0.5)
            cut = np.s_[max(0, y.min()) : y.max(), max(0, x.min()) : x.max()]
            cv2.imwrite(str(a.look / f"face_{'after' if round_ else 'before'}.png"), np.hstack([shot.photo[cut], shot.ours[cut]])[..., ::-1])
        if not a.check and round_ < a.rounds:
            if a.only != "brows":
                put_on_hue(a.who, shot)
                put_on_skin(a.who, shot)
            if a.only != "skin":
                put_on_brows(a.who, shot)
    wrong = [k for k, (least, low, high_) in LIMIT.items() if told[k][0] < least or not low <= told[k][1] <= high_] + ["lids"] * (told["lids"][0] > LIDS) + ["hue"] * (told["hue"] > HUE)
    if wrong:
        print("[face] not yet as in the picture:", ", ".join(wrong))
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
