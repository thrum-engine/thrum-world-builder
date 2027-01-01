"""The brows of one person, stroke by stroke, read off the same portrait as the lids and the lashes.

A brow is two things. Some hundred strong hairs, each a stroke of its own, and beneath them many fine and paler ones that a portrait shows as a tint.
Both are read apart. Every stroke is followed from end to end and becomes one hair that stands on the sculpted skin and covers the stroke as the camera saw it.
The tint becomes a stain on the skin, for hairs that no camera tells apart should not be told apart in ours either; a few fine ones stand in it. So the edges
are as soft as in the picture, and the first hairs at the nose stand alone and upright if the person's do.
Grey brows have a third kind: hairs lighter than the skin. A dark hair may shine as bright here and there, so they count only where there are many of them.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import film
from .eyelids import Portrait, Socket, ramp, unit
from .hair_face import Short, drawn, lay, triangle_frame
from .hair_head import Head
from .lashes import LUMA, SEEN, choose, curve, darkest, lay_down, linear, look_of, opening_of, pigment, unfilm

FINE = 0.038  # mm across at the root of a fine hair. Published means over all are 0.06 to 0.08; those of the strong ones are read off the picture
USUAL = 0.080  # mm at the root: what a stroke is taken for that is lighter than the skin, where the picture cannot tell
THIN = 0.50  # how much light a hair takes on the way from its root to its tip, on average, beside what it takes where it is thickest: as short.js draws them
MORE, ONE, THINNEST, THICKEST = 1.45, 0.046, 0.016, 0.068  # a stroke is so much more hair than its middle shows; mm of a usual hair of a brow at its root, and the limits
DOWN, LIGHT = 0.30, (0.72, 0.95)  # beside each strong hair so many downy ones round the edge of the brow, and how much of what a dark hair takes they take
EVEN, ENDS, NEAR = 2.2, 1.2, 2.5  # no hair is more than so many times as thick and dark as is usual within so many mm; near both ends of a brow, where few stand, one shows at once
HEAPED = 1.5  # no place of a brow holds more than so many times as much strong hair as is usual in it
OUTSIDE, FREE = 0.22, 1.0  # less than this share of the usual crowd is outside a brow; no strong hair stands out from it by more than so many mm
SHAPE = 0.5  # so much of what the shape of a face says about its light is believed: shadows that fall on it are not in that. Read beside the finished page: 0 and 1 are both worse
GAP = 0.20, 0.50  # natural logarithm of light: a stroke less than the first darker than the bare skin is no hair, from the second on it is one
RUNS_ON = 0.05, 0.18  # a stroke is lost before its hair begins and before it ends: shares of what can be followed of it
GREY = 0.45  # light strokes are hairs without pigment, and not dark ones shining, when they are at least this much of all that the dark strokes are
MANY, SHADE = 1500, 0.25  # fine hairs in one brow at most, and the share of the tint between strokes that is no hair but shade
FAINT = 0.75  # they are thinner and take less: what they leave of the light is what the strong ones leave, raised to this
SHORTEST, LONGEST, LEAST = 1.8, 11.0, 5.0  # mm of a stroke; and of a hair
ALONG, LED = 0.40, 0.35  # mm over which the way of a stroke is read, and how far to either side along it a place of the picture is read: less, and the grain of a soft picture breaks strokes up
BEGINS, FADES, FAINT_ONE = 0.12, 0.09, 0.14  # a stroke is followed from a place as dark as the first, until it is as faint as the second, and counts if it is as dark as the third all along
HAZE = 0.45, 3.0  # a brow goes on without strokes as long as the picture is at least so dark, as a share of what is usual among them, and not further from them than so many mm
LONG = ([0, 0.15, 0.5, 0.8, 1], [7.0, 9.0, 9.0, 7.5, 6.0])  # mm, from the nose to the tail; the longest ones
SAMPLES = 14
# Hairs that are read one by one and drawn again never add up to the brow in the picture: beside her casting portrait ours had a third of the contrast from hair to hair, and bites out of its lower
# edge. So the stain holds the strokes themselves, as sharp as the picture has them, and the hairs stand on it for depth: that is what one sees of them from the side and when light moves.
OWN_STROKES = 6.0  # pixels to a millimetre from which on a picture shows strokes that are worth keeping
OWN_HUE = 0.2  # so much of its own colour a place keeps, the rest is the colour of the whole brow
STAND = 0.55, 0.08  # then so much of its thickness a strong hair keeps, and so many of the fine ones stay. A third of them hid four tenths of the strokes under an even orange veil
REACH = 0.35, 4.0  # the brow goes on past its hairs where the picture is at least so dark, as a share of what is usual in it, and not further than so many mm


# What a millimetre of dark hair and of red hair takes of red, green and blue light: doi 10.1111/j.1467-8659.2011.01976.x. All hair is a mixture of the two.
PIGMENTS = np.array([[0.419, 0.697, 1.37], [0.187, 0.40, 1.05]])
COPPER = 0.10  # and of light red hair, which is as red as it is shown
NATURAL = 0.40  # so far from what the portrait shows toward those pigments: beside three photographs of one person the page is then neither too red nor too green


def natural(sigma: np.ndarray, far: float = NATURAL) -> np.ndarray:
    """Part of the way to the mixture of real pigments that takes as much light in all and comes nearest in hue. What a portrait shows of a brow is redder than any hair, because
    the skin it lies on glows through it; before a bright wall such hairs would be pink."""
    passes = lambda a: 0.55 * np.exp(-1.7 * a)  # a hair of short.js
    want, best = passes(sigma), None
    for share in np.linspace(0, 1, 21):
        one = share * PIGMENTS[0] + (1 - share) * PIGMENTS[1]
        lo, hi = 0.0, 40.0
        for _ in range(40):
            lo, hi = (0.5 * (lo + hi), hi) if passes(0.5 * (lo + hi) * one) @ LUMA > want @ LUMA else (lo, 0.5 * (lo + hi))
        off = float((np.log((passes(lo * one) + 0.02) / (want + 0.02)) ** 2).sum())
        if best is None or off < best[0]:
            best = off, lo * one
    return best[1] ** far * np.maximum(sigma, 1e-3) ** (1 - far)


def slimming(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How thick a hair is along its way, root to tip, and how much of the light behind it a place on it takes, beside where it is thickest: as short.js draws them."""
    thin = (1 - 0.78 * s**1.6) * (0.25 + 0.75 * ramp(s / 0.2))
    return thin, 0.25 + 0.75 * thin


DRAWN = {1: 0.92, 2: 2.9, 3: 5.1, 5: 7.1, 7: 9.2, 9: 11.2}  # how wide cv2.line draws a line of this thickness, in pixels
OWN = 0.34  # so much of the light that gets into a hair comes out of it again in the hair's own colour: many over one another end in that and not in black. short.js has the same


def painted(at: np.ndarray, thick: np.ndarray, look: np.ndarray, shine: np.ndarray, shape: tuple[int, int], up: int = 4) -> np.ndarray:
    """What hairs leave of the light of the skin, drawn one over the other as the page draws them: places (hair, sample, 2) and thickness in pixels, and `look`, what one
    hair leaves of each colour where it is thickest, of which `shine` is the light of its surface."""
    left = np.ones((*shape, 3), np.float32)
    s = (np.arange(at.shape[1]) + 0.5) / at.shape[1]
    thin, takes = slimming(s)
    one = np.maximum(look - shine, 1e-3)
    own = OWN * one
    gone = 1 - (one - own) / (1 - own)
    lo = np.floor(at.min(1)).astype(int) - 3
    hi = np.ceil(at.max(1)).astype(int) + 4
    lo, hi = np.maximum(lo, 0), np.minimum(hi, np.array(shape[::-1]))
    for i in np.flatnonzero((hi - lo > 1).all(1)):
        (x0, y0), (x1, y1) = lo[i], hi[i]
        ink = np.zeros(((y1 - y0) * up, (x1 - x0) * up), np.float32)
        q = np.rint(((at[i] - lo[i] + 0.5) * up - 0.5) * 16).astype(int)
        for j in range(len(s) - 1):
            wide = thick[i] * 0.5 * (thin[j] + thin[j + 1]) * up
            line = max((n for n in DRAWN if DRAWN[n] < 1.25 * wide), default=1)
            cv2.line(ink, tuple(map(int, q[j])), tuple(map(int, q[j + 1])), float(0.5 * (takes[j] + takes[j + 1]) * min(1.0, wide / DRAWN[line])), line, shift=4)
        much = cv2.resize(ink, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)[..., None]
        left[y0:y1, x0:x1] = left[y0:y1, x0:x1] * (1 - much * gone[i]) + much * (gone[i] * own[i] + shine)
    return left


def light_by_shape(head: Head, lens: Portrait, eyes: list[Socket], log=print):
    """How much light, of each colour, skin that faces a given way sends back in this portrait. Light from all round falls on a face as smoothly as nine numbers can say
    (spherical harmonics up to the second), and forehead, cheeks and nose tell which. So the skin under a brow is known by its shape: bright on the ridge, dark toward the
    hollow beside the nose. Without that the hollow is taken for hair."""
    k, at = lens.per_mm, lens(head.x) + lens.shift
    h, w = lens.image.shape[:2]
    brows = np.asarray(head.up @ sum(head.skin.groups[f"{side}_brow_region"].astype(np.float64) for side in ("left", "right"))) > 0.5
    ok = (head.groups["skin_exterior"] > 0.99) & ((head.n * unit(lens.eye - head.x)).sum(1) > 0.35) & (at > 3).all(1) & (at < np.array([w, h]) - 4).all(1)
    ok &= (np.linalg.norm(head.x - head.x[brows].mean(0), axis=1) < 0.11) & (cKDTree(head.x[brows]).query(head.x)[0] > 0.006)
    ok &= np.min([np.linalg.norm(head.x - e.centre, axis=1) for e in eyes], 0) > 0.024
    z = min(1.0, 8 / k)
    small = cv2.GaussianBlur(linear(cv2.resize(lens.image, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)), (0, 0), 0.7 * k * z)
    seen = unfilm(small[np.clip((at[ok, 1] * z).astype(int), 0, small.shape[0] - 1), np.clip((at[ok, 0] * z).astype(int), 0, small.shape[1] - 1)])
    hue = seen / seen.sum(1, keepdims=True)
    skin = (np.abs(hue / np.median(hue, 0) - 1) < 0.16).all(1)  # lips, hair and cloth have another colour

    def ways(n: np.ndarray) -> np.ndarray:
        x, y, z = np.moveaxis(n, -1, 0)
        return np.stack([np.ones_like(x), x, y, z, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y], -1)

    A, much = ways(head.n[ok]), skin.astype(np.float64)
    hold = np.diag([0, *[0.002] * 3, *[0.02] * 5]) * len(A)
    for _ in range(12):
        fit = np.linalg.solve(A.T @ (A * much[:, None]) + hold, A.T @ (seen * much[:, None]))
        off = np.abs(A @ fit / np.maximum(seen, 0.02) - 1).max(1)
        much = skin / (1 + (off / max(1.5 * np.median(off[skin]), 0.02)) ** 2)
    log(f"[brows] light by shape, read at {int(skin.sum())} places of the face, half of them within {np.median(off[skin]) * 100:.0f}% of it")
    least = 0.05 * np.median(seen[skin], 0)
    light = lambda n: np.maximum(ways(n) @ fit, least)
    light.usual = np.median(seen[skin], 0)
    return light


class View:
    """A window of the portrait around one brow: how much hair each spot shows, and which way it runs."""

    def __init__(self, head: Head, lens: Portrait, eye: Socket, light) -> None:
        self.k = k = lens.per_mm
        self.out = 1 if eye.side == "left" else -1
        region = np.asarray(head.up @ head.skin.groups[f"{eye.side}_brow_region"].astype(np.float64)) > 0.5
        self.pts = np.flatnonzero(region)
        at = lens(head.x[self.pts]) + lens.shift
        lo, hi = np.floor(at.min(0) - 12 * k).astype(int), np.ceil(at.max(0) + 12 * k).astype(int)
        lo = np.maximum(lo, 0)
        self.origin = lo
        self.log = log = np.log(np.maximum(linear(lens.image[lo[1] : hi[1], lo[0] : hi[0]]), 2e-3))
        h, w = log.shape[:2]
        blur = lambda a, mm: cv2.GaussianBlur(a.astype(np.float32), (0, 0), mm * k)
        disc = lambda mm, s=1.0: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(round(mm * k * s)) | 1,) * 2)
        q = head.quads[region[head.quads].all(1)]
        spot = np.full(len(head.x), -1)
        spot[self.pts] = np.arange(len(self.pts))
        hull = drawn((h, w), at, spot[q], lo[0], lo[1]).astype(np.uint8)  # where the sculpt has its brow, which is within a millimetre or two of the picture's
        # Dark hair stands out in every colour alike. Light red hair is nearly as light as the skin, and only takes away the blue and some green: there it is looked for.
        beyond = cv2.distanceTransform(1 - hull, cv2.DIST_L2, 5) / k
        out_by = np.clip(np.median(log[(beyond > 2.5) & (beyond < 6)], axis=0) - np.percentile(log[hull > 0], 30, axis=0), 0, None)
        self.by = LUMA if out_by @ LUMA > 0.6 or out_by.sum() < 0.1 else out_by / out_by.sum()
        grey = log @ self.by
        # Bare skin as it would be without the brow: what lies on both sides of it, as smooth as a forehead.
        s = 0.25
        small = cv2.resize(blur(grey, 0.25), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        base = cv2.resize(cv2.GaussianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, disc(13, s)), (0, 0), 2.5 * k * s), (w, h), interpolation=cv2.INTER_LINEAR)
        self.dark = np.clip(base - cv2.GaussianBlur(grey, (0, 0), 0.4), 0, None)
        # Hair is where there are strokes, dark or light. A hollow beside the nose is dark too, but smooth.
        lines = cv2.morphologyEx(grey.astype(np.float32), cv2.MORPH_CLOSE, disc(0.55)) - cv2.morphologyEx(grey.astype(np.float32), cv2.MORPH_OPEN, disc(0.55))
        near = 1 - ramp((cv2.distanceTransform(1 - hull, cv2.DIST_L2, 5) / k - 2.0) / 3.5)
        opening, lid = opening_of(lens, eye, lo, (h, w))
        far = cv2.distanceTransform(1 - opening, cv2.DIST_L2, 5) / k
        # Lashes are strokes too, and so are laughter lines: they begin beside the outer corner of the eye, where no brow comes down to.
        higher = (lid[0, 1] - np.mgrid[:h, :w][0]) / k
        busy = blur(lines, 0.7) * ramp((far - 7.0) / 1.5) * ramp((higher - 5.5) / 4.0)
        middle = (hull > 0) & (far > 8.5)
        self.sure = near * ramp((busy / max(1e-3, np.percentile(busy[middle], 85)) - 0.14) / 0.30)
        # One brow is one patch, and what stands close by it, mostly toward the nose.
        strokes = lines * self.sure
        rough = blur(strokes, 0.8)
        many, label = cv2.connectedComponents((rough > 0.07 * np.percentile(rough[middle], 98)).astype(np.uint8))
        mass = np.bincount(label[middle], strokes[middle], many)
        mass[0] = 0
        body = (label == mass.argmax()).astype(np.uint8)
        wide = cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(14 * k) | 1, int(6 * k) | 1)))
        self.sure = self.sure * np.clip(cv2.GaussianBlur(wide.astype(np.float32), (0, 0), 0.4 * k) * 2 - 1, 0, 1)
        # Strokes side by side all run one way. The grain of a picture runs every way. But in the arch of a full brow strokes from above and from below meet, and it is as dark there as anywhere else in it.
        self.spin = self._flow(grey, blur, self.sure)
        tint = blur(self.dark, 0.6)
        much = tint / max(1e-3, np.percentile(tint[body > 0], 75))
        full = ramp((much - 0.35) / 0.25) * body
        self.sure = self.sure * np.maximum(ramp((np.linalg.norm(self.spin, axis=2) - 0.22) / 0.22), full)
        # Toward its end a brow is a brown haze: hairs so fine that the picture shows none of them singly. Whatever goes on from the strokes there and is nearly as dark belongs to it.
        # Toward the nose it does not: the hollow under the brow is as dark.
        column = np.mgrid[:h, :w][1] * self.out
        self.may = (near > 0.3) & (far > 7.5) & (higher > 5.5)
        self.haze = haze(much, body, (near > 0.3) & (far > 8.0) & (higher > 6.0) & (column > np.median(column[body > 0])), k)
        self.sure = np.maximum(self.sure, self.haze)
        self.spin = self._flow(grey, blur, self.sure)
        # Single strokes: darker than what lies on both sides of them. At the nose they stand further apart than anywhere else, so there less of them will do.
        shade = cv2.GaussianBlur(grey, (0, 0), 0.4)
        thin = blur(cv2.morphologyEx(shade.astype(np.float32), cv2.MORPH_CLOSE, disc(0.8)), 0.25) - shade
        thread = shade - blur(cv2.morphologyEx(shade.astype(np.float32), cv2.MORPH_OPEN, disc(0.8)), 0.25)
        self.thin, self.thread = thin, thread
        some = near * np.clip(cv2.GaussianBlur(wide.astype(np.float32), (0, 0), 0.4 * k) * 2 - 1, 0, 1) * ramp((busy / max(1e-3, np.percentile(busy[middle], 85)) - 0.05) / 0.20)
        # The skin beneath, in its own colour and light: what lies around the brow, led on across it, from further away where there is none close by. The pale down that some
        # have over the whole forehead lies on that skin too, and is no brow.
        deep = blur(self.dark, 0.6)
        brow = (self.sure > 0.04) & (deep > 0.22 * np.percentile(deep[middle], 95))
        around = (cv2.GaussianBlur(brow.astype(np.float32), (0, 0), 0.5 * k) < 0.05) & (near > 0) & (far > 4.5) & (self.dark < 1.1) & (thin < 0.12) & (thread < 0.16)
        shape = np.log(film.shown(light(self._facing(head, lens, (h, w))) ** SHAPE * light.usual ** (1 - SHAPE))).astype(np.float32)
        rest = log - shape  # what the shape does not explain: its own colour, and shade that something throws
        led = np.zeros((h, w, 3), np.float32) + np.median(rest[around], axis=0)
        for mm in (12.0, 6.0, 3.0):
            much = blur(around, mm)
            led = np.stack([(blur(np.where(around, rest[..., i], 0), mm) + 0.03 * led[..., i]) / (much + 0.03) for i in range(3)], 2)
        self.bare = bare = shape + led
        self.skin = np.median(unfilm(np.exp(bare[self.sure > 0.5])), axis=0)  # in amounts of light, as everything that says what a hair takes away
        self.least = float(darkest("brow", self.skin)[2])  # what the darkest hair still shows of blue light beside this skin. With it a stroke tells how thick its hair is
        # A dark hair is darker than the bare skin too, and a grey one lighter. The gaps between shining hairs are not.
        under = bare @ self.by - shade
        # How dark the grain of the bare skin gets says from where on a line is a hair: light red hair stands out little, and in a clean picture that little is enough.
        clean = around & (cv2.distanceTransform(1 - wide, cv2.DIST_L2, 5) > 1.5 * k)
        grain = float(np.percentile(thin[clean], 95)) if clean.sum() > 1000 else 0.10
        least, weakest = min(0.10, max(0.02, 1.2 * grain)), min(0.35, max(0.12, 6 * grain))
        self.grain = (round(grain, 3), round(least, 3), round(weakest, 3))
        strong = float(np.clip(np.percentile(thin[self.sure > 0.5], 98.5), weakest, 2.2))
        self.stroke = np.clip((1 - np.exp(-np.clip(thin - least, 0, None))) / (1 - np.exp(-strong)), 0, 1) * some * ramp((under - 0.16) / 0.22)
        light = float(np.clip(np.percentile(thread[self.sure > 0.5], 98.5), 0.25, 1.5))
        self.gleam = np.clip((np.exp(np.clip(thread - 0.08, 0, None)) - 1) / (np.exp(light) - 1), 0, 1) * some * ramp((-under - 0.04) / 0.16)
        self.grey = float((self.gleam * self.sure * light).sum() / (self.stroke * self.sure * strong).sum())
        if self.grey < GREY:
            self.gleam = np.zeros_like(self.stroke)
        # What is left when they are taken out: skin with the fine hairs on it.
        keep = 1 - np.clip(1.6 * np.maximum(self.stroke, self.gleam), 0, 1)
        share = np.maximum(blur(keep, 0.35), 0.02)
        between = np.stack([blur(log[..., i] * keep, 0.35) / share for i in range(3)], 2)
        tint = np.clip((bare - between) @ self.by - 0.07, 0, None)  # the skin led across is known to about this much
        deep = float(np.clip(np.percentile(tint[self.sure > 0.5], 95), 0.12, 2.0))
        close = (tint > 0.75 * deep) & (self.sure > 0.6)
        cover = 0.6 * np.clip((1 - np.exp(-tint)) / (1 - np.exp(-float(np.median(tint[close])))), 0, 1.1)
        among = np.maximum(ramp((blur(np.maximum(self.stroke, self.gleam), 0.9) - 0.02) / 0.05), self.haze)  # fine hairs stand among strong ones; a tint anywhere else is shade
        self.target = -np.log(1 - np.minimum(cover, 0.93)) * self.sure * among
        # Where light hair is, its colour says, also where no stroke stands out from the others.
        self.body = None
        if self.by is not LUMA:
            many, label = cv2.connectedComponents((self.target > 0.2 * np.percentile(self.target[middle], 90)).astype(np.uint8))
            mass = np.bincount(label[middle], self.target[middle], many)
            mass[0] = 0
            self.body = np.clip(blur(label == mass.argmax(), 0.35) * 2 - 0.4, 0, 1)
            self.target = self.target * self.body
        self.lit = float(np.exp(bare[close] @ LUMA).mean())  # how well the picture shows this brow: the one in shade tells less about colour

    def patches(self, at: np.ndarray) -> np.ndarray:
        """On which patch of hair each of these places of the window lies, counted from 1; 0 for none."""
        label = cv2.connectedComponents((self.target > 0.2 * np.percentile(self.target[self.target > 0], 90)).astype(np.uint8))[1]
        x, y = np.clip(np.rint(at).astype(int), 0, np.array(label.shape[::-1]) - 1).T
        return label[y, x]

    def ink(self) -> float:
        """Square millimetres of black hair that would take as much light as this brow does."""
        left = np.clip(unfilm(np.exp(self.log)) / unfilm(np.exp(self.bare)), 0.02, 1)
        return float(((-np.log(left) @ LUMA) * self.sure).sum() / self.k**2)

    def _facing(self, head: Head, lens: Portrait, size: tuple[int, int], soft: float = 1.2, step: float = 0.25) -> np.ndarray:
        """Which way the skin faces at each place of the window, over `soft` mm: relief finer than that is hair that the sculpt took for skin."""
        h, w = size
        z, edge = 1 / (step * self.k), 40
        at = (lens(head.x) + lens.shift - self.origin) * z + edge
        W, H = int(w * z) + 2 * edge, int(h * z) + 2 * edge
        ok = ((head.n * (lens.eye - head.x)).sum(1) > 0) & (at > 0).all(1) & (at < [W - 1, H - 1]).all(1)
        q = at[ok].astype(int)
        field = np.zeros((H, W, 4), np.float32)
        np.add.at(field, (q[:, 1], q[:, 0]), np.c_[head.n[ok], np.ones(len(q))])
        field = cv2.GaussianBlur(field, (0, 0), soft / step)
        n = unit(field[..., :3] / np.maximum(field[..., 3:], 1e-6))
        y, x = np.mgrid[:h, :w].astype(np.float32)
        return cv2.remap(n.astype(np.float32), x * np.float32(z) + edge, y * np.float32(z) + edge, cv2.INTER_LINEAR)

    @staticmethod
    def _flow(grey: np.ndarray, blur, sure: np.ndarray) -> np.ndarray:
        """The way of the strokes: lines run across the steepest change. Seen over a millimetre, as single ones cross. Longer where they agree."""
        band = blur(grey, 0.06) - blur(grey, 0.45)
        gx, gy = cv2.Sobel(band, cv2.CV_32F, 1, 0), cv2.Sobel(band, cv2.CV_32F, 0, 1)
        weight = blur(sure, 0.3) + 0.02
        J = [blur(a * weight, 0.9) for a in (gx * gx, gx * gy, gy * gy)]
        return np.stack([J[0] - J[2], 2 * J[1]], 2) / np.maximum(J[0] + J[2], 1e-9)[..., None]

    def way(self, at: np.ndarray) -> np.ndarray:
        """Which way hairs run at these places of the window, as pictures count: right and down. Away from the nose, and up rather than down."""
        c, s = (map_coordinates(self.spin[..., i], at[:, ::-1].T, order=1, mode="nearest") for i in (0, 1))
        a = 0.5 * np.arctan2(s, c) + np.pi / 2
        d = np.stack([np.cos(a), np.sin(a)], 1)
        return d * np.where((d * [self.out, -0.55]).sum(1) < 0, -1, 1)[:, None]

    def strokes(self, rng: np.random.Generator, of: np.ndarray | None = None) -> list[tuple]:
        """Every dark stroke, or light one, followed from its strongest place to both ends. For each: where the hair is rooted, the middle control point and the tip of the one
        bend that fits it best, in pixels of the window, and how dark it is, 0 to 1."""
        k = self.k
        ink = cv2.GaussianBlur((self.stroke if of is None else of).astype(np.float32), (0, 0), 0.05 * k)
        gx, gy = cv2.Sobel(ink, cv2.CV_32F, 1, 0), cv2.Sobel(ink, cv2.CV_32F, 0, 1)
        J = [cv2.GaussianBlur(a, (0, 0), ALONG * k) for a in (gx * gx, gx * gy, gy * gy)]
        turn = 0.5 * np.arctan2(2 * J[1], J[0] - J[2]) + np.pi / 2
        h, w = ink.shape
        # The grain of a picture breaks a faint stroke into dots. Along its own way it is one line again.
        y, x = np.mgrid[:h, :w].astype(np.float32)
        c, s, was = np.cos(turn).astype(np.float32), np.sin(turn).astype(np.float32), ink
        far = LED if self.by is LUMA else 0.5
        ink = np.mean([cv2.remap(was, x + np.float32(t * k) * c, y + np.float32(t * k) * s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for t in np.linspace(-far, far, 11)], 0)
        if (was > 0.1).any():
            ink = np.clip(ink * np.percentile(was[was > 0.1], 95) / np.percentile(ink[was > 0.1], 95), 0, 1)
        ink = ink.astype(np.float32)
        taken, out = np.zeros((h, w), np.uint8), []
        step, off = 0.6, np.linspace(-1.2, 1.2, 7)

        def look(x, y):
            i, j = np.asarray(x).astype(int), np.asarray(y).astype(int)
            a, b = x - i, y - j
            return (ink[j, i] * (1 - a) + ink[j, i + 1] * a) * (1 - b) + (ink[j + 1, i] * (1 - a) + ink[j + 1, i + 1] * a) * b

        def follow(x, y, d):
            path, weak, been, start = [], 0.0, 0.0, d
            while len(path) * step < LONGEST * k:
                a = turn[min(h - 1, max(0, int(round(y)))), min(w - 1, max(0, int(round(x))))]
                f = np.array([np.cos(a), np.sin(a)])
                f *= 1 if f @ d >= 0 else -1
                d = unit((0.72 * d + 0.28 * f)[None])[0] if f @ d > 0.75 else d  # where strokes cross, straight on
                x, y = x + step * d[0], y + step * d[1]
                if not (4 < x < w - 5 and 4 < y < h - 5) or d @ start < 0.45:
                    break
                across = look(x - off * d[1], y + off * d[0])
                to = 0.5 * float((across**4 * off).sum() / max((across**4).sum(), 1e-9))  # stay on its middle
                x, y = x - to * d[1], y + to * d[0]
                v = look(x, y)
                weak = weak + step if v < FADES else 0.0
                been = been + step if taken[int(round(y)), int(round(x))] else 0.0
                path.append((x, y, v))
                if weak > 0.30 * k or been > 0.8 * k:
                    path = path[: len(path) - int(max(weak, been) / step)]
                    break
            return path

        y, x = np.mgrid[:h, :w]
        beside = [map_coordinates(ink, [y + e * np.cos(turn), x - e * np.sin(turn)], order=1, mode="nearest") for e in (-1.0, 1.0)]
        crest = np.where((ink >= np.maximum(*beside)) & (ink > BEGINS), ink, 0)  # begin on the middle of a stroke, the strongest first
        crest[:5], crest[-6:], crest[:, :5], crest[:, -6:] = 0, 0, 0, 0
        for j in np.argsort(-crest, axis=None)[: int((crest > 0).sum())]:
            y, x = divmod(int(j), w)
            if taken[y, x]:
                continue
            a = turn[y, x]
            d = np.array([np.cos(a), np.sin(a)])
            path = np.array(follow(x, y, -d)[::-1] + [(x, y, ink[y, x])] + follow(x, y, d))
            cv2.polylines(taken, [np.rint(path[:, :2] * 16).astype(np.int32)], False, 1, max(1, int(round(0.075 * k))), shift=4)
            taken[y, x] = 1
            long = np.linalg.norm(path[-1, :2] - path[0, :2]) / k
            if long < SHORTEST or path[:, 2].mean() < FAINT_ONE:
                continue
            if long > LONGEST:  # two hairs end to end look like one
                path = path[: int(len(path) * LONGEST / long)] if rng.random() < 0.5 else path[-int(len(path) * LONGEST / long) :]
            path = path[:: 1 if (path[-1, :2] - path[0, :2]) @ self.way(path[len(path) // 2 : len(path) // 2 + 1, :2])[0] > 0 else -1]
            p = path[:, :2]
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            t = (t / t[-1])[:, None]
            b = 2 * t * (1 - t)
            middle = (b * (p - (1 - t) ** 2 * p[0] - t**2 * p[-1])).sum(0) / (b * b).sum()
            out.append((p[0], middle, p[-1], float(path[:, 2].mean())))
        return out

    def widths(self, lines: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
        """How thick the hair of each stroke is, in mm, and what it leaves of the light of what lies beneath it. A stroke is blurred, but the light it takes away is not
        lost by that: summed across the stroke it is the thickness of the hair times what the hair takes of each colour, and of blue it takes nearly all."""
        light, s, off = unfilm(np.exp(self.log)), np.linspace(0.12, 0.88, 24)[:, None], np.linspace(-0.25, 0.25, 41)
        look = lambda f, at: np.stack([map_coordinates(f[..., c], [at[..., 1].ravel(), at[..., 0].ravel()], order=1, mode="nearest").reshape(at.shape[:-1]) for c in range(3)], -1)
        taken = []
        for r, m, e, _ in lines:
            q = (1 - s) ** 2 * r + 2 * s * (1 - s) * m + s * s * e
            d = unit(np.gradient(q, axis=0))
            across = look(light, q[:, None] + np.stack([-d[:, 1], d[:, 0]], 1)[:, None] * off[None, :, None] * self.k).mean(0)
            t = np.linspace(0, 1, len(off))[:, None]
            base = across[:4].mean(0) * (1 - t) + across[-4:].mean(0) * t
            taken.append((1 - across / base).sum(0) * (off[1] - off[0]))
        taken = np.array(taken)
        if taken.mean() < 0:  # lighter than the skin: how thick such a hair is does not show
            full = np.percentile(-taken @ LUMA, 80)
            return USUAL * np.clip(np.sqrt(np.clip(-taken @ LUMA / full, 0.2, 1.4)), 0.65, 1.15) / MORE, np.median(1 - taken / USUAL, axis=0)
        thick = taken.max(1) / (1 - self.least)
        usual = np.median(thick)
        clear = thick > usual
        colour = np.median((1 - taken / thick[:, None])[clear], axis=0)
        return np.clip(thick, 0.15 * usual, 3 * usual) / THIN, np.clip(colour, 0.02, None)


def haze(much: np.ndarray, strokes: np.ndarray, may: np.ndarray, k: float) -> np.ndarray:
    """Where a brow goes on without strokes, 0 to 1. much: how dark the picture is, as a share of what is usual among the strokes; may: where a brow can be; k: pixels to a millimetre."""
    beside = cv2.distanceTransform(1 - (strokes > 0).astype(np.uint8), cv2.DIST_L2, 5) < HAZE[1] * k
    on = ((much > HAZE[0]) & may & beside | (strokes > 0)).astype(np.uint8)
    label = cv2.connectedComponents(on)[1]
    whole = np.isin(label, np.unique(label[strokes > 0])) & (on > 0) & may & (much > HAZE[0])
    many, label = cv2.connectedComponents(whole.astype(np.uint8))
    if many > 1:  # a lash or two may hang together with the strokes
        whole = label == 1 + np.bincount(label[label > 0])[1:].argmax()
    return np.clip(2 * cv2.GaussianBlur(whole.astype(np.float32), (0, 0), 0.3 * k) - 0.5, 0, 1)


def extent(own: np.ndarray, here: np.ndarray, may: np.ndarray, k: float) -> np.ndarray:
    """Where the brow lies in the picture, 0 to 1. own: how much light is left of what bare skin would send; here: where hairs were found; may: where a brow can be; k: pixels to a millimetre."""
    dark = cv2.GaussianBlur(1 - own.astype(np.float32), (0, 0), 0.5 * k)
    beside = cv2.distanceTransform((here < 0.5).astype(np.uint8), cv2.DIST_L2, 5) < REACH[1] * k
    on = ((dark > REACH[0] * np.median(dark[here > 0.9])) & may & beside | (here > 0.5)).astype(np.uint8)
    label = cv2.connectedComponents(on)[1]
    on = np.isin(label, np.unique(label[here > 0.9])) & (on > 0)
    on = cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2.5 * k) | 1,) * 2))
    # It fades as the picture fades, out to the tips of single hairs. Cut off at one line it looked stamped on.
    round_ = np.clip(cv2.GaussianBlur(cv2.dilate(on, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(8 * k) | 1,) * 2)).astype(np.float32), (0, 0), 1.2 * k) * 2 - 1, 0, 1) * may
    fine = np.maximum(dark, cv2.GaussianBlur(1 - own.astype(np.float32), (0, 0), 0.12 * k)) / max(1e-3, float(np.median(dark[here > 0.9])))
    much = np.clip((fine - 0.06) / 0.16, 0, 1) * round_
    # What hangs on nothing is grain of the picture, or a freckle beside the brow.
    label = cv2.connectedComponents((much > 0.15).astype(np.uint8))[1]
    return much * np.isin(label, np.unique(label[(on > 0) & (label > 0)]))


def in_line(at: np.ndarray, much: np.ndarray, near: float = 2.6, patch: np.ndarray | None = None) -> np.ndarray:
    """Which hairs belong to the brow: those that hang together, and lone ones in line with them just beyond either end. Wrinkles and moles do neither. Places in mm.
    `patch`: on which patch of hair in the picture each lies, 0 for none. Where a soft picture shows few single hairs there are gaps between them, and one patch is one brow all the same."""
    pairs = cKDTree(at).query_pairs(near, output_type="ndarray")
    if patch is not None:
        on = np.flatnonzero(patch > 0)
        on = on[np.argsort(patch[on], kind="stable")]
        pairs = np.r_[pairs, np.c_[on[:-1], on[1:]][patch[on[:-1]] == patch[on[1:]]]]
    many, part = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), (len(at), len(at))), directed=False)
    main = part == np.bincount(part, much, many).argmax()
    x, y = at.T
    middle = np.polynomial.Polynomial.fit(x[main], y[main], 2, w=np.sqrt(much[main]))
    lo, hi = np.percentile(x[main], [1, 99])
    held = np.clip(x, lo, hi)
    off = np.abs(y - middle(held) - 0.6 * middle.deriv()(held) * (x - held))
    # A brow is about as wide as it is close by. What hangs on to it by a thread and lies far below it is a crease of the lid.
    wide = np.array([np.percentile(off[main & (np.abs(x - at) < 6)], 80) if (main & (np.abs(x - at) < 6)).any() else 3.0 for at in held])
    return (main | (np.abs(x - held) > 0) & (np.abs(x - held) < 4.0)) & (off < np.clip(1.9 * wide, 2.5, 6.0))


def evened(at: np.ndarray, much: np.ndarray, limit: np.ndarray, near: float = NEAR, few: int = 6) -> np.ndarray:
    """How much of each hair to keep so that none stands out from those around it: `much` it takes, at these places in mm, against `limit` times the median of its neighbours."""
    d, i = cKDTree(at).query(at, min(len(at), 25))
    d, i = d[:, 1:], i[:, 1:]
    use = (d < near) | (np.arange(d.shape[1]) < few)
    usual = np.nanmedian(np.where(use, much[i], np.nan), axis=1)
    return np.minimum(1, limit * usual / np.maximum(much, 1e-9))


def crossing(path: np.ndarray, sure: np.ndarray, least: float = 12.0) -> np.ndarray:
    """Which hairs to leave out so that no two cross at more than `least` degrees; the surer one stays. Each path is a row of places in a picture."""
    gone = np.zeros(len(path), bool)
    a, b = path[:, :-1], path[:, 1:]
    run = unit(path[:, -1] - path[:, 0])
    for i in np.argsort(-sure):
        if gone[i]:
            continue
        d1, d2 = (b - a)[i][:, None], (b - a)  # each piece of this one against each piece of all others
        w = a[:, None] - a[i][None, :, None]
        det = d1[None, ..., 0] * d2[:, None, :, 1] - d1[None, ..., 1] * d2[:, None, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (w[..., 0] * d2[:, None, :, 1] - w[..., 1] * d2[:, None, :, 0]) / det
            v = (w[..., 0] * d1[None, ..., 1] - w[..., 1] * d1[None, ..., 0]) / det
        meets = ((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)).any((1, 2)) & (np.abs(run @ run[i]) < np.cos(np.radians(least)))
        gone |= meets & (sure < sure[i])
    return gone


def grow_brow(head: Head, lens: Portrait, eye: Socket, view: View, much: float, rng: np.random.Generator, log=print) -> dict:
    """`much`: how much more hair than the picture seems to show."""
    k, out = view.k, view.out
    middle = head.x[view.pts].mean(0)
    patch = head.patch((np.linalg.norm(head.x - middle, axis=1) < 0.05) & (head.groups["skin_exterior"] > 0.99))
    place = lambda p: lens(p) + lens.shift - view.origin - 0.5
    at_all = place(head.x)
    # Where along the brow: by the picture, from the first to the last percent of its hair.
    column = np.cumsum((view.target + view.stroke + view.gleam).sum(0))
    ends = np.interp([0.01, 0.99], column / column[-1], np.arange(len(column)))
    s = (np.arange(SAMPLES) + 0.5) / SAMPLES

    def pool(of: np.ndarray, to_a_mm2: float, least: float, near: float, scatter: float) -> dict:
        """Hairs that could grow where the picture `of` shows something within `near` mm, lying along the flow but for `scatter` degrees."""
        inside = ((at_all >= 0) & (at_all < np.array(of.shape[::-1]) - 1)).all(1)
        reach = cv2.GaussianBlur((of > least).astype(np.float32), (0, 0), near * k)
        density = np.zeros(len(head.x))
        density[inside] = np.where(cv2.GaussianBlur(reach, (0, 0), 1.0 * k)[at_all[inside, 1].astype(int), at_all[inside, 0].astype(int)] > 0.04, to_a_mm2 * 1e6, 0)
        t, b = patch.scatter(density, rng, 0.2)
        root, n = patch.at(t, b)
        at = place(root)
        here = map_coordinates(reach, [at[:, 1], at[:, 0]], order=1) > 0.06
        t, b, root, n, at = (a[here] for a in (t, b, root, n, at))
        along = np.clip((at[:, 0] - ends[0]) / (ends[1] - ends[0]), 0, 1)
        along = along if out > 0 else 1 - along
        flow = view.way(at)
        e1 = unit(np.cross([0.0, 1, 0], n))
        e2, step = np.cross(n, e1), 5e-4
        M = np.linalg.inv(np.stack([(place(root + step * e) - at) / step for e in (e1, e2)], 2))
        long = np.interp(along, *LONG) * rng.uniform(0.45, 1.12, len(at)) * 1e-3
        # A hair bends with the flow: half of what the flow turns until its tip.
        ahead = view.way(at + flow * (long * 1e3 * k * 0.8)[:, None])
        bend = np.arctan2(flow[:, 0] * ahead[:, 1] - flow[:, 1] * ahead[:, 0], (flow * ahead).sum(1))
        side = -0.42 * np.sin(np.clip(bend, -0.6, 0.6)) + 0.05 * rng.normal(size=len(at))  # the skin's second axis runs up, a picture's down
        rise = np.radians(np.interp(along, [0, 0.3, 1], [26, 17, 12]) * np.exp(0.3 * rng.normal(size=len(at))))
        return dict(corner=patch.tris[t], bary=b, root=root, n=n, along=along, flow=flow, e1=e1, e2=e2, M=M, long=long, side=side, rise=rise, clear=rng.uniform(0.10, 0.55, len(at)) * 1e-3,
                    turn=np.radians(scatter) * rng.normal(size=len(at)))

    def grown(c: dict, s: np.ndarray) -> tuple:
        """Middle and tip of each hair, and how it runs through the picture: places and the way from each to the next."""
        cos, sin = np.cos(c["turn"]), np.sin(c["turn"])
        flow = np.stack([c["flow"][:, 0] * cos - c["flow"][:, 1] * sin, c["flow"][:, 0] * sin + c["flow"][:, 1] * cos], 1)
        a = np.einsum("nij,nj->ni", c["M"], flow)
        mid, tip = lay(head, patch, c["root"], c["n"], unit(a[:, :1] * c["e1"] + a[:, 1:] * c["e2"]), c["long"], c["rise"], c["clear"], c["side"])
        q = curve(c["root"], mid, tip, s)
        at = place(q.reshape(-1, 3)).reshape(*q.shape[:2], 2)
        gap = np.linalg.norm(np.diff(at, axis=1, prepend=at[:, :1]), axis=2)
        gap[:, 0] = gap[:, 1]
        return mid, tip, at, gap

    def keep(c: dict, pick: np.ndarray, thick: np.ndarray, mid: np.ndarray, tip: np.ndarray) -> dict:
        return dict(corner=c["corner"][pick], bary=c["bary"][pick], root=c["root"][pick], mid=mid[pick], tip=tip[pick], long=c["long"][pick], along=c["along"][pick], thick=thick[pick])

    # ---- the strokes
    every = pool(np.maximum(view.stroke, view.gleam), 30, 0.2, 0.25, 0)  # the skin round about, as places in the picture and on the sculpt
    seen = cKDTree(place(every["root"]))

    def skin_at(q: np.ndarray) -> tuple:
        """The skin that the camera sees at these places of the picture."""
        i = seen.query(q)[1]
        a = np.einsum("nij,nj->ni", every["M"][i], q - seen.data[i])
        t, b, _ = patch.nearest(every["root"][i] + a[:, :1] * every["e1"][i] + a[:, 1:] * every["e2"][i])
        return t, b, *patch.at(t, b)

    dark = view.strokes(rng)
    pale = view.strokes(rng, view.gleam) if view.gleam.any() else []
    thick, view.ratio = view.widths(dark)
    if pale:
        more, view.pale = view.widths(pale)
        thick = np.r_[thick, more]
    thick = thick * much
    grey = np.arange(len(dark) + len(pale)) >= len(dark)
    r, m, e, ink = (np.array(a) for a in zip(*dark, *pale))
    a, z = -RUNS_ON[0], 1 + RUNS_ON[1]
    spot = lambda u, v: (1 - u) * (1 - v) * r + (u * (1 - v) + v * (1 - u)) * m + u * v * e  # the same bend from one place on it to another: its ends, and the point between that shapes it
    r, m, e = spot(a, a), spot(a, z), spot(z, z)
    # Between two light hairs the bare skin looks like a dark one. A hair is darker than the skin.
    way = np.linspace(0.1, 0.9, 12)[:, None, None]
    way = (1 - way) ** 2 * r + 2 * way * (1 - way) * m + way**2 * e
    under = np.median(map_coordinates(view.bare @ view.by - cv2.GaussianBlur(view.log @ view.by, (0, 0), 0.6), [way[..., 1], way[..., 0]], order=1), axis=0)
    thick = np.where(grey, thick, thick * ramp((under - GAP[0]) / (GAP[1] - GAP[0])))
    # Where strokes cross, one breaks into pieces. No hair of a brow is shorter than about five millimetres, so a short piece goes on the way it was going.
    whole = np.linalg.norm(e - r, axis=1) / k
    on = np.maximum(np.minimum(LEAST, 2.2 * whole) - whole, 0)[:, None]
    m, e = r + (m - r) * (1 + 0.5 * on / whole[:, None]), e + unit(e - m) * on * k
    t, b, root, n = skin_at(r)
    (_, _, tip, n_tip), (_, _, mid, n_mid) = skin_at(e), skin_at(m)
    long = np.linalg.norm(tip - root, axis=1)
    along = np.clip((r[:, 0] - ends[0]) / (ends[1] - ends[0]), 0, 1)
    along = along if out > 0 else 1 - along
    # They stand off the skin a little, more toward the nose, and are slid over it until each covers its own stroke again.
    lift = lambda deg, spread: np.sin(np.radians(deg * np.exp(spread * rng.normal(size=len(r)))))
    tip = tip + n_tip * rng.uniform(0.10, 0.55, len(r))[:, None] * 1e-3
    mid = mid + n_mid * (0.5 * long * lift(np.interp(along, [0, 0.3, 1], [24, 15, 11]), 0.3))[:, None]
    for _ in range(3):
        for p, want in ((mid, m), (tip, e)):
            i = seen.query(want)[1]
            a = np.einsum("nij,nj->ni", every["M"][i], want - place(p))
            p += a[:, :1] * every["e1"][i] + a[:, 1:] * every["e2"][i]
    q = curve(root, mid, tip, s)
    at = place(q.reshape(-1, 3)).reshape(*q.shape[:2], 2)
    gap = np.linalg.norm(np.diff(at, axis=1, prepend=at[:, :1]), axis=2)
    gap[:, 0] = gap[:, 1]
    mass = thick[:, None] * k * (1 - 0.78 * s**1.6) * gap
    hair = grey | (under > GAP[0] + 0.3 * (GAP[1] - GAP[0]))
    if view.body is None:
        pick = in_line(at.mean(1) / k, mass.sum(1), patch=view.patches(at.mean(1))) & hair
    else:
        pick = (map_coordinates(view.body, at.mean(1)[:, ::-1].T, order=1) > 0.5) & hair
    strong = {a: v[pick] for a, v in dict(corner=patch.tris[t], bary=b, root=root, mid=mid, tip=tip, long=long, along=along, thick=thick, grey=grey).items()}
    # Two strokes end to end look like one. No hair of a brow is much longer than its neighbours.
    order = np.argsort(strong["along"])
    usual = np.empty(len(order))
    usual[order] = [np.median(strong["long"][order[max(0, i - 15) : i + 16]]) for i in range(len(order))]
    u = np.minimum(1, 1.2 * usual / strong["long"])[:, None]
    a, c_, z = strong["root"], strong["mid"], strong["tip"]
    strong["mid"], strong["tip"], strong["long"] = a + u * (c_ - a), (1 - u) ** 2 * a + 2 * u * (1 - u) * c_ + u**2 * z, strong["long"] * u[:, 0]
    # A stroke is a few hairs that lie close together. Alone outside the others stands only one, and a thin one.
    field = cv2.GaussianBlur(np.bincount((cells := lay_down(at[pick], mass[pick], view.target.shape))[0].ravel(), cells[1].ravel(), view.target.size).reshape(view.target.shape), (0, 0), 1.3 * k)
    if view.body is not None:  # few strokes say little about where the brow is thick
        field = cv2.GaussianBlur(view.target.astype(np.float64), (0, 0), 1.0 * k)
    crowd = map_coordinates(field, at[pick].mean(1)[:, ::-1].T, order=1)
    usual_crowd = float(np.median(crowd))
    lone = ramp((crowd / usual_crowd - 0.25) / 0.5)
    # The skin above a brow has lines of its own, between the pale hairs of its down and along the fold of the lid. Single dark hairs apart from the rest stand only toward the nose.
    # A dark line between light ones of the down, over skin that is hardly darker than the rest, is a gap and no hair.
    w = np.linspace(0.15, 0.85, 10)[:, None, None]
    q = ((1 - w) ** 2 * r + 2 * w * (1 - w) * m + w**2 * e)[:, pick]
    side = unit(np.gradient(q, axis=0)) @ np.array([[0, 1], [-1, 0.0]])
    read = lambda f, off: map_coordinates(f, np.moveaxis((q + off * k * side)[..., ::-1], 2, 0), order=1, mode="nearest").mean(0)
    beside = np.max([read(view.thread, o * z) for o in (0.2, 0.3, 0.4) for z in (-1, 1)], axis=0)
    tint = map_coordinates(cv2.GaussianBlur(((view.bare - view.log) @ view.by).astype(np.float32), (0, 0), 0.5 * k), np.moveaxis(q[..., ::-1], 2, 0), order=1, mode="nearest").mean(0)
    between = (beside > read(view.thin, 0)) & (tint < 0.3) & (strong["along"] < 0.85)
    stay = (lone > 0.35) & ~between | (strong["along"] < 0.10)
    apart = int((~stay).sum())
    pick[np.flatnonzero(pick)[~stay]] = False
    strong, lone = {a: v[stay] for a, v in strong.items()}, lone[stay]
    # One that leaves the brow ends soon after: long wires over a clean edge are what one sees first. In life the edge fades out in down.
    path = curve(strong["root"], strong["mid"], strong["tip"], s)
    held = map_coordinates(field, np.moveaxis(place(path.reshape(-1, 3)).reshape(*path.shape[:2], 2)[..., ::-1], 2, 0), order=1) > OUTSIDE * usual_crowd
    last = np.where(held.any(1), s[len(s) - 1 - held[:, ::-1].argmax(1)], 0.0)
    u = np.clip(last + np.where(held.any(1), FREE, 3.0) * 1e-3 / strong["long"], 0.25, 1)[:, None]
    a, c_, z = strong["root"], strong["mid"], strong["tip"]
    strong["mid"], strong["tip"], strong["long"] = a + u * (c_ - a), (1 - u) ** 2 * a + 2 * u * (1 - u) * c_ + u**2 * z, strong["long"] * u[:, 0]
    # A stroke that is longer on the skin than any hair of a brow is two or three, one after the other: at the tail the portrait looks along them.
    parts = np.clip(np.ceil(strong["long"] / (1.2e-3 * np.interp(strong["along"], *LONG))), 1, 3).astype(int)
    who, each = np.repeat(np.arange(len(parts)), parts), np.concatenate([np.arange(q) for q in parts])
    span = np.where(parts[who] == 1, 1, 1.24 / parts[who])
    u = each * (1 - span) / np.maximum(parts[who] - 1, 1)
    v = u + span
    a, c_, z = (strong[q][who] for q in ("root", "mid", "tip"))
    spot3 = lambda u, v: ((1 - u) * (1 - v))[:, None] * a + (u * (1 - v) + v * (1 - u))[:, None] * c_ + (u * v)[:, None] * z
    strong, lone = {q: w[who].copy() for q, w in strong.items()} | {"root": spot3(u, u), "mid": spot3(u, v), "tip": spot3(v, v), "long": strong["long"][who] * span}, lone[who]
    t2, b2, _ = patch.nearest(strong["root"][each > 0])
    strong["corner"][each > 0], strong["bary"][each > 0], strong["root"][each > 0] = patch.tris[t2], b2, patch.at(t2, b2)[0]
    # What a stroke takes of the light is shared out among its hairs. A faint one is one thin hair, and one with less pigment.
    whole = MORE * strong["thick"] * (0.45 + 0.55 * lone)
    # Where few hairs stand, at both ends, one that is thicker or darker than the rest or lies across them is seen before all others.
    mm = 1e3 * np.linalg.norm(np.ptp(head.x[view.pts], axis=0))  # about the way along the brow
    inner, outer = strong["along"] * mm < 8, (1 - strong["along"]) * mm < 10
    path = place(curve(strong["root"], strong["mid"], strong["tip"], np.linspace(0, 1, 9)).reshape(-1, 3)).reshape(len(whole), -1, 2)
    first = np.flatnonzero(inner)
    way = unit(path[:, -1] - path[:, 0])
    usual_way = unit(np.stack([(way * np.exp(-0.5 * (np.linalg.norm(path[:, 4] - p[4], axis=1) / (2.5 * k)) ** 2)[:, None]).sum(0) for p in path]))
    stay = np.ones(len(whole), bool)
    stay[first] = ~crossing(path[first], (way * usual_way).sum(1)[first])
    strong, lone, whole, inner, outer, path = {a: v[stay] for a, v in strong.items()}, lone[stay], whole[stay], inner[stay], outer[stay], path[stay]
    whole = whole * evened(path[:, 4] / k, whole, np.where(inner | outer, ENDS, EVEN))
    # Skin that the portrait sees at a slant is wider than it looks there, and so is what lies on it: a stroke at the tail is several hairs side by side, not one on the other.
    t2, b2, _ = patch.nearest(strong["root"])
    slant = 1 / np.clip((patch.at(t2, b2)[1] * unit(lens.eye - strong["root"])).sum(1), 0.33, 1)
    # The same slant heaps strokes on one another in the picture, and then a spot of skin would hold more hair than any other of this brow.
    spots_ = curve(strong["root"], strong["mid"], strong["tip"], np.linspace(0.1, 0.9, 7))
    near_ = cKDTree(spots_.reshape(-1, 3)).query_ball_point(spots_.reshape(-1, 3), 1.2e-3)
    each = np.repeat(whole * strong["long"], 7)
    full = np.array([each[i].sum() for i in near_]).reshape(len(whole), 7).mean(1)
    whole = whole * np.minimum(1, HEAPED * np.median(full) / full)
    many = np.clip(np.rint(whole / ONE * slant * rng.uniform(0.8, 1.2, len(whole))), 1, 1 + 3 * lone * slant).astype(int)
    lead = whole / many * (1 + 0.35 * (1 - 1 / many))  # one of them stays the stroke that one sees, and the others lie round about it
    strong["thick"] = np.clip(lead, THINNEST, THICKEST)
    strong["deep"] = np.clip(lead / strong["thick"] * rng.uniform(0.80, 1.10, len(whole)), LIGHT[0], 1)
    two = np.repeat(np.arange(len(many)), many - 1)
    if len(two):
        q = {a: v[two].copy() for a, v in strong.items()}
        way = unit(q["tip"] - q["root"])
        t2, b2, _ = patch.nearest(q["root"])
        aside = unit(np.cross(patch.at(t2, b2)[1], way))
        wide = slant[two][:, None] ** 1.5
        shift = lambda much, along_: 1e-3 * (much * rng.normal(size=len(two))[:, None] * aside + along_ * rng.normal(size=len(two))[:, None] * way)
        beside = 1e-3 * 0.09 * wide * rng.normal(size=len(two))[:, None] * aside  # the whole hair; what follows is how it differs from its stroke
        q["root"], q["mid"], q["tip"] = q["root"] + beside + shift(0.05, 0.6), q["mid"] + beside + shift(0.05, 0.3), q["tip"] + beside + shift(0.20, 0.8)
        t2, b2, _ = patch.nearest(q["root"])
        q["corner"], q["bary"], q["root"] = patch.tris[t2], b2, patch.at(t2, b2)[0]
        q["thick"] = np.clip(((whole - lead) / np.maximum(many - 1, 1))[two] * rng.uniform(0.75, 1.2, len(two)), THINNEST, THICKEST)
        q["deep"] = np.clip(q["deep"] * rng.uniform(0.75, 1.10, len(two)), LIGHT[0], 1)
        strong = {a: np.concatenate([strong[a], q[a]]) for a in strong}
    drawn_ = lambda pick, at, mass: np.bincount((cells := lay_down(at[pick], mass[pick], view.target.shape))[0].ravel(), cells[1].ravel(), view.target.size).reshape(view.target.shape)
    soft = lambda f, mm: cv2.GaussianBlur(f.astype(np.float64), (0, 0), mm * k)
    both = view.stroke + view.gleam
    miss = float(np.abs(soft(drawn_(pick, at, mass), 0.10) - soft(both, 0.10)).sum() / both.sum())

    # ---- the fine hairs beneath them
    # Only round about the hairs that were kept: a tint anywhere else is shade, or a freckle.
    here = cv2.morphologyEx(soft(drawn_(pick, at, mass), 1.1), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(6 * k) | 1,) * 2))  # a brow has no holes
    # Light hair stands out little, and few of its strokes are found one by one: then the few already say where the brow is.
    usual = float(np.median(map_coordinates(here, at[pick].mean(1)[:, ::-1].T, order=1)))
    few = np.clip(usual / 0.2, 0.2, 1)
    here = np.maximum(ramp((here / few - 0.02) / 0.16), view.haze) if view.body is None else view.body.astype(np.float64)
    # What the strong hairs do not explain is the skin between them: fine hairs that no camera tells apart, and shade. So the strong ones are drawn as the page draws them, and
    # over half a millimetre picture and drawing must send back the same light.
    def spots(q: dict) -> np.ndarray:
        path = curve(q["root"], q["mid"], q["tip"], s)
        return place(path.reshape(-1, 3)).reshape(*path.shape[:2], 2)

    tinted = lambda deep, look: 1 - np.asarray(deep)[:, None] * (1 - look)
    even = lambda f: np.stack([soft(f[..., i], 0.45) for i in range(3)], 2)
    hers = even(np.clip(unfilm(np.exp(view.log)) / unfilm(np.exp(view.bare)), 0, 1.15)) ** much
    # A picture keeps its colours at half its sharpness, so the hue of a single stroke is that of its neighbourhood. How dark a hair is, its stroke tells; of which colour, the whole brow.
    inside = here > 0.9
    takes = (1 - hers[inside]).mean(0)
    view.hue = takes / (takes @ LUMA)
    view.ratio = np.clip(1 - (1 - view.ratio @ LUMA) * view.hue, 0.02, None) if view.ratio @ LUMA < 1 else view.ratio
    shine = SEEN["brow"][0][0] / view.skin
    far = NATURAL if view.body is None else COPPER
    look = [look_of("brow", natural(pigment("brow", v, view.skin), far), view.skin) for v in (view.ratio, view.ratio**FAINT)]
    through = painted(spots(strong), strong["thick"] * k, tinted(strong["deep"], look[0]), shine, view.target.shape)
    bed = np.clip(hers / even(through), 0.05, 1)
    # As many fine hairs as it takes to hide that much of the skin.
    hides = np.clip((1 - SHADE) * (1 - bed @ LUMA) / (1 - look[1] @ LUMA), 0, 0.92)
    view.target = (-np.log(1 - hides) * here).astype(np.float32)
    c = pool(view.target, 30, 0.05, 1.2, 9)
    mid, tip, at, gap = grown(c, s)
    thick = FINE * rng.uniform(0.65, 1.25, len(at))
    mass = thick[:, None] * k * np.prod(slimming(s), axis=0) * gap
    pick, _ = choose(at, mass, view.target, np.ones_like(view.target), c["root"] * 1e3, max(0.8, 0.07 * k), 0.12, MANY)
    if len(pick):
        pick = pick[in_line(at[pick].mean(1) / k, mass[pick].sum(1), 1.4)]
    else:  # in a very sharp picture the strokes explain all of it: a few fine hairs among them, as every brow has
        spot = np.clip(np.rint(at.mean(1)).astype(int), 0, np.array(here.shape[::-1]) - 1)
        among = np.flatnonzero(here[spot[:, 1], spot[:, 0]] > 0.8)
        pick = rng.choice(among, min(60, len(among)), replace=False)
    own = k >= OWN_STROKES and view.body is None and not strong["grey"].any()
    if own:
        pick = rng.choice(pick, int(STAND[1] * len(pick)), replace=False)
        strong["thick"] = strong["thick"] * STAND[0]
        through = painted(spots(strong), strong["thick"] * k, tinted(strong["deep"], look[0]), shine, view.target.shape)
    fine = keep(c, pick, thick, mid, tip)
    # The rest of the tint is a stain on the skin, less what these hairs take.
    less = painted(at[pick], thick[pick] * k, np.tile(look[1], (len(pick), 1)), shine, view.target.shape)
    view.stain = 1 - here[..., None] * (1 - np.clip(bed / even(less), 0.12, 1))
    if own:  # what the picture shows, hair by hair, less what the hairs over it take on the whole
        left = np.clip(unfilm(np.exp(view.log)) / unfilm(np.exp(view.bare)), 0.03, 1.15) ** much
        # How dark each place is the picture knows hair by hair, of which colour only over half a millimetre and more. Taken as they stand, the thin ends at the rim came out orange.
        takes = -np.log(left)
        light_ = takes @ LUMA
        common = takes[inside].mean(0) / max(1e-3, float(light_[inside].mean()))
        left = np.exp(-(OWN_HUE * takes + (1 - OWN_HUE) * light_[..., None] * common))
        view.stain = 1 - extent(np.clip(left, 0, 1) @ LUMA, here, view.may, k)[..., None] * (1 - np.clip(left / np.maximum(even(through * less), 0.3), 0.05, 1))
    view.own = own
    # ---- down: short, thin and light hairs round the edge, thickest where the brow ends and gone two or three millimetres on. No picture shows them one by one.
    edge = field / usual_crowd
    edge = (edge * np.exp(1 - 3.2 * edge) * (edge > 0.015)).astype(np.float32)
    c = pool(edge, 9, 0.02, 0.3, 13)
    c["long"] = c["long"] * 0.55
    mid, tip, at_, _ = grown(c, s)
    chance = map_coordinates(edge, at_.mean(1)[:, ::-1].T, order=1)
    many = min(int(DOWN * len(strong["root"])), int((chance > 0).sum()))
    pick = rng.choice(len(chance), many, replace=False, p=np.maximum(chance, 0) / np.maximum(chance, 0).sum())
    down = keep(c, pick, rng.uniform(0.015, 0.027, len(chance)), mid, tip) | {"deep": rng.uniform(*LIGHT, many)}
    body, share = here > 0.9, lambda a: np.round(1 - a.mean(0), 2).tolist()
    view.takes = {"hers": share((unfilm(np.exp(view.log)) / unfilm(np.exp(view.bare)))[body]), "strong": share(through[body]), "fine": share(less[body]), "stain": share(view.stain[body]), "all": share((through * less * view.stain)[body])}
    log(f"[brows] {eye.side}: {len(strong['root'])} strong hairs, {int(strong['grey'].sum())} of them grey ({view.grey:.2f}), {np.percentile(strong['long'] * 1e3, [10, 50, 90]).round(1).tolist()} mm long and {np.percentile(strong['thick'] * 1e3, [10, 50, 90]).round(0).tolist()} um thick, {(~hair).sum()} strokes were none, {miss:.0%} off the strokes, "
        f"leaving {view.ratio.round(3).tolist()} of the light; {len(fine['root'])} fine ones and {many} downy ones, and a stain that leaves {np.median(view.stain[here > 0.9], 0).round(2).tolist()}, a tenth of it {np.percentile(view.stain[here > 0.9], 10, axis=0).round(2).tolist()}")
    log(f"[brows] {eye.side}: of the light they take {view.takes}")
    w = [strong["thick"][(strong["along"] >= a) & (strong["along"] < a + 0.1)] * strong["deep"][(strong["along"] >= a) & (strong["along"] < a + 0.1)] * 1e3 for a in np.arange(0, 1, 0.1)]
    log(f"[brows] {eye.side}: strong hairs along it {[len(q) for q in w]}, um of black each {[int(np.median(q)) if len(q) else 0 for q in w]}, the strongest {[int(q.max()) if len(q) else 0 for q in w]}, slant {[round(float(np.median(slant[np.clip(np.searchsorted(np.sort(slant), slant), 0, len(slant) - 1)])), 2)]}, left out {(~stay).sum()} that crossed and {apart} that stood apart or were gaps between light ones")
    return {"strong": strong, "fine": fine, "down": down, "view": view, "miss": miss}


def stain(head: Head, lens: Portrait, views: list[View], per_mm: float = 2.5) -> tuple[np.ndarray, list[float]]:
    """The stain of both brows as a picture in the layout of the skin's own texture: how much of each colour is left. And where in that layout it lies: corner, width, height."""
    if all(v.own for v in views):
        per_mm = min(10.0, max(per_mm, lens.per_mm))
    pts = np.concatenate([v.pts for v in views])
    patch = head.patch((np.linalg.norm(head.x[:, None] - np.array([head.x[v.pts].mean(0) for v in views]), axis=2).min(1) < 0.05) & (head.groups["skin_exterior"] > 0.99))
    uv = head.uv[patch.tris]
    e, f = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    size = np.sqrt(np.median(patch.area * 1e6) / np.median(0.5 * np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])))  # millimetres to one width of the texture
    lo, hi = head.uv[pts].min(0) - 14 / size, head.uv[pts].max(0) + 14 / size
    w, h = np.ceil((hi - lo) * size * per_mm).astype(int)
    q = lo + (np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 2) + 0.5) / [w, h] * (hi - lo)
    k = cKDTree(uv.mean(1)).query(q, 24)[1]
    e, f, g = uv[k, 1] - uv[k, 0], uv[k, 2] - uv[k, 0], q[:, None] - uv[k, 0]
    det = e[..., 0] * f[..., 1] - e[..., 1] * f[..., 0]
    a, b = (g[..., 0] * f[..., 1] - g[..., 1] * f[..., 0]) / det, (e[..., 0] * g[..., 1] - e[..., 1] * g[..., 0]) / det
    out = np.maximum(np.maximum(-a, -b), a + b - 1)
    j, i = out.argmin(1), np.arange(len(q))
    on = out[i, j] < 0.02
    x, _ = patch.at(k[i, j], np.stack([1 - a[i, j] - b[i, j], a[i, j], b[i, j]], 1))
    left = np.ones((len(q), 3))
    for v in views:
        at = lens(x) + lens.shift - v.origin - 0.5
        there = on & (at > 0).all(1) & (at < np.array(v.stain.shape[1::-1]) - 1).all(1)
        left[there] = np.minimum(left[there], np.stack([map_coordinates(v.stain[..., c], at[there, ::-1].T, order=1) for c in range(3)], 1))
    return left.reshape(h, w, 3), [*lo.tolist(), *(hi - lo).tolist()]


def make_brows(lens: Portrait, eyes: list, head: Head, seed: int = 11, log=print) -> tuple[Short, dict, tuple[np.ndarray, list[float]]]:
    """Both brows: the hairs, what was measured, and the stain that lies between them on the skin."""
    rng = np.random.default_rng(seed)
    light = light_by_shape(head, lens, [eye for eye, _ in eyes], log)
    views = [View(head, lens, eye, light) for eye, _ in eyes]
    # Both brows of a person hold about the same amount of hair. One that lies in shade looks heavier than it is, because the shade on it cannot be told from hair as well, so
    # the better lit one has more to say.
    ink, say = np.array([v.ink() for v in views]), np.array([v.lit**2 for v in views])
    much = np.clip(np.exp((np.log(ink) * say).sum() / say.sum()) / ink, 0.75, 1.33)
    log(f"[brows] {'and '.join(f'{eye.side} {q:.0f} mm2 of hair, taken x{m:.2f} ' for (eye, _), q, m in zip(eyes, ink, much))}")
    both = [grow_brow(head, lens, eye, v, m, rng, log) for (eye, _), v, m in zip(eyes, views, much)]
    skin = np.mean([q["view"].skin for q in both], 0)
    ratio = np.average([q["view"].ratio for q in both], 0, [q["view"].lit ** 2 for q in both])
    against = {"strong": ratio} | ({"grey": np.mean([q["view"].pale for q in both if hasattr(q["view"], "pale")], 0)} if any(hasattr(q["view"], "pale") for q in both) else {})
    far = COPPER if any(v.body is not None for v in views) else NATURAL
    sigma = {k: pigment("brow", v, skin) if k == "grey" else natural(pigment("brow", v, skin), far) for k, v in against.items()}
    sigma["fine"] = natural(pigment("brow", against["strong"] ** FAINT, skin), far)
    # The fine ones first: hairs are drawn in this order, and the strong ones lie over them.
    parts = [(kind, q[kind]) for kind in ("down", "fine", "strong") for q in both]
    corner, bary, root, mid, tip, thick = (np.concatenate([q[k] for _, q in parts]) for k in ("corner", "bary", "root", "mid", "tip", "thick"))
    n = len(root)
    radius = 0.5e-3 * thick
    # Lighter hairs have less pigment: so much that they take this share of what a dark one takes.
    steps = np.linspace(LIGHT[0], 1, 12)
    lighter = np.log([natural(pigment("brow", 1 - d * (1 - against["strong"]), skin), far) for d in steps])
    dyed = lambda deep: np.exp(np.stack([np.interp(deep, steps, lighter[:, c]) for c in range(3)], 1))
    absorbs = np.concatenate([np.tile(sigma[kind], (len(q["root"]), 1)) if kind == "fine" else dyed(q["deep"]) if kind == "down" else np.where(q["grey"][:, None], sigma.get("grey", 0), dyed(q["deep"])) for kind, q in parts])
    # Wet hairs lie down in strands of a few.
    wet, order = tip.copy(), np.lexsort((root[:, 0], np.round(root[:, 1] * 1e3 / 1.5)))
    for a in range(0, n, 5):
        m = order[a : a + 5]
        if np.ptp(root[m, 0]) < 0.004:
            wet[m] = 0.4 * tip[m] + 0.6 * tip[m].mean(0)
    F = triangle_frame(head.x[corner])
    local = lambda p: np.einsum("nij,nj->ni", F, p - root)
    tone = np.clip(absorbs * np.exp(0.12 * rng.normal(size=(n, 1))), 1e-3, 8)
    notes = {q["view"].out > 0 and "left" or "right": {"strong": len(q["strong"]["root"]), "fine": len(q["fine"]["root"]), "down": len(q["down"]["root"]), "off_the_strokes": round(q["miss"], 3)} for q in both}
    notes |= {k: {q: v.round(3).tolist() for q, v in d.items()} for k, d in (("leaves", against), ("absorbs", sigma))} | {"own_strokes": all(q["view"].own for q in both)}
    log(f"[brows] {notes}")
    return Short("brow", corner, bary, corner, local(mid), local(tip), local(wet), radius, tone, notes), notes, stain(head, lens, [q["view"] for q in both])
