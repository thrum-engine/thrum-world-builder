"""The two portraits that are held in the sheet with the hair: what the card is sent, what is laid in before and after, what the checks say of it, and when all nine are drawn after all.

The painted heads come from trial.py, every colour in them says what it shows. The last class reads a made-up person with the real models: the clay in skin colour with painted hair, whose photographs have a
size that is known. Without the models on this machine it is skipped. Nothing is drawn by a card and nothing is fetched.
"""
from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageFilter
from PIL.PngImagePlugin import PngInfo

from tests.test_sheets import SKIN, ready
from thrum_pipeline.playground import trial
from thrum_pipeline.playground.providers import MiniMaxH3RunPodProvider
from thrum_pipeline.playground.sheets import checks as K, clay as C, graph as G, hair as H, hold, orders, sheets as S
from thrum_pipeline.playground.sheets.parts import IS

COLOURS = {trial.FACE: "face_neck", trial.HAIR: "hair", trial.LIPS: "upper_lip", trial.BODY: "torso", trial.CLOTH: "upper_clothing"}


def parts_of(rgb: np.ndarray) -> np.ndarray:
    return sum(((rgb == c).all(2) * IS[n] for c, n in COLOURS.items()), np.zeros(rgb.shape[:2], int)).astype(np.uint8)


def views(w: int, h: int) -> list[dict]:
    """Nine heads in three rows, as on the real sheet, with the middle of every head 148 mm under the upper edge of its field."""
    out = []
    for n, (id_, yaw) in enumerate((*((i, y) for i, _, y in S.ROUND), ("above", 0))):
        x, y, fw, fh = w * (n % 3) // 3 + 8, h * (n // 3) // 3 + 8, w // 3 - 16, h // 3 - 16
        mm = 467 / fh
        out.append({"id": f"hair_{id_}", "label": f"head with hair, {id_}", "group": "head", "x": x, "y": y, "w": fw, "h": fh, "mm_per_px": mm, "yaw": yaw, "pitch": 45 if id_ == "above" else 0,
                    "cx": x + fw // 2, "cy": y + round(148 / mm)})
    return out


class Graph(unittest.TestCase):
    """What ComfyUI is asked for. `trial.held_by` follows the links from the saved picture backwards, as ComfyUI does."""

    def build(self, **more) -> dict:
        return MiniMaxH3RunPodProvider._build_api_graph(None, prompt_text="words", uploaded_names=["layout.png"], width=6272, height=7168, seed=7, steps=6, sampler_kind="lcm", s_noise=1.1, **more)

    def test_one_pass_begins_with_the_portraits_and_draws_around_them(self) -> None:
        g = self.build(held=("own.png", "mask.png"))
        begins = g[g["25"]["inputs"]["latent_image"][0]]
        self.assertEqual(begins["class_type"], "SetLatentNoiseMask")
        mask, own = (g[begins["inputs"][k][0]] for k in ("mask", "samples"))
        self.assertEqual((mask["class_type"], mask["inputs"]), ("LoadImageMask", {"image": "mask.png", "channel": "red"}))
        self.assertEqual((own["class_type"], g[own["inputs"]["pixels"][0]]["inputs"]["image"], own["inputs"]["vae"]), ("VAEEncode", "own.png", ["3", 0]))
        self.assertEqual(g["26"]["inputs"]["samples"], ["25", 0])
        self.assertEqual(trial.held_by(g), ("own.png", "mask.png"))

    def test_both_passes_hold_them(self) -> None:
        g = self.build(begin=(1792, 2048), held=("own.png", "mask.png"))
        first, last = g["25"], g[g["26"]["inputs"]["samples"][0]]
        self.assertNotEqual(first, last)
        masks = []
        for sampler in (first, last):
            begins = g[sampler["inputs"]["latent_image"][0]]
            self.assertEqual(begins["class_type"], "SetLatentNoiseMask")
            self.assertEqual(g[begins["inputs"]["samples"][0]]["class_type"], "VAEEncode")
            masks.append(g[begins["inputs"]["mask"][0]])
        self.assertEqual(masks[0], masks[1])
        small = g[g[g[first["inputs"]["latent_image"][0]]["inputs"]["samples"][0]]["inputs"]["pixels"][0]]
        self.assertEqual((small["class_type"], small["inputs"]["width"], small["inputs"]["height"], g[small["inputs"]["image"][0]]["inputs"]["image"]), ("ImageScale", 1792, 2048, "own.png"))
        # Into the second pass goes the enlarged first one with the portraits themselves on it, at their full size.
        laid = g[g[g[last["inputs"]["latent_image"][0]]["inputs"]["samples"][0]]["inputs"]["pixels"][0]]["inputs"]
        self.assertEqual((g[laid["destination"][0]]["class_type"], g[laid["destination"][0]]["inputs"]["width"]), ("ImageScale", 6272))
        self.assertEqual((g[laid["source"][0]]["inputs"]["image"], laid["x"], laid["y"]), ("own.png", 0, 0))
        shown = g[laid["mask"][0]]  # where it is white the source shows, which is where nothing is drawn
        self.assertEqual((shown["class_type"], g[shown["inputs"]["mask"][0]]["inputs"]["image"]), ("InvertMask", "mask.png"))
        self.assertEqual(trial.held_by(g), ("own.png", "mask.png"))

    def test_without_portraits_nothing_changes(self) -> None:
        for begin in (None, (1792, 2048)):
            g = self.build(begin=begin)
            self.assertFalse({n["class_type"] for n in g.values()} & {"SetLatentNoiseMask", "LoadImageMask", "ImageCompositeMasked"})
            self.assertIsNone(trial.held_by(g))

    def test_only_the_sheet_with_the_hair_holds_them(self) -> None:
        self.assertEqual([id_ for id_, s in S.SHEETS.items() if s.holds], ["hair"])

    def test_an_order_says_it_and_is_never_drawn_without_them(self) -> None:
        order = {"prompt": "words", "width": 1792, "height": 2048, "seed": 1, "settings": dict(S.LCM)}
        self.assertIsNone(trial.held_by(G.graph(order, ["a.png"])))
        order["settings"]["held"] = {"places": {}}
        self.assertEqual(trial.held_by(G.graph(order, ["a.png"], ["own.png", "mask.png"])), ("own.png", "mask.png"))
        with self.assertRaises(ValueError):
            G.graph(order, ["a.png"])


class Laid(unittest.TestCase):
    """Painted portraits with the grain of a photograph, so that every pixel can be told from its neighbours."""

    SIZE = (1536, 1792)

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder, self.fields = Path(tmp.name), views(*self.SIZE)
        self.by_id = {f["id"]: f for f in self.fields}
        self.shirt = np.zeros((self.SIZE[1] // 2, self.SIZE[0] // 2), bool)  # at half the size, as the clay is smaller than a sheet
        for f in self.fields:
            self.shirt[round((f["cy"] + 150 / f["mm_per_px"]) / 2): (f["y"] + f["h"]) // 2, f["x"] // 2: (f["x"] + f["w"]) // 2] = True

    def portrait(self, id_: str, k: float, paper: tuple = (255, 255, 255)) -> hold.Photo:
        """A head with bare shoulders and hair over them, `k` pixels of it to one of the sheet, cut off 60 mm below the shoulders."""
        f = self.by_id[id_]
        mm = f["mm_per_px"] / k
        size = round(420 / mm), round(350 / mm)
        middle = size[0] // 2, round(140 / mm)
        rgb = np.asarray(trial.head(size, *middle, 1 / mm, f["yaw"], trial.BODY, paper))
        parts = parts_of(rgb)
        x, y = trial.mouth(f["yaw"])
        grain = np.random.default_rng(len(id_)).integers(-9, 10, rgb.shape) * (parts > 0)[..., None]
        return hold.Photo((rgb + grain).clip(0, 255).astype(np.uint8), parts, mm, middle, (f["cx"], f["cy"]), middle[1] + y / mm)

    def lay(self, k: float = 1.0, **more) -> dict:
        self.photos = {i: self.portrait(i, k, **more) for i in ("hair_front", "hair_left")}
        held = hold.write(self.photos, self.fields, self.shirt, self.SIZE, self.folder)
        self.own, self.mask, self.soft = K.load(held["picture"]), np.array(Image.open(held["mask"])), np.asarray(Image.open(held["soft"]))
        self.order = {"fields": self.fields, "settings": {"held": held}}
        return held

    def card(self, **change) -> Path:
        """What the card gives back: something else everywhere, and where the mask is black the portraits, a little softer and `light` times as light."""
        own = np.asarray(Image.fromarray(self.own).filter(ImageFilter.GaussianBlur(change.get("blur", 1.2)))) * change.get("light", 1.0)
        m = cv2.resize(self.mask[..., 0], self.SIZE, interpolation=cv2.INTER_LINEAR)[..., None] / 255
        drawn = np.full(self.own.shape, 200.0) + np.random.default_rng(1).normal(0, 5, (*self.own.shape[:2], 1))
        text = PngInfo()
        text.add_text("prompt", "{}")
        Image.fromarray((drawn * m + own * (1 - m)).clip(0, 255).astype(np.uint8)).save(self.folder / "hair.png", pnginfo=text)
        return self.folder / "hair.png"

    def said(self) -> dict[str, bool]:
        out = {}
        hold.there(self.order, self.folder / "hair.png", lambda id_, title, field, value, limit, ok, meaning: out.update({field: ok}))
        return out

    def test_inside_it_is_the_portrait_itself(self) -> None:
        self.lay()
        picture = self.card()
        before = K.load(picture)
        off = hold.put_back(self.order, picture)["off"]
        self.assertEqual((set(off), self.said()), ({"hair_front", "hair_left"}, {"hair_front": True, "hair_left": True}))
        now = K.load(picture)
        for id_, p in self.photos.items():
            f = self.by_id[id_]
            y, x = np.nonzero(self.soft[hold.place(f)] == 255)
            self.assertGreater(len(y), 20000)
            dx, dy = f["x"] + p.at[0] - p.to[0], f["y"] + p.at[1] - p.to[1]  # one pixel of the portrait is one of the sheet here
            there, laid = p.rgb[y + int(dy), x + int(dx)].astype(int), now[y + f["y"], x + f["x"]].astype(int)
            self.assertLessEqual(np.abs(there - laid).max(), 1)
            self.assertGreater(np.abs(there - before[y + f["y"], x + f["x"]]).mean(), 2, "the copy of the card had lost the grain")
        self.assertTrue((now[self.soft == 0] == before[self.soft == 0]).all(), "everything else is what the card drew")

    def test_as_large_as_the_sheet_and_in_its_place(self) -> None:
        for k in (.8, 1.9):
            held = self.lay(k)
            for id_, p in self.photos.items():
                with self.subTest(id_, k=k):
                    f = self.by_id[id_]
                    lips = np.abs(self.own[hold.place(f)].astype(int) - trial.LIPS).max(2) < 14
                    y, x = np.nonzero(cv2.morphologyEx(lips.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
                    right, below = trial.mouth(f["yaw"])
                    self.assertAlmostEqual(x.mean() + .5 + f["x"], f["cx"] + right / f["mm_per_px"], delta=1.2)
                    self.assertAlmostEqual(y.mean() + .5 + f["y"], f["cy"] + below / f["mm_per_px"], delta=1.2)
                    self.assertAlmostEqual(held["places"][id_]["mm_per_px"], f["mm_per_px"] / k, 4)

    def test_what_the_card_draws(self) -> None:
        self.lay()
        w, h = self.SIZE
        self.assertEqual(self.mask.shape, (h // 16, w // 16, 3))
        self.assertTrue((self.mask == self.mask[..., :1]).all())
        large = cv2.resize(self.mask[..., 0], self.SIZE, interpolation=cv2.INTER_NEAREST)
        for f in self.fields:
            cell, soft = large[hold.place(f)], self.soft[hold.place(f)]
            if f["id"] not in self.photos:
                self.assertEqual((cell.min(), soft.max()), (255, 0), "the other seven are drawn")
                continue
            edge = np.ones(soft.shape, bool)
            edge[24:-24, 24:-24] = False
            self.assertEqual(soft[edge].max(), 0, "nothing is laid at the border of a field")
            self.assertTrue((cell[soft > 0] == 0).all(), "the portrait only lies where the card held its copy")
        outside = np.ones((h, w), bool)
        for f in self.fields:
            outside[hold.place(f)] = False
        self.assertEqual(large[outside].min(), 255)

    def test_hair_over_the_shoulders_and_no_shoulders(self) -> None:
        self.lay(1.0, paper=(238, 242, 245))
        kept = cv2.resize(self.mask[..., 0], self.SIZE, interpolation=cv2.INTER_NEAREST) < 255
        for id_ in self.photos:
            f = self.by_id[id_]
            at, own, held = hold.place(f), self.own[hold.place(f)].astype(int), kept[hold.place(f)]
            far = lambda colour: np.abs(own - colour).max(2)
            self.assertEqual((cv2.erode((far(trial.BODY) < 11).astype(np.uint8), np.ones((3, 3), np.uint8)) & held).sum(), 0, "no bare shoulder is sent to stay")
            below = np.arange(len(own))[:, None] + f["y"] > f["cy"] + 156 / f["mm_per_px"]
            self.assertGreater((held & below & (far(trial.HAIR) < 11)).sum(), 300, "but the hair that lies on it is")
            collar = np.arange(len(own))[:, None] + f["y"] > f["cy"] + 150 / f["mm_per_px"]
            self.assertEqual((held & collar & (far(trial.FACE) < 11)).sum(), 0, "the neck ends above the collar")
            self.assertTrue((own[self.soft[at] > 0].min(1) < 236).any() and (own[2:20, 2:20] == 255).all(), "a grey paper becomes the white one of the sheet")

    def test_in_the_light_of_the_sheet(self) -> None:
        self.lay()
        for light, want in ((.96, .96), (.80, None)):
            picture = self.card(light=light)
            hold.put_back(self.order, picture)
            inside = (self.soft == 255) & (self.own.min(2) < 200)
            share = K.load(picture)[inside].mean() / self.own[inside].mean()
            if want:
                self.assertAlmostEqual(share, want, delta=.006)
            else:  # so dark that it is another picture: nothing is laid on it and the check says so
                self.assertAlmostEqual(share, light, delta=.01)
                self.assertEqual(self.said(), {"hair_front": False, "hair_left": False})

    def test_a_card_that_drew_over_it_is_found_out(self) -> None:
        self.lay()
        self.mask[:] = 255
        picture = self.card()
        before = K.load(picture)
        self.assertEqual(self.said(), {"hair_front": False, "hair_left": False}, "nobody has looked yet")
        hold.put_back(self.order, picture)
        self.assertTrue((K.load(picture) == before).all())
        self.assertEqual(self.said(), {"hair_front": False, "hair_left": False})

    def test_twice_is_once(self) -> None:
        self.lay()
        picture = self.card(light=.97)
        first = hold.put_back(self.order, picture)
        once = picture.read_bytes()
        self.assertEqual((hold.put_back(self.order, picture), picture.read_bytes()), (first, once))
        with Image.open(picture) as im:
            self.assertEqual(im.info["prompt"], "{}", "what the card wrote into the picture stays in it")
        Image.new("RGB", (64, 64)).save(picture)
        with self.assertRaises(RuntimeError):
            hold.put_back(self.order, picture)

    def test_why_it_cannot(self) -> None:
        with self.assertRaisesRegex(hold.Unread, "no portrait from the front and no portrait in profile"):
            hold.lay({"master": "her.png"}, 1700.0, self.fields, np.zeros((478, 2)), {}, self.SIZE, self.folder)
        one = self.folder / "head.png"
        Image.new("RGB", (64, 64), "white").save(one)
        with self.assertRaisesRegex(hold.Unread, "there is no portrait in profile$"):
            hold.lay({"master": str(one), "cast": {"head": str(one), "profile": "gone.png"}}, 1700.0, self.fields, np.zeros((478, 2)), {}, self.SIZE, self.folder)
        self.assertEqual([hold.facing(self.portrait(i, 1.0).parts) for i in ("hair_left", "hair_right")], ["left", "right"])
        with self.assertRaisesRegex(hold.Unread, "not in profile"):
            hold.facing(self.portrait("hair_front", 1.0).parts)
        bare = self.portrait("hair_front", 1.0)
        bare.parts[bare.parts != IS["torso"]] = 0
        with self.assertRaisesRegex(hold.Unread, "hardly anything"):
            hold.write({"hair_front": bare}, self.fields, self.shirt, self.SIZE, self.folder)


class Alike(unittest.TestCase):
    """Nine painted heads with streaks for locks. One of them is changed, and the check that is meant for it says so."""

    def setUp(self) -> None:
        self.order = {"settings": {"held": {"places": {"hair_front": {}, "hair_left": {}}}}}
        self.fields = {f["id"]: f for f in views(1792, 2048)}

    def look(self, f: dict, *, tint=(0, 0, 0), streaks: float = 9.0, low: float = 190.0, wide: float = 0.0) -> SimpleNamespace:
        k, x, y = 1 / f["mm_per_px"], f["cx"] - f["x"], f["cy"] - f["y"]
        rgb = np.array(trial.head((f["w"], f["h"]), x, y, k, 180 if f["pitch"] else f["yaw"], trial.CLOTH, (255, 255, 255)))
        parts = parts_of(rgb)
        if wide:
            parts[round(y - 100 * k): round(y + 80 * k), round(x - (96 + wide) * k): round(x + (96 + wide) * k)] = IS["hair"]
        parts[round(y + low * k):][parts[round(y + low * k):] == IS["hair"]] = IS["upper_clothing"]
        rng = np.random.default_rng(f["x"] + f["y"])
        locks = cv2.GaussianBlur(rng.normal(0, 1, parts.shape).astype(np.float32), (0, 0), sigmaX=1.2, sigmaY=9)
        rgb = np.where((parts == IS["hair"])[..., None], np.add(trial.HAIR, tint) + streaks * (locks / locks.std())[..., None], rgb).clip(0, 255).astype(np.uint8)
        return SimpleNamespace(id=f["id"], f=f, mm=f["mm_per_px"], native=rgb, rgb=rgb, lab=K.lab(rgb), parts=parts, on=parts > 0)

    def failed(self, **changed: dict) -> set[tuple[str, str]]:
        """`changed`: the name of a view -> what is other in it."""
        out = []
        hold.alike(self.order, [self.look(f, **changed.get(i.removeprefix("hair_"), {})) for i, f in self.fields.items()], lambda *c: out.append(c))
        self.assertEqual({(c[0], c[2]) for c in out if c[0] in ("hue", "locks")}, {(n, i) for n in ("hue", "locks") for i in self.fields if i not in ("hair_front", "hair_left", "hair_above")})
        self.assertEqual({(c[0], c[2]) for c in out if c[0] in ("ends", "outline")}, {(n, i) for n in ("ends", "outline") for i in ("hair_back", "hair_right")})
        return {(c[0], c[2]) for c in out if not c[5]}

    def test_the_same_hair(self) -> None:
        self.assertEqual(self.failed(), set())

    def test_each_difference_has_its_check(self) -> None:
        self.assertEqual(self.failed(back_left={"tint": (40, 10, -20)}), {("hue", "hair_back_left")})
        self.assertEqual(self.failed(front_right={"streaks": 3.0}), {("locks", "hair_front_right")})
        self.assertEqual(self.failed(back={"low": 150.0}), {("ends", "hair_back")})
        self.assertEqual(self.failed(right={"wide": 40.0}), {("outline", "hair_right")})

    def test_smooth_hair_has_no_locks_to_compare(self) -> None:
        out = []
        hold.alike(self.order, [self.look(f, streaks=0.0) for f in self.fields.values()], lambda *c: out.append(c))
        self.assertNotIn("locks", {c[0] for c in out})
        self.assertTrue(all(c[5] for c in out))


BROWN = (92, 50, 26)


class Reads:
    """The reader, told where the painted hair is: it takes it for a part of the background."""

    def __init__(self, real) -> None:
        self.real = real

    def read(self, rgb: np.ndarray, **how) -> np.ndarray:
        parts = self.real.read(rgb, **how)
        brown = np.linalg.norm(K.lab(cv2.GaussianBlur(rgb, (0, 0), 2)) - K.lab(np.uint8([[BROWN]])), axis=2) < 22
        return np.where(brown & ~np.isin(parts, [IS["face_neck"], *K.LIPS]), IS["hair"], parts).astype(np.uint8)


class Made:
    """The clay in skin colour with painted hair: the photographs of its casting sheet, each at a size that is known, and the views of a sheet. Its hair is `long` millimetres from the middle of the head
    down and `wide` to each side; its profile is seen from the side `yaw`."""

    def __init__(self, frame: str, long: float, wide: float, yaw: int) -> None:
        self.c, self.yaw, mm = C.clay(None, frame), yaw, .55
        self.middle = H.middle(self.c)
        face = K.face(C.view(self.c, 0, 0, 640, 640, mm, self.middle)["rgb"])["points"]
        y, x = np.mgrid[:1400, :1000]
        x, y = (x - 500) * mm, (y - 320) * mm
        w = wide * np.where(y < -60, .85 * np.sqrt(np.clip(1 - ((-60 - y) / 75) ** 2, 0, 1)), .85 + .15 * np.clip((y + 60) / 120, 0, 1))
        parts = np.where((abs(x) < 62) & (y > -40) & (y < 120), IS["face_neck"], np.where((abs(x) < w) & (y < long), IS["hair"], 0)).astype(np.uint8)
        self.hair = H.shape(self.c, np.full((*parts.shape, 3), BROWN, np.uint8), parts, face + [180, 0], face, mm, 320)

    def photo(self, yaw: float, mm: float, w: int, h: int, at: np.ndarray, pitch: float = 0, shirt: bool = False) -> np.ndarray:
        got = C.view(self.c, yaw, pitch, w, h, mm, at, skin=SKIN)
        if shirt:
            H.shirt(got, self.c, yaw, pitch, mm, at)
        bare, rng = got["rgb"].astype(np.float32), np.random.default_rng(7)
        H.paint(got, self.hair, yaw, pitch, mm, at)
        on = cv2.GaussianBlur((got["parts"] == IS["hair"]).astype(np.float32), (0, 0), .8)[..., None]
        locks = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=max(.35 / mm, .5), sigmaY=6 / mm)[..., None]
        rgb = bare * (1 - on) + np.array(BROWN) * (1 + .42 * locks / locks.std()) * on
        return np.where((got["parts"] > 0)[..., None], rgb + rng.normal(0, 2, (h, w, 1)), 255).clip(0, 255).astype(np.uint8)

    def cast(self, folder: Path) -> dict[str, str]:
        """The five photographs as files. `known`: how large the two portraits are, and where in them the middle of the head lies."""
        y = self.c.v[:, 1] * 1000
        h, out, self.known = int(np.ptp(y) / .6 * 1.06), {}, {}
        for n, yaw in (("front", 0), ("side", self.yaw), ("back", 180)):
            out[n] = self.photo(yaw, .6, h * 2 // 3, h, np.array([0, (y.min() + y.max()) / 2000, 0]))
        for n, yaw, mm, side in (("head", 0, .236, 1620), ("profile", self.yaw, .218, 1360)):
            down = side * mm / 2 - 145
            out[n], self.known[n] = self.photo(yaw, mm, side, side, self.middle - [0, down / 1000, 0]), (mm, side / 2, side / 2 - down / mm)
        for n, im in out.items():
            Image.fromarray(im).save(folder / f"{n}.png", compress_level=1)
        return {n: str(folder / f"{n}.png") for n in out}

    def drawn(self, order: dict) -> np.ndarray:
        sheet = np.full((order["height"], order["width"], 3), 255, np.uint8)
        for f in order["fields"]:
            right, up, _ = C.axes(f["yaw"], f["pitch"])
            at = np.array(f["at"]) + (right * (f["x"] + f["w"] / 2 - f["cx"]) - up * (f["y"] + f["h"] / 2 - f["cy"])) * f["mm_per_px"] / 1000
            sheet[hold.place(f)] = self.photo(f["yaw"], f["mm_per_px"], f["w"], f["h"], at, f["pitch"], shirt=True)
        return sheet


@unittest.skipUnless(ready(), "the models that read a picture are not on this machine")
class Person(unittest.TestCase):
    """From the casting sheet of a made-up person to the checked sheet. Only the card is missing: its seven heads are photographs of the same clay, and around the portraits it keeps to the mask."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder, reads = Path(tmp.name), Reads(K.reader())
        told = patch.object(K, "reader", lambda: reads)
        told.start()
        self.addCleanup(told.stop)

    def through(self, frame: str, long: float, wide: float, yaw: int) -> dict:
        who = Made(frame, long, wide, yaw)
        cast = who.cast(self.folder)
        self.inputs = {"master": cast.pop("front"), "cast": cast, "figure": None, "frame": frame, "hold": True}
        order = dataclasses.asdict(orders("hair", "draft", 5, self.inputs, self.folder / "run")[0])
        held, side = order["settings"]["held"], "hair_left" if yaw > 0 else "hair_right"
        self.assertNotIn("not_held", order["settings"])
        self.assertEqual(set(held["places"]), {"hair_front", side})
        json.dumps(order)
        for id_, n in (("hair_front", "head"), (side, "profile")):
            f, p, (mm, x, y) = next(f for f in order["fields"] if f["id"] == id_), held["places"][id_], who.known[n]
            k = p["mm_per_px"] / f["mm_per_px"]
            self.assertAlmostEqual(p["mm_per_px"] / mm, 1, delta=.025, msg=f"{id_}: as large as the sheet")
            self.assertLess(np.hypot(p["to"][0] + k * (x - p["at"][0]) - f["cx"], p["to"][1] + k * (y - p["at"][1]) - f["cy"]) * f["mm_per_px"], 4, f"{id_}: the middle of the head in its place")
            self.assertGreater(p["share"], .9)
        own, m = K.load(held["picture"]), np.asarray(Image.open(held["mask"]))[..., 0]
        m = cv2.resize(m, own.shape[1::-1], interpolation=cv2.INTER_NEAREST)[..., None] / 255
        picture = self.folder / "hair.png"
        Image.fromarray((who.drawn(order) * m + cv2.GaussianBlur(own, (0, 0), 1) * (1 - m)).astype(np.uint8)).save(picture)
        hold.put_back(order, picture)
        got = K.check(order, picture, self.inputs)
        self.assertEqual([(c["id"], c["field"], c["value"], c["limit"]) for c in got.checks if not c["ok"]], [])
        seen = {(c["id"], c["field"]) for c in got.checks}
        self.assertEqual({i for i, f in seen if f == "hair_front"} & set(K.OWN), set(), "a portrait that is held is not judged again")
        self.assertLessEqual({("held", "hair_front"), ("held", side), ("hue", "hair_back"), ("locks", "hair_back"), ("ends", "hair_back"), ("outline", "hair_back")}, seen)
        self.assertLessEqual({("person", "hair_front_left"), ("lamp", "hair_back")}, seen)
        return order

    def test_a_woman(self) -> None:
        words = self.through("female", 230, 120, 90)["prompt"]
        self.assertIn("Two of the nine photographs are there already: the first in the first row is <Picture 2>, the third in the first row is <Picture 3>.", words)
        self.assertIn("she is seen from the front, from the front and her left, from her left; in the second row", words)
        # A portrait without a face: all nine are drawn, with the words of before, and it is said why.
        self.inputs["cast"]["head"] = self.inputs["cast"]["back"]
        order = orders("hair", "draft", 5, self.inputs, self.folder / "run")[0]
        self.assertNotIn("held", order.settings)
        self.assertEqual(order.settings["not_held"], "The two portraits are drawn anew with the rest of the sheet: no face can be read in the portrait from the front.")
        self.assertNotIn("already", order.prompt)
        self.assertIn("with the hair of <Picture 2>, <Picture 3> and <Picture 4>. In the first row,", order.prompt)

    def test_a_man_seen_from_his_right(self) -> None:
        words = self.through("male", 95, 105, -90)["prompt"]
        self.assertIn("the first in the first row is <Picture 2>, the first in the third row is <Picture 3>.", words)
        self.assertNotRegex(words, r"\b([Hh]er|[Ss]he)\b")


if __name__ == "__main__":
    unittest.main()
