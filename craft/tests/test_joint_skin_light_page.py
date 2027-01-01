"""The light of a portrait, put together from pictures of the same person under many lamps: with made-up skin and a light that is known (skin_light_page.py). No browser."""

import base64
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from thrum_pipeline.sculpt.joint import skin_light_page as page
from thrum_pipeline.sculpt.joint.skin_light_page import HARD, PATCH, TO_Y, chosen, coded, patches, put, shares


def person(count: int = 900):
    """Places that look every way a face and a body do, and how light each is under a room or a lamp: skin lit by what it faces."""
    rng = np.random.default_rng(5)
    n = rng.normal(size=(count, 3)) + [0, 0, 1.4]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    own = np.array([0.62, 0.40, 0.31]) * np.exp(rng.normal(0, 0.05, (count, 1)))
    return n, own


def under(D, n, own, share):
    """What each of the soft lamps of the page does to these places."""
    v, u = np.meshgrid((np.arange(page.H) + 0.5) / page.H * np.pi - np.pi / 2, (np.arange(page.W) + 0.5) / page.W * 2 * np.pi - np.pi, indexing="ij")
    G, part = np.stack([np.cos(v) * np.sin(u), np.sin(v), np.cos(v) * np.cos(u)], -1).reshape(-1, 3), (np.cos(v) * (np.pi / page.H) * (2 * np.pi / page.W)).reshape(-1)
    light = np.maximum(n @ G.T, 0) * part / np.pi
    return np.stack([(light @ (share[:, j] * PATCH))[:, None] * own for j in range(len(D))])


def direction(az, el):
    a, e = np.radians([az, el])
    return np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])


class Light(unittest.TestCase):
    def setUp(self):
        self.D, self.share = patches()
        self.n, self.own = person()
        self.soft = under(self.D, self.n, self.own, self.share)
        self.hard = np.stack([np.maximum(self.n @ direction(*q), 0)[:, None] * self.own * HARD / np.pi for q in ((40, 25), (22, 25), (58, 25))])

    def at(self, seen):
        return SimpleNamespace(seen=seen, weight=np.ones(len(seen)), of=np.zeros(len(seen), int))

    def test_the_lamps_make_up_a_whole_room(self):
        np.testing.assert_allclose(self.share.sum(1), 1, atol=1e-9)

    def test_a_known_light_is_found(self):
        room = np.maximum(self.D @ direction(-30, 20), 0) * 0.08 + 0.02
        seen = np.tensordot(room, self.soft, 1) + 0.7 * self.hard[0]
        r, off, _ = shares(self.at(seen), self.soft, self.hard, self.D)
        self.assertLess(np.median(np.abs(off)), 0.02)
        self.assertGreater(r[len(self.D)], 0.45)
        self.assertGreater(r[len(self.D)], 3 * r[len(self.D) + 1 :].max())

    def test_a_tint_of_the_skin_is_no_colour_of_the_lamp(self):
        tint = np.array([0.06, -0.01, -0.09])
        seen = (np.tensordot(np.full(len(self.D), 0.03), self.soft, 1) + 0.5 * self.hard[0]) * np.exp(tint)
        _, off, got = shares(self.at(seen), self.soft, self.hard, self.D)
        np.testing.assert_allclose(got[0], tint - tint @ TO_Y, atol=0.01)
        self.assertLess(np.median(np.abs(off - tint @ TO_Y)), 0.05)

    def test_hair_tells_of_the_light_that_no_skin_sees(self):
        rng, D = np.random.default_rng(4), self.D
        above = np.maximum(D @ direction(180, 50), 0) ** 3
        room = 0.02 + 0.15 * above
        n = rng.normal(size=(500, 3)) + [0, 1.0, -0.4]  # the crown and what hangs down the sides
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        hair = np.array([0.20, 0.09, 0.05]) * np.exp(rng.normal(0, 0.15, (500, 1)))
        ahead = (self.n[:, 2] > 0.45) & (self.n[:, 1] < 0.55)  # of a face
        skin = self.soft[:, ahead]
        many = skin.shape[1]
        soft = np.concatenate([skin, under(D, n, hair, self.share)], 1)
        seen = np.tensordot(room, soft, 1)
        seen[many:] *= 1.4 * np.exp(rng.normal(0, 0.1, (500, 1)))  # lighter than anybody has said, and no strand like hers
        none = lambda s: np.zeros((3, *s.shape[1:]))
        face = shares(self.at(seen[:many]), skin, none(skin), D)
        both = shares(SimpleNamespace(seen=seen, weight=np.r_[np.ones(many), np.full(500, 0.6)], of=np.r_[np.zeros(many, int), np.full(500, page.HAIR)]), soft, none(soft), D)
        behind = lambda r: float((r[: len(D)] * above).sum() / above.sum() / r[: len(D)].mean())
        true = behind(room)
        self.assertLess(behind(face[0]), 0.7 * true, "the face alone does not know of it")
        self.assertAlmostEqual(behind(both[0]), true, delta=0.25 * true)
        np.testing.assert_allclose(both[2][2], np.log(1.4), atol=0.15)
        self.assertLess(np.median(np.abs(both[1][:many])), 0.03, "and the face stays as light as it is")

    def test_what_is_unlike_all_the_rest_hardly_counts(self):
        seen = np.tensordot(np.full(len(self.D), 0.03), self.soft, 1) + 0.5 * self.hard[0]
        right, _, _ = shares(self.at(seen), self.soft, self.hard, self.D)
        dirty = seen.copy()
        dirty[::15] *= 0.4  # brows, hair, a shadow that the sculpt has elsewhere
        got, _, _ = shares(self.at(dirty), self.soft, self.hard, self.D)
        light = lambda r: np.tensordot(r, np.concatenate([self.soft, self.hard]), 1) @ TO_Y
        self.assertLess(np.median(np.abs(light(got) / light(right) - 1)), 0.05)

    def test_the_few_places_that_face_down_have_their_say(self):
        n = self.soft.shape[1]
        down = np.argsort(-self.soft[self.D[:, 1] < -0.6].sum(0).mean(-1) / self.soft.sum(0).mean(-1))[: n // 25]
        rest = np.setdiff1d(np.arange(n), down)[: n // 2]
        many = np.concatenate([np.tile(rest, 8), down])  # as in a portrait: hardly one place in a hundred faces down
        w = page.evenly(self.soft[:, many])
        self.assertGreater(np.median(w[-len(down):]), 1.4 * np.median(w[: -len(down)]))
        self.assertLessEqual(w.max(), np.sqrt(page.RARE) + 1e-9)

    def test_a_room_can_be_written_down(self):
        import base64

        room = np.linspace(0, 3, page.W * page.H)
        got = np.frombuffer(base64.b64decode(coded(room[:, None])["half"]), np.float16).reshape(-1, 3)
        np.testing.assert_allclose(got[:, 1], room, atol=2e-3)


class Asked(unittest.TestCase):
    def test_a_strip_that_the_page_draws_far_too_dark_is_asked_too(self):
        im = np.full((400, 300, 3), 240, np.uint8)
        im[50:250, 60:240] = 205, 165, 145
        im[250:300, 60:240] = 40, 27, 21  # under the chin
        face = np.zeros(im.shape[:2], bool)
        face[60:240, 70:230] = True
        places = page.Places.__new__(page.Places)
        places.size, places._face = 200.0, lambda *_: face
        q = np.full((478, 2), 5.0)
        light = places._lab(im)[0][275, 150]
        self.assertTrue(4 < light < 18)
        self.assertTrue(places._skin(im, q, 4.0)[275, 150])
        self.assertFalse(places._skin(im, q)[275, 150])
        self.assertFalse(places._skin(im, q, 4.0)[20, 20])


class Falls(unittest.TestCase):
    def test_light_falls_off_as_the_lens_has_it(self):
        one = page.Figure.__new__(page.Figure)
        one.high = np.array([0.0, 0.1, 0.49, 0.88, 1.0])
        f = one.falls(0.6)
        np.testing.assert_allclose(f[[0, 1, 3, 4]], [0.6, 0.6, 1, 1], atol=1e-9)
        self.assertAlmostEqual(float(f[2]), 0.8, places=6)


class Book(unittest.TestCase):
    def test_only_portraits_with_a_camera_and_nothing_else_changes(self):
        book = {"head": {"camera": {}, "lamp": {"old": 1}}, "face": {"camera": {}, "lamp": {"old": 2}}, "note": "by hand"}
        self.assertEqual(chosen(book, ["pictures/one/master/head.png", "elsewhere.png"]), ["head"])
        self.assertEqual(chosen(book, []), ["head", "face"])
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "targets.json"
            f.write_text(json.dumps(book))
            put(f, "head", {"new": 1})
            self.assertEqual(json.loads(f.read_text()), book | {"head": {"camera": {}, "lamp": {"new": 1}}})

    def test_a_tint_of_one_portrait_is_its_light_and_a_common_one_is_the_skin(self):
        room = np.full((page.H, page.W, 1), 0.5)
        lamp = lambda tint: {"key": {"colour": [1, 1, 1], "E": 2.0}, "dome": page.coded(room), "backdrop": [1, 1, 1], "skin_tint": tint}
        got = page.shared({"a": lamp([0.03, 0.0, 0.01]), "b": lamp([-0.01, 0.0, 0.01]), "c": lamp([0.01, 0.0, 0.01])})
        self.assertTrue(np.allclose(got["a"]["key"]["colour"], np.exp([0.02, 0, 0]), atol=1e-3))
        self.assertTrue(np.allclose(got["c"]["key"]["colour"], 1, atol=1e-3))
        self.assertEqual(got["a"]["skin_tint"], [0.01, 0.0, 0.01])
        self.assertEqual(got["a"]["backdrop"], [1, 1, 1])
        dome = np.frombuffer(base64.b64decode(got["a"]["dome"]["half"]), np.float16).reshape(-1, 3)
        self.assertAlmostEqual(float(dome[0, 0] / dome[0, 1]), float(np.exp(0.02)), places=2)


class Empty(unittest.TestCase):
    def test_a_page_that_has_lost_the_graphics_card_is_not_measured(self):
        noise = np.random.default_rng(1).integers(0, 255, (40, 40, 3), np.uint8)
        picture = (np.mgrid[:40, :40][1][..., None] * 5 + noise // 20).astype(np.uint8)  # soft, with the grain of a skin
        self.assertIs(page.there(picture), picture)
        for broken in (np.zeros((40, 40, 3), np.uint8), noise):
            with self.assertRaisesRegex(RuntimeError, "short of memory"):
                page.there(broken)


if __name__ == "__main__":
    unittest.main()
