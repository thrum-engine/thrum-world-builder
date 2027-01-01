"""Casting for the character sheets: the words, the check on every roll, and that a roll can be repeated as it was made. No card, no models."""

from __future__ import annotations

import io
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

os.environ["THRUM_OFFLINE"] = "1"

from thrum_pipeline.playground import sheet_casting as casting
from thrum_pipeline.playground.models import VIEWS_10, CharacterProject, GenerationRecord
from thrum_pipeline.playground.prompt_engine import ReferenceBinding, compile_prompt
from thrum_pipeline.playground.providers import PROVIDERS, GenerationJobInput, GenerationJobOutput, MiniMaxH3RunPodProvider
from thrum_pipeline.playground.server import create_app
from thrum_pipeline.playground.storage import PlaygroundStore

GOOD = {"ok": True, "short": "Ready for the sheets", "items": [], "light": {}, "head_px": 700, "large": True}


def words(proj, **k):
    return compile_prompt(proj, **{"stage": "explore", "framing": "full_body", "provider_id": "minimax_h3", **k}).positive


class Words(unittest.TestCase):
    def setUp(self) -> None:
        self.proj = CharacterProject(id="x", title="X", active_provider="minimax_h3")

    def test_every_character_is_cast_in_even_light(self) -> None:
        """Also those from before it. The window is only used when somebody chose it since."""
        of = lambda **saved: CharacterProject.from_dict({"id": "x", **saved}).style_preset
        self.assertEqual((self.proj.style_preset, of(), of(style_preset="photoreal"), of(style_preset="cinematic_photo")), ("sheets", "sheets", "sheets", "cinematic_photo"))
        self.proj.style_preset = "photoreal"
        self.assertEqual(CharacterProject.from_dict(self.proj.to_dict()).style_preset, "photoreal")

    def test_every_casting_picture_has_the_even_light(self) -> None:
        """Both layers, the shaved head, all sides, a portrait, and a picture drawn from a roll."""
        roll = [ReferenceBinding(role="anchor_front", label="Roll", path="roll.png")]
        for view in ("front", *(v.id for v in VIEWS_10 if v.id != "front")):
            for layer, cover in (("bare", "unobstructed_anatomy"), ("studio_grey", "minimal_neutral_cover"), ("clothed", "clothed_turnaround"), ("bald_sculpt", "unobstructed_anatomy")):
                for stage in ("explore", "confirm"):
                    for refs in ([], roll):
                        with self.subTest(view=view, layer=layer, stage=stage, refs=len(refs)):
                            said = words(self.proj, view_id=view, layer=layer, coverage_mode=cover, stage=stage, reference_bindings=refs)
                            self.assertIn("inside a round white tent that glows evenly from all sides", said)
                            for lamp in ("window with", "a large studio window", "off-camera scrims"):
                                self.assertNotIn(lamp, said)
        self.assertIn("round white tent that glows evenly", words(self.proj, framing="portrait", coverage_mode="unobstructed_anatomy"))

    def test_even_light_and_no_window(self) -> None:
        said = words(self.proj)
        self.assertIn("inside a round white tent that glows evenly from all sides", said)
        self.assertNotIn("window", said)
        self.assertIn("window", words(self.proj, style_preset="photoreal"))
        self.assertNotIn("window", words(self.proj, framing="portrait"))

    def test_the_underwear_is_the_one_the_sheets_draw(self) -> None:
        from thrum_pipeline.playground.sheets import sheets

        self.assertEqual((casting.WEAR, casting.WEAR_HE), (sheets.WEAR, sheets.WEAR_HE))
        self.assertIn(casting.WEAR, words(self.proj))
        self.proj.dna.frame = "male"
        he = words(self.proj)
        self.assertIn(casting.WEAR_HE, he)
        self.assertIn("half of his face and body", he)
        self.assertNotIn("her ", he)

    def test_own_clothes_in_the_words_win(self) -> None:
        self.assertNotIn(casting.WEAR, words(self.proj, custom_positive="a woman wearing a blue raincoat"))

    def test_the_bare_layer_works_in_this_look_too(self) -> None:
        said = words(self.proj, coverage_mode="unobstructed_anatomy", include_studio_wear=False)
        self.assertEqual(said, words(self.proj, coverage_mode="unobstructed_anatomy", include_studio_wear=False, style_preset="photoreal").split("\n\nShot on")[0] + "\n\n" + casting.light("female"))

    def test_other_models_get_the_same_light(self) -> None:
        self.assertIn("round white tent that glows evenly", words(self.proj, provider_id="nano_banana"))

    def test_the_size_for_the_sheets_is_kept_whole(self) -> None:
        tiers = MiniMaxH3RunPodProvider().capabilities().quality_presets
        self.assertEqual((tiers["sheets"]["full_body"], tiers["sheets"]["downscale_factor"]), ([3328, 4992], 1.0))

    def test_the_window_of_an_old_roll_is_not_handed_on(self) -> None:
        old, candid = (SimpleNamespace(compiled_prompt=said, style_preset=None) for said in ("daylight from a large studio window", "Candid unretouched"))
        self.assertEqual((casting.look_for(old, self.proj), casting.look_for(candid, self.proj)), ("sheets", "cinematic_photo"))
        self.proj.style_preset = "photoreal"  # chosen by hand
        self.assertEqual(casting.look_for(old, self.proj), "photoreal")

    def test_the_look_of_a_roll_from_before_it_was_written_down(self) -> None:
        of = lambda said, style=None: casting.style_of(SimpleNamespace(compiled_prompt=said, style_preset=style))
        self.assertEqual(of("… daylight from a large studio window …"), "photoreal")
        self.assertEqual(of("Candid unretouched full-length 35 mm …"), "cinematic_photo")
        self.assertEqual(of("anything", "sheets"), "sheets")


def figure(**moved):
    """Points of a pose as MediaPipe gives them: somebody straight from the front, arms away from the body."""
    at = {0: (.5, .08), 7: (.53, .08), 8: (.47, .08), 11: (.58, .2), 12: (.42, .2), 15: (.75, .5), 16: (.25, .5), 17: (.76, .53), 18: (.24, .53), 19: (.77, .54), 20: (.23, .54),
          23: (.55, .5), 24: (.45, .5), 27: (.54, .9), 28: (.46, .9), 29: (.54, .93), 30: (.46, .93), 31: (.55, .95), 32: (.45, .95), **{int(k[1:]): v for k, v in moved.items()}}
    pts = [SimpleNamespace(x=at.get(i, (.5, .5))[0], y=at.get(i, (.5, .5))[1]) for i in range(33)]
    return pts, [SimpleNamespace(x=(p.x - .5) * 2, z=0.0) for p in pts]


def stands(points, picture=None, yaw=0.0):
    pts, seen_from_above = points
    lamp = SimpleNamespace(pose_tool=lambda: (SimpleNamespace(Image=lambda **k: None, ImageFormat=SimpleNamespace(SRGB=0)),
                                              SimpleNamespace(detect=lambda im: SimpleNamespace(pose_landmarks=[pts], pose_world_landmarks=[seen_from_above]))))
    said = {}
    casting.stands(np.full((600, 400, 3), 245, np.uint8) if picture is None else picture, yaw, lamp, lambda id_, title, ok, meaning, short: said.update({id_: (ok, short)}))
    return said


class Check(unittest.TestCase):
    def test_a_good_figure(self) -> None:
        self.assertEqual({k: v[0] for k, v in stands(figure()).items()}, {"whole": True, "stance": True, "ground": True})

    def test_a_hand_outside_the_picture(self) -> None:
        self.assertEqual(stands(figure(p19=(1.01, .54)))["whole"], (False, "Cut off"))

    def test_arms_at_the_body(self) -> None:
        self.assertEqual(stands(figure(p15=(.57, .5), p16=(.43, .5)))["stance"], (False, "Arms at the body"))

    def test_a_turned_figure(self) -> None:
        pts, above = figure()
        above[11].z, above[12].z = .1, -.1
        self.assertFalse(stands((pts, above))["stance"][0])
        self.assertFalse(stands(figure(), yaw=25.0)["stance"][0])

    def test_something_behind_the_figure(self) -> None:
        im = np.full((600, 400, 3), 245, np.uint8)
        im[:, 380:] = 120
        self.assertEqual(stands(figure(), im)["ground"], (False, "Background not plain"))

    def test_nobody_there(self) -> None:
        lamp = SimpleNamespace(pose_tool=lambda: (mock.MagicMock(), SimpleNamespace(detect=lambda im: SimpleNamespace(pose_landmarks=[]))))
        said = []
        casting.stands(np.zeros((600, 400, 3), np.uint8), 0.0, lamp, lambda *a: said.append(a[:3]))
        self.assertEqual(said, [("whole", "The whole figure", False)])

    def test_the_first_fault_is_named_and_a_small_head_is_said(self) -> None:
        bad = [{"id": "light", "ok": False, "short": "Lamp from the left"}, {"id": "ground", "ok": False, "short": "Background not plain"}]
        light = {"left_right": -20.0, "top_down": 3.0, "blown": 0.0}
        self.assertEqual((casting.done(bad, light, 300)["short"], casting.done(bad, light, 300)["large"]), ("Lamp from the left", False))
        self.assertTrue(casting.done([], light, 640)["large"])


class Stand(MiniMaxH3RunPodProvider):
    """Draws nothing, and remembers what it was asked for."""

    def __init__(self) -> None:
        self.asked = []

    def generate(self, req, config):
        self.asked.append(req)
        b = io.BytesIO()
        Image.new("RGB", (64, 96), (200, 180, 170)).save(b, "PNG")
        return GenerationJobOutput(png_bytes=b.getvalue(), width=64, height=96, model="stand-in", seed=req.seed, duration_s=.1, provider_meta={})


class Card(unittest.TestCase):
    def test_the_model_stays_on_a_48_gb_card(self) -> None:
        """H3 fills such a card. Emptying it before every picture loads the model again: 55 seconds a draft instead of 17."""
        from thrum_pipeline.playground import providers

        def asked(total: float) -> list[str]:
            calls = []
            seen = {"reachable": True, "vram_free_gb": .4, "vram_total_gb": total}
            with mock.patch.dict(os.environ, {"THRUM_OFFLINE": "0"}), mock.patch.object(providers, "get_h3_gpu_telemetry", return_value=seen), \
                    mock.patch.object(providers.requests, "post", side_effect=lambda url, **k: calls.append(url.rsplit("/", 1)[1]) or SimpleNamespace(status_code=400, text="enough")), \
                    self.assertRaises(Exception):
                providers.MiniMaxH3RunPodProvider().generate(GenerationJobInput(prompt="x", negative_prompt="", framing="full_body", quality_tier="draft", seed=1), {"endpoint_url": "http://card.test"})
            return calls

        self.assertEqual((asked(44.4), asked(79.6)), (["prompt"], ["free", "prompt"]))


class Larger(unittest.TestCase):
    """The same words and seed at a larger size have to show the same person, so the draft is drawn first and only the last step at the full size."""

    def graph(self, w: int, h: int, begin=(1664, 2496), **k) -> dict:
        from thrum_pipeline.playground.providers import MiniMaxH3RunPodProvider

        return MiniMaxH3RunPodProvider()._build_api_graph(prompt_text="x", uploaded_names=[], width=w, height=h, seed=7, **{"steps": 6, "sampler_kind": "lcm", "s_noise": 1.1, **k}, begin=begin)

    def test_five_steps_are_those_of_the_draft(self) -> None:
        g = self.graph(3328, 4992)
        self.assertEqual((g["20"]["inputs"]["width"], g["20"]["inputs"]["height"], g["21"]["inputs"]["noise_seed"], g["24a"]["inputs"]["step"]), (1664, 2496, 7, 5))
        self.assertEqual((g["42"]["inputs"]["width"], g["42"]["inputs"]["height"], g["46"]["inputs"]["sigmas"]), (3328, 4992, "0.3774, 0.0000"))
        self.assertAlmostEqual(g["23"]["inputs"]["s_noise_end"], .94)  # where the draft stands after five of its six steps
        self.assertEqual(g["26"]["inputs"]["samples"], ["47", 0])

    def test_the_draft_itself_and_other_settings_are_drawn_in_one_go(self) -> None:
        for g in (self.graph(1664, 2496), self.graph(3328, 4992, None), self.graph(3328, 4992, steps=8), self.graph(3328, 4992, sampler_kind="euler"), self.graph(3328, 4992, scheduler="bong_tangent")):
            self.assertEqual((g["26"]["inputs"]["samples"], g["25"]["inputs"]["sigmas"], "47" in g), (["25", 0], ["24", 0], False))


class Studio(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = PlaygroundStore(Path(self.tmp.name) / "playground")
        self.client, self.model = TestClient(create_app(store=self.store)), Stand()
        for p in (mock.patch.dict(PROVIDERS, {"minimax_h3": self.model}), mock.patch.object(casting, "read", side_effect=lambda *a, **k: dict(GOOD))):
            self.read = p.start()
            self.addCleanup(p.stop)
        self.id = self.store.create("Test", preset_id="blank_slate", dna_override={"frame": "female"}).id
        self.client.put(f"/api/projects/{self.id}", json={"active_provider": "minimax_h3", "positive_template": "a tall woman"})

    def done(self, reply) -> list[GenerationRecord]:
        self.assertEqual(reply.status_code, 200, reply.text)
        job, end = reply.json()["job"]["id"], time.monotonic() + 15
        while (got := self.client.get(f"/api/jobs/{job}").json()["job"])["status"] not in ("done", "error"):
            self.assertLess(time.monotonic(), end)
            time.sleep(.03)
        self.assertEqual(got["status"], "done", got.get("errors"))
        by = {g.id: g for g in self.store.load(self.id).generations}
        return [by[i] for i in got["generated_ids"]]

    def roll(self, **k) -> list[GenerationRecord]:
        return self.done(self.client.post(f"/api/projects/{self.id}/generate", json={"stage": "explore", "count": 1, "seed": 7, "seed_locked": True, **k}))

    def test_a_roll_has_its_look_and_its_check(self) -> None:
        g = self.roll()[0]
        self.assertEqual((g.style_preset, g.sheet_check["short"], g.drawn_with), ("sheets", "Ready for the sheets", []))
        self.assertIn("round white tent that glows evenly", self.model.asked[-1].prompt)

    def test_a_check_that_breaks_never_costs_the_roll(self) -> None:
        self.read.side_effect = RuntimeError("no reader")
        g = self.roll()[0]
        self.assertIsNone(g.sheet_check)
        self.assertTrue(self.store.resolve_asset_path(self.id, g.image_relpath).is_file())

    def test_high_res_sends_the_words_of_the_roll_to_the_letter(self) -> None:
        g = self.roll(style_preset="photoreal", include_studio_wear=False, coverage_mode="unobstructed_anatomy")[0]
        said = "words of an earlier version of the studio, with a window"
        proj = self.store.load(self.id)
        next(x for x in proj.generations if x.id == g.id).compiled_prompt = said
        self.store.save(proj)
        cand = self.store.load(self.id).candidates[0]
        ask = lambda **k: self.done(self.client.post(f"/api/projects/{self.id}/candidates/{cand.id}/promote", json={"quality_tier": "confirm", "use_parent_ref": False, **k}))
        big = ask()[0]
        self.assertEqual((self.model.asked[-1].prompt, self.model.asked[-1].seed, self.model.asked[-1].reference_paths, big.compiled_prompt), (said, 7, [], said))
        ask(custom_positive="a tall woman with a scar")
        self.assertIn("a scar", self.model.asked[-1].prompt)

    def test_the_other_half_of_an_old_pair_is_drawn_in_even_light(self) -> None:
        g = self.roll(style_preset="photoreal")[0]
        self.assertIn("window", self.model.asked[-1].prompt)
        other = self.done(self.client.post(f"/api/projects/{self.id}/generations/{g.id}/pair"))[0]
        self.assertEqual((other.style_preset, other.seed, other.coverage_mode), ("sheets", 7, "unobstructed_anatomy"))
        self.assertIn("round white tent that glows evenly", self.model.asked[-1].prompt)

    def test_grey_and_bare_are_still_rolled_together(self) -> None:
        got = self.roll(dual_grey_and_nude=True)
        self.assertEqual({g.coverage_mode for g in got}, {"minimal_neutral_cover", "unobstructed_anatomy"})
        self.assertEqual({(g.seed, g.pair_id, g.style_preset) for g in got}, {(7, got[0].pair_id, "sheets")})
        self.assertTrue(all(g.sheet_check for g in got))

    def test_an_old_roll_is_checked_when_it_is_asked_for_and_only_once(self) -> None:
        g = self.roll()[0]
        proj = self.store.load(self.id)
        next(x for x in proj.generations if x.id == g.id).sheet_check = None
        self.store.save(proj)
        self.read.reset_mock()
        url = f"/api/projects/{self.id}/generations/{g.id}/sheet-check"
        self.assertEqual([self.client.get(url).json()["check"]["ok"] for _ in range(2)], [True, True])
        self.assertEqual(self.read.call_count, 1)
        self.assertEqual(self.client.get(url.replace(g.id, "nobody")).status_code, 404)

    def test_locking_says_whether_the_sheets_can_be_drawn_from_it(self) -> None:
        got = self.roll(dual_grey_and_nude=True)
        cand = self.store.load(self.id).candidates[-1]
        said = self.client.post(f"/api/projects/{self.id}/candidates/{cand.id}/lock", json={"layer": "bare"}).json()["for_sheets"]
        self.assertIn(said["generation_id"], [g.id for g in got])
        self.assertTrue(said["check"]["ok"])


if __name__ == "__main__":
    unittest.main()
