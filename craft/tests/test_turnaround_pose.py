"""The mannequin takes the character's stance, and the gate reads limb heights without failing a rigid body."""

import io
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

from scripts import build_turnaround_mannequin as bm
from scripts import run_cohort_mannequin_turnarounds as run
from scripts.cohort_h3_manifest import COHORT_BY_SLUG
from thrum_pipeline.playground import turnaround_check as tc


def front_view(verts: np.ndarray, faces: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """Filled front outline of a posed body, 1200 px tall."""
    y0, y1 = verts[skin, 1].min(), verts[skin, 1].max()
    k = 1200 / (y1 - y0)
    p = np.stack([verts[:, 0] * k + 700, (y1 - verts[:, 1]) * k + 40], 1)
    im = np.zeros((1300, 1400), np.uint8)
    for tri in np.round(p[faces] * 16).astype(np.int32):
        cv2.fillConvexPoly(im, tri, 1, shift=4)
    return im > 0


class FrontFit(unittest.TestCase):
    def test_mannequin_takes_a_wider_stance(self):
        body = bm._get_gnm_body()
        beta = torch.zeros(len(body.adapter.identity_names))
        names = tuple(body.adapter.control_joint_names)
        rv = bm.build_open_forward_mannequin_rotvecs(names)
        for side, sign in (("left", 1), ("right", -1)):
            rv[names.index(f"{side}_shoulder"), 2] += sign * np.deg2rad(8)
        rest, joints = body.evaluate_neutral(beta)
        v = body.pose_lbs(rest, joints, rv).numpy()
        mask = front_view(v, body.skin_triangles_np, body.skin_mask_np)
        fit = bm.fit_mannequin_to_front(body, mask, None, beta, steps=120)
        self.assertGreater(fit["gap_before_mm"][1], 12)
        self.assertLess(fit["gap_mm"][0], 3)
        self.assertLess(fit["gap_mm"][1], 12)

    def test_feet_stay_side_by_side_and_the_head_tilts_to_the_chin(self):
        body = bm._get_gnm_body()
        beta = torch.zeros(len(body.adapter.identity_names))
        names = tuple(body.adapter.control_joint_names)
        rv = bm.build_open_forward_mannequin_rotvecs(names)
        for side, sign in (("left", 1), ("right", -1)):
            rv[names.index(f"{side}_leg"), 2] += sign * np.deg2rad(7)
        rest, joints = body.evaluate_neutral(beta)
        v = body.pose_lbs(rest, joints, rv).numpy()
        skin = body.skin_mask_np
        weights = body.weights_64.detach().cpu().numpy()

        def in_mm(verts):
            k = 1700 / np.ptp(verts[skin, 1])
            return np.stack([verts[:, 0], verts[skin, 1].max() - verts[:, 1]], 1) * k, verts[:, 2] * k

        p, z = in_mm(v)
        chin = bm._chin_vertex(p, z, skin & (weights[:, names.index("head")] > 0.5))
        goal = float(p[chin, 1]) + 15
        fit = bm.fit_mannequin_to_front(body, front_view(v, body.skin_triangles_np, skin), None, beta, steps=120, chin_y_mm=goal)
        rest, joints = body.evaluate_neutral(fit["beta"])
        p, z = in_mm(body.pose_lbs(rest, joints, fit["rotvecs"]).numpy())
        feet = [z[skin & (weights[:, names.index(f"{s}_foot")] > 0.5)].mean() for s in ("left", "right")]
        self.assertLess(abs(feet[0] - feet[1]), 25)
        self.assertAlmostEqual(float(p[chin, 1]), goal, delta=5)


class LimbHeights(unittest.TestCase):
    def test_reading_is_the_median_over_framings_less_the_view_bias(self):
        class P:
            def __init__(self, y):
                self.x, self.y, self.visibility = 0.5, y, 0.9

        class Noisy:
            calls = 0

            def detect(self, _image):
                Noisy.calls += 1
                y = 0.9 if Noisy.calls == 1 else 0.5  # one wild reading must not count
                return type("R", (), {"pose_landmarks": [[P(y)] * 33]})()

        mask = np.zeros((400, 300), bool)
        mask[50:350, 100:200] = True
        rgb = np.full((400, 300, 3), 255, np.uint8)
        with patch.object(tc, "_get_pose_detector", return_value=Noisy()):
            heights, seen = tc.read_limb_heights(rgb, mask, "west")
        self.assertEqual(Noisy.calls, 12)
        plain = heights[0] + tc.LANDMARK_VIEW_BIAS_MM["west"][0]
        self.assertAlmostEqual(heights[2], plain - 16, delta=0.2)
        self.assertAlmostEqual(plain, 850, delta=60)
        self.assertEqual(seen, [0.9] * 4)

    def test_limits_are_unchanged(self):
        t = tc.HARD_THRESHOLDS
        self.assertEqual((t["mirror_median_mm"], t["mirror_p90_mm"], t["body_width_pct"]), (3.0, 12.0, 3.0))
        self.assertEqual((t["elbow_spread_mm"], t["elbow_front_side_mm"]), (25.0, 20.0))
        self.assertEqual((t["wrist_spread_mm"], t["wrist_front_side_mm"]), (30.0, 25.0))


class MirrorAlignment(unittest.TestCase):
    """One size and shift for the whole figure is forgiven; a different shape is not."""

    def setUp(self):
        y = np.arange(1700.0)
        half = 90 + 45 * np.sin(y / 130) + np.where((y > 330) & (y < 860), 0.45 * (y - 330), 0)
        self.front = np.column_stack([-half, half * 0.96])

    def opposite(self, size=1.0, lift=0.0):
        y = np.arange(1700.0) * size + lift
        return np.column_stack([-np.interp(y, np.arange(1700.0), self.front[:, i]) / size for i in (1, 0)])

    def test_a_view_drawn_slightly_larger_passes_and_the_size_is_reported(self):
        got = tc.compare_mirrored_outlines(self.front, self.opposite(0.982, 14))
        self.assertTrue(got["passed"])
        self.assertGreater(got["drawn_median_mm"], 3.0)
        self.assertAlmostEqual(got["size_pct"], -1.8, delta=0.2)
        self.assertAlmostEqual(got["lift_mm"], 14, delta=2)

    def test_a_pair_that_agrees_is_left_as_drawn(self):
        got = tc.compare_mirrored_outlines(self.front, self.opposite())
        self.assertEqual((got["size_pct"], got["lift_mm"], got["median_mm"]), (0, 0, 0))

    def test_a_much_larger_view_still_fails(self):
        for size in (0.95, 0.97, 1.03, 1.05):
            self.assertFalse(tc.compare_mirrored_outlines(self.front, self.opposite(size))["passed"])

    def test_a_limb_out_of_place_or_a_wider_body_still_fails(self):
        arm = self.opposite()
        arm[330:860, 0] -= np.linspace(0, 40, 530)
        wide = self.opposite()
        wide += np.array([-6.0, 6.0])
        for b in (arm, wide):
            self.assertFalse(tc.compare_mirrored_outlines(self.front, b)["passed"])


class Rerolls(unittest.TestCase):
    def test_a_better_view_counts_beside_a_worse_pair(self):
        bad = {"median_mm": 16.0, "p90_mm": 72.9}
        before = {"a": bad, "b": {"median_mm": 6.0, "p90_mm": 41.0}}
        after = {"a": bad, "b": {"median_mm": 3.0, "p90_mm": 12.0}}
        self.assertLess(run.mirror_excess(after), run.mirror_excess(before))
        self.assertEqual(run.mirror_excess({"b": after["b"]}), 0.0)

    def test_best_combination_finds_the_set_that_agrees(self):
        def view(shift=0.0, wrist=750.0):
            edges = np.tile([-100.0, 100.0], (1700, 1))
            edges[300:900, 0] -= shift
            return {"edges": edges, "sound": True, "chin": 215.0, ("elbows", "left"): 560.0, ("elbows", "right"): 560.0, ("wrists", "left"): wrist, ("wrists", "right"): wrist}

        pool = {v: [view()] for v in ("front", "back", "west", "east", "front_west", "back_east", "front_east", "back_west")}
        pool["front_west"] = [view(shift=40), view(wrist=800), view()]
        self.assertEqual(run.best_combination(pool)["front_west"], 2)


class Light(unittest.TestCase):
    """A figure with three shades of skin, lit evenly or from one side."""

    def setUp(self):
        self.mask = np.zeros((1200, 800), bool)
        self.mask[100:1100, 250:550] = True
        self.skin = np.zeros((1200, 800, 3), np.float32)
        self.skin[self.mask] = (0.32, 0.18, 0.11)
        self.skin[100:1100:2, 250:550] *= 0.4  # fine dark and light detail

    def png(self, light=1.0):
        im = np.where(self.mask[..., None], self.skin * light, 1.0)
        buf = io.BytesIO()
        Image.fromarray(run._to_srgb8(im)).save(buf, format="PNG")
        return buf.getvalue()

    def read(self, png):
        return run._to_linear(np.asarray(Image.open(io.BytesIO(png)).convert("RGB")))

    def test_matching_the_skin_keeps_shadow_depth_and_the_backdrop(self):
        before = self.png()
        after = self.read(run._calibrate_png_bytes_to_hero_skin(before, (70.0, 140.0, 142.0)))
        before = self.read(before)
        self.assertLess(after[401, 400].sum(), 0.9 * before[401, 400].sum())  # it did darken
        for im in (before, after):
            self.assertAlmostEqual(float(im[400, 400, 1] / im[401, 400, 1]), 0.4, delta=0.02)
        self.assertTrue((after[:50] == 1).all())

    def test_side_light_is_evened_and_even_light_is_left_alone(self):
        side = 2.0 ** np.linspace(-0.5, 0.5, 300, dtype=np.float32)
        lamp = np.ones((1200, 800, 1), np.float32)
        lamp[:, 250:550, 0] = side
        with patch.object(tc, "segment_person_silhouette", return_value=(self.mask, None)):
            lit = self.read(run._even_side_light(self.png(lamp)))
            plain = self.read(run._even_side_light(self.png()))
        halves = lambda im: float(np.log2(im[300:900, 260:400, 1].mean() / im[300:900, 400:540, 1].mean()))
        self.assertLess(halves(self.read(self.png(lamp))), -0.45)
        self.assertLess(abs(halves(lit)), 0.12)
        self.assertAlmostEqual(float(lit[400, 400, 1] / lit[401, 400, 1]), 0.4, delta=0.03)  # detail stays
        self.assertLess(float(np.abs(plain - self.read(self.png())).max()), 0.01)


class Underwear(unittest.TestCase):
    def test_no_experiment_prompt_asks_for_a_nude(self):
        for slug in ("zuri", "henrik"):
            spec = COHORT_BY_SLUG[slug]
            prompts = [run.build_baseline_prompt(spec), run.build_front_prompt(spec), run.build_front_prompt(spec, from_baseline=False)]
            prompts += [run.build_other_view_prompt(spec, v) for v in run.VIEW_GEN_ORDER if v != "front"]
            for p in prompts:
                self.assertIn("nude", p)  # the final formula stays as it was
                q = run.in_underwear(p, spec.frame)
                self.assertNotIn("nude", q.lower())
                self.assertIn("mid-grey", q)

    def test_nude_and_underwear_prompts_differ_in_clothing_only(self):
        """An improvement tried in underwear must reach the final sets too."""
        clothing = [run.UNDERWEAR["female"], run.UNDERWEAR["male"], "The bra top has wide shoulder straps and a wide closed band across the back, and it looks the same from every side."]
        for spec in (s for s in COHORT_BY_SLUG.values() if s.split == "dev"):
            prompts = [run.build_baseline_prompt(spec), run.build_front_prompt(spec)]
            prompts += [run.build_other_view_prompt(spec, v) for v in run.VIEW_GEN_ORDER if v != "front"]
            for p in prompts:
                q = run.in_underwear(p, spec.frame)
                for words in clothing:
                    q = q.replace(words, "")
                q = q.replace("They wear only , exactly as in <Picture 1>.", "").replace("wear only", "")
                for words in ("nude, with natural bare skin", "nude with natural bare skin", "nude "):
                    p = p.replace(words, "")
                plain = lambda s: s.replace(".", " ").split()
                self.assertEqual(plain(p), plain(q))

    def test_holdouts_are_refused(self):
        spec = next(s for s in COHORT_BY_SLUG.values() if s.split == "sealed_holdout")
        with self.assertRaises(RuntimeError):
            run.run_character(spec, None, None, "", underwear=True)


if __name__ == "__main__":
    unittest.main()
