"""A clean animation build must be able to prepare the dental observations."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tests.test_performance_refs import HeadArchive
from thrum_pipeline.sculpt.joint import person


class CrownBuild(HeadArchive, unittest.TestCase):
    def test_animation_commands_are_installed_with_the_pipeline(self):
        with patch.object(person, "ROOT", self.root):
            w = person.words(Path("workspace/joint/actor"), "v2", "actor-v2", "actor", "", "model")
            graph = person.animation_steps(w, self.root)
            for s in graph:
                for command in s.run:
                    self.assertTrue(command.startswith(person.HERE), command)
                    self.assertNotIn("/tools/base.py", command)
            step = next(s for s in graph if s.name == "crowns")
            self.assertIn("thrum_pipeline/sculpt/joint/dental_observations.py", step.reads)
            self.assertIn("dental_observations actor-v2=actor/v2 ", step.run[0].format(**w))
            self.assertTrue(step.run[0].endswith("/seen"))
            self.assertNotIn("--films", step.run[0])
            self.assertIn("workspace/studies/mouth/real/{id}/seen/base_mesh.npz", step.makes)

    def test_complete_plan_uses_the_same_code_for_film_observations(self):
        step = next(q for q in person.STEPS if q.name == "crowns")
        self.assertIn(person.HERE+"dental_observations", step.run[0])
        self.assertIn("thrum_pipeline/sculpt/joint/dental_observations.py", step.reads)
        self.assertIn("workspace/studies/teeth/real/{id}/films.json", step.reads)
        self.assertIn("workspace/studies/teeth/real/{id}/film/moments.npz", step.reads)

    def test_available_surface_changes_registration_and_invalidates_the_build(self):
        with patch.object(person, "ROOT", self.root):
            w = person.words(Path("workspace/joint/actor"), "v2", "actor-v2", "actor", "", "model")
            marker = self.root / "workspace/studies/speech/capture/actor/takes.json"
            marker.parent.mkdir(parents=True)
            take = dict(slate_sha256="e"*64, movie_sha256="a"*64)
            marker.write_text(json.dumps({"lines": {"greeting": take}}))
            home = self.root / w["V"]
            home.mkdir(parents=True)
            (home/"detail_rest.npy").touch()
            def graph():
                steps = person.animation_steps(w, self.root)
                return {s.name: s for s in steps}
            def binding(plan):
                commands = plan["captured speech"].run
                replay = [cmd for cmd in commands if "speech.replay " in cmd and " --measure " not in cmd]
                self.assertEqual(len(replay), 1)
                self.assertIn(" --measured-only", replay[0])
                for cmd in commands:
                    if " --measure " in cmd:
                        self.assertNotIn("--rest", cmd)
                return replay[0].format(**w)
            before = graph()
            self.assertIn("--rest " + w["V"] + "/detail_rest.npy", binding(before))
            (home/"form_rest.npy").touch()
            after = graph()
            self.assertIn("--rest " + w["V"] + "/form_rest.npy", binding(after))
            for stage in ("rig", "mouth", "expressions", "captured speech"):
                self.assertIn("{V}/form_rest.npy", after[stage].reads)
            self.assertIn("thrum_pipeline/sculpt/joint/lips_in.py", after["expressions"].reads)


class LowerTransfer(unittest.TestCase):
    def test_translation_and_rotation_about_a_displaced_pivot(self):
        from thrum_pipeline.sculpt.joint.dental_observations import lower_to
        from thrum_pipeline.sculpt.joint.mouth import turned

        centre = np.array([-.002, 1.49, .081])
        raw = centre + np.array([[.014, -.001, .022], [-.023, .017, .015], [-.025, .014, -.027]])
        bite = np.array([1.3, 2.8, .03, -1.7, 5., .21])
        low = np.array([-1., -6.5, 1.3, 17., -.05, -2.])
        r, t = lower_to(centre, bite, low)
        np.testing.assert_allclose(turned(raw, bite, centre) @ r.T+t, turned(raw, low, centre), atol=1e-14)
        np.testing.assert_allclose(r.T@r, np.eye(3), atol=1e-14)

    def test_incomplete_pose_is_rejected(self):
        from thrum_pipeline.sculpt.joint.dental_observations import lower_to

        with self.assertRaises(ValueError):
            lower_to(np.zeros(3), np.zeros(6), np.r_[np.zeros(5), np.nan])
