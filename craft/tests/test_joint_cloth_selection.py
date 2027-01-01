import unittest

from thrum_pipeline.sculpt.joint.clothing.trial import selected_moves


class MovementSelection(unittest.TestCase):
    clips = {"stand": 1, "walk": 2, "sitdown": 3, "sit": 4}

    def test_page_spelling_is_accepted(self):
        self.assertEqual(selected_moves(self.clips, ["SitDown"]), {"stand": 1, "sitdown": 3})

    def test_typo_cannot_pass_by_testing_standing_only(self):
        with self.assertRaisesRegex(ValueError, "sitdwon"):
            selected_moves(self.clips, ["Walk", "SitDwon"])

    def test_full_suite_keeps_order_and_contents(self):
        self.assertEqual(list(selected_moves(self.clips, None).items()), list(self.clips.items()))
