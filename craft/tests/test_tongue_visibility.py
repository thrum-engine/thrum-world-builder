import unittest

import numpy as np

from thrum_pipeline.sculpt.joint.speech import lingual


def panel():
    label = np.zeros((48, 48), np.uint8)
    label[4:10, 4:44] = 25
    label[10:15, 4:44] = 27
    label[15:31, 4:44] = 28
    label[31:36, 4:44] = 26
    label[36:42, 4:44] = 24
    image = np.full((48, 48, 3), 155, np.uint8)
    t = np.linspace(0, 1, 16)[:, None, None]
    image[15:31] = [3, 5, 23] + t * [55, 60, 104]
    return image, label, (0, 0, 48), 24, 2


class VisibleTongue(unittest.TestCase):
    def test_lower_tongue_requires_a_clear_space_above(self):
        image, mask, *view = panel()
        self.assertTrue(lingual.below(image, mask, *view))
        for replacement in [image[15:31][::-1].copy(), [10, 15, 22], [8, 8, 8]]:
            image[15:31] = replacement
            self.assertFalse(lingual.below(image, mask, *view))

    def test_edge_mixture_and_missing_pixels_are_not_tongue(self):
        image, mask, *view = panel()
        mask[19:31] = 26
        self.assertFalse(lingual.below(image, mask, *view))
        mask[:]=0
        self.assertFalse(lingual.below(image, mask, *view))
        image, mask, *view = panel()
        image[15:31] = np.arange(16)[:,None,None]*12
        self.assertFalse(lingual.below(image, mask,*view))

    def test_off_centre_crop_and_a_bright_highlight(self):
        image, mask, _, x, mm = panel()
        image[18:23,22] = 255
        full = np.pad(image, ((11,2),(7,5),(0,0)))
        self.assertTrue(lingual.below(full, mask.repeat(2, 0).repeat(2, 1),
                                     (7,11,48), x+7, mm))

    def test_a_single_observation_cannot_move_a_syllable(self):
        t = np.arange(10)/25
        self.assertFalse(lingual.pack(t,[0,0,1,0,0,0,0,0,0,0]))
        self.assertEqual(lingual.pack(t,[0,0,1,1,0,0,1,1,1,0]),
                         {"tongueLow":[[.08,.12],[.24,.32]]})
        self.assertFalse(lingual.pack([0,.04,.08,.72,.76],[0,0,1,1,0]))
        with self.assertRaises(ValueError):
            lingual.pack([0,.04,.08],[1,1])
        with self.assertRaises(ValueError):
            lingual.pack([0,.04,.04],[0,1,1])

    def test_intervals_follow_the_motion_when_dubbed(self):
        from thrum_pipeline.sculpt.joint.speech import aperture
        values = np.zeros((6,aperture.COLUMNS))
        at = np.arange(6)/20
        source = {"film":"line", **aperture.pack(values, at),
                  **lingual.pack(at,[0,1,1,1,0,0])}
        timing = (np.array([.1,.2,.6]),np.array([0.,.1,.3]))
        other = aperture.transfer(source,{"film":"line"},timing)
        self.assertEqual(other["tongueLow"], [[.15,.3]])
        self.assertNotIn("tongueLow",aperture.transfer(source,{"film":"else"},timing))
        self.assertEqual(source["tongueLow"],[[.05,.15]])


    def test_blade_fraction_tracks_the_visible_height_and_ignores_exposure(self):
        for height in (5, 8, 11):
            for high in (90, 177):
                image, mask, *view = panel()
                image[15:31] = [3, 5, 17]
                image[31-height:31] = [high//2, high//2, high]
                # One reflection and two mixed rows next to the teeth.
                image[22:25, 20] = 238
                image[[15, 30]] = 210
                self.assertAlmostEqual(lingual.blade(image, mask, *view), height/16)
                self.assertAlmostEqual(lingual.blade(image, mask.repeat(2, 0).repeat(2, 1),
                                                    *view), height/16)

    def test_profile_clock_excludes_unconfirmed_frames_and_retimes_once(self):
        from thrum_pipeline.sculpt.joint.speech import aperture
        values = np.zeros((8, aperture.COLUMNS))
        at = np.arange(8)/20
        heights = np.array([.5, 0., .4, .45, .55, 0., .3, 0.])
        source = {"film": "line", **aperture.pack(values, at),
                  **lingual.pack(at, heights>0, heights=heights)}
        self.assertEqual(source["tongueBlade"], [[.1, .4], [.15, .45], [.2, .55]])
        timing = (np.array([.1, .2, .6]), np.array([0., .1, .3]))
        other = aperture.transfer(source, {"film": "line"}, timing)
        self.assertEqual(other["tongueBlade"], [[.2, .4], [.3, .45], [.4, .55]])
        self.assertEqual(other["tongueLow"], [[.2, .4]])
        self.assertNotIn("tongueBlade", aperture.transfer(source, {"film": "else"}, timing))

    def test_incomplete_profiles_cannot_drive_the_blade(self):
        at = np.arange(3)/24
        for wrong in ([.4, .5], [0., .4, .6], [.2, .3, np.nan], [1.01, .5, .5], [.5, .5, -.2]):
            with self.assertRaises(ValueError):
                lingual.pack(at, [1, 1, 1], heights=wrong)

    def test_old_recordings_can_supply_just_the_mouth(self):
        from pathlib import Path
        import tempfile
        from thrum_pipeline.sculpt.joint.speech import aperture
        with tempfile.TemporaryDirectory() as d:
            clip=Path(d)/'word.mov'
            clip.touch()
            clean, seg, target = aperture.files(clip,Path(d))
            clean.touch()
            values = np.ones((8,aperture.COLUMNS))
            np.savez(target,values=values,version=5)
            a,low=aperture.observations(clip,folder=Path(d))
            self.assertIsNone(low)
            np.testing.assert_array_equal(a,values)
            seen=np.arange(8)>5
            np.savez(target,values=values,version=aperture.VERSION,tongue=seen)
            np.testing.assert_array_equal(aperture.observations(clip,folder=Path(d))[1],seen)
            valid = seen*.41
            np.savez(target, values=values, version=aperture.VERSION, tongue=seen, blade=valid)
            np.testing.assert_array_equal(aperture.observed(clip, folder=Path(d))[2], valid)
            for broken in (valid[:-1], 1.-valid, valid*3):
                np.savez(target, values=values, version=aperture.VERSION, tongue=seen, blade=broken)
                with self.assertRaisesRegex(ValueError, "visible tongue"):
                    aperture.observed(clip, folder=Path(d))
            np.savez(target,values=values,version=aperture.VERSION,tongue=seen[:-1])
            with self.assertRaisesRegex(ValueError, "tongue"):
                aperture.observations(clip,folder=Path(d))

    def test_narrow_red_strip_rules_out_contact_without_inventing_a_height(self):
        image, mask, *view = panel()
        strips, heights = [], []
        for _ in range(3):
            heights.append(lingual.blade(image, mask, *view, strips=strips))
        mask[18:31] = 26
        for colour in ([55, 60, 110], [11, 12, 21], [128, 128, 128]):
            image[16] = colour
            heights.append(lingual.blade(image, mask, *view, strips=strips))
        image[16] = [55, 60, 110]
        mask[14] = 0
        heights.append(lingual.blade(image, mask, *view, strips=strips))
        self.assertEqual(heights[3:], [0.]*4)
        np.testing.assert_array_equal(lingual.clearance(heights, strips),
                                      [True, True, True, True, False, False, False])
        # Without three resolved views there is no reference colour.
        np.testing.assert_array_equal(lingual.clearance(heights[1:], strips[1:]),
                                      [True, True, False, False, False, False])
        with self.assertRaises(ValueError):
            lingual.clearance(heights, strips[1:])

    def test_thin_strips_follow_their_own_exposures_with_no_blade_samples(self):
        from thrum_pipeline.sculpt.joint.speech import aperture
        at = np.arange(6)/20
        source = {"film": "line", **aperture.pack(np.zeros((6,aperture.COLUMNS)), at),
                  "tongueClear": [[.05, .15]]}
        timing = (np.array([.1,.2,.6]), np.array([0.,.1,.3]))
        other = aperture.transfer(source, {"film":"line"}, timing)
        self.assertEqual(other["tongueClear"], [[.15, .3]])
        self.assertNotIn("tongueBlade", other)
        self.assertNotIn("tongueClear", aperture.transfer(source, {"film":"else"}, timing))

    def test_older_cameras_and_inconsistent_clearance_flags(self):
        from pathlib import Path
        import tempfile
        from thrum_pipeline.sculpt.joint.speech import aperture
        with tempfile.TemporaryDirectory() as d:
            clip = Path(d)/"word.mov"
            clip.touch()
            clean, _, target = aperture.files(clip, Path(d))
            clean.touch()
            seen = np.arange(8)>5
            values = np.ones((8,aperture.COLUMNS))
            np.savez(target, values=values, version=7, tongue=seen, blade=seen*.41)
            self.assertIsNone(aperture.tracking(clip, folder=Path(d))[3])
            for broken in (seen.astype(float), seen[:4], ~seen):
                np.savez(target, values=values, version=aperture.VERSION, tongue=seen, clearance=broken)
                with self.assertRaisesRegex(ValueError, "clearance"):
                    aperture.tracking(clip, folder=Path(d))
            clear = np.arange(8)>3
            np.savez(target, values=values, version=aperture.VERSION, tongue=seen, clearance=clear)
            np.testing.assert_array_equal(aperture.tracking(clip, folder=Path(d))[3], clear)
