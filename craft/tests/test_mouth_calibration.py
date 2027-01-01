"""Camera response and tooth identifiers are shared by every subject."""
import unittest
import numpy as np
from thrum_pipeline.sculpt.joint import mouth_fit as fit, film


class Calibrate(unittest.TestCase):
    def test_white_balance_and_film_response(self):
        target = fit.rgb(np.array([72., 1.5, 10.]))
        skin = np.array([.34, .18, .16])
        light = np.array([.91, .82, .76])
        intensity = film.scene(film.shown(skin * light)) / skin
        recovered = film.scene(film.shown(target * light)) / intensity
        np.testing.assert_allclose(recovered, target, atol=1e-4)

    def test_shadow_is_not_a_stain(self):
        base = fit.rgb(np.array([72., 1.5, 10.]))
        other = fit.rgb(np.array([72., 3., 12.]))
        rows = [{13: base*.3, 21: base}, {13: other*.8}]
        a, b = [fit.chart(v, base) for v in (rows, rows[::-1])]
        np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(a[13], other, atol=1e-5)
        np.testing.assert_allclose(a[21], base, atol=1e-5)
        np.testing.assert_array_equal(a[33], base)
        self.assertEqual(a.shape, (49, 3))

    def test_invalid_sample_cannot_destroy_another_camera(self):
        base = fit.rgb(np.array([69., 2., 11.]))
        other = fit.rgb(np.array([69., 3., 12.]))
        rows = [{13: np.array([np.nan, 0., 0.]), 33: np.zeros(3)}, {13: other}]
        a = fit.chart(rows, base)
        np.testing.assert_allclose(a[13], other, atol=1e-5)
        np.testing.assert_array_equal(a[33], base)
        self.assertTrue(np.all(np.isfinite(a)))

    def test_equal_voice_per_take(self):
        from thrum_pipeline.sculpt.joint.mouth_calibration import balanced
        obs = [{"capture":k, "frames":n, "relative":[v]*3} for k,n,v in
               [("one",300,.95), ("two",7,.68), ("three",20,.72)]]
        for samples in (obs, [*obs, *[obs[0]]*10, None]):
            np.testing.assert_array_equal(balanced(samples), [.72]*3)
        self.assertIsNone(balanced([None]))
        with self.assertRaises(ValueError):
            balanced([{**obs[0], "relative":[0., .72, .87]}])

    def test_small_and_occluded_rows_do_not_supply_a_tint(self):
        from thrum_pipeline.sculpt.joint.mouth_calibration import core
        from thrum_pipeline.sculpt.joint.filmed import UPPER_TEETH
        mask = np.zeros((128,128), dtype="u1")
        centre = np.array([64.,64.])
        args = mask, [0,0,128], centre, 2., mask.shape
        self.assertIsNone(core(*args))
        mask[62:64,32:96] = UPPER_TEETH
        self.assertIsNone(core(*args))
        mask[58:70,32:96] = UPPER_TEETH
        v, u = core(*args)
        self.assertTrue(((58 < v)&(v < 69)&(np.abs(u-64)<12)).all())

    def test_sensor_channel_order_and_response(self):
        from thrum_pipeline.sculpt.joint.mouth_calibration import sample
        img = np.full((30,30,3), [110,121,176], dtype=np.uint8)
        img[0,0] = [159,172,198]
        where = np.array([0]), np.array([0])
        x = sample(img, where, np.array([[10.,9.], [12.,16.]]))
        expected = film.scene(film.linear(np.array([198,172,159]))) / film.scene(film.linear(np.array([176,121,110])))
        np.testing.assert_allclose(x, expected)
        self.assertIsNone(sample(img, where, np.array([[90.,-1.]])))

    def test_incident_light_is_read_on_the_correct_arch(self):
        from thrum_pipeline.sculpt.joint.filmed import LOWER_TEETH, UPPER_TEETH
        from thrum_pipeline.sculpt.joint.mouth_calibration import core
        labels = np.zeros((128,128), dtype="u1")
        labels[46:60, 25:103] = UPPER_TEETH
        labels[67:80, 25:103] = LOWER_TEETH
        args = labels, [0,0,128], np.array([64.,64.]), 2., labels.shape
        v, u = core(*args, lower=True)
        self.assertTrue(((67 < v) & (v < 79)).all())
        self.assertTrue((labels[core(*args)] == UPPER_TEETH).all())
        labels[67:80, 25:103] = 0
        self.assertIsNone(core(*args, lower=True))

    def test_one_colour_per_arch_and_one_vote_per_film(self):
        from thrum_pipeline.sculpt.joint.mouth_calibration import arch_colours, balanced
        skin = np.array([.50, .27, .23])
        target = [fit.rgb(np.array([L, 2., 11.])) for L in (68., 77.)]
        old = dict(capture='old', frames=30, relative=target[0]/skin)
        only = dict(capture='low', frames=0, lower=dict(frames=5, relative=target[1]/skin))
        both = dict(old, capture='both', lower=only["lower"])
        expected = dict(enamel_film=target[0].round(5).tolist(),
                        enamel_lower_film=target[1].round(5).tolist())
        self.assertEqual(arch_colours([old, None, only], skin), expected)
        self.assertEqual(arch_colours([both], skin), expected)
        self.assertEqual(arch_colours([None], skin), {})
        self.assertNotIn("enamel_lower_film", arch_colours([old], skin))
        dim = dict(capture='shade', frames=0, lower=dict(frames=100, relative=target[0]/skin))
        actual = balanced([old, only, dim, dim], lower=True)
        np.testing.assert_allclose(actual, np.mean(target, axis=0)/skin)
        with self.assertRaises(ValueError):
            balanced([dict(only, lower=dict(frames=1, relative=[.1, np.nan, .8]))], lower=True)
