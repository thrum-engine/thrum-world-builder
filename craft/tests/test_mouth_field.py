"""Motion remains local to connected tissue before contact with the teeth."""
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint.mouth_field import binding, coordinates


def patch(n=9):
    u = np.linspace(-1., 1., n)
    x, y = np.meshgrid(u, u)
    p = .004*np.column_stack((x.ravel(), y.ravel(), np.zeros(n*n)))
    ids = np.arange(n*n).reshape(n,n)[:-1, :-1].ravel()
    f = np.concatenate([ids[:,None] + d for d in ((0,1,n), (n+1,n,1))])
    return p, f


def two_lips():
    # Opposite surfaces 40 microns apart, joined only through the lining.
    p, f = patch()
    n = len(p)
    ids = np.arange(n*2) * 2 + 19
    x = np.concatenate((p, p + (0.,0.,.00004)))
    faces = np.vstack((f, f+n))
    follow = np.zeros((2*n,4))
    follow[:n,1], follow[n:,2] = 1., 1.
    follow[:,3] = .004
    ends = p[[0,len(p)-1]]
    return ids, faces, x, follow, np.ones(len(x), bool), ends


def apply(rows, links, field):
    y = field.copy()
    for v, start, count in rows:
        idx, weight = links[start:start+count].T
        y[v] += weight @ (field[idx.astype(int)] - field[v])
    return y


class Surface(unittest.TestCase):
    def test_sliding_and_opposed_translation_do_not_mix(self):
        args = two_lips()
        ids = args[0]
        rows, links = binding(*args)
        self.assertEqual(len(rows), len(ids))
        self.assertEqual(rows.dtype, np.uint32)
        self.assertEqual(links.dtype, np.float32)
        self.assertGreater(len(links), 2*len(ids))
        field = np.zeros((ids.max()+1,3))
        half = len(ids)//2
        field[ids[:half]] = [.01,-.02,.03]
        field[ids[half:]] = [-.02,.03,-.01]
        np.testing.assert_array_equal(apply(rows, links, field), field)
        noisy = field.copy()
        tip = ids[half//2]
        noisy[tip,2] += .005
        bent = apply(rows, links, noisy)
        self.assertLess(bent[tip,2] - field[tip,2], .001)
        np.testing.assert_array_equal(bent[ids[half:]], field[ids[half:]])

    def test_rebuild_on_a_scaled_turned_head(self):
        ids, f, x, w, outer, ends = two_lips()
        a, b = binding(ids, f, x, w, outer, ends)
        turn = np.array([[0,1,0],[0,0,1],[1,0,0]])
        w[:,3] *= 2
        c, d = binding(ids, f, 2*x@turn, w, outer, 2*ends@turn)
        np.testing.assert_array_equal(a,c)
        np.testing.assert_allclose(b,d,atol=1.e-7)

    def test_affine_sheet_and_boundary(self):
        p, f = patch()
        fade = np.ones(len(p))
        fade[0] = 0.
        matrix = coordinates(p, f, .006, np.arange(len(p)), fade, ridge=1.e-9)
        self.assertAlmostEqual(matrix[0].sum(), 0.)
        linear = p @ np.array([3., 1., 2.]) + .04
        delta = matrix@linear - np.asarray(matrix.sum(axis=1)).ravel()*linear
        np.testing.assert_allclose(delta, 0., atol=1.e-8)

    def test_no_lining_and_no_out_of_bounds_gpu_links(self):
        ids, f, x, w, outer, ends = two_lips()
        outer[-8:] = False
        rows, links = binding(ids, f, x, w, outer, ends)
        self.assertFalse(np.isin(rows[:,0],ids[-8:]).any())
        self.assertFalse(np.isin(links[:,0],ids[-8:]).any())
        for broken in (ids + 2**24, ids[:-1], np.zeros_like(ids)):
            with self.assertRaises(ValueError):
                binding(broken, f, x, w, outer, ends)
        with self.assertRaises(ValueError):
            binding(ids, f-1, x, w, outer, ends)
        with self.assertRaises(ValueError):
            binding(ids, f, x, w, ~np.ones_like(outer), ends)
