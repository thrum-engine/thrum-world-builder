"""An extension limit changes the whole pose, including its neighbours and camera."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from thrum_pipeline.sculpt.joint.mocap.bounds import Lower
from thrum_pipeline.sculpt.joint.mocap.joints import Extension
from thrum_pipeline.sculpt.joint.mocap.solve import D, Rows


class Stops(unittest.TestCase):
    def test_banded_projection(self):
        random = np.random.default_rng(132)
        for f, k, s in ((1, 2, 0), (3, 3, 2), (25, 4, 0), (21, 5, 2)):
            limit = Lower([0, k-1])
            n = f*k + s
            # Construct many coupled systems. Reuse the active coordinates,
            # as we do when a previous iteration found a different support.
            for trial in range(10):
                H = Rows(f, k, s)
                A = np.eye(n)*.7
                g = np.zeros(n)
                for j in range(f):
                    span = slice(max(0,(j-2)*k), (j+1)*k)
                    J = random.normal(size=(k+2, n))
                    J[:, :span.start] = 0.
                    J[:, span.stop:f*k] = 0.
                    r = random.normal(size=k+2)
                    g += J.T @ r
                    A += J.T @ J
                T = torch.tensor
                H.g = T(g[:f*k].reshape(f, k))
                H.gS = T(g[f*k:])
                H.Hs = T(A[:f*k, f*k:].reshape(f, k, s))
                H.HS = T(A[f*k:, f*k:] - .7*np.eye(s))
                B = A[:f*k, :f*k] - .7*np.eye(f*k)
                for j in range(f):
                    for step, block in enumerate((H.H0, H.H1, H.H2)):
                        if j+step < f:
                            block[j] = T(B[j*k:(j+1)*k, (j+step)*k:(j+step+1)*k])
                normal = random.normal(size=n)
                H.across("heading", .53, T(normal[:f*k].reshape(f,k)), T(normal[f*k:]), 1.)
                A += np.outer(normal, normal)
                g += .53*normal
                bound = random.normal(size=(f,2)) * .2 - .05
                x, y = H.solve(torch.full((k,),.7,dtype=D), torch.full((s,),.7,dtype=D),
                               lower=limit, minimum=bound)
                v = np.r_[x.numpy().ravel(), y.numpy()]
                ix = (np.arange(f)[:,None]*k+np.array([0,k-1])).ravel()
                delta = v[ix] - bound.ravel()
                reaction = A @ v + g
                self.assertGreaterEqual(delta.min(), -1e-9)
                self.assertGreaterEqual(reaction[ix].min(), -1e-7)
                np.testing.assert_allclose(delta*reaction[ix], 0., atol=1e-8)
                np.testing.assert_allclose(np.delete(reaction,ix), 0., atol=1e-8)

    def test_fully_extended_with_variable_rest_and_side(self):
        rng = np.random.default_rng(39)
        def axes():
            z = Rotation.from_rotvec(rng.normal(size=3)*.06).apply([0,-1.,0])
            x = np.eye(3)[0] - z*z[0]
            x /= np.linalg.norm(x)
            return np.stack((x, np.cross(z,x), z))
        name = ["Left", "Right"]
        slots = {s+"Leg "+n: j*2+i for j,n in enumerate(("bend","side")) for i,s in enumerate(name)}
        for _ in range(6):
            frame = {s+n: axes() for s in name for n in ("UpLeg","Leg")}
            model = SimpleNamespace(body=SimpleNamespace(axes=frame),slot=slots)
            stop = Extension(model)
            th = torch.tensor(rng.uniform(-.13,.13,size=(6,4)))
            b = stop.limit(th).numpy()
            for i,s in enumerate(name):
                u, v, shin = frame[s+"Leg"]
                x, _, thigh = frame[s+"UpLeg"]
                for sign in (-1,0,1):
                    local = (b[:,i,None]+sign*.01)*u + th[:,i+2,None].numpy()*v
                    q = Rotation.from_rotvec(local).apply(shin)
                    flex = q @ np.cross(x,thigh)
                    if sign:
                        self.assertTrue(np.all(sign*flex > 0.))
                    else:
                        np.testing.assert_allclose(flex,0.,atol=2e-6)
