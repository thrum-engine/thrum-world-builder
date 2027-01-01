"""The flesh of a character it has never seen: joints found from the skin alone, fat that adds up, tendons where they belong."""

import unittest

import numpy as np
import torch

from thrum_pipeline.sculpt.joint.softbody.anatomy import layers
from thrum_pipeline.sculpt.joint.softbody import rig
from thrum_pipeline.sculpt.joint.softbody.cords import cords
from thrum_pipeline.sculpt.joint.softbody.mound import mound
from thrum_pipeline.sculpt.joint.softbody.subject import Subject, seat, topology


def stranger(rng: np.random.Generator, spread: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Skin and true joints of a random body."""
    top = topology()
    names = [top.skin.adapter.identity_names[i] for i in top.skin.identity]
    b = np.zeros(len(names))
    b[[k for k, n in enumerate(names) if "body" in n.lower()][:20]] = rng.normal(0, spread, 20)
    x, joints = (a.numpy().astype(float) for a in top.skin.rest(torch.as_tensor(b).float()))
    return x, np.vstack([joints, joints[top.at["Head"]]])


class SoftbodyTests(unittest.TestCase):
    def test_joints_are_where_the_skin_says(self) -> None:
        top, rng, off = topology(), np.random.default_rng(5), {}
        for _ in range(12):
            x, truth = stranger(rng)
            found, _ = seat(top, x, truth)
            for n in ("LeftLeg", "LeftUpLeg", "LeftForeArm", "LeftArm", "LeftHand"):
                off.setdefault(n, []).append(1000 * np.linalg.norm(found[top.at[n]] - truth[top.at[n]]))
            fingers = [j for j, n in enumerate(top.names) if "HandIndex" in n or "HandThumb" in n or n.endswith("ToeBase")]
            self.assertLess(np.abs(found[fingers] - truth[fingers]).max(), 1e-9)  # nails hang on these
        for n, most in dict(LeftLeg=9, LeftUpLeg=9, LeftForeArm=9, LeftArm=5, LeftHand=1).items():
            self.assertLess(np.median(off[n]), most, n)
            self.assertLess(max(off[n]), 20, n)

    def test_layers_and_tendons_on_a_stranger(self) -> None:
        x, truth = stranger(np.random.default_rng(11))
        ch, lay = layers(Subject.of("stranger", x, truth))
        self.assertAlmostEqual(lay.size["litres_by_site"], lay.size["litres_wanted"], delta=0.02 * lay.size["litres_wanted"])
        fat = lambda part, s, a: 1000 * lay.fat[ch.find(part, "Left", s, a)]
        self.assertGreater(fat("torso", 0.22, 14), 2 * fat("shank", 1.4, -35))  # belly over shin
        self.assertGreater(fat("torso", 0.02, 140), 2 * fat("thigh", 1.0, 0))  # seat over kneecap
        c = cords(ch, lay)
        self.assertEqual(len(c["names"]), 22)
        for i, n in enumerate(c["names"]):
            m = c["who"] == i
            self.assertGreater(m.sum(), 20, n)
            self.assertTrue(0.3 < c["amp"][m].max() < 6.5, n)
            side = top_x(ch, c["vertices"][m & (c["amp"] > 0.3)])
            self.assertGreater((side > -0.01).mean() if n.startswith("Left") else (side < 0.01).mean(), 0.95, n)

        # A hard landing swings soft flesh past skin that stays with its bone. Neighbours must not part, and most of the body must stay as soft as it is. A breast is left alone here: its skin holds it
        # while it swings, which check.mjs looks at.
        rows, hang, _ = rig.stuff(ch, lay)
        live, (tight, low, deep, breast) = rows[:, 7].astype(float), hang.astype(float).T
        load = low + low**3 / np.maximum(tight, 1e-9) ** 2
        sway = np.where(live > 0, np.maximum(rig.hangs((1 + rig.JOLT) * load, np.maximum(tight, 1e-9)) - low, low), 0)
        i, j = ch.top.edges.T
        far = np.linalg.norm(x[i] - x[j], axis=1)
        slack = rig.STEEP + (rig.FREE - rig.STEEP) * rig.smooth(ch.top, breast, 4)
        self.assertLess((np.abs(sway[i] - sway[j]) - (slack[i] + slack[j]) / 2 * far).max(), 1e-5)
        free = rig.even(ch, sway, live, slack)[live > 0]
        self.assertGreater(np.median(free), 0.999)  # nothing left to take away the second time
        self.assertGreater(1000 * np.percentile(sway[live > 0], 90), 8)

        # Fingers and toes end on their last bone, as the nails do.
        (share, last), t = rig.ends(ch), rig.tables(ch, lay)
        for p in np.flatnonzero(share == 1):
            self.assertEqual(t["bind_joint"][t["bind_start"][p] : t["bind_start"][p + 1]].tolist(), [last[p]])

    def test_a_breast_is_what_stands_out(self) -> None:
        """Whatever the rule calls breast is gone once that much is taken off, and it lies on the front of the chest only."""
        rng, seen = np.random.default_rng(3), 0
        for _ in range(4):
            x, truth = stranger(rng)
            ch, lay = layers(Subject.of("stranger", x, truth))
            high, under = mound(ch, lay)
            self.assertTrue((high >= 0).all() and (under <= lay.fat + 1e-9).all())
            t = ch.parts["torso"]
            self.assertEqual(high[(t.share < 0.5) | (np.abs(t.a) > 90)].max(), 0)
            if high.max() < 0.015:
                continue
            seen += 1
            flat, lay2 = layers(Subject.of("flat", x + lay.inward * high[:, None], truth))
            self.assertLess(mound(flat, lay2)[0].max(), 0.5 * high.max())
        self.assertGreater(seen, 0)


def top_x(ch, vertices: np.ndarray) -> np.ndarray:
    """How far to the left these vertices of the drawn body lie."""
    idx, w = ch.top.hang
    return ((ch.sub.x[idx, 0] * w).sum(1))[ch.top.source][vertices]


if __name__ == "__main__":
    unittest.main()
