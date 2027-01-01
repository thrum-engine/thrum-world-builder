"""The reader of pores goes over a large picture in bands, and must find what it would find in one piece."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from thrum_pipeline.sculpt.joint import skin_reader


class Bands(unittest.TestCase):
    def test_bands_read_what_the_whole_reads(self):
        r, mm = np.random.default_rng(3), 0.1
        high, wide = 420, 200
        rgb = np.clip(r.normal(170, 12, (high, wide, 3)), 0, 255).astype(np.uint8)
        y, x = np.mgrid[:high, :wide] / 60.0
        coarse = np.dstack([0.3 * np.sin(x), 0.3 * np.cos(y), np.ones((high, wide))])
        coarse = (coarse / np.linalg.norm(coarse, axis=2, keepdims=True)).astype(np.float32)
        coarse[:, :25] = 0  # beside her
        torch.manual_seed(1)
        net = skin_reader.Net().eval()
        with torch.no_grad():
            for p in net.parameters():
                p.add_(0.02 * torch.randn_like(p))  # one that says something
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(skin_reader, "device", return_value="cpu"):
            weights = Path(folder) / "weights.pt"
            torch.save(net.state_dict(), weights)
            whole = skin_reader.read(weights, rgb, coarse, mm, tile=1024)
            one = skin_reader.read(weights, rgb, coarse, mm, tile=256, edge=64)
        self.assertEqual(whole.shape, (high, wide, 3))
        self.assertGreater(float(np.abs(whole).mean()), 1e-4)
        self.assertEqual(float(np.abs(whole[:, :20]).max()), 0.0, "nothing where she is not")
        self.assertLess(float(np.abs(whole - one).mean()), 0.15 * float(np.abs(whole).mean()))


if __name__ == "__main__":
    unittest.main()
