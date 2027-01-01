"""Sapiens2 normals and point maps for one photograph, whole and in overlapping native-resolution crops.

Every prediction is returned in our camera frame: x right, y up, z toward the camera.
"""

from __future__ import annotations

import gc

import cv2
import numpy as np
import torch

# Weights are Meta's, under the Sapiens2 License (accepted by the owner on 29 December 2026).
MODELS = {
    ("normal", "1b"): "3480505c6690732dfdc91e7078213dba14844ab3",
    ("normal", "5b"): "898f7c3a0273d3132028789d242257a0aa87314e",
    ("points", "1b"): "54215eb82a4d9cbeabdc5c2c2e1b09086212e6f1",
    ("points", "5b"): "75ccdf5a89f5d7e75c498dfd08c4b333a56a11ec",
}
NET_H, NET_W = 1024, 768
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
# Measured against rendered truth: the normals already use our axes, the points are x right, y down, z away.
FLIP = {"normal": np.array([1, 1, 1], np.float32), "points": np.array([1, -1, -1], np.float32)}


class Sapiens:
    def __init__(self, kind: str = "normal", size: str = "1b", dtype=torch.float16, times: int = 1) -> None:
        """`times`: 2 gives the network a picture of 2048 x 1536 in place of 1024 x 768. On a scanned head of known relief that brought out lines and pores of .6 to 1.2 mm better
        (.77 of 1 in place of .71) and left the broad shape as it was. It takes about four times as long."""
        import transformers
        from huggingface_hub import snapshot_download

        gpu = torch.cuda.is_available()
        repo = f"facebook/sapiens2-{'normal' if kind == 'normal' else 'pointmap'}-{size}"
        # A rented machine may fetch the weights; this one only ever reads its cache.
        path = snapshot_download(repo, revision=MODELS[kind, size], local_files_only=not gpu, allow_patterns=["*config.json", "model*.safetensors*"])
        cls = transformers.Sapiens2ForNormalEstimation if kind == "normal" else transformers.Sapiens2ForPointmapEstimation
        self.device = torch.device("cuda" if gpu else "mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype, self.kind, self.times = dtype, kind, times
        self.net = cls.from_pretrained(path, dtype=dtype, local_files_only=True).to(self.device).eval()

    @torch.inference_mode()
    def _forward(self, rgb: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(((rgb / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]).to(self.device, self.dtype)
        out = self.net(pixel_values=x)
        y = out.normals if self.kind == "normal" else out.pointmaps
        if self.kind == "points" and out.scales is not None:
            self.scale = float(out.scales.float().ravel()[0])
        return y[0].float().cpu().numpy().transpose(1, 2, 0) * FLIP[self.kind]

    def crop(self, rgb: np.ndarray, x0: float, y0: float, height: float) -> tuple[np.ndarray, np.ndarray]:
        """Predict one 3:4 crop. Returns the network-resolution map and the affine from net to image pixels."""
        s = height / (NET_H * self.times)
        M = np.array([[s, 0, x0 + 0.5 * s - 0.5], [0, s, y0 + 0.5 * s - 0.5]], np.float32)
        key = (id(rgb), round(s, 3))
        if s > 1.2 and getattr(self, "_blurred", (None,))[0] != key:
            self._blurred = (key, cv2.GaussianBlur(rgb, (0, 0), 0.45 * s), rgb)
        blur = self._blurred[1] if s > 1.2 else rgb
        edge = tuple(float(v) for v in np.median(np.concatenate([rgb[0], rgb[:, 0], rgb[:, -1]]), 0))
        inp = cv2.warpAffine(blur, M, (NET_W * self.times, NET_H * self.times), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=edge)
        return self._forward(inp.astype(np.float32)), M

    def close(self) -> None:
        del self.net
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()


def tiles(mask: np.ndarray) -> dict[str, list[tuple[float, float, float]]]:
    """Crops as (x0, y0, height): the whole frame, a body tier, and a fine tier over head, hands and feet."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    out = {"whole": [((w - h * 0.75) / 2, 0.0, float(h))], "body": [], "fine": []}
    for tier, frac in (("body", 0.5), ("fine", 0.25)):
        ch = h * frac
        cw = ch * 0.75
        top, bottom = y0 - 0.06 * ch, y1 + 0.06 * ch
        rows = max(1, int(np.ceil((bottom - top - ch) / (0.55 * ch))) + 1)
        for i in range(rows):
            ty = top + (bottom - top - ch) * (i / max(1, rows - 1))
            band = mask[max(0, int(ty)) : int(ty + ch)]
            cols = np.flatnonzero(band.any(0))
            if not len(cols):
                continue
            l, r = cols[0] - 0.06 * cw, cols[-1] + 0.06 * cw
            n = max(1, int(np.ceil((r - l - cw) / (0.6 * cw))) + 1)
            for j in range(n):
                tx = (l + r - cw) / 2 if n == 1 else l + (r - l - cw) * j / (n - 1)
                sub = mask[max(0, int(ty)) : int(ty + ch), max(0, int(tx)) : int(tx + cw)]
                if sub.size and sub.mean() > 0.04:
                    out[tier].append((float(tx), float(ty), float(ch)))
    return out


def add_crop(acc: np.ndarray, wsum: np.ndarray, pred: np.ndarray, M: np.ndarray) -> None:
    """Resample a crop onto image pixels and blend it in, with a weight that fades to zero at the crop edge."""
    h, w = wsum.shape
    net_h, net_w = pred.shape[:2]
    x0, y0 = max(0, int(M[0, 2])), max(0, int(M[1, 2]))
    x1, y1 = min(w, int(np.ceil(M[0, 2] + M[0, 0] * net_w)) + 1), min(h, int(np.ceil(M[1, 2] + M[1, 1] * net_h)) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    K = M.copy()
    K[:, 2] -= (x0, y0)
    size = (x1 - x0, y1 - y0)
    wy = np.sin(np.pi * (np.arange(net_h) + 0.5) / net_h) ** 2
    wx = np.sin(np.pi * (np.arange(net_w) + 0.5) / net_w) ** 2
    n = cv2.warpAffine(pred.astype(np.float32), K, size, flags=cv2.INTER_CUBIC if M[0, 0] > 1 else cv2.INTER_AREA)
    n /= np.maximum(1e-6, np.linalg.norm(n, axis=2, keepdims=True))
    a = cv2.warpAffine((wy[:, None] * wx[None]).astype(np.float32), K, size, flags=cv2.INTER_LINEAR)
    acc[y0:y1, x0:x1] += n * a[..., None]
    wsum[y0:y1, x0:x1] += a


def to_image(pred: np.ndarray, M: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Resample a net-resolution crop to image pixels, with a weight that fades to zero at the crop edge."""
    net_h, net_w = pred.shape[:2]
    wy = np.sin(np.pi * (np.arange(net_h) + 0.5) / net_h) ** 2
    wx = np.sin(np.pi * (np.arange(net_w) + 0.5) / net_w) ** 2
    h, w = shape
    full = cv2.warpAffine(pred.astype(np.float32), M, (w, h), flags=cv2.INTER_CUBIC if M[0, 0] > 1 else cv2.INTER_AREA)
    wt = cv2.warpAffine((wy[:, None] * wx[None]).astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR)
    return full, wt
