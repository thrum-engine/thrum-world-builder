"""What each pixel of a person shows: which part of the body, hair, or clothing. Sapiens2's 29 classes, read on this Mac.

    from .parts import Parts, FABRIC, SKIN
    labels = Parts().read(rgb)            # one class per pixel
    fabric = np.isin(labels, FABRIC)
"""

from __future__ import annotations

import gc

import cv2
import numpy as np

NAMES = ["background", "apparel", "eyeglass", "face_neck", "hair", "left_foot", "left_hand", "left_lower_arm", "left_lower_leg", "left_shoe", "left_sock",
         "left_upper_arm", "left_upper_leg", "lower_clothing", "right_foot", "right_hand", "right_lower_arm", "right_lower_leg", "right_shoe", "right_sock",
         "right_upper_arm", "right_upper_leg", "torso", "upper_clothing", "lower_lip", "upper_lip", "lower_teeth", "upper_teeth", "tongue"]
IS = {n: i for i, n in enumerate(NAMES)}
FABRIC = [IS[n] for n in ("apparel", "left_shoe", "left_sock", "right_shoe", "right_sock", "lower_clothing", "upper_clothing")]
SKIN = [i for i, n in enumerate(NAMES) if i not in (*FABRIC, IS["background"], IS["eyeglass"], IS["hair"])]
NET_H, NET_W = 1024, 768
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Parts:
    def __init__(self) -> None:
        import torch
        import transformers
        from huggingface_hub import snapshot_download

        from ...sculpt.joint.filmed import SEG, SEG_HERE

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        name, revision = SEG if self.device == "cuda" else SEG_HERE
        path = snapshot_download(name, revision=revision, local_files_only=self.device != "cuda", allow_patterns=["*.json", "model*.safetensors*"])
        self.dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.net = transformers.Sapiens2ForSemanticSegmentation.from_pretrained(path, dtype=self.dtype, local_files_only=True).to(self.device).eval()

    def _chances(self, rgb: np.ndarray, M: np.ndarray, edge: tuple, size: tuple[int, int]) -> np.ndarray:
        """Chance of every class over one 3:4 crop, at `size`. M leads from the network's pixels to the picture's."""
        torch = self.torch
        s = float(M[0, 0])
        look = cv2.GaussianBlur(rgb, (0, 0), 0.45 * s) if s > 1.2 else rgb
        x = cv2.warpAffine(look, M, (NET_W, NET_H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=edge).astype(np.float32) / 255
        with torch.inference_mode():
            said = self.net(pixel_values=torch.from_numpy(((x - MEAN) / STD).astype(np.float32).transpose(2, 0, 1)[None]).to(self.device, self.dtype)).logits.float()
            said = torch.nn.functional.interpolate(said, size=size, mode="bilinear", align_corners=False).softmax(1)[0]
        return said.cpu().numpy()

    def read(self, rgb: np.ndarray, *, fine: bool = True, most: int = 1600) -> np.ndarray:
        """Class of every pixel: the whole frame says which part it is, crops of half its height say where it ends."""
        h, w = rgb.shape[:2]
        k = min(1.0, most / h)
        gh, gw = round(h * k), round(w * k)
        edge = tuple(float(v) for v in np.median(np.concatenate([rgb[0], rgb[:, 0], rgb[:, -1]]), 0))
        tall = max(h, w / 0.75)
        crops = [((w - 0.75 * tall) / 2, (h - tall) / 2, tall, 1.0)]
        if fine:
            c = tall / 2
            for y in np.linspace(0, h - c, 3) if h > c else [(h - c) / 2]:
                for x in np.linspace(0, w - 0.75 * c, 2) if w > 0.75 * c * 1.15 else [(w - 0.75 * c) / 2]:
                    crops.append((float(x), float(y), c, 0.6))
        total = np.zeros((len(NAMES), gh, gw), np.float32)
        for x0, y0, tall_, weight in crops:
            s = tall_ / NET_H
            M = np.array([[s, 0, x0 + 0.5 * s - 0.5], [0, s, y0 + 0.5 * s - 0.5]], np.float32)
            nh, nw = max(2, round(tall_ * k)), max(2, round(0.75 * tall_ * k))
            got = self._chances(rgb, M, edge, (nh, nw)) * weight
            if weight < 1:  # a crop knows least at its rim
                got *= (np.sin(np.pi * (np.arange(nh) + 0.5) / nh)[:, None] * np.sin(np.pi * (np.arange(nw) + 0.5) / nw)[None])[None]
            oy, ox = round(y0 * k), round(x0 * k)
            a, b, c_, d = max(0, oy), min(gh, oy + nh), max(0, ox), min(gw, ox + nw)
            total[:, a:b, c_:d] += got[:, a - oy : b - oy, c_ - ox : d - ox]
        return cv2.resize(total.argmax(0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

    def close(self) -> None:
        del self.net
        gc.collect()
        if self.device == "mps":
            self.torch.mps.empty_cache()
        elif self.device == "cuda":
            self.torch.cuda.empty_cache()
