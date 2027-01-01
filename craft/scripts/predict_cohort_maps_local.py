"""Fast 100% Local Apple Silicon MPS Tiled Lotus-Normal-D + Mask + Depth Generator for Cohort Workspaces.

Uses locally cached `jingheya/lotus-normal-d-v1-1` (zero cloud/RunPod cost, `THRUM_OFFLINE=1` safe)
to generate `maps/{view}_{mask,normal,depth}.png` for any `workspace/sculpt-ready/cohort_*` folder.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thrum_pipeline.sculpt.normal_depth import decode_normal_map, integrate_normal_guided_depth

VIEWS = [
    "front", "front_west", "front_east", "above", "below",
    "west", "east", "back_west", "back_east", "back",
]
MAP_W, MAP_H = 1664, 2496


def extract_clean_mask(rgb: np.ndarray) -> np.ndarray:
    """Clean white-backdrop foreground mask with largest CC + internal-only small-hole fill."""
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(rgb.astype(np.float32) - bg[None, None, :], axis=2)
    fg = (dist > 14.0).astype(np.uint8)
    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if ncc <= 1:
        return fg > 0
    best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    mask = (lbl == best).astype(np.uint8)
    inv = (1 - mask).astype(np.uint8)
    ncc_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    border_labels = set(
        np.unique(np.concatenate([lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]])).tolist()
    )
    for lid in range(1, ncc_bg):
        if lid not in border_labels and int(st_bg[lid, cv2.CC_STAT_AREA]) < 800:
            mask[lbl_bg == lid] = 1
    return mask > 0


class LocalLotusNormal:
    def __init__(self, model_id: str = "jingheya/lotus-normal-d-v1-1") -> None:
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            self.dtype = torch.float16
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.dtype = torch.float16
        else:
            self.device = torch.device("cpu")
            self.dtype = torch.float32
        print(f"[Lotus Local] Loading {model_id} onto {self.device} ({self.dtype})...", flush=True)
        self.vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=self.dtype, local_files_only=True).to(self.device).eval()
        self.unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=self.dtype, local_files_only=True).to(self.device).eval()
        tok = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer", local_files_only=True)
        txt = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=self.dtype, local_files_only=True).to(self.device).eval()
        with torch.inference_mode():
            ids = tok([""], padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids.to(self.device)
            self.empty_embeds = txt(ids)[0].to(dtype=self.dtype)
        del tok, txt
        te = torch.tensor([[1.0, 0.0]], device=self.device, dtype=self.dtype)
        self.task_emb = torch.cat([torch.sin(te), torch.cos(te)], dim=-1)
        self.t = torch.tensor([999], device=self.device, dtype=torch.long)

    @torch.inference_mode()
    def predict_tile(self, rgb_np: np.ndarray, max_side: int = 896) -> np.ndarray:
        h0, w0 = rgb_np.shape[:2]
        scale = float(max_side) / float(max(h0, w0))
        nw = max(64, int(round(w0 * scale / 8.0)) * 8)
        nh = max(64, int(round(h0 * scale / 8.0)) * 8)
        resized = cv2.resize(rgb_np, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
        x = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=self.dtype)
        x = x / 127.5 - 1.0
        lat = self.vae.encode(x).latent_dist.mean * self.vae.config.scaling_factor
        pred_lat = self.unet(
            lat,
            self.t,
            encoder_hidden_states=self.empty_embeds,
            class_labels=self.task_emb,
            return_dict=False,
        )[0]
        out = self.vae.decode(pred_lat / self.vae.config.scaling_factor, return_dict=False)[0]
        n = out[0].float().permute(1, 2, 0).cpu().numpy()
        n = cv2.resize(n, (w0, h0), interpolation=cv2.INTER_LINEAR)
        n = n / np.maximum(1e-6, np.linalg.norm(n, axis=-1, keepdims=True))
        return n.astype(np.float32)

    def predict_multiscale(self, rgb_np: np.ndarray, mask_np: np.ndarray, view_name: str) -> np.ndarray:
        h, w = rgb_np.shape[:2]
        n_global = self.predict_tile(rgb_np, max_side=960)
        ys, xs = np.nonzero(mask_np)
        if len(xs) < 200:
            return n_global
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        bh = max(1, y1 - y0)
        cx = 0.5 * (x0 + x1)
        head_sel = ys < (y0 + int(0.16 * bh))
        hcx = float(np.median(xs[head_sel])) if np.any(head_sel) else cx

        tile_specs = [
            (-0.015, 0.165, hcx, 0.115, 1.00),
            (-0.020, 0.220, hcx, 0.175, 0.78),
            (0.11,   0.29,  cx,  0.28,  0.88),
            (0.20,   0.40,  cx,  0.26,  0.92),
            (0.34,   0.52,  cx,  0.25,  0.90),
            (0.42,   0.66,  cx,  0.28,  0.90),
            (0.60,   0.83,  cx,  0.22,  0.92),
            (0.78,   1.02,  cx,  0.22,  0.85),
        ]
        if view_name not in ("west", "east"):
            tile_specs.extend([
                (0.15, 0.44, cx - 0.27 * bh, 0.18, 0.88),
                (0.15, 0.44, cx + 0.27 * bh, 0.18, 0.88),
                (0.14, 0.34, float(x0) + 0.08 * bh, 0.115, 1.00),
                (0.14, 0.34, float(x1) - 0.08 * bh, 0.115, 1.00),
            ])
        else:
            hand_x = float(x0) + 0.08 * bh if view_name == "west" else float(x1) - 0.08 * bh
            tile_specs.append((0.18, 0.42, hand_x, 0.14, 0.92))

        accum = n_global * 0.24
        w_sum = np.full((h, w, 1), 0.24, dtype=np.float32)
        for yf0, yf1, tcx, hwf, bw in tile_specs:
            ty0, ty1 = max(0, int(round(y0 + yf0 * bh))), min(h, int(round(y0 + yf1 * bh)))
            tx0, tx1 = max(0, int(round(tcx - hwf * bh))), min(w, int(round(tcx + hwf * bh)))
            if (ty1 - ty0) < 96 or (tx1 - tx0) < 96:
                continue
            sub_m = mask_np[ty0:ty1, tx0:tx1]
            if int(sub_m.sum()) < 400:
                continue
            n_tile = self.predict_tile(rgb_np[ty0:ty1, tx0:tx1], max_side=768)
            th, tw = ty1 - ty0, tx1 - tx0
            wy = np.sin(np.pi * np.linspace(0.02, 0.98, th, dtype=np.float32)) ** 1.5
            wx = np.sin(np.pi * np.linspace(0.02, 0.98, tw, dtype=np.float32)) ** 1.5
            win = (wy[:, None] * wx[None, :])[..., None] * float(bw)
            H_cov = n_tile[sub_m].T @ n_global[ty0:ty1, tx0:tx1][sub_m]
            u_s, _, vt_s = np.linalg.svd(H_cov)
            R = vt_s.T @ u_s.T
            if np.linalg.det(R) < 0:
                vt_s[-1, :] *= -1.0
                R = vt_s.T @ u_s.T
            n_tile = (n_tile @ R.T).astype(np.float32)
            accum[ty0:ty1, tx0:tx1] += n_tile * win
            w_sum[ty0:ty1, tx0:tx1] += win

        fused = accum / np.maximum(1e-6, w_sum)
        fused /= np.maximum(1e-6, np.linalg.norm(fused, axis=-1, keepdims=True))
        return fused.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Local MPS tiled Lotus-Normal-D + mask + depth generator.")
    ap.add_argument("--slugs", default="darius,kenji,amara,bjorn,sofia,tariq,holdout_01_lin,holdout_02_mateo,holdout_03_helga")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    slugs = [s.strip() for s in args.slugs.split(",") if s.strip()]
    est = LocalLotusNormal()
    t_all = time.monotonic()

    for slug in slugs:
        ws = ROOT / "workspace" / "sculpt-ready" / f"cohort_{slug}"
        views_d = ws / "views"
        maps_d = ws / "maps"
        maps_d.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Local Lotus-Normal + Depth: {slug} ===", flush=True)
        for vn in VIEWS:
            vp = views_d / f"{vn}.png"
            if not vp.is_file():
                continue
            mp = maps_d / f"{vn}_mask.png"
            npth = maps_d / f"{vn}_normal.png"
            dp = maps_d / f"{vn}_depth.png"
            if not args.force and mp.is_file() and npth.is_file() and dp.is_file():
                print(f"  [{slug}/{vn:10s}] cached", flush=True)
                continue
            t0 = time.monotonic()
            rgb_raw = np.asarray(Image.open(vp).convert("RGB"), dtype=np.uint8)
            if rgb_raw.shape[1] != MAP_W or rgb_raw.shape[0] != MAP_H:
                rgb = cv2.resize(rgb_raw, (MAP_W, MAP_H), interpolation=cv2.INTER_AREA)
            else:
                rgb = rgb_raw
            mask = extract_clean_mask(rgb)
            Image.fromarray(mask.astype(np.uint8) * 255).save(mp)

            n = est.predict_multiscale(rgb, mask, vn)
            n_rgb = np.clip((n + 1.0) * 127.5, 0, 255).astype(np.uint8)
            n_rgb[~mask] = 0
            Image.fromarray(n_rgb).save(npth)

            n_cam = decode_normal_map(n_rgb, blur_sigma=0.22)
            _, d_u8 = integrate_normal_guided_depth(
                n_cam, mask, macro_depth=None, solve_max_side=1200, macro_weight=1.2e-4, min_nz=0.18, max_slope=4.5, occlusion_aware=True
            )
            Image.fromarray(np.stack([d_u8, d_u8, d_u8], axis=-1)).save(dp)
            print(f"  [{slug}/{vn:10s}] mask+normal+depth done in {time.monotonic()-t0:.1f}s", flush=True)
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    print(f"\nALL LOCAL COHORT MAPS DONE in {time.monotonic()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
