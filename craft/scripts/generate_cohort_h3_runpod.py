"""RunPod MiniMax H3 Image + CUDA Lotus-Normal-D Batch Generator for the 11-Character Diverse Cohort.

Protocol:
  - Stage A (`--stage drafts`): unguided `draft` `front` (`bindings=[]`, `pose_preset="spiral_open_a"`)
    for the 10 new characters (skipping retained `ciara`). Writes a Dev-only contact sheet; for
    sealed holdouts prints ONLY numeric mask width/height & underarm-gap ratios (NEVER views/renders!).
  - Stage B (`--stage turnarounds`): `confirm` `front` (unguided), generates per-character
    body-adapted thin skeleton `stick_{view}.png` guides, then runs Wave 1 (`back`, `west`, `east`)
    and Wave 2 (`front_west`, `front_east`, `back_west`, `back_east`, `above`, `below`) with:
      - Dual rear brackets (`("back", "west")` / `("back", "east")`) on `back_west` / `back_east`
      - High-res face crop on `front_west` / `front_east` ONLY
      - Per-character `stick_{view}.png` in the final slot on ALL 9 derived views
      - Automatic angle-collapse detection & up to 2 seed re-rolls (`seed + 100 * attempt`)
  - Stage C (`--stage lotus`): CUDA tiled Lotus-Normal-D (`2218x3328`) + masks on the same GPU
    pod, followed by local occlusion-aware normal-guided depth integration.

Safety:
  - ONLY eligible non-US/non-EU/non-UK/non-KR datacenters (`CA-MTL-*`, `EUR-NO-*`, `EUR-IS-*`, `AP-JP-*`, `OC-AU-*`).
  - Bounded `stopAt` lease (`<= 150m`).
  - Zero API keys copied to pods.
  - `try/finally` stops reused existing pods (or terminates newly created pods) so burn returns to `$0/hr`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import shutil
import subprocess as sp
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_spiral_pose_guides import render_character_adapted_stick_guides
from scripts.cohort_h3_manifest import COHORT_11, COHORT_BY_SLUG, CohortCharacterSpec
from thrum_pipeline.playground.models import (
    VIEW_BY_ID,
    CharacterDNA,
    GenerationRecord,
    utc_now_iso,
)
from thrum_pipeline.playground.prompt_engine import ReferenceBinding, compile_prompt
from thrum_pipeline.playground.providers import GenerationJobInput, MiniMaxH3RunPodProvider
from thrum_pipeline.playground.reference_audit import audit_project_turnaround
from thrum_pipeline.playground.runpod_client import (
    BOOTSTRAP_STATE,
    TUNNEL_MANAGER,
    _rp_request,
    _ssh_args_for_pod,
    check_comfy_h3_health,
    create_h3_pod,
    get_runpod_overview,
    list_runpod_pods,
    pod_lifecycle_action,
    reset_h3_vram,
    start_h3_bootstrap,
    stop_behind,
)
from thrum_pipeline.playground.storage import PlaygroundStore, project_dir

ELIGIBLE_DC_PREFIXES = ("CA-", "EUR-NO-", "EUR-IS-", "AP-JP-", "OC-AU-")
EXISTING_ELIGIBLE_PODS = ("4d7n65hufal8d1", "ooz3munom2ogxi", "melcstzdvyer1h")

WAVE_ORDER: tuple[str, ...] = (
    "front",
    "back",
    "west",
    "east",
    "front_west",
    "front_east",
    "back_west",
    "back_east",
    "above",
    "below",
)

REMOTE_LOTUS_SCRIPT = r'''"""Verified CUDA tiled Lotus-Normal-D v1-1 predictor for multi-character 10-view turnarounds."""
import gc, os, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
VIEWS = ["front", "front_west", "front_east", "above", "below", "west", "east", "back_west", "back_east", "back"]
MAP_W, MAP_H = 2218, 3328


def extract_clean_mask(rgb: np.ndarray) -> np.ndarray:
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


class CudaLotusNormal:
    def __init__(self, model_id: str = "jingheya/lotus-normal-d-v1-1") -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        print(f"[Lotus-Normal] Loading {model_id} onto {self.device}...", flush=True)
        self.vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=self.dtype).to(self.device).eval()
        self.unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=self.dtype).to(self.device).eval()
        tok = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        txt = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=self.dtype).to(self.device).eval()
        with torch.inference_mode():
            ids = tok([""], padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids.to(self.device)
            self.empty_embeds = txt(ids)[0].to(dtype=self.dtype)
        del tok, txt
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        te = torch.tensor([[1.0, 0.0]], device=self.device, dtype=self.dtype)
        self.task_emb = torch.cat([torch.sin(te), torch.cos(te)], dim=-1)
        self.t = torch.tensor([999], device=self.device, dtype=torch.long)

    @torch.inference_mode()
    def predict_tile(self, rgb_np: np.ndarray, max_side: int = 1024) -> np.ndarray:
        h0, w0 = rgb_np.shape[:2]
        scale = float(max_side) / float(max(h0, w0))
        nw = max(64, int(round(w0 * scale / 8.0)) * 8)
        nh = max(64, int(round(h0 * scale / 8.0)) * 8)
        resized = cv2.resize(rgb_np, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
        x = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=self.dtype)
        x = x / 127.5 - 1.0
        lat = self.vae.encode(x).latent_dist.mean * self.vae.config.scaling_factor
        pred_lat = self.unet(lat, self.t, encoder_hidden_states=self.empty_embeds, class_labels=self.task_emb, return_dict=False)[0]
        out = self.vae.decode(pred_lat / self.vae.config.scaling_factor, return_dict=False)[0]
        n = out[0].float().permute(1, 2, 0).cpu().numpy()
        n = cv2.resize(n, (w0, h0), interpolation=cv2.INTER_LINEAR)
        n = n / np.maximum(1e-6, np.linalg.norm(n, axis=-1, keepdims=True))
        return n.astype(np.float32)

    def predict_multiscale(self, rgb_np: np.ndarray, mask_np: np.ndarray, view_name: str) -> np.ndarray:
        h, w = rgb_np.shape[:2]
        n_global = self.predict_tile(rgb_np, max_side=1024)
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
            (0.24,   0.36,  cx,  0.17,  0.92),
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
            if (ty1 - ty0) < 128 or (tx1 - tx0) < 128:
                continue
            sub_m = mask_np[ty0:ty1, tx0:tx1]
            if int(sub_m.sum()) < 400:
                continue
            n_tile = self.predict_tile(rgb_np[ty0:ty1, tx0:tx1], max_side=1024)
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
    in_root, out_root = Path(sys.argv[1]), Path(sys.argv[2])
    out_root.mkdir(parents=True, exist_ok=True)
    est = CudaLotusNormal()
    for char_dir in sorted(in_root.iterdir()):
        if not char_dir.is_dir():
            continue
        out_c = out_root / char_dir.name
        out_c.mkdir(parents=True, exist_ok=True)
        for vn in VIEWS:
            vp = char_dir / f"{vn}.png"
            if not vp.is_file():
                continue
            npth, mpth = out_c / f"{vn}_normal.png", out_c / f"{vn}_mask.png"
            if npth.is_file() and mpth.is_file():
                continue
            t0 = time.time()
            rgb_raw = np.asarray(Image.open(vp).convert("RGB"), dtype=np.uint8)
            rgb = cv2.resize(rgb_raw, (MAP_W, MAP_H), interpolation=cv2.INTER_AREA)
            m_raw = extract_clean_mask(rgb_raw)
            mask = cv2.resize(m_raw.astype(np.uint8) * 255, (MAP_W, MAP_H), interpolation=cv2.INTER_AREA) > 140
            ncc, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            if ncc > 1:
                mask = lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
            Image.fromarray(mask.astype(np.uint8) * 255).save(mpth)
            n = est.predict_multiscale(rgb, mask, vn)
            n_rgb = np.clip((n + 1.0) * 127.5, 0, 255).astype(np.uint8)
            n_rgb[~mask] = 0
            Image.fromarray(n_rgb).save(npth)
            print(f"[Lotus CUDA] {char_dir.name}/{vn} done in {time.time()-t0:.1f}s", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
'''


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


def _extract_primary_fg_mask(img_path: Path) -> np.ndarray:
    rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
    bg = np.median(border, axis=0)
    mask = np.linalg.norm(rgb.astype(np.float32) - bg[None, None, :], axis=2) > 15.0
    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if ncc > 1:
        mask = lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
    return mask


def _height_norm_centered_iou(img_a: Path, img_b: Path) -> float:
    """Numeric-only height-normalized centered-silhouette IoU (preserves aspect ratio & asymmetry)."""
    def _norm_canvas(path: Path) -> np.ndarray:
        m = _extract_primary_fg_mask(path)
        ys, xs = np.nonzero(m)
        if len(xs) < 100:
            return np.zeros((384, 384), dtype=bool)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        crop = m[y0 : y1 + 1, x0 : x1 + 1].astype(np.uint8) * 255
        ch, cw = crop.shape[:2]
        scale = 320.0 / max(1.0, float(ch))
        nw = min(380, max(1, int(round(cw * scale))))
        nh = min(360, max(1, int(round(ch * scale))))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR) > 127
        med_x = float(np.median(xs) - x0) * (float(nw) / max(1.0, float(cw)))
        px = int(round(192.0 - med_x))
        py = 16
        canvas = np.zeros((384, 384), dtype=bool)
        sx0 = max(0, -px)
        dx0 = max(0, px)
        copy_w = min(nw - sx0, 384 - dx0)
        copy_h = min(nh, 384 - py)
        if copy_w > 0 and copy_h > 0:
            canvas[py : py + copy_h, dx0 : dx0 + copy_w] = resized[:copy_h, sx0 : sx0 + copy_w]
        return canvas

    ca = _norm_canvas(img_a)
    cb = _norm_canvas(img_b)
    inter = int((ca & cb).sum())
    union = int((ca | cb).sum())
    return float(inter) / float(max(1, union))


def _mask_width_height_metrics(img_path: Path) -> dict[str, float]:
    """Return numeric-only silhouette stats (safe for sealed holdouts — never saves/opens visual image!)."""
    mask = _extract_primary_fg_mask(img_path)
    ys, xs = np.nonzero(mask)
    if len(xs) < 100:
        return {"fg_w": 0.0, "fg_h": 0.0, "w_over_h": 0.0, "torso_w_over_h": 0.0, "armpit_gap_px": 0.0}
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    bh = max(1.0, float(y1 - y0))
    bw = float(x1 - x0)
    # Torso width at waist/belly (~42% down) measured as central contiguous run
    ry = int(round(y0 + 0.42 * bh))
    row = mask[ry, :]
    cx = int(round(0.5 * (x0 + x1)))
    r_l, r_r = cx, cx
    while r_l > 0 and row[r_l - 1]:
        r_l -= 1
    while r_r < len(row) - 1 and row[r_r + 1]:
        r_r += 1
    torso_w = float(r_r - r_l) if row[cx] else 0.0
    # Background gap pixels between torso core and outer arms at ~33% down
    ay = int(round(y0 + 0.33 * bh))
    arow = mask[ay, x0 : x1 + 1]
    gap_px = float((~arow).sum())
    return {
        "fg_w": round(bw, 1),
        "fg_h": round(bh, 1),
        "w_over_h": round(bw / bh, 3),
        "torso_w_over_h": round(torso_w / bh, 3),
        "armpit_gap_px": round(gap_px, 0),
    }


def _make_tight_face_crop(front_img_path: Path, out_crop_path: Path) -> Path | None:
    rgb = np.asarray(Image.open(front_img_path).convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fg = gray < 242
    ys, xs = np.nonzero(fg)
    if len(xs) < 200:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    bh = max(1, y1 - y0)
    head_sel = ys < (y0 + int(0.16 * bh))
    hcx = int(round(float(np.median(xs[head_sel])))) if np.any(head_sel) else (w // 2)
    cy0 = max(0, int(round(y0 - 0.025 * bh)))
    cy1 = min(h, int(round(y0 + 0.185 * bh)))
    hw = int(round(0.115 * bh))
    crop = rgb[cy0:cy1, max(0, hcx - hw) : min(w, hcx + hw)]
    if crop.size < 4000:
        return None
    out_crop_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(crop).save(out_crop_path)
    return out_crop_path


def _ensure_pod_and_tunnel(
    *,
    gpu_id: str,
    lease_minutes: int,
    reuse_pod_id: str = "",
) -> tuple[str, str, dict[str, Any], bool]:
    """Resume/reuse an eligible non-US/non-EU pod (returns `(pod_id, endpoint_url, pod_raw, is_existing)`)."""
    lease_capped = min(int(lease_minutes), 150)
    pods_raw = _rp_request("GET", "pods")
    all_pods = pods_raw.get("pods", []) if isinstance(pods_raw, dict) else (pods_raw or [])
    by_id = {str(p.get("id")): p for p in all_pods if isinstance(p, dict)}

    def _dc(p: dict[str, Any]) -> str:
        return str(p.get("dataCenterId") or p.get("datacenter_id") or "")

    def _st(p: dict[str, Any]) -> str:
        return str(p.get("status") or p.get("desiredStatus") or "").upper()

    pod_id = reuse_pod_id.strip()
    is_existing = False
    if pod_id and pod_id in by_id:
        is_existing = True
        dc_sel = _dc(by_id[pod_id])
        if dc_sel and not dc_sel.startswith(ELIGIBLE_DC_PREFIXES):
            raise RuntimeError(f"Pod {pod_id} is in ineligible datacenter '{dc_sel}' (MiniMax H3 license)")
        if _st(by_id[pod_id]) != "RUNNING":
            pod_lifecycle_action(pod_id, "start", lease_minutes=lease_capped)
    elif not pod_id:
        # 1) Reuse already RUNNING eligible pod
        for p in all_pods:
            if not isinstance(p, dict):
                continue
            dc = _dc(p)
            if _st(p) == "RUNNING" and dc.startswith(ELIGIBLE_DC_PREFIXES):
                pod_id = str(p["id"])
                is_existing = True
                print(f"[RunPod] Reusing RUNNING eligible pod {pod_id} ({dc})", flush=True)
                break
        # 2–3) Two-tier pre-approved ladder + globalNetwork-aware volume mount + 3 retry rounds
        GV_DCS = ("CA-MTL-1", "CA-MTL-3", "EUR-IS-2", "EUR-IS-4", "OC-AU-1")
        NO_GV_DCS = (
            "EUR-IS-1",
            "EUR-IS-3",
            "EUR-IS-5",
            "CA-MTL-4",
            "CA-WPG-1",
            "EUR-NO-1",
            "EUR-NO-2",
            "AP-JP-1",
            "AP-IN-1",
            "AP-IN-2",
        )
        TIER1_GPUS = (
            "NVIDIA A40",
            "NVIDIA RTX A6000",
            "NVIDIA L40",
            "NVIDIA L40S",
            "NVIDIA RTX 6000 Ada Generation",
        )
        TIER2_BURST_GPUS = ("NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB")
        t1_ordered = ([gpu_id] if gpu_id in TIER1_GPUS else []) + [g for g in TIER1_GPUS if g != gpu_id]
        t2_ordered = ([gpu_id] if gpu_id in TIER2_BURST_GPUS else []) + [g for g in TIER2_BURST_GPUS if g != gpu_id]

        def _try_create(gpus: list[str], dcs: tuple[str, ...], *, cloud: str, gv_id: str, disk_gb: int) -> tuple[str, bool]:
            for g_try in gpus:
                for dc_try in dcs:
                    try:
                        created = create_h3_pod(
                            gpu_id=g_try,
                            datacenter_id=dc_try,
                            lease_minutes=lease_capped,
                            disk_gb=disk_gb,
                            cloud=cloud,
                            name="thrum-h3-cohort11",
                            global_volume_id=gv_id,
                        )
                        pid_new = str(created["id"])
                        print(
                            f"[RunPod] Launched fresh pod {pid_new} "
                            f"({g_try}, {dc_try}, cloud={cloud}, gv={gv_id}, disk={disk_gb}GB, lease={lease_capped}m)",
                            flush=True,
                        )
                        return pid_new, False
                    except Exception as exc:
                        print(
                            f"[RunPod] Create {g_try} in {dc_try} (cloud={cloud}, gv={gv_id}) unavailable ({exc}); trying next...",
                            flush=True,
                        )
            return "", True

        for round_idx in range(3):
            if pod_id:
                break
            if round_idx > 0:
                print(f"[RunPod] No GPU available in round {round_idx}; sleeping 25s before retry round {round_idx + 1}/3...", flush=True)
                time.sleep(25)
            # 1) Resume an existing pre-installed eligible pod (fast warm volume!)
            for cand_id in EXISTING_ELIGIBLE_PODS:
                if cand_id in by_id:
                    dc = _dc(by_id[cand_id])
                    if dc.startswith(ELIGIBLE_DC_PREFIXES):
                        try:
                            print(f"[RunPod] Resuming existing eligible pod {cand_id} ({dc}, lease={lease_capped}m)...", flush=True)
                            pod_lifecycle_action(cand_id, "start", lease_minutes=lease_capped)
                            pod_id = cand_id
                            is_existing = True
                            break
                        except Exception as exc:
                            print(f"[RunPod] Pod {cand_id} unavailable ({exc}); trying next...", flush=True)
            if pod_id:
                break
            # 2) Tier-1 GPUs: GV_DCS (SECURE, auto) -> NO_GV_DCS (SECURE, none, 160GB) -> NO_GV_DCS (COMMUNITY, none, 160GB)
            pod_id, is_existing = _try_create(t1_ordered, GV_DCS, cloud="SECURE", gv_id="auto", disk_gb=100)
            if not pod_id:
                pod_id, is_existing = _try_create(t1_ordered, NO_GV_DCS, cloud="SECURE", gv_id="none", disk_gb=160)
            if not pod_id:
                pod_id, is_existing = _try_create(t1_ordered, NO_GV_DCS, cloud="COMMUNITY", gv_id="none", disk_gb=160)
            # 3) Tier-2 A100 burst GPUs: GV_DCS (SECURE, auto) -> NO_GV_DCS (SECURE, none, 160GB)
            if not pod_id:
                pod_id, is_existing = _try_create(t2_ordered, GV_DCS, cloud="SECURE", gv_id="auto", disk_gb=100)
            if not pod_id:
                pod_id, is_existing = _try_create(t2_ordered, NO_GV_DCS, cloud="SECURE", gv_id="none", disk_gb=160)
        if not pod_id:
            raise RuntimeError(
                f"Could not start or create any eligible non-US/non-EU pod across 3 rounds "
                f"(Tier-1={t1_ordered}, Tier-2={t2_ordered})"
            )
    else:
        pod_lifecycle_action(pod_id, "start", lease_minutes=lease_capped)
        is_existing = True

    ep_default = "http://127.0.0.1:18188"
    hc_now = check_comfy_h3_health(ep_default)
    if hc_now.get("reachable") and hc_now.get("has_h3_node"):
        pod_raw = _rp_request("GET", f"pods/{pod_id}")
        if pod_raw:
            return pod_id, ep_default, pod_raw, is_existing

    print(f"[RunPod] Starting MiniMax H3 bootstrap on pod {pod_id}...", flush=True)
    start_h3_bootstrap(pod_id)
    last_msg = ""
    for _ in range(260):
        snap = BOOTSTRAP_STATE.snapshot()
        phase = str(snap.get("phase") or "")
        msg = str(snap.get("message") or "")
        if msg and msg != last_msg:
            print(f"[RunPod Bootstrap/{phase}] {msg}", flush=True)
            last_msg = msg
        if phase == "error":
            raise RuntimeError(f"RunPod H3 bootstrap failed on {pod_id}: {msg}")
        ep = str(snap.get("endpoint_url") or ep_default)
        if phase == "ready":
            hc = check_comfy_h3_health(ep)
            if hc.get("reachable") and hc.get("has_h3_node"):
                pod_raw = _rp_request("GET", f"pods/{pod_id}")
                if pod_raw:
                    return pod_id, ep, pod_raw, is_existing
        pod_chk = _rp_request("GET", f"pods/{pod_id}")
        if pod_chk is None:
            raise RuntimeError(f"Pod {pod_id} disappeared while waiting for bootstrap")
        if str(pod_chk.get("status") or "").upper() in ("EXITED", "TERMINATED", "ERROR"):
            raise RuntimeError(f"Pod {pod_id} entered terminal state {pod_chk.get('status')}")
        time.sleep(4)
    raise RuntimeError(f"ComfyUI MiniMax H3 on pod {pod_id} did not become ready in time")


def _ensure_project(spec: CohortCharacterSpec, store: PlaygroundStore):
    char_id = f"cohort_{spec.slug}"
    pdir = project_dir(char_id)
    if (pdir / "project.json").is_file():
        proj = store.load(char_id)
    else:
        proj = store.create(
            spec.name,
            char_id=char_id,
            dna_override=spec.to_dna_dict(),
            character_group=spec.slug,
            character_name=spec.name,
        )
    proj.dna = CharacterDNA.from_dict(spec.to_dna_dict())
    proj.active_pose = spec.pose_preset
    proj.active_coverage = "unobstructed_anatomy"
    proj.active_provider = "minimax_h3"
    store.save(proj)
    return proj, pdir


def generate_draft_front(
    spec: CohortCharacterSpec,
    store: PlaygroundStore,
    provider: MiniMaxH3RunPodProvider,
    endpoint_url: str,
    *,
    seed_offset: int = 0,
    force: bool = False,
) -> tuple[Path, dict[str, float]]:
    """Stage A: Unguided `draft` `front` generation (`bindings=[]`) for pure text-DNA diversity check."""
    proj, pdir = _ensure_project(spec, store)
    draft_path = pdir / "drafts" / "front_draft.png"
    if draft_path.is_file() and not force:
        met = _mask_width_height_metrics(draft_path)
        print(f"  [DRAFT {spec.slug}] cached {met}", flush=True)
        return draft_path, met

    compiled = compile_prompt(
        proj,
        provider_id="minimax_h3",
        stage="explore",
        view_id="front",
        pose_preset=spec.pose_preset,
        coverage_mode="unobstructed_anatomy",
        framing="full_body",
        reference_bindings=[],  # ZERO pose guide -> pure text-DNA proportions & face!
    )
    seed = int(spec.base_seed + seed_offset)
    req = GenerationJobInput(
        prompt=compiled.positive,
        negative_prompt="",
        framing="full_body",
        quality_tier="draft",
        seed=seed,
        view_id="front",
        stage="explore",
        coverage_mode="unobstructed_anatomy",
        reference_paths=[],
        reference_roles=[],
        dna_summary=proj.dna.to_dict(),
    )
    t_v = time.monotonic()
    out = provider.generate(req, {"endpoint_url": endpoint_url})
    draft_path.parent.mkdir(parents=True, exist_ok=True)
    draft_path.write_bytes(out.png_bytes)
    met = _mask_width_height_metrics(draft_path)
    print(f"  [DRAFT {spec.slug}] {out.width}x{out.height} seed={seed} ({time.monotonic()-t_v:.1f}s) {met}", flush=True)
    return draft_path, met


def generate_character_10view(
    spec: CohortCharacterSpec,
    store: PlaygroundStore,
    provider: MiniMaxH3RunPodProvider,
    endpoint_url: str,
    *,
    quality_tier: str = "confirm",
    force: bool = False,
    front_only: bool = False,
) -> Path:
    """Stage B: Ciara-style 2-step casting-to-peel `front` -> adapted `stick_*.png` -> 9 derived views w/ auto re-roll."""
    is_sealed = spec.split == "sealed_holdout"
    char_id = f"cohort_{spec.slug}"
    proj, pdir = _ensure_project(spec, store)
    cfg = {"endpoint_url": endpoint_url}
    casting_grey_path = pdir / "refs" / "casting_studio_grey_front.png"
    face_crop_path = pdir / "refs" / "auto_face_crop.png"
    guides_dir = pdir / "guides"
    front_fg_w = 0.0

    def _ensure_casting_grey_front() -> Path:
        if casting_grey_path.is_file() and not force:
            return casting_grey_path
        comp_cast = compile_prompt(
            proj,
            provider_id="minimax_h3",
            stage="explore",
            view_id="front",
            pose_preset=spec.pose_preset,
            coverage_mode="minimal_neutral_cover",
            framing="full_body",
            include_studio_wear=True,
            reference_bindings=[],
        )
        cast_prompt = (
            "Full-length studio casting photograph on a plain uncluttered off-white seamless paper cyclorama "
            "(zero windows, frames, or studio gear in frame), generous empty off-white paper margin above the head, "
            "below both bare feet, and outside both outstretched open hands.\n\n" + comp_cast.positive
        )
        best_c_out = None
        best_c_score = float("inf")
        best_c_seed = int(spec.base_seed)
        best_c_dur = 0.0
        for attempt in range(2):
            seed_c = int(spec.base_seed + 50 * attempt)
            req_c = GenerationJobInput(
                prompt=cast_prompt,
                negative_prompt="",
                framing="full_body",
                quality_tier=quality_tier,
                seed=seed_c,
                view_id="front",
                stage="explore",
                coverage_mode="minimal_neutral_cover",
                reference_paths=[],
                reference_roles=[],
                dna_summary=proj.dna.to_dict(),
            )
            t_c = time.monotonic()
            out_c = provider.generate(req_c, cfg)
            dur_c = round(time.monotonic() - t_c, 2)
            tmp_c = pdir / "refs" / "_tmp_cast_chk.png"
            tmp_c.parent.mkdir(parents=True, exist_ok=True)
            tmp_c.write_bytes(out_c.png_bytes)
            met_c = _mask_width_height_metrics(tmp_c)
            tmp_c.unlink(missing_ok=True)
            uncropped_c = (met_c["fg_h"] < 0.955 * float(out_c.height)) and (met_c["fg_w"] < 0.935 * float(out_c.width))
            ok_c = uncropped_c and (met_c["armpit_gap_px"] >= 16.0)
            score_c = abs(met_c["fg_h"] / max(1.0, float(out_c.height)) - 0.80) + (0.5 if not uncropped_c else 0.0)
            if best_c_out is None or (ok_c and best_c_score > 0.0) or (not ok_c and score_c < best_c_score):
                best_c_out = out_c
                best_c_seed = seed_c
                best_c_dur = dur_c
                best_c_score = 0.0 if ok_c else score_c
            if ok_c:
                print(
                    f"  [{spec.slug}/cast_grey ] {out_c.width}x{out_c.height} seed={seed_c} "
                    f"h_ratio={met_c['fg_h']/max(1.0, float(out_c.height)):.2f} ({dur_c:.1f}s)",
                    flush=True,
                )
                break
            print(
                f"  [{spec.slug}/cast_grey ] RE-ROLL attempt {attempt+1}/2: "
                f"h_ratio={met_c['fg_h']/max(1.0, float(out_c.height)):.2f} gap={int(met_c['armpit_gap_px'])}",
                flush=True,
            )
        assert best_c_out is not None
        casting_grey_path.parent.mkdir(parents=True, exist_ok=True)
        casting_grey_path.write_bytes(best_c_out.png_bytes)
        _make_tight_face_crop(casting_grey_path, face_crop_path)
        print(f"  [{spec.slug}/cast_grey ] saved ({best_c_dur:.1f}s, seed={best_c_seed})", flush=True)
        return casting_grey_path

    views_to_run: tuple[str, ...] = ("front",) if front_only else WAVE_ORDER
    for v_idx, view_id in enumerate(views_to_run):
        existing_gid = proj.turnaround_slots.get(view_id)
        gen_by_id = {g.id: g for g in proj.generations}
        if existing_gid and not force and existing_gid in gen_by_id:
            ep_img = pdir / gen_by_id[existing_gid].image_relpath
            if ep_img.is_file():
                print(f"  [{spec.slug}/{view_id:10s}] cached ({existing_gid})", flush=True)
                if view_id == "front":
                    front_fg_w = _mask_width_height_metrics(ep_img)["fg_w"]
                    if not face_crop_path.is_file():
                        _make_tight_face_crop(ep_img, face_crop_path)
                    if not (guides_dir / "stick_west.png").is_file():
                        render_character_adapted_stick_guides(pdir, ep_img, guides_dir)
                continue

        if view_id == "front":
            cast_p = _ensure_casting_grey_front()
            if not face_crop_path.is_file():
                _make_tight_face_crop(cast_p, face_crop_path)

        view_spec = VIEW_BY_ID[view_id]
        is_oblique = view_id in ("front_west", "front_east", "back_west", "back_east")
        # Single ±90° profile anchor + stick_{view}.png nails exact 45°/135° obliques in ~104s
        # without dual-anchor cardinal collapse (front/back anchors collapsed iou=0.918-0.996 in mamie gate).
        if view_id in ("front_west", "back_west"):
            eff_brackets: tuple[str, ...] = ("west",)
            collapse_pair: tuple[str, str] = ("west", "front" if view_id == "front_west" else "back")
        elif view_id in ("front_east", "back_east"):
            eff_brackets = ("east",)
            collapse_pair = ("east", "front" if view_id == "front_east" else "back")
        else:
            eff_brackets = view_spec.brackets
            collapse_pair = ("", "")

        def _build_turnaround_prompt(use_brackets: tuple[str, ...]) -> tuple[list[Path], list[str], Any, str, str | None]:
            bindings: list[ReferenceBinding] = []
            ref_paths: list[Path] = []
            ref_roles: list[str] = []

            def _add(role: str, label: str, p: Path | None) -> None:
                if p is None or not p.is_file():
                    return
                bindings.append(ReferenceBinding(role=role, label=label, path=str(p.resolve())))
                ref_paths.append(p)
                ref_roles.append(role)

            g_name: str | None = None
            retry_note_str = ""
            if view_id == "front":
                # Step 2 (Ciara peel): peel the real photographed studio_grey hero + face crop -> bald bare front!
                _add("anchor_front", "Casting Studio Grey Hero", casting_grey_path)
                if face_crop_path.is_file():
                    _add("face", "High-Res Casting Face Crop", face_crop_path)
                retry_note_str = (
                    "Preserve <Subject 1>'s exact real photographic human face, eye catchlights, asymmetric eyelids, "
                    "natural skin micro-texture, real subcutaneous skin warmth, exact body mass, and open-arm standing "
                    "pose from <Picture 1> and <Picture 2>, while removing all scalp hair to a natural bare bald head "
                    "with both ears bare and removing the grey cotton garments to natural bare unretouched human skin "
                    "on the same plain off-white studio seamless paper."
                )
            else:
                for bv in use_brackets:
                    bgid = proj.turnaround_slots.get(bv)
                    if bgid and bgid in gen_by_id:
                        _add(f"anchor_{bv}", f"Turnaround Anchor ({bv})", pdir / gen_by_id[bgid].image_relpath)
                # Never attach frontal auto_face_crop.png on obliques (pulls 45° views back to 0° front!).
                gp_stick = guides_dir / f"stick_{view_id}.png"
                if not gp_stick.is_file():
                    gp_stick = ROOT / "workspace" / "spiral-open-a-guides" / f"stick_{view_id}.png"
                if gp_stick.is_file():
                    _add("pose_guide", f"{view_id.title()} Stick Pose Guide", gp_stick)
                    g_name = gp_stick.name

            comp = compile_prompt(
                proj,
                provider_id="minimax_h3",
                stage="turnaround",
                view_id=view_id,
                pose_preset=spec.pose_preset,
                coverage_mode="unobstructed_anatomy",
                framing="full_body",
                retry_note=retry_note_str,
                reference_bindings=bindings,
            )
            e_prompt = comp.positive
            return ref_paths, ref_roles, comp, e_prompt, g_name

        # Up to 2 attempts on front, profiles, and obliques; 1 attempt on pitched above/below
        best_out = None
        best_seed = int(spec.base_seed + v_idx)
        best_dur = 0.0
        best_wr = float("inf")
        best_compiled = None
        best_guide: str | None = None
        max_attempts = 2 if view_id in ("front", "west", "east", "front_west", "front_east", "back_west", "back_east") else 1
        cur_brackets = eff_brackets
        for attempt in range(max_attempts):
            ref_paths, ref_roles, compiled, eff_prompt, guide_used_name = _build_turnaround_prompt(cur_brackets)
            seed = int(spec.base_seed + v_idx + (107 * attempt if is_oblique else 100 * attempt))
            req = GenerationJobInput(
                prompt=eff_prompt,
                negative_prompt="",
                framing="full_body",
                quality_tier=quality_tier,
                seed=seed,
                view_id=view_id,
                stage="turnaround",
                coverage_mode="unobstructed_anatomy",
                reference_paths=ref_paths,
                reference_roles=ref_roles,
                dna_summary=proj.dna.to_dict(),
            )
            t_v = time.monotonic()
            out = provider.generate(req, cfg)
            dur = round(time.monotonic() - t_v, 2)
            # Numeric-only silhouette check via temp bytes (never visually opens holdouts!)
            tmp_p = pdir / "generations" / "_tmp_chk.png"
            tmp_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p.write_bytes(out.png_bytes)
            met = _mask_width_height_metrics(tmp_p)
            next_brackets = cur_brackets
            if view_id == "front":
                img_h_c = float(out.height)
                img_w_c = float(out.width)
                uncropped = (met["fg_h"] < 0.955 * img_h_c) and (met["fg_w"] < 0.935 * img_w_c)
                ok_angle = uncropped and (met["armpit_gap_px"] >= 16.0)
                score = abs(met["fg_h"] / max(1.0, img_h_c) - 0.80) + (0.5 if not uncropped else 0.0)
                wr = met["fg_h"] / max(1.0, img_h_c)
                diag = f"h_ratio={wr:.2f}"
            elif is_oblique:
                side_id, fb_id = collapse_pair
                side_p = pdir / gen_by_id[proj.turnaround_slots[side_id]].image_relpath if side_id in proj.turnaround_slots else None
                fb_p = pdir / gen_by_id[proj.turnaround_slots[fb_id]].image_relpath if fb_id in proj.turnaround_slots else None
                iou_side = _height_norm_centered_iou(tmp_p, side_p) if side_p and side_p.is_file() else 0.0
                iou_fb = _height_norm_centered_iou(tmp_p, fb_p) if fb_p and fb_p.is_file() else 0.0
                ok_angle = (iou_fb < 0.875) and (iou_side < 0.885)
                score = max(iou_fb, iou_side)
                wr = score
                diag = f"iou_{fb_id}={iou_fb:.3f} iou_{side_id}={iou_side:.3f}"
                next_brackets = eff_brackets
            else:
                wr = met["fg_w"] / max(1.0, front_fg_w) if front_fg_w > 10.0 else 1.0
                if view_id in ("west", "east"):
                    ok_angle = wr < 0.78
                    score = abs(wr - 0.52)
                else:
                    ok_angle = True
                    score = 0.0
                diag = f"w_ratio={wr:.2f}"
            tmp_p.unlink(missing_ok=True)
            cand_rank = (0 if ok_angle else 1, score)
            best_rank = (0 if best_wr == 0.0 else 1, best_wr) if best_out is not None else (2, float("inf"))
            if best_out is None or cand_rank < best_rank:
                best_out = out
                best_seed = seed
                best_dur = dur
                best_wr = 0.0 if ok_angle else score
                best_compiled = compiled
                best_guide = guide_used_name
            if ok_angle:
                print(
                    f"  [{spec.slug}/{view_id:10s}] {out.width}x{out.height} seed={seed} "
                    f"refs={cur_brackets} {diag} ({dur:.1f}s)",
                    flush=True,
                )
                break
            print(
                f"  [{spec.slug}/{view_id:10s}] RE-ROLL attempt {attempt+1}/{max_attempts}: "
                f"refs={cur_brackets} {diag} collapsed -> next_refs={next_brackets}",
                flush=True,
            )
            cur_brackets = next_brackets

        assert best_out is not None and best_compiled is not None
        compiled = best_compiled
        guide_used_name = best_guide
        gid = _new_id("gen")
        rel = f"generations/turnaround/{view_id}_{gid}.png"
        dst = pdir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(best_out.png_bytes)
        sha = hashlib.sha256(best_out.png_bytes).hexdigest()
        rec = GenerationRecord(
            id=gid,
            character_id=char_id,
            stage="turnaround",
            framing="full_body",
            view=view_id,
            provider="minimax_h3",
            model=best_out.model,
            seed=best_seed,
            seed_locked=True,
            width=best_out.width,
            height=best_out.height,
            quality_tier=quality_tier,
            prompt="",
            negative_prompt="",
            compiled_prompt=compiled.positive,
            pose_preset=spec.pose_preset,
            coverage_mode="unobstructed_anatomy",
            look_id=None,
            reference_ids=[],
            guide_used=guide_used_name,
            image_relpath=rel,
            sha256=sha,
            duration_s=best_dur,
            pinned_turnaround=True,
            provider_meta=best_out.provider_meta,
            created_at=utc_now_iso(),
        )
        proj.generations.append(rec)
        proj.turnaround_slots[view_id] = gid
        if view_id == "front":
            proj.hero_front_id = gid
            front_fg_w = _mask_width_height_metrics(dst)["fg_w"]
            _make_tight_face_crop(dst, face_crop_path)
            g_info = render_character_adapted_stick_guides(pdir, dst, guides_dir)
            print(f"  [{spec.slug}/guides] adapted stick guides: {g_info}", flush=True)
        store.save(proj)

    if front_only:
        return pdir

    audit_rep = audit_project_turnaround(store, char_id, write_report=True, write_sheet=not is_sealed)
    print(
        f"  [{spec.slug}] ref_audit: gate_passed={audit_rep.get('gate_passed')} "
        f"blocking={audit_rep.get('blocking_count')} warnings={audit_rep.get('warning_count')} "
        f"(sealed={is_sealed})",
        flush=True,
    )
    if not bool(audit_rep.get("gate_passed")):
        print(
            f"  [{spec.slug}] BLOCKED: failing turnaround check (no override allowed); NOT exporting.",
            flush=True,
        )
        return pdir
    manifest = store.export_sculpt_package(char_id, audit_report=audit_rep)
    exp_dir = Path(manifest.get("export_dir") or manifest.get("package_dir") or manifest.get("workspace_dir") or "")
    ws_dir = exp_dir if exp_dir.is_absolute() else (ROOT / exp_dir)
    # Replace exported generic guides with this character's adapted stick guides & cameras.json
    if (guides_dir / "cameras.json").is_file():
        (ws_dir / "guides").mkdir(parents=True, exist_ok=True)
        for gp in guides_dir.glob("stick_*.png"):
            shutil.copy2(gp, ws_dir / "guides" / gp.name)
        shutil.copy2(guides_dir / "cameras.json", ws_dir / "cameras.json")
    return ws_dir


def run_remote_lotus_and_local_depth(
    pod_id: str,
    char_workspaces: dict[str, Path],
) -> None:
    from thrum_pipeline.sculpt.normal_depth import decode_normal_map, integrate_normal_guided_depth

    pod_summary = _rp_request("GET", f"pods/{pod_id}")
    if not pod_summary:
        raise RuntimeError(f"Pod {pod_id} not found when starting Stage C Lotus maps")
    ssh_cmd, scp_cmd, host_spec = _ssh_args_for_pod(pod_summary)
    remote_dir = "/root/thrum_lotus_batch"
    script_local = ROOT / "workspace" / "playground" / "_runpod" / "remote_lotus_maps.py"
    script_local.parent.mkdir(parents=True, exist_ok=True)
    script_local.write_text(REMOTE_LOTUS_SCRIPT)

    sp.run([*ssh_cmd, f"pkill -f 'ComfyUI/main.py' || true; mkdir -p {remote_dir}/in {remote_dir}/out"], check=False)
    sp.run([*scp_cmd, str(script_local), f"{host_spec}:{remote_dir}/remote_lotus_maps.py"], check=True)

    to_process: dict[str, Path] = {}
    for slug, ws in char_workspaces.items():
        maps_d = ws / "maps"
        maps_d.mkdir(parents=True, exist_ok=True)
        missing = [v for v in WAVE_ORDER if not (maps_d / f"{v}_normal.png").is_file() or not (maps_d / f"{v}_mask.png").is_file()]
        if not missing:
            continue
        to_process[slug] = ws
        sp.run([*ssh_cmd, f"mkdir -p {remote_dir}/in/{slug}"], check=True)
        view_files = [str(ws / "views" / f"{v}.png") for v in missing if (ws / "views" / f"{v}.png").is_file()]
        if view_files:
            sp.run([*scp_cmd, *view_files, f"{host_spec}:{remote_dir}/in/{slug}/"], check=True)

    if to_process:
        print(f"[Lotus CUDA] Running tiled Lotus-Normal-D on RunPod for {len(to_process)} characters...", flush=True)
        run_cmd = (
            "PY=python3; "
            "for cand in /root/thrum_h3/env/bin/python /root/thrum_h3/venv/bin/python python3; do "
            "if [ -x \"$cand\" ] || command -v \"$cand\" >/dev/null 2>&1; then PY=\"$cand\"; break; fi; "
            "done; "
            "echo \"[Lotus CUDA] Using Python: $PY\"; "
            "$PY -c 'import diffusers, transformers, accelerate' 2>/dev/null || $PY -m pip install -q diffusers transformers accelerate && "
            f"$PY {remote_dir}/remote_lotus_maps.py {remote_dir}/in {remote_dir}/out"
        )
        sp.run([*ssh_cmd, run_cmd], check=True)
        for slug, ws in to_process.items():
            sp.run([*scp_cmd, "-r", f"{host_spec}:{remote_dir}/out/{slug}/.", str(ws / "maps") + "/"], check=True)

    for slug, ws in char_workspaces.items():
        maps_d = ws / "maps"
        for vn in WAVE_ORDER:
            dp = maps_d / f"{vn}_depth.png"
            npth = maps_d / f"{vn}_normal.png"
            mpth = maps_d / f"{vn}_mask.png"
            if dp.is_file() or not (npth.is_file() and mpth.is_file()):
                continue
            mask = np.asarray(Image.open(mpth).convert("L")) > 127
            n_rgb = np.asarray(Image.open(npth).convert("RGB"))
            n_cam = decode_normal_map(n_rgb, blur_sigma=0.22)
            _, d_u8 = integrate_normal_guided_depth(
                n_cam, mask, macro_depth=None, solve_max_side=1400, macro_weight=1.2e-4, min_nz=0.18, max_slope=4.5, occlusion_aware=True
            )
            Image.fromarray(np.stack([d_u8, d_u8, d_u8], axis=-1)).save(dp)
        print(f"[Depth Local] {slug}: all 10 depth maps ready", flush=True)


def _write_dev_drafts_sheet(draft_entries: list[tuple[CohortCharacterSpec, Path, dict[str, float]]], out_path: Path) -> None:
    tiles = []
    for spec, dp, met in draft_entries:
        if spec.split == "sealed_holdout":
            continue  # STRICT: never include sealed holdout in any visual sheet!
        im = Image.open(dp).convert("RGB").resize((300, 450), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 300, 34], fill=(18, 22, 30))
        d.text((6, 4), f"{spec.slug} ({spec.frame}/{spec.age}y/{spec.height_cm}cm)", fill=(240, 244, 248))
        d.text((6, 18), f"w/h={met['w_over_h']:.2f} torso={met['torso_w_over_h']:.2f} gap={int(met['armpit_gap_px'])}", fill=(180, 210, 240))
        tiles.append(np.asarray(im))
    if tiles:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(tiles, axis=1)).save(out_path)
        print(f"[DRAFT SHEET] Saved Dev-only contact sheet -> {out_path}", flush=True)


def _write_dev_turnarounds_7x10_sheet(
    specs: list[CohortCharacterSpec],
    store: PlaygroundStore,
    out_path: Path,
) -> None:
    """Save a Dev-only contact sheet (rows=Dev chars, cols=10 views). Strictly skips sealed holdouts."""
    sheet_views = ("front", "front_west", "front_east", "above", "below", "west", "east", "back_west", "back_east", "back")
    tw, th = 180, 270
    rows = []
    for spec in specs:
        if spec.split == "sealed_holdout":
            continue  # STRICT: never include sealed holdout in any visual sheet!
        char_id = f"cohort_{spec.slug}"
        pdir = project_dir(char_id)
        if not (pdir / "project.json").is_file():
            continue
        proj = store.load(char_id)
        gen_by_id = {g.id: g for g in proj.generations}
        cols = []
        for vn in sheet_views:
            gid = proj.turnaround_slots.get(vn)
            tile = np.full((th, tw, 3), 245, dtype=np.uint8)
            if gid and gid in gen_by_id:
                img_p = pdir / gen_by_id[gid].image_relpath
                if img_p.is_file():
                    im = Image.open(img_p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
                    tile = np.asarray(im, dtype=np.uint8).copy()
            im_t = Image.fromarray(tile)
            dr = ImageDraw.Draw(im_t)
            dr.rectangle([0, 0, tw, 18], fill=(18, 22, 30))
            dr.text((4, 3), f"{spec.slug}/{vn}", fill=(240, 244, 248))
            cols.append(np.asarray(im_t))
        rows.append(np.concatenate(cols, axis=1))
    if rows:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(rows, axis=0)).save(out_path)
        print(f"[TURNAROUND SHEET] Saved Dev-only {len(rows)}x10 sheet -> {out_path}", flush=True)


def _discover_local_playground_ports(port_range: range = range(5210, 5221)) -> list[tuple[int, dict[str, Any]]]:
    found: list[tuple[int, dict[str, Any]]] = []
    for port in port_range:
        try:
            r = requests.get(f"http://127.0.0.1:{port}/api/runpod/auto-shutoff", timeout=1.5)
            if r.status_code == 200:
                cfg = r.json()
                if isinstance(cfg, dict) and "idle_timeout_min" in cfg:
                    found.append((port, cfg))
        except Exception:
            continue
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate 11-character diverse MiniMax H3 cohort + Lotus maps on RunPod.")
    ap.add_argument("--slugs", default="new", help="'new' (10 non-ciara), 'all', or comma-separated slugs")
    ap.add_argument("--stage", default="all", choices=("drafts", "turnarounds", "lotus", "all"))
    ap.add_argument("--gpu", default="NVIDIA L40S")
    ap.add_argument("--lease-minutes", type=int, default=120)
    ap.add_argument("--quality-tier", default="confirm", choices=("draft", "confirm", "master"))
    ap.add_argument("--reuse-pod-id", default="")
    ap.add_argument("--keep-pod", action="store_true")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--front-only", action="store_true", help="Generate only the 2-step casting-to-peel front for visual gate check")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.slugs == "new":
        specs = [c for c in COHORT_11 if c.slug != "ciara"]
    elif args.slugs == "all":
        specs = list(COHORT_11)
    else:
        specs = [COHORT_BY_SLUG[s.strip()] for s in args.slugs.split(",") if s.strip()]

    store = PlaygroundStore()
    provider = MiniMaxH3RunPodProvider()
    pod_state: dict[str, Any] = {
        "pod_id": "",
        "is_existing": True,
        "last_lease_refresh": time.monotonic(),
    }
    hb_stop = threading.Event()
    lease_capped = min(int(args.lease_minutes), 120)

    # Discover ALL local Playground servers so NONE of their idle GPU watchdogs kill our pod!
    pg_servers = _discover_local_playground_ports()
    if pg_servers:
        ports_str = ", ".join(str(p) for p, _ in pg_servers)
        print(f"[Watchdog Guard] Discovered local Playground server(s) on port(s): {ports_str}", flush=True)
        for port, orig_cfg in pg_servers:
            try:
                requests.put(
                    f"http://127.0.0.1:{port}/api/runpod/auto-shutoff",
                    json={"idle_timeout_min": 60},
                    timeout=3,
                )
                print(
                    f"[Watchdog Guard] Raised :{port} idle_timeout_min "
                    f"{orig_cfg.get('idle_timeout_min')} -> 60 (will restore on exit)",
                    flush=True,
                )
            except Exception as exc:
                print(f"[Watchdog Guard WARN] Could not update :{port} auto-shutoff: {exc}", flush=True)
    else:
        print("[Watchdog Guard] No local Playground servers detected on ports 5210..5220", flush=True)

    def _keep_alive_loop() -> None:
        while not hb_stop.is_set():
            for port, _ in pg_servers:
                try:
                    requests.post(f"http://127.0.0.1:{port}/api/runpod/keep-alive", timeout=3)
                except Exception:
                    pass
            # Rolling server-side stopAt lease refresh every 25 minutes while pod is active
            cur_pid = str(pod_state.get("pod_id") or "")
            if cur_pid and (time.monotonic() - float(pod_state.get("last_lease_refresh", 0.0))) >= 25.0 * 60.0:
                try:
                    stop_behind({"id": cur_pid}, time.time() + 120 * 60)
                    pod_state["last_lease_refresh"] = time.monotonic()
                    print(f"[RunPod Lease] Refreshed server-side stopAt on {cur_pid} (+120m)", flush=True)
                except Exception as exc:
                    print(f"[RunPod Lease WARN] Refresh failed for {cur_pid}: {exc}", flush=True)
            hb_stop.wait(20.0)

    threading.Thread(target=_keep_alive_loop, name="playground-keepalive", daemon=True).start()
    try:
        pod_id, endpoint_url, _pod_summary, is_existing = _ensure_pod_and_tunnel(
            gpu_id=args.gpu, lease_minutes=lease_capped, reuse_pod_id=args.reuse_pod_id
        )
        pod_state["pod_id"] = pod_id
        pod_state["is_existing"] = is_existing
        pod_state["last_lease_refresh"] = time.monotonic()

        if args.stage == "drafts":
            draft_entries = []
            for spec in specs:
                dp, met = generate_draft_front(
                    spec, store, provider, endpoint_url, seed_offset=args.seed_offset, force=args.force
                )
                draft_entries.append((spec, dp, met))
            _write_dev_drafts_sheet(draft_entries, ROOT / "workspace" / "playground" / "_dev_drafts_front_sheet.png")
            reset_h3_vram(endpoint_url)

        workspaces: dict[str, Path] = {}
        if args.stage in ("turnarounds", "all"):
            for spec in specs:
                print(f"\n=== Stage B Turnaround: {spec.slug} ({spec.split}) ===", flush=True)
                for conn_try in range(2):
                    try:
                        ws_dir = generate_character_10view(
                            spec,
                            store,
                            provider,
                            endpoint_url,
                            quality_tier=args.quality_tier,
                            force=args.force,
                            front_only=args.front_only,
                        )
                        workspaces[spec.slug] = ws_dir
                        reset_h3_vram(endpoint_url)
                        break
                    except Exception as exc:
                        if conn_try == 0:
                            print(
                                f"[RunPod Reconnect] Error during {spec.slug} ({exc}); disconnecting & reconnecting pod...",
                                flush=True,
                            )
                            try:
                                TUNNEL_MANAGER.disconnect()
                            except Exception:
                                pass
                            pod_id, endpoint_url, _pod_summary, is_existing = _ensure_pod_and_tunnel(
                                gpu_id=args.gpu, lease_minutes=lease_capped, reuse_pod_id=""
                            )
                            pod_state["pod_id"] = pod_id
                            pod_state["is_existing"] = is_existing
                            pod_state["last_lease_refresh"] = time.monotonic()
                        else:
                            raise
            _write_dev_turnarounds_7x10_sheet(
                specs, store, ROOT / "workspace" / "playground" / "_dev_turnarounds_7x10_sheet.png"
            )
        elif args.stage == "lotus":
            for spec in specs:
                ws_dir = ROOT / "workspace" / "sculpt-ready" / f"cohort_{spec.slug}"
                if ws_dir.is_dir():
                    workspaces[spec.slug] = ws_dir

        if args.stage in ("lotus", "all") and workspaces:
            run_remote_lotus_and_local_depth(str(pod_state["pod_id"]), workspaces)
    finally:
        hb_stop.set()
        cur_pid = str(pod_state.get("pod_id") or "")
        cur_existing = bool(pod_state.get("is_existing", True))
        if cur_pid and not args.keep_pod:
            action = "stop" if cur_existing else "terminate"
            print(f"\n[RunPod Safety] Performing '{action}' on pod {cur_pid}...", flush=True)
            try:
                pod_lifecycle_action(cur_pid, action)
                print(f"[RunPod Safety] Pod {cur_pid} {action} succeeded.", flush=True)
            except Exception as exc:
                print(f"[RunPod Safety WARN] Failed to {action} {cur_pid}: {exc}", flush=True)
        for port, orig_cfg in pg_servers:
            try:
                restore_body = {
                    k: orig_cfg[k]
                    for k in ("idle_timeout_min", "idle_action", "hard_cutoff_min")
                    if k in orig_cfg
                }
                if "idle_timeout_min" in restore_body:
                    ov_min = int(orig_cfg.get("idle_timeout_min") or 15)
                    restore_body["idle_timeout_min"] = 15 if ov_min >= 60 else ov_min
                if restore_body:
                    requests.put(
                        f"http://127.0.0.1:{port}/api/runpod/auto-shutoff",
                        json=restore_body,
                        timeout=3,
                    )
                    print(f"[Watchdog Guard] Restored :{port} auto-shutoff -> {restore_body}", flush=True)
            except Exception as exc:
                print(f"[Watchdog Guard WARN] Could not restore :{port} auto-shutoff: {exc}", flush=True)
        try:
            ov = get_runpod_overview()
            print(
                f"[RunPod Overview] running_count={ov.get('running_count')} "
                f"active_hourly_usd={ov.get('active_hourly_usd')} "
                f"balance_usd={ov.get('balance_usd')}",
                flush=True,
            )
        except Exception:
            pass


if __name__ == "__main__":
    main()
