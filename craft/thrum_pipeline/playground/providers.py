"""Pluggable image-generation providers for the Thrum Character Creation Playground.

Supports:
  - `nano_banana`: Google Gemini Nano Banana 3 (`gemini-nano-banana-3`) + Normal/Depth perception maps
  - `minimax_h3`: MiniMax H3 Image via ComfyUI API (RunPod proxy or SSH tunnel) with zero manual node graphs
  - `openai_imagegen`: OpenAI ImageGen (`gpt-image-1`)
  - `custom_http`: User-configured HTTP/JSON endpoint (RunPod serverless, fal, Replicate, Flux, Qwen-Image, etc.)
  - `mock_studio`: Zero-cost offline studio renderer (works with THRUM_OFFLINE=1 and real MakeHuman 10-view guides)
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from ..capture.nano_banana import (
    GEMINI_API_BASE,
    NANO_BANANA_MODEL,
    generate_nano_banana_perception_map,
)
from .models import VIEW_BY_ID
from .runpod_client import check_comfy_h3_health, get_h3_gpu_telemetry, h3_model_lock_summary, load_env_secret, offline, provider_configs, reset_h3_vram
from .storage import load_custom_provider_configs, resolve_guide_path, save_custom_provider_configs


@dataclass(frozen=True)
class ProviderCapabilities:
    id: str
    name: str
    vendor: str
    tagline: str
    supports_seed: bool
    supports_negative_prompt: bool
    supports_references: bool
    max_references: int
    supports_perception_maps: bool
    supports_batch: bool
    production_eligible: bool
    license_note: str
    quality_presets: dict[str, dict[str, Any]]
    extra_settings_schema: list[dict[str, Any]] = field(default_factory=list)


class ProviderError(RuntimeError):
    """Structured generation error with human summary, machine code, and recovery action."""

    def __init__(
        self,
        summary: str,
        *,
        code: str = "engine_error",
        action: str = "retry",
        raw_detail: str = "",
    ) -> None:
        super().__init__(summary)
        self.summary = summary
        self.code = code
        self.action = action  # free_vram | open_gpu | retry
        self.raw_detail = raw_detail or summary

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "code": self.code,
            "action": self.action,
            "detail": self.raw_detail[:600],
        }


H3_WAIT_S = 2700  # a picture may wait this long behind others
H3_SILENT_S = 90  # and the card may be out of reach this long


def extract_h3_execution_error(status_obj: dict[str, Any] | None) -> tuple[str, str, str]:
    """Parse ComfyUI history status.messages for execution_error -> (node_type, exc_type, exc_msg)."""
    if not isinstance(status_obj, dict):
        return "", "", ""
    for msg in status_obj.get("messages") or []:
        if isinstance(msg, (list, tuple)) and len(msg) >= 2 and msg[0] == "execution_error":
            info = msg[1] if isinstance(msg[1], dict) else {}
            return (
                str(info.get("node_type") or ""),
                str(info.get("exception_type") or ""),
                str(info.get("exception_message") or "").strip(),
            )
    return "", "", ""


def h3_ahead(endpoint: str, prompt_id: str) -> int | None:
    """How many pictures the card draws before this one: 0 when it is being drawn now, None when it is no longer in the queue."""
    q = requests.get(f"{endpoint}/queue", timeout=(5, 15)).json()
    if any(p[1] == prompt_id for p in q.get("queue_running") or []):
        return 0
    waiting = sorted(q.get("queue_pending") or [], key=lambda p: p[0])
    place = next((i for i, p in enumerate(waiting) if p[1] == prompt_id), None)
    return None if place is None else place + max(1, len(q.get("queue_running") or []))


def h3_already_asked(endpoint: str, graph: dict[str, Any], done_too: bool = False) -> str | None:
    """The number of this very picture, if the card was already asked for it: the studio was restarted meanwhile, and the card knows nothing of that. With `done_too` also one that it has finished."""

    def plain(g: Any) -> Any:  # the name of the file holds the time of asking
        return {k: {**n, "inputs": {a: b for a, b in (n.get("inputs") or {}).items() if a != "filename_prefix"}} for k, n in g.items()} if isinstance(g, dict) else g

    want = json.loads(json.dumps(plain(graph)))
    try:
        q = requests.get(f"{endpoint}/queue", timeout=(5, 15)).json()
        rows = [*(q.get("queue_running") or []), *(q.get("queue_pending") or [])]
        if done_too:
            found = requests.get(f"{endpoint}/history", params={"max_items": 30}, timeout=(10, 30)).json()
            rows += [h["prompt"] for h in reversed(list(found.values())) if (h.get("status") or {}).get("status_str") == "success" and h.get("prompt")]
    except (requests.RequestException, ValueError, KeyError, AttributeError):
        return None
    return next((p[1] for p in rows if len(p) > 2 and plain(p[2]) == want), None)


def classify_h3_exception(
    exc: Exception,
    *,
    endpoint: str,
    telemetry: dict[str, Any] | None = None,
) -> ProviderError:
    """Translate raw network/ComfyUI/CUDA failures into clear, actionable studio errors."""
    if isinstance(exc, ProviderError):
        return exc
    raw = str(exc)
    low = raw.lower()
    if isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError)):
        return ProviderError(
            f"Lost connection to your cloud GPU ({endpoint}). The SSH tunnel may have dropped or the pod stopped.",
            code="connection_lost",
            action="open_gpu",
            raw_detail=raw,
        )
    if isinstance(exc, requests.exceptions.Timeout):
        vram_note = ""
        if telemetry and telemetry.get("reachable"):
            vram_note = f" (VRAM {telemetry.get('vram_pct')}% used)"
        return ProviderError(
            f"Cloud GPU stopped responding{vram_note}. Open Cloud GPU or reset VRAM and retry.",
            code="timeout",
            action="free_vram",
            raw_detail=raw,
        )
    if "out of memory" in low or "cuda error" in low or "oom" in low:
        return ProviderError(
            "Cloud GPU ran out of VRAM during rendering. VRAM has been cleared — retry or use Draft/Confirm resolution.",
            code="vram_oom",
            action="free_vram",
            raw_detail=raw,
        )
    if "not in list" in low or "safetensors" in low or "no such file" in low:
        return ProviderError(
            "MiniMax H3 model weights are missing or not loaded on the pod. Open Cloud GPU and click Connect MiniMax H3.",
            code="missing_model",
            action="open_gpu",
            raw_detail=raw,
        )
    return ProviderError(
        f"MiniMax H3 render failed: {raw[:220]}",
        code="engine_error",
        action="retry",
        raw_detail=raw,
    )


@dataclass
class GenerationJobInput:
    prompt: str
    negative_prompt: str
    framing: str  # casting_sheet | full_body | portrait
    quality_tier: str  # draft | confirm | master
    seed: int
    view_id: str = "front"
    stage: str = "explore"
    coverage_mode: str = "clothed_turnaround"
    reference_paths: list[Path] = field(default_factory=list)
    reference_roles: list[str] = field(default_factory=list)
    dna_summary: dict[str, Any] = field(default_factory=dict)
    extra_params: dict[str, Any] = field(default_factory=dict)
    progress_cb: Any = None


@dataclass
class GenerationJobOutput:
    png_bytes: bytes
    width: int
    height: int
    model: str
    seed: int
    duration_s: float
    provider_meta: dict[str, Any] = field(default_factory=dict)


class ImageProvider(ABC):
    @abstractmethod
    def capabilities(self) -> ProviderCapabilities:
        ...

    @abstractmethod
    def status(self, config: dict[str, Any]) -> dict[str, Any]:
        ...

    @abstractmethod
    def generate(self, req: GenerationJobInput, config: dict[str, Any]) -> GenerationJobOutput:
        ...


class NanoBananaProvider(ImageProvider):
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            id="nano_banana",
            name="Nano Banana 3",
            vendor="Google Gemini API",
            tagline="Fast 1K–4K character design, multi-ref conditioning & pixel-locked Normal/Depth maps.",
            supports_seed=True,
            supports_negative_prompt=False,
            supports_references=True,
            max_references=6,
            supports_perception_maps=True,
            supports_batch=True,
            production_eligible=True,
            license_note="Gemini Developer API (verify attribution & SynthID handling before public release).",
            quality_presets={
                "draft": {"label": "Draft (1K Fast)", "image_size": "1K", "portrait": "1:1", "full_body": "2:3", "casting_sheet": "16:9"},
                "confirm": {"label": "Confirm (2K Crisp)", "image_size": "2K", "portrait": "1:1", "full_body": "2:3", "casting_sheet": "16:9"},
                "master": {"label": "Master (4K Turnaround)", "image_size": "4K", "portrait": "1:1", "full_body": "2:3", "casting_sheet": "16:9"},
            },
            extra_settings_schema=[
                {"key": "model", "label": "Model ID", "type": "text", "default": NANO_BANANA_MODEL},
                {"key": "aspect_ratio_override", "label": "Aspect Override", "type": "select", "options": ["auto", "1:1", "3:4", "2:3", "4:5"], "default": "auto"},
            ],
        )

    def status(self, config: dict[str, Any]) -> dict[str, Any]:
        offline = os.getenv("THRUM_OFFLINE") == "1"
        has_key = bool(load_env_secret("GEMINI_API_KEY"))
        return {
            "configured": has_key,
            "ready": has_key and not offline,
            "offline": offline,
            "detail": "THRUM_OFFLINE=1 (switch to Studio Simulator or unset offline)" if offline else (
                "GEMINI_API_KEY detected in .env" if has_key else "Set GEMINI_API_KEY in .env"
            ),
        }

    def generate(self, req: GenerationJobInput, config: dict[str, Any]) -> GenerationJobOutput:
        if os.getenv("THRUM_OFFLINE") == "1":
            raise RuntimeError("Nano Banana is disabled while THRUM_OFFLINE=1. Use Studio Simulator for offline testing.")
        key = load_env_secret("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not found in environment or .env")

        caps = self.capabilities()
        preset = caps.quality_presets.get(req.quality_tier, caps.quality_presets["confirm"])
        model = str(req.extra_params.get("model") or config.get("model") or NANO_BANANA_MODEL)
        aspect_override = str(req.extra_params.get("aspect_ratio_override") or config.get("aspect_ratio_override") or "auto")
        aspect = preset.get(req.framing) or preset["full_body"]
        if aspect_override != "auto":
            aspect = aspect_override

        parts: list[dict[str, Any]] = []
        for rp in req.reference_paths[: caps.max_references]:
            if not rp.is_file():
                continue
            raw_ref = rp.read_bytes()
            with Image.open(io.BytesIO(raw_ref)) as im:
                mime = Image.MIME.get(im.format or "PNG", "image/png")
            parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(raw_ref).decode("ascii")}})
        parts.append({"text": req.prompt})

        gen_cfg: dict[str, Any] = {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": aspect, "imageSize": preset["image_size"]},
        }
        # Pass deterministic seed if supported by API (gracefully retry without if rejected)
        if req.seed is not None:
            gen_cfg["seed"] = int(req.seed) & 0x7FFFFFFF

        t0 = time.monotonic()
        url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
        headers = {"x-goog-api-key": key}

        def _call(cfg: dict[str, Any]) -> requests.Response:
            return requests.post(
                url,
                headers=headers,
                json={"contents": [{"parts": parts}], "generationConfig": cfg},
                timeout=(30, 420),
            )

        r = _call(gen_cfg)
        if r.status_code == 400 and "seed" in r.text.lower() and "seed" in gen_cfg:
            gen_cfg.pop("seed", None)
            r = _call(gen_cfg)
        if not r.ok:
            raise RuntimeError(f"Nano Banana HTTP {r.status_code}: {r.text[:400].replace(key, '[redacted]')}")

        data = r.json()
        cands = data.get("candidates", [])
        if not cands:
            raise RuntimeError(f"Nano Banana returned no candidates: {data.get('promptFeedback')}")
        c_parts = cands[0].get("content", {}).get("parts", [])
        img_parts = [p["inlineData"] for p in c_parts if "inlineData" in p and not p.get("thought")]
        if not img_parts:
            text_msg = " ".join(str(p.get("text", "")) for p in c_parts if "text" in p)
            raise RuntimeError(f"Nano Banana produced no image: {text_msg[:300]}")

        raw_bytes = base64.b64decode(img_parts[-1]["data"])
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            w, h = im.size
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            png_bytes = buf.getvalue()

        return GenerationJobOutput(
            png_bytes=png_bytes,
            width=w,
            height=h,
            model=data.get("modelVersion", model),
            seed=req.seed,
            duration_s=round(time.monotonic() - t0, 2),
            provider_meta={"aspect_ratio": aspect, "image_size": preset["image_size"], "usage": data.get("usageMetadata")},
        )


H3_SIGMAS = (1.0, 0.9677, 0.8877, 0.75, 0.5336, 0.2326, 0.0)  # what ComfyUI's "simple" scheduler gives for this model and six steps


class MiniMaxH3RunPodProvider(ImageProvider):
    """Zero-node-graph MiniMax H3 Image adapter speaking directly to ComfyUI API on RunPod or localhost."""

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            id="minimax_h3",
            name="MiniMax H3 Image (RunPod)",
            vendor="MiniMax / RunPod ComfyUI",
            tagline="Native 16–48 MP supersampled photorealism (0.5× Lanczos downscale), multi-ref editing & deterministic seed lock.",
            supports_seed=True,
            supports_negative_prompt=False,
            supports_references=True,
            max_references=6,
            supports_perception_maps=False,
            supports_batch=True,
            production_eligible=False,
            license_note="Private R&D / cleared territory grant only (per interchange.json).",
            quality_presets={
                "sketch": {
                    "label": "Fast Sketch (1.5 MP · ~7s · 4 steps)",
                    "portrait": [1280, 1280],
                    "full_body": [1024, 1536],
                    "casting_sheet": [3456, 1728],
                    "steps": 4,
                    "downscale_factor": 1.0,
                },
                "draft": {
                    "label": "Draft (4.2 MP · Fast ~9s · 6 steps)",
                    "portrait": [2048, 2048],
                    "full_body": [1664, 2496],
                    "casting_sheet": [3456, 1728],
                    "steps": 6,
                    "downscale_factor": 1.0,
                },
                "sheets": {  # the size the sheets are drawn from
                    "label": "For the Sheets (16.6 MP, kept whole · ~35 s)",
                    "portrait": [4096, 4096],
                    "full_body": [3328, 4992],
                    "casting_sheet": [11008, 5504],
                    "steps": 6,
                    "downscale_factor": 1.0,
                },
                "confirm": {
                    "label": "Confirm (16.6 MP → 4.2 MP Lanczos · Realism Floor)",
                    "portrait": [4096, 4096],
                    "full_body": [3328, 4992],
                    "casting_sheet": [11008, 5504],
                    "steps": 6,
                    "downscale_factor": 0.5,
                },
                "master": {
                    "label": "Master (47.6 MP → 11.9 MP Lanczos · Ultra)",
                    "portrait": [5632, 5632],
                    "full_body": [5632, 8448],
                    "casting_sheet": [11008, 5504],
                    "steps": 6,
                    "downscale_factor": 0.5,
                },
            },
            extra_settings_schema=[
                {"key": "endpoint_url", "label": "ComfyUI / RunPod URL", "type": "text", "default": "http://127.0.0.1:8188"},
                {"key": "steps", "label": "Steps", "type": "number", "default": 6, "min": 4, "max": 28},
                {"key": "sampler", "label": "Sampler", "type": "select", "options": ["lcm", "euler"], "default": "lcm"},
                {"key": "scheduler", "label": "Scheduler", "type": "select", "options": ["simple", "bong_tangent"], "default": "simple"},
                {"key": "s_noise", "label": "LCM s_noise", "type": "number", "default": 1.1, "step": 0.05},
                {"key": "s_noise_end", "label": "LCM s_noise_end", "type": "number", "default": 0.9, "step": 0.05},
                {"key": "downscale_mode", "label": "Supersample Delivery", "type": "select", "options": ["lanczos_half", "native"], "default": "lanczos_half"},
            ],
        )

    def _endpoint(self, config: dict[str, Any]) -> str:
        return str(config.get("endpoint_url") or os.getenv("MINIMAX_H3_URL") or "http://127.0.0.1:8188").strip().rstrip("/")

    def status(self, config: dict[str, Any]) -> dict[str, Any]:
        offline = os.getenv("THRUM_OFFLINE") == "1"
        ep = self._endpoint(config)
        lock = h3_model_lock_summary()
        health = {"reachable": False, "has_h3_node": False} if offline else check_comfy_h3_health(ep)
        return {
            "configured": bool(ep),
            "ready": bool(health.get("reachable") and health.get("has_h3_node") and not offline),
            "offline": offline,
            "endpoint_url": ep,
            "health": health,
            "lock": lock,
            "detail": (
                f"Connected to H3 ComfyUI at {ep}"
                if health.get("has_h3_node")
                else f"Endpoint {ep} not reachable yet (start/tunnel a RunPod H3 pod in Providers drawer)"
            ),
        }

    def _build_api_graph(
        self,
        *,
        prompt_text: str,
        uploaded_names: list[str],
        width: int,
        height: int,
        seed: int,
        steps: int,
        sampler_kind: str,
        s_noise: float,
        s_noise_end: float = 0.9,
        scheduler: str = "simple",
        loras: list[dict[str, Any]] | None = None,
        begin: tuple[int, int] | None = None,
        held: list[str] | tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        """Compile the ComfyUI API JSON graph for MiniMax H3 Image (built-in nodes only).

        `begin`: the size of the draft. The first five of the six steps are drawn in it and only the last one at the full size, so that a large picture shows the person, the stance and
        the light of the draft with the same words and seed. Drawn large from the first step on, the same words and seed give somebody else.

        `held`: the uploaded names of a picture of the full size and of a mask, one pixel for every 16 of it: where the mask is black the picture stays. At every step the sampler puts that part back,
        under as much noise as the rest of the picture still has, so the rest is drawn to fit it. In two passes it is held in both: in the first as small as the draft, in the second anew from the
        picture itself, or it would only be as sharp as the enlarged draft."""
        grown = bool(begin) and tuple(begin) != (width, height) and sampler_kind != "euler" and scheduler == "simple" and int(steps) == len(H3_SIGMAS) - 1
        lock = h3_model_lock_summary()
        files = lock.get("files", {})
        unet_name = files.get("diffusion_models", "minimax_h3_image_pruned_int8_convrot.safetensors")
        clip_name = files.get("text_encoders", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
        vae_name = files.get("vae", "minimax_h3_image_vae_fp16.safetensors")

        graph: dict[str, Any] = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        }

        model_ref: list[Any] = ["1", 0]
        if loras:
            lora_nid = 30
            for entry in loras:
                lname = str(entry.get("name") or "").strip()
                if not lname:
                    continue
                strength = float(entry.get("strength_model", entry.get("strength", 1.0)))
                nid_s = str(lora_nid)
                lora_nid += 1
                graph[nid_s] = {
                    "class_type": "LoraLoaderModelOnly",
                    "inputs": {
                        "model": model_ref,
                        "lora_name": lname,
                        "strength_model": strength,
                    },
                }
                model_ref = [nid_s, 0]

        cond_inputs: dict[str, Any] = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": prompt_text,
            "width": begin[0] if grown else width,
            "height": begin[1] if grown else height,
        }
        next_id = 10
        for idx, name in enumerate(uploaded_names[:6], 1):
            nid = str(next_id)
            next_id += 1
            graph[nid] = {"class_type": "LoadImage", "inputs": {"image": name}}
            cond_inputs[f"images.image_{idx}"] = [nid, 0]

        graph["20"] = {"class_type": "MiniMaxH3ImageConditioning", "inputs": cond_inputs}
        graph["21"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
        graph["22"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["20", 0]}}
        if sampler_kind == "euler":
            graph["23"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        else:
            graph["23"] = {
                "class_type": "SamplerLCM",
                "inputs": {
                    "s_noise": float(s_noise),
                    "s_noise_end": float(s_noise_end),
                    "noise_clip_std": 0.0,
                },
            }
        graph["24"] = {
            "class_type": "BasicScheduler",
            "inputs": {"model": model_ref, "scheduler": str(scheduler or "simple"), "steps": int(steps), "denoise": 1.0},
        }
        graph["25"] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["21", 0],
                "guider": ["22", 0],
                "sampler": ["23", 0],
                "sigmas": ["24", 0],
                "latent_image": ["20", 1],
            },
        }
        graph["26"] = {"class_type": "VAEDecode", "inputs": {"samples": ["25", 0], "vae": ["3", 0]}}
        if held:  # the VAE of H3 works in tiles by itself, so a sheet of 45 megapixels needs no other node
            graph["51"] = {"class_type": "LoadImage", "inputs": {"image": held[0]}}
            graph["52"] = {"class_type": "LoadImageMask", "inputs": {"image": held[1], "channel": "red"}}
            if grown:
                graph["53"] = {"class_type": "ImageScale", "inputs": {"image": ["51", 0], "upscale_method": "lanczos", "width": begin[0], "height": begin[1], "crop": "disabled"}}
            graph["54"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["53" if grown else "51", 0], "vae": ["3", 0]}}
            graph["55"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["54", 0], "mask": ["52", 0]}}
            graph["25"]["inputs"]["latent_image"] = ["55", 0]
        if grown:
            most, last = int(steps) - 1, width / begin[0]
            left = [last * s / (1 + (last - 1) * s) for s in H3_SIGMAS[most:]]  # a larger picture needs more noise for the same share of it to be drawn anew
            graph["23"]["inputs"]["s_noise_end"] = round(s_noise + (s_noise_end - s_noise) * (most - 1) / most, 4)
            graph["24a"] = {"class_type": "SplitSigmas", "inputs": {"sigmas": ["24", 0], "step": most}}
            graph["25"]["inputs"]["sigmas"] = ["24a", 0]
            graph["41"] = {"class_type": "VAEDecode", "inputs": {"samples": ["25", 1], "vae": ["3", 0]}}
            graph["42"] = {"class_type": "ImageScale", "inputs": {"image": ["41", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "disabled"}}
            graph["43"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["42", 0], "vae": ["3", 0]}}
            graph["44"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed) + 1}}
            graph["45"] = {"class_type": "SamplerLCM", "inputs": {"s_noise": float(s_noise_end), "s_noise_end": float(s_noise_end), "noise_clip_std": 0.0}}
            graph["46"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": ", ".join(f"{s:.4f}" for s in left)}}
            graph["47"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["44", 0], "guider": ["22", 0], "sampler": ["45", 0], "sigmas": ["46", 0], "latent_image": ["43", 0]}}
            graph["26"]["inputs"]["samples"] = ["47", 0]
            if held:
                graph["56"] = {"class_type": "InvertMask", "inputs": {"mask": ["52", 0]}}
                graph["57"] = {"class_type": "ImageCompositeMasked", "inputs": {"destination": ["42", 0], "source": ["51", 0], "x": 0, "y": 0, "resize_source": False, "mask": ["56", 0]}}
                graph["43"]["inputs"]["pixels"] = ["57", 0]
                graph["58"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["43", 0], "mask": ["52", 0]}}
                graph["47"]["inputs"]["latent_image"] = ["58", 0]
        graph["27"] = {
            "class_type": "SaveImage",
            "inputs": {"images": ["26", 0], "filename_prefix": f"thrum_pg_{int(time.time())}"},
        }
        return graph

    @staticmethod
    def _maybe_lanczos_downscale(png_bytes: bytes, factor: float) -> tuple[bytes, int, int, int, int]:
        """Return (delivery_png_bytes, out_w, out_h, native_w, native_h)."""
        with Image.open(io.BytesIO(png_bytes)) as im:
            im.load()
            nw, nh = im.size
            if 0.0 < factor < 0.999:
                tw = max(64, int(round(nw * factor)))
                th = max(64, int(round(nh * factor)))
                out_im = im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                out_im.save(buf, format="PNG")
                return buf.getvalue(), tw, th, nw, nh
            return png_bytes, nw, nh, nw, nh

    def generate(self, req: GenerationJobInput, config: dict[str, Any]) -> GenerationJobOutput:
        if offline(str(config.get("endpoint_url") or "")):
            raise RuntimeError("MiniMax H3 is disabled while THRUM_OFFLINE=1.")
        ep = self._endpoint(config)
        caps = self.capabilities()
        preset = caps.quality_presets.get(req.quality_tier, caps.quality_presets["confirm"])
        w, h = req.extra_params.get("size") or preset.get(req.framing) or preset["full_body"]
        # Ensure multiples of 64
        w = max(512, (int(w) // 64) * 64)
        h = max(512, (int(h) // 64) * 64)
        sampler_kind = str(req.extra_params.get("sampler") or config.get("sampler") or "lcm")
        scheduler = str(req.extra_params.get("scheduler") or config.get("scheduler") or "simple")
        default_steps = 8 if scheduler == "bong_tangent" else int(preset.get("steps", 6))
        steps = int(req.extra_params.get("steps") or config.get("steps") or default_steps)
        s_noise = float(req.extra_params.get("s_noise") or config.get("s_noise") or 1.1)
        s_noise_end = float(req.extra_params.get("s_noise_end") or config.get("s_noise_end") or 0.9)
        downscale_mode = str(req.extra_params.get("downscale_mode") or config.get("downscale_mode") or "lanczos_half")
        preset_factor = float(preset.get("downscale_factor", 1.0))
        downscale_factor = preset_factor if downscale_mode == "lanczos_half" and req.framing != "casting_sheet" else 1.0  # five photographs in one: each is cut out and needs every pixel

        def _report(msg: str) -> None:
            if callable(req.progress_cb):
                try:
                    req.progress_cb(msg)
                except Exception:
                    pass

        t0 = time.monotonic()
        try:
            # 1. Upload reference / guide images cleanly to ComfyUI's /upload/image.
            # Keep >= 2048 px short edge intact because MiniMaxH3ImageConditioning encodes VAE latents at 2048 short edge.
            uploaded_names: list[str] = []

            def send(data: bytes, tag: str | int) -> str:
                fname = f"pg_{hashlib.sha256(data).hexdigest()[:12]}_{tag}.png"
                ur = requests.post(
                    f"{ep}/upload/image",
                    files={"image": (fname, data, "image/png")},
                    data={"overwrite": "true"},
                    timeout=(60 + len(data) / 250_000, 60),  # the first one also covers the sending: a large sheet on a slow line takes minutes, not the 15 seconds of a connection
                )
                ur.raise_for_status()
                return ur.json().get("name", fname)

            if req.reference_paths:
                _report(f"Uploading {min(len(req.reference_paths), caps.max_references)} reference image(s) to GPU…")
            for idx, rp in enumerate(req.reference_paths[: caps.max_references]):
                if not rp.is_file():
                    continue
                raw = rp.read_bytes()
                with Image.open(io.BytesIO(raw)) as im:
                    im = im.convert("RGB")
                    if max(im.size) > int(req.extra_params.get("reference_most") or 3072):
                        im.thumbnail((int(req.extra_params.get("reference_most") or 3072),) * 2, Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    im.save(buf, format="PNG")
                    upload_bytes = buf.getvalue()
                uploaded_names.append(send(upload_bytes, idx))
            held = [send(Path(p).read_bytes(), tag) for p, tag in zip(req.extra_params.get("held") or (), ("held", "mask"))]  # no references: a picture and its mask, sent as they are

            # 2. Keep models warm in VRAM so back-to-back renders run in ~8-10s (only trim cache if critically low < 0.8 GB)
            telem = get_h3_gpu_telemetry(ep)
            # H3 fills a 48 GB card by itself, and ComfyUI makes room when it has to. Trimming there only loads the model again before every picture: 55 seconds a draft instead of 17.
            if telem.get("reachable") and float(telem.get("vram_free_gb") or 99) < 0.8 and float(telem.get("vram_total_gb") or 0) > 60:
                _report("Trimming CUDA cache before render…")
                try:
                    requests.post(
                        f"{ep}/free",
                        json={"unload_models": False, "free_memory": True},
                        timeout=(5, 10),
                    )
                except Exception:
                    pass

            # 3. Submit compiled API graph
            _report("Submitting render to GPU…")
            loras_cfg = req.extra_params.get("loras")
            if loras_cfg is None:
                loras_cfg = config.get("loras")
            own_graph = req.extra_params.get("graph")  # a sheet brings its own, see sheets/graph.py
            graph = own_graph(uploaded_names, *([held] if held else [])) if callable(own_graph) else self._build_api_graph(
                prompt_text=req.prompt,
                uploaded_names=uploaded_names,
                width=w,
                height=h,
                seed=req.seed,
                steps=steps,
                sampler_kind=sampler_kind,
                s_noise=s_noise,
                s_noise_end=s_noise_end,
                scheduler=scheduler,
                loras=loras_cfg if isinstance(loras_cfg, list) else None,
                begin=None if uploaded_names or req.extra_params.get("size") or req.framing == "casting_sheet" else tuple(caps.quality_presets["draft"].get(req.framing) or caps.quality_presets["draft"]["full_body"]),
                held=held or None,
            )
            pid = h3_already_asked(ep, graph, done_too=True) if req.extra_params.get("again") else None  # asked for before the studio was restarted
            pr = None if pid else requests.post(f"{ep}/prompt", json={"prompt": graph}, timeout=(15, 60))
            if pr is not None and pr.status_code == 400:
                err_txt = pr.text[:400]
                if "safetensors" in err_txt.lower() or "not in list" in err_txt.lower():
                    raise ProviderError(
                        "MiniMax H3 model weights are missing on the pod. Open Cloud GPU and click Connect MiniMax H3.",
                        code="missing_model",
                        action="open_gpu",
                        raw_detail=err_txt,
                    )
                raise ProviderError(
                    f"GPU engine rejected the render request: {err_txt[:180]}",
                    code="graph_rejected",
                    action="retry",
                    raw_detail=err_txt,
                )
            if pr is not None:
                pr.raise_for_status()
                pid = pr.json()["prompt_id"]

            # 4. Poll /history until finished. Only its own drawing counts against the time limit: others may draw on the same card, and H3 fills 48 GB whenever it works.
            # An A40 needs 67 seconds for 4 MP, 122 for 17 MP and 351 for 48 MP, and up to 80 more to load the model.
            by_size = 120 + 3 * (58 + 64 * (w * h / 16.6e6) ** 1.45)
            tier_timeout_s = int(req.extra_params.get("timeout_s") or max(by_size, {"draft": 180, "confirm": 300, "master": 600}.get(req.quality_tier, 300)))
            asked = time.monotonic()
            began = silent = None  # when its drawing began; since when the card does not answer
            hist = None
            poll_i = 0
            stop = req.extra_params.get("stop")  # says when the owner no longer wants the picture

            def end_this_one() -> None:  # by its number: other pictures may be waiting or drawn on the same card
                requests.post(f"{ep}/queue", json={"delete": [pid]}, timeout=(5, 10))
                requests.post(f"{ep}/interrupt", json={"prompt_id": pid}, timeout=(5, 10))

            while began is None or time.monotonic() - began < tier_timeout_s:
                if callable(stop) and stop():
                    end_this_one()
                    raise ProviderError("Stopped.", code="stopped", action="retry")
                try:
                    hr = requests.get(f"{ep}/history/{pid}", timeout=(10, 30))
                    hist = hr.json().get(pid) if hr.ok else None
                    ahead = h3_ahead(ep, pid) if began is None and not hist else 0
                    silent = None
                except (requests.RequestException, ValueError):  # the connection comes back by itself within seconds; the card goes on drawing
                    silent = silent or time.monotonic()
                    if time.monotonic() - silent > H3_SILENT_S:
                        raise
                    time.sleep(1.5)
                    continue
                if hist:
                    break
                if ahead:
                    if time.monotonic() - asked > H3_WAIT_S:
                        end_this_one()
                        raise ProviderError(f"The GPU was busy with other pictures for {H3_WAIT_S // 60} minutes. This one was taken out of its queue.", code="gpu_busy", action="retry")
                    _report(f"Waiting for {ahead} other picture{'' if ahead == 1 else 's'} on the GPU")
                    time.sleep(1.5)
                    continue
                began = began or time.monotonic()
                if poll_i % 3 == 0:
                    live_t = get_h3_gpu_telemetry(ep)
                    if live_t.get("reachable"):
                        vpct = float(live_t.get("vram_pct") or 0)
                        elapsed_now = time.monotonic() - began
                        if vpct >= 99.0 and elapsed_now >= 90:
                            _report(
                                f"VRAM critical ({vpct}%) — may be stalled · "
                                f"{live_t.get('vram_used_gb')}/{live_t.get('vram_total_gb')} GB"
                            )
                        else:
                            _report(
                                f"Rendering on {live_t.get('gpu_name', 'GPU')} · "
                                f"VRAM {live_t.get('vram_used_gb')}/{live_t.get('vram_total_gb')} GB ({vpct}%)"
                            )
                poll_i += 1
                time.sleep(1.5)

            if not hist:
                stall_t = get_h3_gpu_telemetry(ep)
                try:
                    end_this_one()
                    reset_h3_vram(ep, interrupt=False)
                except Exception:
                    pass
                vram_msg = (
                    f" while VRAM was {stall_t.get('vram_pct')}% full ({stall_t.get('vram_free_gb')} GB free)"
                    if stall_t.get("reachable")
                    else ""
                )
                raise ProviderError(
                    f"GPU render stalled past {tier_timeout_s}s{vram_msg}. VRAM was automatically reset — please retry.",
                    code="vram_stall",
                    action="free_vram",
                    raw_detail=f"prompt_id={pid} telemetry={stall_t}",
                )

            status_obj = hist.get("status") or {}
            if status_obj.get("status_str") != "success":
                node_type, exc_type, exc_msg = extract_h3_execution_error(status_obj)
                detail_str = f"{node_type} ({exc_type}): {exc_msg}".strip(": ()") or str(status_obj)[:400]
                low = detail_str.lower()
                if "out of memory" in low or "cuda" in low or "oom" in low:
                    try:
                        reset_h3_vram(ep, interrupt=False)
                    except Exception:
                        pass
                    raise ProviderError(
                        f"GPU ran out of VRAM during {node_type or 'rendering'}. VRAM was cleared — retry or lower resolution.",
                        code="vram_oom",
                        action="free_vram",
                        raw_detail=detail_str,
                    )
                if "not found" in low or "safetensors" in low or "no such file" in low:
                    raise ProviderError(
                        "MiniMax H3 model weights were not found on the pod. Open Cloud GPU and reconnect.",
                        code="missing_model",
                        action="open_gpu",
                        raw_detail=detail_str,
                    )
                raise ProviderError(
                    f"GPU engine error in {node_type or 'MiniMax H3'}: {exc_msg or detail_str[:160]}",
                    code="engine_error",
                    action="retry",
                    raw_detail=detail_str,
                )

            images = [im for out in hist.get("outputs", {}).values() for im in out.get("images", [])]
            if not images:
                raise ProviderError(
                    "GPU finished the job without returning an image.",
                    code="engine_error",
                    action="retry",
                    raw_detail=str(hist)[:400],
                )
            _report("Downloading rendered PNG from GPU…")
            im_info = images[0]
            vr = requests.get(
                f"{ep}/view",
                params={
                    "filename": im_info["filename"],
                    "subfolder": im_info.get("subfolder", ""),
                    "type": im_info.get("type", "output"),
                },
                timeout=(15, 180),
            )
            vr.raise_for_status()
            delivery_bytes, rw, rh, nw, nh = self._maybe_lanczos_downscale(vr.content, downscale_factor)
        except ProviderError:
            raise
        except Exception as exc:
            raise classify_h3_exception(exc, endpoint=ep, telemetry=get_h3_gpu_telemetry(ep)) from exc

        return GenerationJobOutput(
            png_bytes=delivery_bytes,
            width=rw,
            height=rh,
            model="minimax-h3-image-int8",
            seed=req.seed,
            duration_s=round(time.monotonic() - t0 - (began - asked if began else 0), 2),  # the wait behind other pictures is not its cost
            provider_meta={
                "endpoint": ep,
                "prompt_id": pid,
                "steps": steps,
                "sampler": sampler_kind,
                "scheduler": scheduler,
                "s_noise": s_noise,
                "s_noise_end": s_noise_end,
                "native_width": nw,
                "native_height": nh,
                "downscale_mode": downscale_mode,
                "downscale_factor": downscale_factor,
            },
        )


class OpenAIImageProvider(ImageProvider):
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            id="openai_imagegen",
            name="OpenAI ImageGen",
            vendor="OpenAI",
            tagline="Strong prompt adherence and fictional character concept exploration (gpt-image-1).",
            supports_seed=False,
            supports_negative_prompt=False,
            supports_references=True,
            max_references=4,
            supports_perception_maps=False,
            supports_batch=True,
            production_eligible=True,
            license_note="OpenAI Customer Assigned Output (commercial fictional character use permitted).",
            quality_presets={
                "draft": {"label": "Draft (Low Quality · Fast)", "quality": "low", "portrait": "1024x1024", "full_body": "1024x1536", "casting_sheet": "1536x1024"},
                "confirm": {"label": "Confirm (Medium Quality)", "quality": "medium", "portrait": "1024x1024", "full_body": "1024x1536", "casting_sheet": "1536x1024"},
                "master": {"label": "Master (High Quality)", "quality": "high", "portrait": "1024x1024", "full_body": "1024x1536", "casting_sheet": "1536x1024"},
            },
            extra_settings_schema=[
                {"key": "model", "label": "Model", "type": "text", "default": "gpt-image-1"},
            ],
        )

    def status(self, config: dict[str, Any]) -> dict[str, Any]:
        offline = os.getenv("THRUM_OFFLINE") == "1"
        has_key = bool(load_env_secret("OPENAI_API_KEY"))
        return {
            "configured": has_key,
            "ready": has_key and not offline,
            "offline": offline,
            "detail": "OPENAI_API_KEY ready" if has_key else "Add OPENAI_API_KEY to .env to enable",
        }

    def generate(self, req: GenerationJobInput, config: dict[str, Any]) -> GenerationJobOutput:
        if os.getenv("THRUM_OFFLINE") == "1":
            raise RuntimeError("OpenAI ImageGen is disabled while THRUM_OFFLINE=1.")
        key = load_env_secret("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not found in environment or .env")

        caps = self.capabilities()
        preset = caps.quality_presets.get(req.quality_tier, caps.quality_presets["confirm"])
        size = preset.get(req.framing) or preset["full_body"]
        model = str(req.extra_params.get("model") or config.get("model") or "gpt-image-1")
        headers = {"Authorization": f"Bearer {key}"}

        t0 = time.monotonic()
        refs = [rp for rp in req.reference_paths[: caps.max_references] if rp.is_file()]
        if refs:
            files = [("image[]", (rp.name, rp.read_bytes(), "image/png")) for rp in refs]
            r = requests.post(
                "https://api.openai.com/v1/images/edits",
                headers=headers,
                data={"model": model, "prompt": req.prompt, "size": size, "quality": preset["quality"]},
                files=files,
                timeout=(30, 300),
            )
        else:
            r = requests.post(
                "https://api.openai.com/v1/images/generations",
                headers=headers,
                json={"model": model, "prompt": req.prompt, "size": size, "quality": preset["quality"]},
                timeout=(30, 300),
            )
        if not r.ok:
            raise RuntimeError(f"OpenAI ImageGen HTTP {r.status_code}: {r.text[:360].replace(key, '[redacted]')}")
        item = r.json()["data"][0]
        raw = base64.b64decode(item["b64_json"]) if "b64_json" in item else requests.get(item["url"], timeout=60).content
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            w, h = im.size
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            png_bytes = buf.getvalue()
        return GenerationJobOutput(
            png_bytes=png_bytes,
            width=w,
            height=h,
            model=model,
            seed=req.seed,
            duration_s=round(time.monotonic() - t0, 2),
            provider_meta={"quality": preset["quality"], "size": size},
        )


class CustomHTTPProvider(ImageProvider):
    """Generic pluggable HTTP provider for Flux, Qwen-Image, fal, Replicate, RunPod Serverless, or local diffusers."""

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            id="custom_http",
            name="Custom HTTP / Serverless",
            vendor="User Endpoint",
            tagline="Plug in any external or local image API (Flux, Qwen-Image, RunPod Serverless, fal, SDXL) with full positive & negative prompts.",
            supports_seed=True,
            supports_negative_prompt=True,
            supports_references=True,
            max_references=4,
            supports_perception_maps=False,
            supports_batch=True,
            production_eligible=True,
            license_note="Depends on your configured model/endpoint.",
            quality_presets={
                "draft": {"label": "Draft (768×1152)", "portrait": [768, 768], "full_body": [768, 1152], "casting_sheet": [1536, 768], "steps": 16},
                "confirm": {"label": "Confirm (1024×1536)", "portrait": [1024, 1024], "full_body": [1024, 1536], "casting_sheet": [2048, 1024], "steps": 28},
                "master": {"label": "Master (1536×2304)", "portrait": [1536, 1536], "full_body": [1536, 2304], "casting_sheet": [3072, 1536], "steps": 36},
            },
            extra_settings_schema=[
                {"key": "endpoint_url", "label": "POST Endpoint URL", "type": "text", "default": ""},
                {"key": "auth_env_var", "label": "Bearer Key Env Var (optional)", "type": "text", "default": "CUSTOM_IMAGE_API_KEY"},
                {"key": "model", "label": "Model Name", "type": "text", "default": "qwen-image"},
                {"key": "cfg_scale", "label": "CFG Scale", "type": "number", "default": 4.5, "step": 0.5},
            ],
        )

    def status(self, config: dict[str, Any]) -> dict[str, Any]:
        offline = os.getenv("THRUM_OFFLINE") == "1"
        ep = str(config.get("endpoint_url") or "").strip()
        return {
            "configured": bool(ep),
            "ready": bool(ep) and not offline,
            "offline": offline,
            "endpoint_url": ep,
            "detail": f"Ready → {ep}" if ep else "Configure an endpoint URL in Providers settings",
        }

    def generate(self, req: GenerationJobInput, config: dict[str, Any]) -> GenerationJobOutput:
        if os.getenv("THRUM_OFFLINE") == "1":
            raise RuntimeError("Custom HTTP provider is disabled while THRUM_OFFLINE=1.")
        ep = str(config.get("endpoint_url") or "").strip()
        if not ep:
            raise RuntimeError("Set Custom HTTP endpoint_url in Providers settings first.")
        caps = self.capabilities()
        preset = caps.quality_presets.get(req.quality_tier, caps.quality_presets["confirm"])
        w, h = preset.get(req.framing) or preset["full_body"]
        headers = {"Content-Type": "application/json"}
        env_var = str(config.get("auth_env_var") or "").strip()
        if env_var:
            tok = load_env_secret(env_var)
            if tok:
                headers["Authorization"] = f"Bearer {tok}"

        refs_b64 = [
            base64.b64encode(rp.read_bytes()).decode("ascii")
            for rp in req.reference_paths[: caps.max_references]
            if rp.is_file()
        ]
        payload = {
            "model": str(req.extra_params.get("model") or config.get("model") or "custom"),
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "seed": req.seed,
            "width": w,
            "height": h,
            "steps": int(req.extra_params.get("steps") or preset["steps"]),
            "cfg_scale": float(req.extra_params.get("cfg_scale") or config.get("cfg_scale") or 4.5),
            "reference_images_b64": refs_b64,
        }
        t0 = time.monotonic()
        r = requests.post(ep, headers=headers, json=payload, timeout=(20, 300))
        r.raise_for_status()
        data = r.json()
        raw: bytes | None = None
        if isinstance(data, dict):
            if "image_b64" in data:
                raw = base64.b64decode(data["image_b64"])
            elif "b64_json" in data:
                raw = base64.b64decode(data["b64_json"])
            elif "images" in data and data["images"]:
                raw = base64.b64decode(data["images"][0])
            elif "data" in data and data["data"]:
                item = data["data"][0]
                raw = base64.b64decode(item["b64_json"]) if "b64_json" in item else requests.get(item["url"], timeout=60).content
            elif "url" in data:
                raw = requests.get(data["url"], timeout=60).content
        if not raw:
            raise RuntimeError("Custom HTTP provider response did not include image_b64, images[], data[], or url.")
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            rw, rh = im.size
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            png_bytes = buf.getvalue()
        return GenerationJobOutput(
            png_bytes=png_bytes,
            width=rw,
            height=rh,
            model=payload["model"],
            seed=req.seed,
            duration_s=round(time.monotonic() - t0, 2),
            provider_meta={"endpoint": ep},
        )


class MockStudioProvider(ImageProvider):
    """Offline deterministic studio preview renderer using real MakeHuman 10-view clay silhouettes.

    Lets creators rapidly prototype prompts, seeds, lookbooks, 10-point rotations, and 3D handoff
    completely offline with zero API spend.
    """

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            id="mock_studio",
            name="Studio Simulator (Offline / Free)",
            vendor="Thrum Local Preview",
            tagline="Instant deterministic previews using real MakeHuman 10-view silhouettes — zero API spend, supports negative prompts & seed lock.",
            supports_seed=True,
            supports_negative_prompt=True,
            supports_references=True,
            max_references=6,
            supports_perception_maps=True,
            supports_batch=True,
            production_eligible=True,
            license_note="Local offline preview only (CC0 / MIT).",
            quality_presets={
                "draft": {"label": "Draft (512×768 · Instant)", "portrait": [512, 512], "full_body": [512, 768], "casting_sheet": [1536, 768]},
                "confirm": {"label": "Confirm (1024×1536)", "portrait": [1024, 1024], "full_body": [1024, 1536], "casting_sheet": [2048, 1024]},
                "master": {"label": "Master (1536×2304)", "portrait": [1536, 1536], "full_body": [1536, 2304], "casting_sheet": [3072, 1536]},
            },
        )

    def status(self, config: dict[str, Any]) -> dict[str, Any]:
        return {
            "configured": True,
            "ready": True,
            "offline": True,
            "detail": "Always ready offline · zero API spend",
        }

    @staticmethod
    def _five(w: int, h: int, guide: Any) -> Image.Image:
        """The mannequin as a casting sheet: three whole figures and two heads."""
        out, tall = Image.new("RGB", (w, h), (255, 255, 255)), int(h * 0.94)
        for i, view in enumerate(("front", "west", "back", "front", "west")):
            with Image.open(guide(view)) as im:
                im = im.convert("RGB")
            box = ImageOps.invert(im.convert("L")).point(lambda v: 255 * (v > 10)).getbbox()
            im = im.crop(box)
            if i < 3:
                im = im.resize((round(im.width * tall / im.height), tall), Image.Resampling.LANCZOS)
                out.paste(im, (int(w * (0.13, 0.36, 0.59)[i]) - im.width // 2, (h - tall) // 2))
            else:
                im = im.crop((0, 0, im.width, int(im.height * 0.17)))
                im = im.crop(ImageOps.invert(im.convert("L")).point(lambda v: 255 * (v > 10)).getbbox())
                k = min(0.2 * w / im.width, 0.45 * h / im.height)
                im = im.resize((round(im.width * k), round(im.height * k)), Image.Resampling.LANCZOS)
                out.paste(im, (int(w * 0.86) - im.width // 2, int(h * (0.02 + 0.5 * (i - 3)))))
        return out

    def generate(self, req: GenerationJobInput, config: dict[str, Any]) -> GenerationJobOutput:
        t0 = time.monotonic()
        caps = self.capabilities()
        preset = caps.quality_presets.get(req.quality_tier, caps.quality_presets["draft"])
        w, h = preset.get(req.framing) or preset["full_body"]

        # Deterministic seed + prompt hash for repeatable styling
        sig = hashlib.sha256(f"{req.seed}|{req.prompt}|{req.view_id}|{req.coverage_mode}".encode()).digest()
        rng = random.Random(int.from_bytes(sig[:8], "big"))

        # Load real 10-view MakeHuman clay mannequin when present so turnaround angles are genuinely 3D-accurate!
        guide_style = "clay" if req.coverage_mode == "feathered_blue_pigment" else "mono"
        guide_path = resolve_guide_path(req.view_id, guide_style=guide_style, provider_id="minimax_h3")

        if guide_path and guide_path.is_file():
            with Image.open(guide_path) as gim:
                base = gim.convert("RGB")
            if req.framing == "casting_sheet":
                base = self._five(w, h, lambda view: resolve_guide_path(view, guide_style=guide_style, provider_id="minimax_h3"))
            elif req.framing == "portrait":
                # Crop around head & shoulders cleanly
                gw, gh = base.size
                crop_box = (int(gw * 0.24), int(gh * 0.03), int(gw * 0.76), int(gh * 0.42))
                base = ImageOps.fit(base.crop(crop_box), (w, h), method=Image.Resampling.LANCZOS)
            else:
                base = ImageOps.fit(base, (w, h), method=Image.Resampling.LANCZOS)

            arr = np.asarray(base, dtype=np.float32)
            # Detect foreground vs white background
            fg = (arr.mean(axis=2) < 246)
            # Subtle warm/cool skin & wardrobe tinting driven by seed + prompt keywords
            prompt_l = req.prompt.lower()
            if "brown" in prompt_l or "mahogany" in prompt_l:
                skin_tint = np.array([1.06, 0.84, 0.68], dtype=np.float32)
            elif "olive" in prompt_l or "golden" in prompt_l:
                skin_tint = np.array([1.05, 0.96, 0.82], dtype=np.float32)
            elif "fair" in prompt_l or "silver" in prompt_l:
                skin_tint = np.array([1.05, 0.97, 0.93], dtype=np.float32)
            else:
                skin_tint = np.array([1.0 + rng.uniform(-0.06, 0.08), 0.92 + rng.uniform(-0.06, 0.06), 0.84 + rng.uniform(-0.08, 0.08)], dtype=np.float32)

            # Keep blue cobalt pixels intact if feathered_blue_pigment
            is_blue = (arr[:, :, 2] > arr[:, :, 0] + 35) & fg
            skin_mask = fg & ~is_blue
            # Subtle per-seed tonal shift
            jitter = np.array([rng.uniform(0.95, 1.05), rng.uniform(0.95, 1.05), rng.uniform(0.95, 1.05)], dtype=np.float32)
            arr[skin_mask] = np.clip(arr[skin_mask] * skin_tint * jitter, 0, 255)

            # For clothed/wardrobe mode, tint torso & legs as simulated outfit fabric color
            if req.coverage_mode == "clothed_turnaround" and req.stage in ("explore", "confirm", "wardrobe", "turnaround"):
                if "vermilion" in prompt_l or "red" in prompt_l:
                    cloth_col = np.array([0.92, 0.34, 0.28], dtype=np.float32)
                elif "ochre" in prompt_l or "yellow" in prompt_l:
                    cloth_col = np.array([0.95, 0.76, 0.30], dtype=np.float32)
                elif "teal" in prompt_l or "petrol" in prompt_l:
                    cloth_col = np.array([0.24, 0.56, 0.62], dtype=np.float32)
                elif "linen" in prompt_l or "sand" in prompt_l:
                    cloth_col = np.array([0.86, 0.81, 0.72], dtype=np.float32)
                else:
                    cloth_col = np.array([rng.uniform(0.28, 0.72), rng.uniform(0.32, 0.68), rng.uniform(0.36, 0.74)], dtype=np.float32)
                ys = np.arange(h)[:, None] / float(h)
                torso_band = (ys > (0.68 if req.framing == "portrait" else 0.21)) & (ys < 0.88) & fg
                arr[torso_band] = np.clip(arr[torso_band] * cloth_col, 0, 255)

            # Soft clean studio backdrop (pure white for turnaround, soft slate for portrait explore)
            bg_col = np.array([255, 255, 255], dtype=np.float32) if req.stage == "turnaround" else np.array([240, 243, 246], dtype=np.float32)
            arr[~fg] = bg_col
            canvas = Image.fromarray(arr.astype(np.uint8))
        else:
            canvas = Image.new("RGB", (w, h), (238, 242, 246))

        # Crisp studio metadata footer bar (non-intrusive, makes seed/view/tier instantly legible in simulation)
        draw = ImageDraw.Draw(canvas)
        view_label = VIEW_BY_ID[req.view_id].short_label if req.view_id in VIEW_BY_ID else req.view_id
        badge_h = max(24, int(h * 0.036))
        draw.rectangle([0, h - badge_h, w, h], fill=(17, 23, 28))
        cov_tag = "HAIRLESS" if req.coverage_mode != "clothed_turnaround" else "LOOK"
        txt = f"SIM · {view_label} · {cov_tag} · SEED {req.seed} · {w}x{h}"
        draw.text((10, h - badge_h + max(4, (badge_h - 12) // 2)), txt, fill=(78, 205, 196))

        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        return GenerationJobOutput(
            png_bytes=buf.getvalue(),
            width=w,
            height=h,
            model="thrum-studio-simulator-v1",
            seed=req.seed,
            duration_s=round(time.monotonic() - t0, 3),
            provider_meta={"simulated": True, "guide_used": guide_path.name if guide_path else None},
        )


PROVIDERS: dict[str, ImageProvider] = {
    "nano_banana": NanoBananaProvider(),
    "minimax_h3": MiniMaxH3RunPodProvider(),
    "openai_imagegen": OpenAIImageProvider(),
    "custom_http": CustomHTTPProvider(),
    "mock_studio": MockStudioProvider(),
}


def list_providers_info() -> list[dict[str, Any]]:
    saved = provider_configs()
    out: list[dict[str, Any]] = []
    for pid, inst in PROVIDERS.items():
        caps = inst.capabilities()
        cfg = saved.get(pid, {})
        st = inst.status(cfg)
        out.append(
            {
                "id": caps.id,
                "name": caps.name,
                "vendor": caps.vendor,
                "tagline": caps.tagline,
                "supports_seed": caps.supports_seed,
                "supports_negative_prompt": caps.supports_negative_prompt,
                "supports_references": caps.supports_references,
                "max_references": caps.max_references,
                "supports_perception_maps": caps.supports_perception_maps,
                "supports_batch": caps.supports_batch,
                "production_eligible": caps.production_eligible,
                "license_note": caps.license_note,
                "quality_presets": caps.quality_presets,
                "extra_settings_schema": caps.extra_settings_schema,
                "config": cfg,
                "status": st,
            }
        )
    return out


def update_provider_config(provider_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    if provider_id not in PROVIDERS:
        raise ValueError(f"Unknown provider '{provider_id}'")
    saved = load_custom_provider_configs()
    cur = dict(saved.get(provider_id, {}))
    cur.update(patch)
    saved[provider_id] = cur
    save_custom_provider_configs(saved)
    return {"provider_id": provider_id, "config": cur, "status": PROVIDERS[provider_id].status(cur)}


def generate_perception_map_for_view(
    dest_path: Path,
    source_image: Path,
    *,
    subject_id: str,
    map_kind: str,
    provider_id: str = "nano_banana",
) -> Path:
    """Generate a Normal or Depth map for a turnaround view (live Nano Banana or offline simulator)."""
    if provider_id == "mock_studio" or os.getenv("THRUM_OFFLINE") == "1":
        # Create a clean synthetic normal/depth preview derived from image gradients & luminance
        with Image.open(source_image) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        gray = rgb.mean(axis=2)
        fg = gray < 248
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.04
        gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.04
        if map_kind == "normal":
            nz = np.sqrt(np.clip(1.0 - gx * gx - gy * gy, 0.05, 1.0))
            out = np.zeros_like(rgb)
            out[:, :, 0] = np.clip(127.5 * (1.0 - gx), 0, 255)
            out[:, :, 1] = np.clip(127.5 * (1.0 + gy), 0, 255)
            out[:, :, 2] = np.clip(127.5 * (1.0 + nz), 0, 255)
            out[~fg] = [128, 128, 255]
        else:
            # Smooth pseudo-depth gradient
            out = np.zeros_like(rgb)
            norm_g = np.clip((255.0 - gray) / 255.0, 0.0, 1.0)
            out[:, :, 0] = np.clip(255.0 * np.sin(norm_g * 3.14), 0, 255)
            out[:, :, 1] = np.clip(255.0 * np.sin(norm_g * 3.14 + 2.09), 0, 255)
            out[:, :, 2] = np.clip(255.0 * np.sin(norm_g * 3.14 + 4.18), 0, 255)
            out[~fg] = [255, 255, 255]
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out.astype(np.uint8)).save(dest_path, format="PNG")
        return dest_path

    return generate_nano_banana_perception_map(
        dest_path,
        source_image,
        subject_id=subject_id,
        map_kind=map_kind,
        image_size="2K",
    )
