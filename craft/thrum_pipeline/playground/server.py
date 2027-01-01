"""FastAPI backend for the Thrum Character Creation Playground."""

from __future__ import annotations

from collections import deque
import copy
import dataclasses
import io
import json
import os
import random
import re
import secrets
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from ..contract import ROOT
from ..receipts import atomic_write_json
from . import casting_sheet, machines, sheet_casting, shield, small
from .models import (
    COVERAGE_MODES,
    ORBIT_RING_ORDER,
    POSE_PRESETS,
    REFERENCE_ROLES,
    STARTER_PRESETS,
    STYLE_PRESETS,
    VIEW_BY_ID,
    VIEWS_10,
    CandidateRecord,
    CharacterDNA,
    CharacterProject,
    GenerationRecord,
    LookPreset,
    infer_generation_layer,
    utc_now_iso,
)
from .prompt_engine import (
    AVAILABLE_TOKENS,
    ReferenceBinding,
    compile_prompt,
    effective_dna_with_look,
    scope_dna_traits,
)
from .providers import (
    PROVIDERS,
    GenerationJobInput,
    ProviderError,
    generate_perception_map_for_view,
    list_providers_info,
    update_provider_config,
)
from .gpu_guard import GpuGuard
from .runpod_client import (
    BOOTSTRAP_STATE,
    LEASE_MOST,
    OURS,
    TUNNEL_MANAGER,
    check_comfy_h3_health,
    create_h3_pod,
    ensure_global_volume,
    fetch_pod_logs,
    get_h3_gpu_telemetry,
    get_runpod_overview,
    has_runpod_key,
    list_global_volumes,
    gpu_choice,
    list_machines,
    list_runpod_pods,
    provider_configs,
    pod_lifecycle_action,
    probe_pod_work,
    put_watchdog,
    reset_h3_vram,
    start_h3_bootstrap,
    stop_behind,
    offline,
)
from .reference_audit import audit_project_turnaround, audit_view_image
from .sheet_routes import add_sheet_routes
from .sheet_studio import Sheets, master_picture
from .storage import (
    PlaygroundStore,
    list_available_guides,
    pictures_sent,
    resolve_guide_mask_path,
    resolve_guide_path,
)

WEB_DIR = ROOT / "web"

# ---------- Pydantic Request Schemas ----------


class CreateProjectRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)
    char_id: str | None = None
    preset_id: str = "blank_slate"
    dna_override: dict[str, Any] | None = None
    character_group: str | None = None
    character_name: str | None = None
    version_label: str = "v1"


class CreateVersionRequest(BaseModel):
    mode: str = "branch"  # branch | blank
    version_label: str = ""


class UpdateProjectRequest(BaseModel):
    title: str | None = None
    character_group: str | None = None
    character_name: str | None = None
    version_label: str | None = None
    dna: dict[str, Any] | None = None
    positive_template: str | None = None
    negative_prompt: str | None = None
    auto_compose: bool | None = None
    active_provider: str | None = None
    style_preset: str | None = None
    active_pose: str | None = None
    active_coverage: str | None = None
    default_studio_wear: bool | None = None
    guide_style: str | None = None
    seed: int | None = None
    seed_locked: bool | None = None
    active_look_id: str | None = None
    hero_front_id: str | None = None
    hero_portrait_id: str | None = None
    view_prompt_overrides: dict[str, str] | None = None


class ReferencePatchRequest(BaseModel):
    role: str | None = None
    label: str | None = None
    enabled: bool | None = None
    weight: float | None = None


class LookInput(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    hair_style: str = ""
    hair_color: str = ""
    facial_hair: str = "none"
    outfit: str = ""
    footwear: str = ""
    accessories: str = "none"
    notes: str = ""


class CompilePromptRequest(BaseModel):
    stage: str = "explore"
    framing: str = "full_body"
    view_id: str = "front"
    provider_id: str | None = None
    look_id: str | None = None
    pose_preset: str | None = None
    coverage_mode: str | None = None
    layer: str | None = None
    parent_id: str | None = None
    face_crop_relpath: str | None = None
    include_face_crop: bool = True
    back_profile_note: str | None = None
    custom_positive: str | None = None
    custom_negative: str | None = None
    retry_note: str = ""
    use_pose_guide: bool = False
    include_studio_wear: bool | None = None
    style_preset: str | None = None


class GenerateRequest(BaseModel):
    stage: str = "explore"  # explore | confirm | wardrobe | turnaround
    framing: str = "full_body"  # portrait | full_body
    views: list[str] = Field(default_factory=lambda: ["front"])
    count: int = Field(default=1, ge=1, le=16)
    quality_tier: str = "draft"  # draft | confirm | master
    provider_id: str | None = None
    seed: int | None = None
    seed_locked: bool | None = None
    seed_mode: str = "increment"  # increment | random | same
    look_id: str | None = None
    pose_preset: str | None = None
    coverage_mode: str | None = None
    guide_style: str | None = None
    use_pose_guide: bool = False
    include_studio_wear: bool | None = None
    dual_grey_and_nude: bool = False
    pair_id: str | None = None
    grow_from_draft: bool = False
    style_preset: str | None = None  # the look an earlier roll was made in, to repeat it; otherwise the character's
    exact_prompt: str | None = None  # the words of an earlier roll as they were sent: with its seed they give the same person again, larger
    custom_positive: str | None = None
    custom_negative: str | None = None
    retry_note: str = ""
    parent_id: str | None = None
    candidate_id: str | None = None
    layer: str | None = None  # clothed | studio_grey | bare | bald_sculpt
    back_profile_note: str | None = None
    face_crop_relpath: str | None = None
    include_face_crop: bool = True
    reference_ids_override: list[str] | None = None
    extra_params: dict[str, Any] = Field(default_factory=dict)


class CandidatePatchRequest(BaseModel):
    status: str | None = None  # candidate | shortlisted | locked | archived
    label: str | None = None
    back_profile_note: str | None = None


class CandidatePeelRequest(BaseModel):
    target_layer: str = "bare"  # clothed | studio_grey | bare | bald_sculpt
    view: str = "front"
    quality_tier: str = "draft"
    provider_id: str | None = None
    pose_preset: str | None = None
    custom_positive: str | None = None
    use_parent_ref: bool = True
    include_face_crop: bool = True
    retry_note: str = ""


class CandidateAngleRequest(BaseModel):
    view: str = "west"  # west | east | back | front_west | front_east | back_west | back_east
    layer: str | None = None
    quality_tier: str = "draft"
    provider_id: str | None = None
    custom_positive: str | None = None
    use_parent_ref: bool = True
    include_face_crop: bool = True
    back_profile_note: str | None = None
    retry_note: str = ""


class CandidatePromoteRequest(BaseModel):
    quality_tier: str = "confirm"  # confirm | master
    view: str = "front"
    layer: str | None = None
    provider_id: str | None = None
    custom_positive: str | None = None
    use_parent_ref: bool = True
    include_face_crop: bool = False
    retry_note: str = ""


class CandidateLockRequest(BaseModel):
    layer: str | None = None


class CandidatePromotionReviewRequest(BaseModel):
    view: str = "front"
    layer: str = "bare"
    decision: str = Field(..., pattern="^(accept|reject)$")


class GenerationPatchRequest(BaseModel):
    starred: bool | None = None
    pin_hero_front: bool | None = None
    pin_hero_portrait: bool | None = None
    pin_turnaround_view: str | None = None
    assign_look_id: str | None = None


class ProviderConfigPatch(BaseModel):
    config: dict[str, Any] = Field(default_factory=dict)


class PerceptionMapsRequest(BaseModel):
    views: list[str] = Field(default_factory=list)
    provider_id: str | None = None


class RunPodActionRequest(BaseModel):
    action: str = "stop"  # start | stop | restart | terminate
    lease_minutes: int | None = 60


class GpuStartRequest(BaseModel):
    gpu_id: str = "NVIDIA A40"
    pod_id: str | None = None  # a machine that was stopped, to be woken; otherwise a new one is rented
    datacenter_id: str = "ANY"  # ANY | EUROPE | NORTH_AMERICA | APAC | H3_GLOBAL | <DC_ID>
    lease_minutes: int = Field(default=720, ge=15, le=LEASE_MOST)  # the machine ends itself then, whatever it is doing
    price_agreed: bool = False  # for cards above the prices the project has agreed to


class ExportSculptRequest(BaseModel):
    generate_sheet: bool = True


class ReorderJobsRequest(BaseModel):
    job_ids: list[str] = Field(default_factory=list)


class ReorderJobItemsRequest(BaseModel):
    item_ids: list[str] = Field(default_factory=list)


# ---------- Pre-Sculpt Reference Audit & QC ----------


def evaluate_view_qc(photo_path: Path, view_id: str) -> dict[str, Any] | None:
    if not photo_path.is_file():
        return None
    try:
        rep = audit_view_image(photo_path, view_id)
        m = rep.get("metrics", {})
        aligned_iou: float | None = None
        try:
            gmask_path = resolve_guide_mask_path(view_id)
            if gmask_path and gmask_path.is_file():
                ph = cv2.imread(str(photo_path), cv2.IMREAD_COLOR)
                gm = cv2.imread(str(gmask_path), cv2.IMREAD_GRAYSCALE)
                if ph is not None and gm is not None:
                    gray = cv2.cvtColor(ph, cv2.COLOR_BGR2GRAY)
                    subj = (gray < 244).astype(np.uint8)
                    gm_resized = cv2.resize(gm, (subj.shape[1], subj.shape[0]), interpolation=cv2.INTER_NEAREST)
                    gbin = (gm_resized > 127).astype(np.uint8)
                    inter = int(np.logical_and(subj > 0, gbin > 0).sum())
                    union = int(np.logical_or(subj > 0, gbin > 0).sum())
                    if union > 0:
                        aligned_iou = round(inter / union, 3)
        except Exception:
            aligned_iou = None

        out: dict[str, Any] = {
            "passed": bool(rep.get("passed", False)),
            "status": rep.get("status", "fail"),
            "bg_lr_stops": m.get("bg_lr_stops", 0.0),
            "skin_lr_stops": m.get("skin_lr_stops", 0.0),
            "skin_shadow_stops": m.get("skin_shadow_stops", 0.0),
            "neck_shadow_stops": m.get("neck_shadow_stops", 0.0),
            "below_floor_shadow_stops": m.get("below_floor_shadow_stops", 0.0),
            "bg_rms": m.get("bg_rms", 0.0),
            "blocking_reasons": rep.get("blocking_reasons", []),
            "warnings": rep.get("warnings", []),
        }
        if aligned_iou is not None:
            out["aligned_iou"] = aligned_iou
        return out
    except Exception:
        return None


def is_casting_roll(stage: str, view: str, provider: str) -> bool:
    """A front picture from Casting. One of these is locked, and the character sheets take their light, stance and size from it."""
    return stage in ("explore", "confirm") and view == "front" and provider != "mock_studio"


def check_for_sheets(picture: Path, framing: str) -> dict[str, Any] | None:
    """Can the character sheets be drawn from this roll? Nothing when it could not be read: a roll is never lost over it."""
    try:
        return casting_sheet.read(picture) if framing == casting_sheet.FRAMING else sheet_casting.read(picture, full_body=framing == "full_body")
    except Exception as exc:
        print(f"[playground] the check for the sheets failed on {picture.name}: {type(exc).__name__}: {exc}", flush=True)
        return None


# ---------- Native Pre-Downscale Face Crop Extractor ----------


def extract_head_crop_png(png_bytes: bytes, *, min_width: int = 512) -> bytes | None:
    """Extract a centered head-and-shoulders square PNG from a full-body front render.

    Gives MiniMax H3's Qwen3-VL vision encoder ~240–315 px IPD instead of ~45 px IPD
    when bound as <Picture 2> during clothed->bare peels, hair->bald peels, and angle checks.
    """
    try:
        with Image.open(io.BytesIO(png_bytes)) as im:
            im = im.convert("RGB")
            w, h = im.size
            if w < min_width or h < min_width:
                return None
            side = min(w, max(256, int(round(h * 0.28))))
            x0 = max(0, (w - side) // 2)
            y0 = max(0, int(round(h * 0.015)))
            x1 = min(w, x0 + side)
            y1 = min(h, y0 + side)
            crop = im.crop((x0, y0, x1, y1))
            if crop.width > 1024:
                crop = crop.resize((1024, 1024), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        return None


def save_head_crop(store: PlaygroundStore, char_id: str, gen_id: str, png_bytes: bytes, fields: dict | None = None) -> str | None:
    """The face for cards and references. A casting sheet has a portrait of its own; `fields` says where."""
    crop_bytes = casting_sheet.portrait_png(png_bytes, fields) if fields else extract_head_crop_png(png_bytes)
    if not crop_bytes:
        return None
    rel = f"generations/crops/{gen_id}_face.png"
    dst = store.resolve_asset_path(char_id, rel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(crop_bytes)
    return rel


# ---------- Reference Binding Resolution (Auto-Wired 10-Point Bracketing!) ----------


def resolve_reference_bindings(
    store: PlaygroundStore,
    proj: CharacterProject,
    *,
    stage: str,
    view_id: str,
    provider_id: str,
    pose_preset: str,
    guide_style: str,
    use_pose_guide: bool,
    parent_id: str | None = None,
    face_crop_path: Path | None = None,
) -> tuple[list[ReferenceBinding], list[Path], str | None]:
    """Assemble ordered reference images + semantic roles for the provider.

    For 10-point turnaround:
      1. Pose guide (MakeHuman 3D mono mannequin for H3, stick+arrow diagram for Nano Banana)
      2. Bracketed turnaround anchor(s) (Wave 1 `front` for cardinals; 2-view bracket for obliques!)
      3. Locked Hero Front / Face reference for identity preservation
    """
    bindings: list[ReferenceBinding] = []
    paths: list[Path] = []
    used_paths: set[str] = set()
    guide_used_name: str | None = None

    def _add(role: str, label: str, p: Path | None) -> None:
        if p is None or not p.is_file():
            return
        sp = str(p.resolve())
        if sp in used_paths:
            return
        used_paths.add(sp)
        bindings.append(ReferenceBinding(role=role, label=label, path=sp))
        paths.append(p)

    gen_by_id = {g.id: g for g in proj.generations}

    def _gen_path(gid: str | None) -> Path | None:
        if not gid or gid not in gen_by_id:
            return None
        p = store.resolve_asset_path(proj.id, gen_by_id[gid].image_relpath)
        return p if p.is_file() else None

    if stage == "turnaround":
        view_spec = VIEW_BY_ID.get(view_id, VIEW_BY_ID["front"])
        guide_path: Path | None = None
        if use_pose_guide and pose_preset == "makehuman_forward_w":
            guide_path = resolve_guide_path(view_id, guide_style=guide_style, provider_id=provider_id)
            if guide_path:
                guide_used_name = guide_path.name

        # For Nano Banana, keep Pose Guide first (Image 1).
        # For MiniMax H3, put photographic identity anchors + face crop FIRST (<Picture 1..N-1>) and
        # the pose guide LAST (<Picture N>) so the grey dummy never dominates skin or proportions.
        if guide_path and provider_id != "minimax_h3":
            _add("pose_guide", f"Pose Guide ({view_spec.short_label})", guide_path)

        # Bracketed Turnaround Anchors (Wave 1 -> Wave 2)
        # On MiniMax H3 rear obliques (back_west / back_east), anchor strictly on `back` when present so side-profile
        # facial features in `west`/`east` never pull her head over her shoulder toward the camera.
        effective_brackets = (
            ("back",)
            if (provider_id == "minimax_h3" and view_id in ("back_west", "back_east") and proj.turnaround_slots.get("back"))
            else view_spec.brackets
        )
        for bracket_view in effective_brackets:
            bgid = proj.turnaround_slots.get(bracket_view)
            bp = _gen_path(bgid)
            if bp:
                _add(f"anchor_{bracket_view}", f"Turnaround Anchor ({bracket_view})", bp)

        # If front view or no turnaround anchors yet, bind Hero Front
        if view_id == "front" or not any(b.role.startswith("anchor_") for b in bindings):
            hp = _gen_path(proj.hero_front_id)
            if hp:
                _add("anchor_front", "Locked Hero Front", hp)

        # Face / Identity Reference (if angle sees the face).
        # For MiniMax H3 pitched views (above/below), omit the frontal direct-eye-contact close-up portrait
        # when a full-body anchor is already bound so her eyes stay level instead of tracking the pitched camera.
        include_face_ref = view_spec.needs_face_ref and not (
            provider_id == "minimax_h3"
            and view_id in ("above", "below")
            and any(b.role.startswith("anchor_") for b in bindings)
        )
        if include_face_ref:
            face_ref = next((r for r in proj.references if r.enabled and r.role == "face"), None)
            if face_ref:
                _add("face", face_ref.label or "Face Reference", store.get_reference_path(proj.id, face_ref))
            elif face_crop_path and face_crop_path.is_file():
                _add("face", "High-Res Face Crop", face_crop_path)
            elif proj.sculpt_face_crop_relpath:
                fp = store.resolve_asset_path(proj.id, proj.sculpt_face_crop_relpath)
                if fp.is_file():
                    _add("face", "Locked Sculpt Face Crop", fp)
            elif proj.hero_portrait_id:
                _add("face", "Hero Portrait", _gen_path(proj.hero_portrait_id))

        # If clothed turnaround, also include enabled outfit/hair references
        if proj.active_coverage == "clothed_turnaround":
            for ref in proj.references:
                if ref.enabled and ref.role in ("outfit", "hair"):
                    _add(ref.role, ref.label, store.get_reference_path(proj.id, ref))

        # On MiniMax H3 turnarounds, `guide_style == "auto"` intentionally omits the shaded MakeHuman dummy
        # whenever a photographic Hero/Wave-1 anchor is bound — preventing dummy neck/waist bloat while letting
        # H3's native 3D spatial understanding + Two-Wave Bracketing preserve the character's true proportions.
        # Users can still explicitly select `mono` or `stick` if they want a guide attached.
        attach_h3_guide = bool(
            guide_path
            and provider_id == "minimax_h3"
            and not (guide_style == "auto" and any(b.role.startswith("anchor_") for b in bindings))
        )
        if attach_h3_guide:
            _add("pose_guide", f"Pose Guide ({view_spec.short_label})", guide_path)
        elif provider_id == "minimax_h3" and guide_style == "auto":
            guide_used_name = None

    else:
        # Stages: explore | confirm | wardrobe
        if use_pose_guide and pose_preset == "makehuman_forward_w" and stage in ("explore", "confirm") and view_id in VIEW_BY_ID:
            gp = resolve_guide_path(view_id, guide_style=guide_style, provider_id=provider_id)
            if gp:
                guide_used_name = gp.name
                _add("pose_guide", "Front Pose Guide", gp)

        # Parent generation anchor for Confirm / Wardrobe / Candidate Workbench iterations
        if parent_id:
            _add("anchor_front", "Selected Roll", _gen_path(parent_id))
            if (
                face_crop_path
                and face_crop_path.is_file()
                and view_id not in ("back", "back_west", "back_east", "above", "below")
            ):
                _add("face", "High-Res Face Crop", face_crop_path)
        elif stage == "wardrobe":
            if proj.hero_front_id:
                _add("anchor_front", "Locked Hero Front", _gen_path(proj.hero_front_id))
            elif proj.hero_portrait_id:
                _add("face", "Locked Hero Portrait", _gen_path(proj.hero_portrait_id))

        # User-uploaded enabled references (ordered face -> body -> outfit -> hair -> pose -> style)
        role_priority = {r: i for i, r in enumerate(REFERENCE_ROLES)}
        for ref in sorted((r for r in proj.references if r.enabled), key=lambda x: role_priority.get(x.role, 99)):
            _add(ref.role, ref.label, store.get_reference_path(proj.id, ref))

    return bindings, paths, guide_used_name


# ---------- App Factory ----------

GREY_REST_S = 600.0  # after a lost connection no grey version is made in the background for so long


def create_app(
    store: PlaygroundStore | None = None,
    sheets: Sheets | None = None,
    *,
    auto_grey_backfill: bool | None = None,
    grey_poll_seconds: float = 15.0,
) -> FastAPI:
    pg_store = store or PlaygroundStore()
    app = FastAPI(title="Thrum Character Creation Playground", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    jobs_lock = threading.Lock()
    project_write_lock, reading_faces = threading.Lock(), threading.Lock()
    queue_cv = threading.Condition(jobs_lock)
    jobs: dict[str, dict[str, Any]] = {}
    pending_queue: list[str] = []
    job_workers: dict[str, Any] = {}
    job_specs: dict[str, dict[str, Any]] = {}
    job_cancel_flags: set[str] = set()
    diagnostics: deque[dict[str, Any]] = deque(maxlen=40)
    queue_persist_path = pg_store.root / "_render_queue.json"

    auto_grey_enabled = (os.getenv("THRUM_OFFLINE") != "1") if auto_grey_backfill is None else bool(auto_grey_backfill)
    allow_mock_backfill = auto_grey_backfill is True
    last_active_char_id: str | None = None
    grey_failed_at = Path(pg_store.root) / "_grey_failed.json"  # kept on disk: a studio that starts again must not pay for the same failures again
    grey_rest = {"until": 0.0}  # no grey versions in the background before this: the connection to the card was lost

    def _read_grey_failed() -> set[tuple[str, str]]:
        try:
            return {(c, g) for c, g in json.loads(grey_failed_at.read_text())}
        except (OSError, ValueError):
            return set()

    grey_backfill_failed = _read_grey_failed()

    def _grey_failed(char_id: str, gen_id: str, failed: bool) -> None:
        if ((char_id, gen_id) in grey_backfill_failed) == failed:
            return
        (grey_backfill_failed.add if failed else grey_backfill_failed.discard)((char_id, gen_id))
        atomic_write_json(grey_failed_at, sorted(grey_backfill_failed))

    def _pods_in_use() -> list[str]:
        """The pods the Playground itself is using: the one that renders its jobs, and one that is being set up."""
        boot = BOOTSTRAP_STATE.snapshot()
        used = [boot.get("pod_id")] if boot.get("active") else []
        with jobs_lock:
            if any(st.get("status") in ("running", "queued") for st in jobs.values()):
                used.append(TUNNEL_MANAGER.pod())
        return [p for p in used if p]

    gpu_guard = GpuGuard(
        pg_store.root / "_gpu_guard.json",
        machines=list_machines,
        probe=probe_pod_work,
        end=pod_lifecycle_action,
        note=lambda severity, summary, code: _record_diag("gpu", severity, summary, code=code),
        in_use=_pods_in_use,
        put=put_watchdog,
        net=stop_behind,
    )

    app.state.gpu_guard = gpu_guard  # a trial looks after its made-up machines with it

    def _busy() -> bool:
        with jobs_lock:
            return any(st.get("status") in ("running", "queued") for st in jobs.values())

    app.state.busy = _busy  # the program is not started again meanwhile
    held = threading.Event()
    app.state.hold = lambda on: held.set() if on else held.clear()  # no grey versions in the background while changed code waits for a pause

    def _auto_shutoff_snapshot() -> dict[str, Any]:
        snap = gpu_guard.snapshot(TUNNEL_MANAGER.pod())
        snap["busy"] = snap["busy"] or bool(_pods_in_use())
        return snap

    if os.getenv("THRUM_OFFLINE") != "1":
        ready = lambda: os.getenv("THRUM_OFFLINE") != "1" and has_runpod_key()
        threading.Thread(target=gpu_guard.run, args=(ready,), name="thrum-gpu-guard", daemon=True).start()

        def _mend_connection() -> None:
            wait = 20
            while True:
                time.sleep(wait)
                try:
                    wait = 20
                    if ready() and TUNNEL_MANAGER.mend():
                        _record_diag("gpu", "info", "The connection to the GPU had broken and stands again.")
                        _kick_idle_grey_backfill()
                except Exception:  # the machine may be gone: the panel shows that by itself
                    wait = 120

        threading.Thread(target=_mend_connection, name="thrum-connection", daemon=True).start()

    def _persist_queue_locked() -> None:
        """Persist unfinished queued/running generation jobs so hot-reloads never drop renders."""
        try:
            running_ids = [jid for jid, st in jobs.items() if st.get("status") == "running" and jid in job_specs and jid not in job_cancel_flags]
            queued_ids = [jid for jid in pending_queue if jid in jobs and jobs[jid].get("status") == "queued" and jid in job_specs]
            ordered = running_ids + [jid for jid in queued_ids if jid not in running_ids]
            saved_entries: list[dict[str, Any]] = []
            for jid in ordered:
                st = jobs[jid]
                spec = job_specs[jid]
                rem_items = []
                for it in st.get("items", []):
                    if it.get("status") in ("queued", "running"):
                        copy_it = dict(it)
                        copy_it["status"] = "queued"
                        rem_items.append(copy_it)
                if rem_items:
                    saved_entries.append(
                        {
                            "job_id": jid,
                            "char_id": spec["char_id"],
                            "body": spec["body"],
                            "items": rem_items,
                        }
                    )
            if saved_entries:
                atomic_write_json(queue_persist_path, {"jobs": saved_entries})
            elif queue_persist_path.is_file():
                queue_persist_path.unlink(missing_ok=True)
        except Exception:
            pass

    def _kick_idle_grey_backfill() -> None:
        if not auto_grey_enabled:
            return
        with queue_cv:
            queue_cv.notify()

    def _is_bare_needing_grey(proj: CharacterProject, gen: GenerationRecord) -> bool:
        if gen.coverage_mode != "unobstructed_anatomy":
            return False
        if gen.framing not in (casting_sheet.FRAMING, "full_body"):
            return False
        if gen.stage not in ("explore", "confirm"):
            return False
        pid = gen.provider or proj.active_provider
        if pid == "mock_studio" and not allow_mock_backfill:
            return False
        if pid not in PROVIDERS:
            return False
        if (proj.id, gen.id) in grey_backfill_failed:
            return False
        try:
            if not pg_store.resolve_asset_path(proj.id, gen.image_relpath).is_file():
                return False
        except Exception:
            return False
        has_grey = any(
            g2.coverage_mode == "minimal_neutral_cover"
            and ((gen.pair_id and g2.pair_id == gen.pair_id) or g2.parent_id == gen.id)
            for g2 in proj.generations
        )
        if has_grey:
            return False
        with jobs_lock:
            for st in jobs.values():
                if st.get("status") not in ("queued", "running"):
                    continue
                if st.get("character_id") != proj.id:
                    continue
                if st.get("source_gen_id") == gen.id:
                    return False
                if gen.pair_id and any(
                    it.get("pair_id") == gen.pair_id
                    and it.get("cov_override") == "minimal_neutral_cover"
                    and it.get("status") in ("queued", "running")
                    for it in st.get("items", [])
                ):
                    return False
        return True

    def _find_next_missing_grey() -> tuple[CharacterProject, GenerationRecord] | None:
        try:
            summaries = pg_store.list_projects()
        except Exception:
            return None
        summaries.sort(key=lambda s: str(s.get("updated_at") or ""), reverse=True)
        ordered_ids = [str(s["id"]) for s in summaries if s.get("id")]
        if last_active_char_id and last_active_char_id in ordered_ids:
            ordered_ids.remove(last_active_char_id)
            ordered_ids.insert(0, last_active_char_id)
        for cid in ordered_ids:
            try:
                proj = pg_store.load(cid)
            except Exception:
                continue
            for gen in reversed(proj.generations):
                if _is_bare_needing_grey(proj, gen):
                    return proj, gen
        return None

    def _is_provider_ready_for_backfill(pid: str) -> bool:
        if pid == "mock_studio":
            return allow_mock_backfill
        if pid == "minimax_h3":
            ep = _resolve_h3_endpoint()
            if not ep:
                return False
            try:
                return bool(check_comfy_h3_health(ep).get("has_h3_node"))
            except Exception:
                return False
        prov = PROVIDERS.get(pid)
        if not prov:
            return False
        try:
            return bool(prov.status(provider_configs().get(pid, {})).get("ready"))
        except Exception:
            return False

    def _try_start_idle_grey_job() -> bool:
        if held.is_set() or time.monotonic() < grey_rest["until"]:
            return False
        candidate = _find_next_missing_grey()
        if not candidate:
            return False
        proj, rec = candidate
        pid = rec.provider or proj.active_provider
        if not _is_provider_ready_for_backfill(pid):
            return False
        try:
            req, _pair_id = _build_pair_request(proj.id, rec.id, target_cov="minimal_neutral_cover")
            snap = _submit_generation_job(
                proj.id,
                req,
                background=True,
                source_gen_id=rec.id,
                only_if_idle=True,
            )
            return snap is not None
        except Exception:
            return False

    def _queue_dispatcher() -> None:
        while True:
            worker_fn = None
            job_id = None
            with queue_cv:
                if pending_queue:
                    job_id = pending_queue.pop(0)
                    worker_fn = job_workers.pop(job_id, None)
                    st = jobs.get(job_id)
                    if not st or st.get("status") == "cancelled" or job_id in job_cancel_flags:
                        if st and st.get("status") != "cancelled":
                            st["status"] = "cancelled"
                            st["progress_detail"] = "Cancelled"
                            for it in st.get("items", []):
                                if it.get("status") == "queued":
                                    it["status"] = "cancelled"
                        continue
            if worker_fn is not None:
                try:
                    worker_fn()
                except Exception as exc:
                    _update_job(job_id, status="error", progress_detail=f"Worker error: {exc}")
                continue

            if auto_grey_enabled and _try_start_idle_grey_job():
                continue

            with queue_cv:
                if not pending_queue:
                    queue_cv.wait(timeout=grey_poll_seconds if auto_grey_enabled else None)

    dispatcher_thread = threading.Thread(target=_queue_dispatcher, name="thrum-pg-queue", daemon=True)
    dispatcher_thread.start()

    def _enqueue_job(
        job_id: str,
        job_state: dict[str, Any],
        worker_fn: Any,
        *,
        persist_spec: dict[str, Any] | None = None,
        background: bool = False,
        only_if_idle: bool = False,
    ) -> dict[str, Any] | None:
        with queue_cv:
            if only_if_idle and (
                pending_queue or any(st.get("status") == "running" for st in jobs.values())
            ):
                return None
            jobs[job_id] = job_state
            job_workers[job_id] = worker_fn
            if persist_spec is not None and not background:
                job_specs[job_id] = persist_spec
            if background:
                pending_queue.append(job_id)
            else:
                insert_at = next(
                    (i for i, qid in enumerate(pending_queue) if jobs.get(qid, {}).get("background")),
                    len(pending_queue),
                )
                pending_queue.insert(insert_at, job_id)
            if TUNNEL_MANAGER.pod():
                gpu_guard.touch(TUNNEL_MANAGER.pod())
            _persist_queue_locked()
            snap = _snapshot_job_locked(job_id)
            queue_cv.notify()
        return snap

    def _snapshot_job_locked(job_id: str) -> dict[str, Any]:
        st = jobs[job_id]
        out = dict(st)
        out["items"] = [dict(it) for it in st.get("items", [])]
        out["generated_ids"] = list(st.get("generated_ids", []))
        out["errors"] = list(st.get("errors", []))
        out["error_items"] = list(st.get("error_items", []))
        if st.get("status") == "running":
            out["queue_position"] = 0
        elif job_id in pending_queue:
            out["queue_position"] = pending_queue.index(job_id) + 1
        else:
            out["queue_position"] = None
        out["cancellable"] = st.get("status") in ("queued", "running")
        return out

    def _record_diag(
        source: str,
        severity: str,
        summary: str,
        *,
        detail: str = "",
        code: str = "",
        action: str = "",
    ) -> None:
        with jobs_lock:
            diagnostics.appendleft(
                {
                    "id": secrets.token_hex(4),
                    "timestamp": utc_now_iso(),
                    "source": source,
                    "severity": severity,  # info | warn | error
                    "summary": summary,
                    "detail": detail[:600],
                    "code": code,
                    "action": action,
                }
            )

    def _resolve_h3_endpoint() -> str:
        return str(provider_configs().get("minimax_h3", {}).get("endpoint_url") or "").strip()

    # Ensure at least one starter character exists only if user explicitly creates one — keep empty clean or let UI guide
    def _update_job(job_id: str, **patch: Any) -> None:
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id].update(patch)

    # ---------- Static Frontend Routes ----------

    server_boot_id = secrets.token_hex(6)
    no_cache_headers = {"Cache-Control": "no-store, max-age=0"}

    def _asset_mtime(name: str) -> int:
        p = WEB_DIR / name
        try:
            return p.stat().st_mtime_ns
        except OSError:
            return 0

    def _load_sculpt_characters() -> list[dict[str, Any]]:
        idx_path = WEB_DIR / "public" / "sculpt-inspector" / "index.json"
        if not idx_path.is_file():
            return []
        try:
            raw = json.loads(idx_path.read_text(encoding="utf-8"))
            chars = raw.get("characters")
            return chars if isinstance(chars, list) else []
        except Exception:
            return []

    def _render_playground_html() -> HTMLResponse:
        html = (WEB_DIR / "playground.html").read_text(encoding="utf-8")
        css_v = _asset_mtime("playground.css")
        js_v = _asset_mtime("playground.js")
        html = html.replace('href="/playground.css"', f'href="/playground.css?v={css_v}"')
        html = html.replace('src="/playground.js"', f'src="/playground.js?v={js_v}"')
        return HTMLResponse(content=html, headers=no_cache_headers)

    def _render_sculpt_html() -> HTMLResponse:
        html = (WEB_DIR / "sculpt.html").read_text(encoding="utf-8")
        importmap_and_embed = """  <script type="importmap">
  {
    "imports": {
      "three": "/vendor/three/build/three.module.js",
      "three/addons/": "/vendor/three/examples/jsm/"
    }
  }
  </script>
  <style id="studioEmbedStyles">
    html[data-embed="1"] .topbar { display: none !important; }
    html[data-embed="1"] body { height: 100vh; display: flex; flex-direction: column; }
    html[data-embed="1"] .workspace { flex: 1; min-height: 0; height: auto !important; }
    @media (max-width: 1080px) {
      .workspace {
        grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) !important;
        grid-template-rows: minmax(280px, 1fr) auto !important;
        overflow-y: auto !important;
      }
      .diag-pane {
        grid-column: 1 / -1 !important;
        max-height: 240px !important;
      }
    }
    html[data-theme="light"] {
      --bg: #f3f3f1;
      --panel: #ffffff;
      --panel-alt: #eaeae6;
      --panel-2: #eaeae6;
      --border: #d5d5cf;
      --text: #171715;
      --muted: #575751;
      --accent: #9a4412;
      --accent-dim: rgba(154, 68, 18, 0.12);
      --ok: #146c38;
      --warn: #8a4b08;
      --bad: #b42318;
    }
    html[data-theme="light"] body { background: #f3f3f1; color: #171715; }
    html[data-theme="light"] .control-strip,
    html[data-theme="light"] .pane { background: #ffffff; border-color: #d5d5cf; color: #171715; }
    html[data-theme="light"] .pane-head,
    html[data-theme="light"] .pane-foot { background: #f7f7f5; border-color: #e2e2dc; color: #171715; }
    html[data-theme="light"] .pill-row button,
    html[data-theme="light"] .seg-tabs button,
    html[data-theme="light"] .tool-btn,
    html[data-theme="light"] select { background: #eaeae6; color: #171715; border-color: #cfcfc8; }
    html[data-theme="light"] .pill-row button.active,
    html[data-theme="light"] .seg-tabs button.active,
    html[data-theme="light"] .error-cta-btn { background: #9a4412 !important; color: #ffffff !important; border-color: #9a4412 !important; }
    html[data-theme="light"] .timeline-table tr.active td { background: rgba(154, 68, 18, 0.12) !important; color: #171715 !important; }
    html[data-sfw="1"] #refImage { filter: blur(18px) saturate(0.75); transition: filter 160ms ease; }
    html[data-sfw="1"] #refViewport:hover #refImage { filter: blur(12px) saturate(0.8); }
  </style>
  <script>
    (function () {
      const p = new URLSearchParams(location.search);
      if (p.get("embed") === "1") document.documentElement.dataset.embed = "1";
      if (p.get("theme")) document.documentElement.dataset.theme = p.get("theme");
      if (p.get("sfw") === "1") document.documentElement.dataset.sfw = "1";
      window.addEventListener("message", function (ev) {
        const msg = ev && ev.data;
        if (!msg || msg.source !== "thrum-studio") return;
        if (msg.theme) document.documentElement.dataset.theme = msg.theme;
        if (typeof msg.sfw === "boolean") document.documentElement.dataset.sfw = msg.sfw ? "1" : "0";
        if (msg.view) {
          const wanted = String(msg.view).toLowerCase();
          const btns = document.querySelectorAll("#viewNav button");
          btns.forEach(function (b) {
            const key = String(b.dataset.view || b.textContent || "").toLowerCase().replace(/[^a-z0-9]+/g, "_");
            if (key === wanted && !b.classList.contains("active")) {
              b.click();
            }
          });
        }
      });
    })();
  </script>"""
        html = html.replace("</head>", f"{importmap_and_embed}\n</head>", 1)
        return HTMLResponse(content=html, headers=no_cache_headers)

    @app.get("/")
    def index_page():
        return _render_playground_html()

    @app.get("/characters")
    @app.get("/characters/{char_id}")
    @app.get("/characters/{char_id}/{stage}")
    def spa_character_routes(char_id: str | None = None, stage: str | None = None):
        return _render_playground_html()

    @app.get("/playground.html")
    def playground_page():
        return _render_playground_html()

    @app.get("/playground.css")
    def playground_css():
        return FileResponse(WEB_DIR / "playground.css", media_type="text/css", headers=no_cache_headers)

    @app.get("/playground.js")
    def playground_js():
        return FileResponse(WEB_DIR / "playground.js", media_type="application/javascript", headers=no_cache_headers)

    @app.get("/studio/{relpath:path}")
    def studio_module_asset(relpath: str):
        studio_root = (WEB_DIR / "studio").resolve()
        target = (studio_root / relpath).resolve()
        if studio_root not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Studio asset not found")
        media = "text/css" if target.suffix == ".css" else "application/javascript"
        return FileResponse(target, media_type=media, headers=no_cache_headers)

    @app.get("/sculpt.html")
    def sculpt_page():
        return _render_sculpt_html()

    @app.get("/sculpt.css")
    def sculpt_css():
        return FileResponse(WEB_DIR / "sculpt.css", media_type="text/css", headers=no_cache_headers)

    @app.get("/sculpt.js")
    def sculpt_js():
        return FileResponse(WEB_DIR / "sculpt.js", media_type="application/javascript", headers=no_cache_headers)

    @app.get("/sculpt-inspector/{relpath:path}")
    def sculpt_inspector_asset(relpath: str):
        insp_root = (WEB_DIR / "public" / "sculpt-inspector").resolve()
        target = (insp_root / relpath).resolve()
        if insp_root not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Sculpt inspector asset not found")
        return FileResponse(target)

    @app.get("/vendor/three/{relpath:path}")
    def vendor_three_asset(relpath: str):
        three_root = (ROOT / "node_modules" / "three").resolve()
        target = (three_root / relpath).resolve()
        if three_root not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Three.js module not found")
        media = "application/javascript" if target.suffix in (".js", ".mjs") else None
        return FileResponse(target, media_type=media)

    @app.get("/api/dev/version")
    def dev_version():
        studio_mtimes = 0
        studio_dir = WEB_DIR / "studio"
        if studio_dir.is_dir():
            for fp in studio_dir.glob("*.js"):
                try:
                    studio_mtimes ^= fp.stat().st_mtime_ns
                except OSError:
                    pass
        return {
            "boot_id": server_boot_id,
            "html": _asset_mtime("playground.html"),
            "css": _asset_mtime("playground.css"),
            "js": _asset_mtime("playground.js") ^ studio_mtimes,
        }

    @app.get("/mark.svg")
    def mark_svg():
        return FileResponse(WEB_DIR / "public" / "mark.svg", media_type="image/svg+xml")

    # ---------- Bootstrap & Metadata ----------

    @app.get("/api/bootstrap")
    def bootstrap():
        return {
            "providers": list_providers_info(),
            "views_10": [asdict(v) for v in VIEWS_10],
            "orbit_ring": list(ORBIT_RING_ORDER),
            "pose_presets": list(POSE_PRESETS.values()),
            "style_presets": list(STYLE_PRESETS.values()),
            "coverage_modes": list(COVERAGE_MODES.values()),
            "reference_roles": list(REFERENCE_ROLES),
            "prompt_tokens": AVAILABLE_TOKENS,
            "starter_presets": {k: {"id": k, "label": v["label"]} for k, v in STARTER_PRESETS.items()},
            "available_guides": list_available_guides(),
            "sculpt_characters": _load_sculpt_characters(),
            "projects": pg_store.list_projects(),
            "characters": pg_store.list_characters(),
        }

    # ---------- Projects & Characters CRUD ----------

    @app.get("/api/characters")
    def list_characters():
        return {"characters": pg_store.list_characters()}

    @app.get("/api/projects")
    def list_projects():
        return {"projects": pg_store.list_projects()}

    @app.post("/api/projects")
    def create_project(body: CreateProjectRequest):
        try:
            proj = pg_store.create(
                body.title,
                char_id=body.char_id,
                preset_id=body.preset_id,
                dna_override=body.dna_override,
                character_group=body.character_group,
                character_name=body.character_name,
                version_label=body.version_label,
            )
            return proj.to_dict()
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/projects/{char_id}/versions")
    def create_project_version(char_id: str, body: CreateVersionRequest):
        try:
            proj = pg_store.create_version(
                char_id,
                mode=body.mode,
                version_label=body.version_label,
            )
            return proj.to_dict()
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Character '{char_id}' not found")
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/projects/{char_id}")
    def get_project(char_id: str):
        nonlocal last_active_char_id
        try:
            proj = pg_store.load(char_id)
            proj.ensure_candidates()
            last_active_char_id = char_id
            return proj.to_dict()
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Character '{char_id}' not found")
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.put("/api/projects/{char_id}")
    def update_project(char_id: str, body: UpdateProjectRequest):
        with project_write_lock:
            try:
                proj = pg_store.load(char_id)
            except FileNotFoundError:
                raise HTTPException(status_code=404, detail=f"Character '{char_id}' not found")

            if body.title is not None:
                proj.title = body.title.strip() or proj.title
            if body.character_group is not None:
                proj.character_group = body.character_group.strip()
            if body.character_name is not None:
                proj.character_name = body.character_name.strip() or proj.character_name
            if body.version_label is not None:
                proj.version_label = body.version_label.strip() or proj.version_label
            if body.dna is not None:
                merged = proj.dna.to_dict()
                merged.update(body.dna)
                proj.dna = CharacterDNA.from_dict(merged)
            if body.positive_template is not None:
                proj.positive_template = body.positive_template
            if body.negative_prompt is not None:
                proj.negative_prompt = body.negative_prompt
            if body.auto_compose is not None:
                proj.auto_compose = body.auto_compose
            if body.active_provider is not None and body.active_provider in PROVIDERS:
                proj.active_provider = body.active_provider
            if body.style_preset is not None and body.style_preset in STYLE_PRESETS:
                proj.style_preset = body.style_preset
            if body.active_pose is not None and body.active_pose in POSE_PRESETS:
                proj.active_pose = body.active_pose
            if body.active_coverage is not None and body.active_coverage in COVERAGE_MODES:
                proj.active_coverage = body.active_coverage
            if body.default_studio_wear is not None:
                proj.default_studio_wear = body.default_studio_wear
            if body.guide_style is not None:
                proj.guide_style = body.guide_style
            if body.seed is not None:
                proj.seed = int(body.seed)
            if body.seed_locked is not None:
                proj.seed_locked = body.seed_locked
            if body.active_look_id is not None:
                proj.active_look_id = body.active_look_id or None
            if body.hero_front_id is not None:
                proj.hero_front_id = body.hero_front_id or None
            if body.hero_portrait_id is not None:
                proj.hero_portrait_id = body.hero_portrait_id or None
            if body.view_prompt_overrides is not None:
                proj.view_prompt_overrides = {k: v for k, v in body.view_prompt_overrides.items() if k in VIEW_BY_ID}

            pg_store.save(proj)
            return proj.to_dict()

    @app.delete("/api/projects/{char_id}")
    def delete_project(char_id: str):
        try:
            pg_store.delete(char_id)
            return {"deleted": char_id}
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ---------- References ----------

    @app.post("/api/projects/{char_id}/references")
    async def upload_reference(
        char_id: str,
        file: UploadFile = File(...),
        role: str = Form("face"),
        label: str = Form(""),
    ):
        if role not in REFERENCE_ROLES:
            raise HTTPException(status_code=400, detail=f"Invalid role '{role}'. Expected one of {REFERENCE_ROLES}")
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty file")
        try:
            asset = pg_store.add_reference(char_id, raw, file.filename or "reference.png", role=role, label=label)
            return asset.to_dict()
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Character '{char_id}' not found")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read image: {exc}")

    @app.patch("/api/projects/{char_id}/references/{ref_id}")
    def patch_reference(char_id: str, ref_id: str, body: ReferencePatchRequest):
        proj = pg_store.load(char_id)
        ref = next((r for r in proj.references if r.id == ref_id), None)
        if not ref:
            raise HTTPException(status_code=404, detail="Reference not found")
        if body.role is not None and body.role in REFERENCE_ROLES:
            ref.role = body.role
        if body.label is not None:
            ref.label = body.label.strip()
        if body.enabled is not None:
            ref.enabled = body.enabled
        if body.weight is not None:
            ref.weight = max(0.0, min(2.0, float(body.weight)))
        pg_store.save(proj)
        return ref.to_dict()

    @app.delete("/api/projects/{char_id}/references/{ref_id}")
    def delete_reference(char_id: str, ref_id: str):
        proj = pg_store.load(char_id)
        ref = next((r for r in proj.references if r.id == ref_id), None)
        if not ref:
            raise HTTPException(status_code=404, detail="Reference not found")
        p = pg_store.get_reference_path(char_id, ref)
        if p.is_file():
            p.unlink()
        proj.references = [r for r in proj.references if r.id != ref_id]
        pg_store.save(proj)
        return {"deleted": ref_id}

    # ---------- Wardrobe & Hair Looks ----------

    @app.post("/api/projects/{char_id}/looks")
    def create_look(char_id: str, body: LookInput):
        proj = pg_store.load(char_id)
        look = LookPreset(
            id=f"look-{secrets.token_hex(4)}",
            name=body.name.strip(),
            hair_style=body.hair_style.strip(),
            hair_color=body.hair_color.strip(),
            facial_hair=body.facial_hair.strip() or "none",
            outfit=body.outfit.strip(),
            footwear=body.footwear.strip(),
            accessories=body.accessories.strip() or "none",
            notes=body.notes.strip(),
        )
        proj.looks.append(look)
        proj.active_look_id = look.id
        pg_store.save(proj)
        return look.to_dict()

    @app.put("/api/projects/{char_id}/looks/{look_id}")
    def update_look(char_id: str, look_id: str, body: LookInput):
        proj = pg_store.load(char_id)
        look = next((lk for lk in proj.looks if lk.id == look_id), None)
        if not look:
            raise HTTPException(status_code=404, detail="Look not found")
        look.name = body.name.strip()
        look.hair_style = body.hair_style.strip()
        look.hair_color = body.hair_color.strip()
        look.facial_hair = body.facial_hair.strip() or "none"
        look.outfit = body.outfit.strip()
        look.footwear = body.footwear.strip()
        look.accessories = body.accessories.strip() or "none"
        look.notes = body.notes.strip()
        pg_store.save(proj)
        return look.to_dict()

    @app.delete("/api/projects/{char_id}/looks/{look_id}")
    def delete_look(char_id: str, look_id: str):
        proj = pg_store.load(char_id)
        proj.looks = [lk for lk in proj.looks if lk.id != look_id]
        if proj.active_look_id == look_id:
            proj.active_look_id = proj.looks[0].id if proj.looks else None
        pg_store.save(proj)
        return {"deleted": look_id}

    # ---------- Prompt Preview Compiler ----------

    @app.post("/api/projects/{char_id}/compile-prompt")
    def compile_prompt_preview(char_id: str, body: CompilePromptRequest):
        proj = pg_store.load(char_id)
        if body.back_profile_note is not None and body.back_profile_note.strip():
            proj.dna.back_profile = body.back_profile_note.strip()
        pid = body.provider_id or proj.active_provider
        prov = PROVIDERS.get(pid)
        if not prov:
            raise HTTPException(status_code=400, detail=f"Unknown provider '{pid}'")
        caps = prov.capabilities()
        face_crop_path: Path | None = None
        if body.include_face_crop and body.face_crop_relpath:
            fp = pg_store.resolve_asset_path(char_id, body.face_crop_relpath)
            if fp.is_file():
                face_crop_path = fp
        bindings, _, guide_used = resolve_reference_bindings(
            pg_store,
            proj,
            stage=body.stage,
            view_id=body.view_id,
            provider_id=pid,
            pose_preset=body.pose_preset or ("portrait_bust" if body.framing == "portrait" else proj.active_pose),
            guide_style=proj.guide_style,
            use_pose_guide=(body.stage == "turnaround" or body.use_pose_guide) and body.framing != "portrait",
            parent_id=body.parent_id,
            face_crop_path=face_crop_path,
        )
        compiled = compile_prompt(
            proj,
            stage=body.stage,
            framing=body.framing,
            view_id=body.view_id,
            provider_id=pid,
            look_id=body.look_id,
            pose_preset=body.pose_preset,
            coverage_mode=body.coverage_mode,
            layer=body.layer,
            custom_positive=body.custom_positive,
            custom_negative=body.custom_negative,
            retry_note=body.retry_note,
            reference_bindings=bindings,
            supports_native_negative=caps.supports_negative_prompt,
            include_studio_wear=body.include_studio_wear,
            style_preset=body.style_preset,
        )
        use_look = None
        if body.stage == "wardrobe":
            use_look = next((lk for lk in proj.looks if lk.id == (body.look_id or proj.active_look_id)), None)
        scoped = scope_dna_traits(
            effective_dna_with_look(proj.dna, use_look),
            view_id=body.view_id,
            layer=body.layer,
            coverage_mode=body.coverage_mode,
        )
        return {
            "positive": compiled.positive,
            "negative": compiled.negative,
            "provider_style": compiled.provider_style,
            "variables": compiled.variables,
            "scoped_traits": scoped,
            "reference_bindings": compiled.reference_bindings,
            "guide_used": guide_used,
            "warnings": compiled.warnings,
        }

    # ---------- Generation & 10-Point Rotation Job Runner ----------

    def _submit_generation_job(
        char_id: str,
        body: GenerateRequest,
        *,
        existing_job_id: str | None = None,
        resume_items: list[dict[str, Any]] | None = None,
        background: bool = False,
        source_gen_id: str | None = None,
        only_if_idle: bool = False,
    ) -> dict[str, Any] | None:
        try:
            proj = pg_store.load(char_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Character project not found")
        pid = body.provider_id or proj.active_provider
        if pid not in PROVIDERS:
            raise HTTPException(status_code=400, detail=f"Unknown provider '{pid}'")

        if body.framing == casting_sheet.FRAMING:
            # A casting sheet comes from words and a seed alone, always in the light the character sheets need. Only its dressed twin or a Master grown from a Draft keeps parent_id.
            alone = {"style_preset": "sheets", "reference_ids_override": [], "use_pose_guide": False, "include_face_crop": False, "face_crop_relpath": None, "retry_note": ""}
            body = body.model_copy(update=alone if (body.pair_id or body.grow_from_draft) else {**alone, "parent_id": None})

        base_seed = body.seed if body.seed is not None else proj.seed
        seed_locked = body.seed_locked if body.seed_locked is not None else proj.seed_locked

        # Freeze prompt-shaping inputs (DNA, prompt, negative, active references, pose, studio wear)
        # at queue time so editing Variables or toggling references for the NEXT batch NEVER
        # mutates or splits an already-running batch (and Grey/Bare pairs always stay identical!).
        frozen_proj = copy.deepcopy(proj)
        frozen_ref_ids = sorted(r.id for r in frozen_proj.references if (r.enabled if body.reference_ids_override is None else r.id in body.reference_ids_override))
        first_view = (body.views or ["front"])[0]
        snap_pose = body.pose_preset or ("portrait_bust" if body.framing == "portrait" else frozen_proj.active_pose)
        snap_use_sw = body.include_studio_wear if body.include_studio_wear is not None else frozen_proj.default_studio_wear
        snap_cov = body.coverage_mode or (
            frozen_proj.active_coverage if body.stage == "turnaround" else (
                "minimal_neutral_cover" if snap_use_sw and body.framing != "portrait" else "clothed_turnaround"
            )
        )
        snap_raw_prompt = (body.custom_positive if body.custom_positive is not None else frozen_proj.positive_template or "").strip()
        snap_display_prompt = snap_raw_prompt
        if not snap_display_prompt:
            try:
                preview_compiled = compile_prompt(
                    frozen_proj,
                    stage=body.stage,
                    framing=body.framing,
                    view_id=first_view,
                    provider_id=pid,
                    look_id=body.look_id,
                    pose_preset=snap_pose,
                    coverage_mode=snap_cov,
                    custom_positive=body.custom_positive,
                    custom_negative=body.custom_negative,
                    retry_note=body.retry_note,
                    reference_bindings=[],
                    supports_native_negative=PROVIDERS[pid].capabilities().supports_negative_prompt,
                    include_studio_wear=snap_use_sw,
                )
                paras = [p.strip() for p in re.split(r"\n\n+", preview_compiled.positive or "") if p.strip()]
                snap_display_prompt = re.sub(
                    r"\bof <Subject 1>,\s*",
                    "of ",
                    next(
                        (
                            p
                            for p in paras
                            if not re.match(r"^(The person in <Picture|<Picture \d+>|Match the|Align exact|Preserve the exact)", p, re.I)
                        ),
                        paras[0] if paras else "Studio render",
                    ),
                    flags=re.I,
                )
            except Exception:
                snap_display_prompt = "Studio render"
        snap_ref_key = ",".join(frozen_ref_ids)
        snap_group_key = f"{snap_display_prompt.lower()}||{body.framing}||{body.quality_tier}||refs:{snap_ref_key}"

        if resume_items is not None:
            items = [dict(it) for it in resume_items]
        else:
            # Order turnaround views automatically so Wave 1 (front -> back, west, east) always precedes Wave 2!
            requested_views = list(body.views or ["front"])
            if body.stage == "turnaround":
                valid_views = [v for v in requested_views if v in VIEW_BY_ID]
                if not valid_views:
                    raise HTTPException(status_code=400, detail="No valid turnaround view IDs provided")
                # Sort: front first, then other wave 1, then wave 2
                def _order_key(vid: str) -> tuple[int, int]:
                    if vid == "front":
                        return (0, 0)
                    spec = VIEW_BY_ID[vid]
                    return (spec.wave, list(VIEW_BY_ID.keys()).index(vid))

                valid_views.sort(key=_order_key)
                tasks = [(vid, 0, None, None, None) for vid in valid_views]
            else:
                vid = requested_views[0]
                if body.dual_grey_and_nude and body.framing != "portrait" and body.stage in ("explore", "confirm"):
                    # Interleave Bare #i -> Studio Grey #i per roll: Bare is always created first as the
                    # canonical source, and its matched Studio Grey SFW image is derived immediately from it
                    # (so SFW mode never waits for an entire 4x bare batch before showing its first Grey roll).
                    pair_seeds = [
                        (int(base_seed) + i if seed_locked else random.randint(100000, 999999999))
                        for i in range(body.count)
                    ]
                    pair_ids = [f"pair-{secrets.token_hex(4)}" for _ in range(body.count)]
                    tasks = []
                    for i in range(body.count):
                        tasks.append((vid, i, "unobstructed_anatomy", pair_seeds[i], pair_ids[i]))
                        tasks.append((vid, i, "minimal_neutral_cover", pair_seeds[i], pair_ids[i]))
                else:
                    single_cov = body.coverage_mode if body.pair_id else None
                    tasks = [(vid, i, single_cov, None, body.pair_id) for i in range(body.count)]

            items = []
            for idx_t, (vid, roll_idx, cov_ov, item_seed, item_pair_id) in enumerate(tasks):
                v_label = VIEW_BY_ID[vid].short_label if (body.stage == "turnaround" and vid in VIEW_BY_ID) else (
                    f"{vid} #{roll_idx + 1}" if len(tasks) > 1 else vid
                )
                if cov_ov == "minimal_neutral_cover":
                    v_label += " (Grey)"
                elif cov_ov == "unobstructed_anatomy":
                    v_label += " (Bare)"
                items.append(
                    {
                        "id": f"it-{secrets.token_hex(4)}",
                        "view": vid,
                        "label": v_label,
                        "roll_idx": roll_idx,
                        "cov_override": cov_ov,
                        "seed": item_seed if item_seed is not None or seed_locked else random.randint(100000, 999999999),  # settled now, so that a restart goes on with the same picture
                        "pair_id": item_pair_id,
                        "status": "queued",
                        "generation_id": None,
                        "error": None,
                    }
                )

        job_id = existing_job_id or f"job-{secrets.token_hex(5)}"

        job_state: dict[str, Any] = {
            "id": job_id,
            "character_id": char_id,
            "character_title": proj.title,
            "stage": body.stage,
            "framing": body.framing,
            "quality_tier": body.quality_tier,
            "provider": pid,
            "group_key": snap_group_key,
            "display_prompt": snap_display_prompt,
            "raw_prompt": snap_raw_prompt,
            "reference_ids": frozen_ref_ids,
            "status": "queued",
            "total": len(items),
            "completed": 0,
            "current_view": items[0]["view"] if items else "",
            "current_item_id": None,
            "progress_detail": "Queued…",
            "items": items,
            "generated_ids": [],
            "errors": [],
            "error_items": [],
            "created_at": utc_now_iso(),
            "background": background,
            "source_gen_id": source_gen_id,
        }

        def _worker() -> None:
            _update_job(job_id, status="running", progress_detail="Preparing prompt & references…")
            provider = PROVIDERS[pid]
            caps = provider.capabilities()
            prov_cfg = provider_configs().get(pid, {})  # of this moment: a job stays on the machine it began on, also when the studio moves to another one

            while True:
                with jobs_lock:
                    st = jobs.get(job_id)
                    if not st or job_id in job_cancel_flags:
                        if st:
                            for it in st.get("items", []):
                                if it.get("status") == "queued":
                                    it["status"] = "cancelled"
                        break
                    next_item = next((it for it in st["items"] if it["status"] == "queued"), None)
                    if next_item is None:
                        break
                    next_item["status"] = "running"
                    item_id = next_item["id"]
                    view_id = next_item["view"]
                    roll_idx = int(next_item.get("roll_idx", 0))
                    task_cov_override = next_item.get("cov_override")
                    item_seed = next_item.get("seed")
                    item_pair_id = next_item.get("pair_id") or body.pair_id
                    active_total = sum(1 for it in st["items"] if it["status"] != "cancelled")
                    done_before = sum(1 for it in st["items"] if it["status"] in ("done", "error"))
                    st["total"] = active_total
                    st["completed"] = done_before
                    st["current_view"] = view_id
                    st["current_item_id"] = item_id
                    st["progress_detail"] = f"Starting {next_item['label']} ({done_before + 1}/{active_total})…"

                try:
                    # Use the frozen batch snapshot for DNA, prompt, references, and pose so user edits
                    # made while a batch is running NEVER mutate remaining items or break Grey/Bare parity.
                    # Only refresh turnaround_slots / generations / hero_front_id so Wave 2 sees Wave 1 anchors!
                    cur_proj = copy.deepcopy(frozen_proj)
                    latest_proj = pg_store.load(char_id)
                    cur_proj.generations = latest_proj.generations
                    cur_proj.turnaround_slots = latest_proj.turnaround_slots
                    cur_proj.hero_front_id = latest_proj.hero_front_id
                    cur_proj.hero_portrait_id = latest_proj.hero_portrait_id
                    cur_proj.candidates = latest_proj.candidates
                    if body.back_profile_note is not None and body.back_profile_note.strip():
                        cur_proj.dna.back_profile = body.back_profile_note.strip()

                    if body.reference_ids_override is not None:
                        allowed = set(body.reference_ids_override)
                        for r in cur_proj.references:
                            r.enabled = r.id in allowed

                    face_crop_path: Path | None = None
                    if body.include_face_crop:
                        if body.face_crop_relpath:
                            fp = pg_store.resolve_asset_path(char_id, body.face_crop_relpath)
                            if fp.is_file():
                                face_crop_path = fp
                        elif body.candidate_id:
                            cand_ref = next((c for c in cur_proj.candidates if c.id == body.candidate_id), None)
                            if cand_ref:
                                chosen_crop = (
                                    cand_ref.bald_face_crop_relpath
                                    if body.layer == "bald_sculpt" and cand_ref.bald_face_crop_relpath
                                    else cand_ref.face_crop_relpath
                                )
                                if chosen_crop:
                                    fp = pg_store.resolve_asset_path(char_id, chosen_crop)
                                    if fp.is_file():
                                        face_crop_path = fp
                    if item_seed is not None:
                        run_seed = int(item_seed)
                    elif seed_locked:
                        if body.stage == "turnaround" and pid == "minimax_h3" and view_id in VIEW_BY_ID:
                            view_offset = list(VIEW_BY_ID.keys()).index(view_id)
                            run_seed = int(base_seed) + view_offset
                        elif body.stage == "turnaround" or body.seed_mode == "same":
                            run_seed = int(base_seed)
                        else:
                            run_seed = int(base_seed) + roll_idx
                    else:
                        run_seed = random.randint(100000, 999999999)

                    pose_preset = body.pose_preset or ("portrait_bust" if body.framing == "portrait" else cur_proj.active_pose)
                    use_sw = body.include_studio_wear if body.include_studio_wear is not None else cur_proj.default_studio_wear
                    coverage_mode = task_cov_override or body.coverage_mode or (
                        cur_proj.active_coverage if body.stage == "turnaround" else (
                            "minimal_neutral_cover" if use_sw and body.framing != "portrait" else "clothed_turnaround"
                        )
                    )
                    guide_style = body.guide_style or cur_proj.guide_style
                    style_preset = body.style_preset or cur_proj.style_preset

                    # When generating the Studio Grey half of a Bare+Grey pair, anchor it directly to its Bare twin
                    # so Studio Grey always keeps the exact same face, hair, pose, and build as Bare.
                    effective_parent_id = body.parent_id
                    if task_cov_override == "minimal_neutral_cover" and item_pair_id:
                        bare_twin = next(
                            (
                                g
                                for g in reversed(cur_proj.generations)
                                if g.pair_id == item_pair_id and g.coverage_mode == "unobstructed_anatomy"
                            ),
                            None,
                        )
                        if bare_twin is not None:
                            effective_parent_id = bare_twin.id
                            if face_crop_path is None and body.include_face_crop and bare_twin.face_crop_relpath:
                                fp = pg_store.resolve_asset_path(char_id, bare_twin.face_crop_relpath)
                                if fp.is_file():
                                    face_crop_path = fp

                    # The dressed twin of a casting sheet: only the clothing is drawn, from the bare sheet alone, and laid on it, so everything else is the same photograph.
                    bare_sheet = next(
                        (g for g in cur_proj.generations if g.id == effective_parent_id and g.framing == casting_sheet.FRAMING and g.coverage_mode == "unobstructed_anatomy"), None
                    )
                    only_dress = body.framing == casting_sheet.FRAMING and coverage_mode == "minimal_neutral_cover" and bare_sheet is not None and pid == "minimax_h3"
                    grow_draft = body.framing == casting_sheet.FRAMING and body.grow_from_draft and bare_sheet is not None
                    bindings, ref_paths, guide_used = resolve_reference_bindings(
                        pg_store,
                        cur_proj,
                        stage=body.stage,
                        view_id=view_id,
                        provider_id=pid,
                        pose_preset=pose_preset,
                        guide_style=guide_style,
                        use_pose_guide=(body.stage == "turnaround" or body.use_pose_guide) and body.framing != "portrait",
                        parent_id=effective_parent_id,
                        face_crop_path=face_crop_path,
                    )
                    if only_dress or grow_draft:
                        bare_path = pg_store.resolve_asset_path(char_id, bare_sheet.image_relpath)
                        bindings = [ReferenceBinding(role="parent", label="the draft casting sheet" if grow_draft else "the bare sheet itself", path=str(bare_path))]
                        ref_paths, guide_used = [bare_path], None

                    compiled = compile_prompt(
                        cur_proj,
                        stage=body.stage,
                        framing=body.framing,
                        view_id=view_id,
                        provider_id=pid,
                        look_id=body.look_id,
                        pose_preset=pose_preset,
                        coverage_mode=coverage_mode,
                        layer=body.layer,
                        custom_positive=body.custom_positive,
                        custom_negative=body.custom_negative,
                        retry_note=body.retry_note,
                        reference_bindings=bindings,
                        supports_native_negative=caps.supports_negative_prompt,
                        include_studio_wear=(
                            False
                            if task_cov_override == "unobstructed_anatomy"
                            else (True if task_cov_override == "minimal_neutral_cover" else body.include_studio_wear)
                        ),
                        style_preset=style_preset,
                    )

                    if body.exact_prompt:
                        compiled = dataclasses.replace(compiled, positive=body.exact_prompt)
                    if only_dress:
                        compiled = dataclasses.replace(compiled, positive=casting_sheet.dress_words(cur_proj.dna.frame))

                    grow_extra: dict[str, Any] = {}
                    if grow_draft and pid == "minimax_h3":
                        from .sheets import grow as sheet_grow
                        from .sheets.sheets import LCM as SHEET_LCM

                        target_tier = casting_sheet.tier(body.quality_tier)
                        mw, mh = caps.quality_presets[target_tier][casting_sheet.FRAMING]
                        grow_order = {
                            "prompt": compiled.positive,
                            "width": mw,
                            "height": mh,
                            "seed": run_seed,
                            "settings": {**SHEET_LCM, "grown_from": sheet_grow.FIRST},
                        }
                        grow_extra = {
                            "size": [mw, mh],
                            "graph": lambda names, _o=grow_order, _g=sheet_grow: _g.graph(_o, names[0]),
                            "reference_most": 4096,
                            "downscale_mode": "native",
                            "timeout_s": 900,
                        }
                    out = provider.generate(
                        GenerationJobInput(
                            prompt=compiled.positive,
                            negative_prompt=compiled.negative,
                            framing=body.framing,
                            quality_tier=body.quality_tier,
                            seed=run_seed,
                            view_id=view_id,
                            stage=body.stage,
                            coverage_mode=coverage_mode,
                            reference_paths=ref_paths,
                            reference_roles=[b.role for b in bindings],
                            dna_summary=cur_proj.dna.to_dict(),
                            extra_params={
                                **body.extra_params,
                                **({"size": casting_sheet.DRESS_SIZE, "reference_most": 4096} if only_dress else {}),
                                **grow_extra,
                                "stop": lambda _jid=job_id: _jid in job_cancel_flags,
                                "again": resume_items is not None,
                            },
                            progress_cb=lambda msg, _jid=job_id: _update_job(_jid, progress_detail=msg),
                        ),
                        prov_cfg,
                    )

                    # If cancelled while rendering, discard result cleanly without overwriting slots
                    with jobs_lock:
                        was_cancelled = job_id in job_cancel_flags
                    if was_cancelled:
                        with jobs_lock:
                            for it in jobs[job_id]["items"]:
                                if it["id"] == item_id:
                                    it["status"] = "cancelled"
                        break

                    picture = out.png_bytes
                    if pid == "minimax_h3" and body.framing == casting_sheet.FRAMING:
                        machines.took(_card().get("gpu", ""), "grey" if only_dress else casting_sheet.tier(body.quality_tier), out.duration_s)
                    if only_dress:
                        picture = casting_sheet.dressed(ref_paths[0], picture, cur_proj.dna.frame)
                    gen_id = f"gen-{secrets.token_hex(4)}"
                    relpath, digest, rw, rh = pg_store.save_generation_image(
                        char_id,
                        gen_id,
                        body.stage,
                        view_id,
                        picture,
                        receipt={
                            "id": gen_id,
                            "character_id": char_id,
                            "stage": body.stage,
                            "framing": body.framing,
                            "view": view_id,
                            "provider": pid,
                            "model": out.model,
                            "seed": out.seed,
                            "quality_tier": body.quality_tier,
                            "compiled_prompt": compiled.positive,
                            "negative_prompt": compiled.negative,
                            "reference_bindings": compiled.reference_bindings,
                            "provider_meta": out.provider_meta,
                        },
                    )

                    qc_info = None
                    if body.stage == "turnaround" and view_id in VIEW_BY_ID:
                        qc_info = evaluate_view_qc(pg_store.resolve_asset_path(char_id, relpath), view_id)

                    if body.framing == casting_sheet.FRAMING:
                        small.make_soon(pg_store.resolve_asset_path(char_id, relpath))
                    sheet_check: dict[str, Any] | None = None
                    if only_dress:  # the same photographs: what holds for the bare one holds for this one
                        sheet_check = bare_sheet.sheet_check
                    elif is_casting_roll(body.stage, view_id, pid):
                        sheet_check = check_for_sheets(pg_store.resolve_asset_path(char_id, relpath), body.framing)

                    extracted_face_crop: str | None = None
                    if view_id == "front" and body.framing != "portrait":
                        extracted_face_crop = save_head_crop(pg_store, char_id, gen_id, picture, (sheet_check or {}).get("fields"))

                    if (
                        not item_pair_id
                        and coverage_mode == "unobstructed_anatomy"
                        and body.framing in (casting_sheet.FRAMING, "full_body")
                        and body.stage in ("explore", "confirm")
                    ):
                        item_pair_id = f"pair-{secrets.token_hex(4)}"
                    rec = GenerationRecord(
                        id=gen_id,
                        character_id=char_id,
                        stage=body.stage,
                        framing=body.framing,
                        view=view_id,
                        provider=pid,
                        model=out.model,
                        seed=out.seed,
                        seed_locked=seed_locked,
                        width=rw,
                        height=rh,
                        quality_tier=body.quality_tier,
                        prompt=body.custom_positive or cur_proj.positive_template,
                        negative_prompt=compiled.negative,
                        compiled_prompt=compiled.positive,
                        pose_preset=pose_preset,
                        coverage_mode=coverage_mode,
                        look_id=body.look_id or cur_proj.active_look_id,
                        reference_ids=[r.id for r in cur_proj.references if r.enabled],
                        drawn_with=pictures_sent({"reference_bindings": compiled.reference_bindings}),
                        guide_used=guide_used,
                        image_relpath=relpath,
                        sha256=digest,
                        duration_s=out.duration_s,
                        pinned_turnaround=(body.stage == "turnaround" and not body.candidate_id),
                        qc=qc_info,
                        parent_id=effective_parent_id,
                        pair_id=item_pair_id,
                        candidate_id=body.candidate_id,
                        layer=body.layer,
                        face_crop_relpath=extracted_face_crop,
                        provider_meta=out.provider_meta,
                        style_preset=style_preset,
                        sheet_check=sheet_check,
                    )
                    if not rec.layer:
                        rec.layer = infer_generation_layer(rec)
                    # Reload latest project under lock so we NEVER overwrite DNA/prompt edits
                    # made by the user while this render was running on the GPU!
                    with project_write_lock:
                        fresh_proj = pg_store.load(char_id)
                        fresh_proj.ensure_candidates()
                        fresh_proj.generations.append(rec)
                        if body.stage == "turnaround" and not body.candidate_id and view_id in VIEW_BY_ID:
                            fresh_proj.turnaround_slots[view_id] = gen_id
                        if body.stage == "wardrobe" and rec.look_id:
                            lk = next((x for x in fresh_proj.looks if x.id == rec.look_id), None)
                            if lk:
                                lk.preview_generation_id = gen_id

                        # Attach to CandidateRecord (or create a new Candidate on fresh Casting rolls)
                        target_cand: CandidateRecord | None = None
                        if body.candidate_id:
                            target_cand = next((c for c in fresh_proj.candidates if c.id == body.candidate_id), None)
                        elif rec.pair_id:
                            # Match existing candidate created by the first half of a Grey+Bare pair
                            gen_lookup = {g.id: g for g in fresh_proj.generations}
                            for c in fresh_proj.candidates:
                                root_g = gen_lookup.get(c.root_generation_id)
                                if root_g and root_g.pair_id == rec.pair_id:
                                    target_cand = c
                                    break
                        if target_cand is None and body.stage in ("explore", "confirm") and body.framing != "portrait":
                            target_cand = CandidateRecord(
                                id=f"cand-{secrets.token_hex(4)}",
                                label=f"Seed {rec.seed}",
                                root_generation_id=rec.id,
                                seed=rec.seed,
                                prompt_snapshot=rec.prompt or snap_display_prompt,
                                back_profile_note=cur_proj.dna.back_profile or "",
                                status="candidate",
                                slots={},
                                face_crop_relpath=extracted_face_crop,
                                created_at=rec.created_at,
                            )
                            fresh_proj.candidates.append(target_cand)

                        if target_cand is not None:
                            rec.candidate_id = target_cand.id
                            slot_view = view_id or "front"
                            slot_layer = rec.layer or "studio_grey"
                            v_slots = target_cand.slots.setdefault(slot_view, {})
                            prev_slot_gid = v_slots.get(slot_layer)
                            v_slots[slot_layer] = rec.id
                            promo_key = f"{slot_view}:{slot_layer}"
                            if (
                                body.stage == "confirm"
                                and body.quality_tier in ("confirm", "master")
                                and prev_slot_gid
                                and prev_slot_gid != rec.id
                            ):
                                # Stepping up resolution can materially alter face, pose, or build:
                                # keep the previous version on record so the user can review and accept or revert.
                                existing_pending = target_cand.pending_promotions.get(promo_key)
                                base_prev_gid = existing_pending.get("prev_id") if existing_pending else prev_slot_gid
                                target_cand.pending_promotions[promo_key] = {
                                    "new_id": rec.id,
                                    "prev_id": base_prev_gid or prev_slot_gid,
                                    "tier": body.quality_tier,
                                }
                            if extracted_face_crop:
                                if slot_layer == "bald_sculpt":
                                    target_cand.bald_face_crop_relpath = extracted_face_crop
                                elif not target_cand.face_crop_relpath or (
                                    body.quality_tier in ("confirm", "master") and promo_key not in target_cand.pending_promotions
                                ):
                                    target_cand.face_crop_relpath = extracted_face_crop

                        pg_store.save(fresh_proj)
                    with jobs_lock:
                        st = jobs[job_id]
                        st["generated_ids"].append(gen_id)
                        for it in st["items"]:
                            if it["id"] == item_id:
                                it["status"] = "done"
                                it["generation_id"] = gen_id
                        st["completed"] = sum(1 for it in st["items"] if it["status"] in ("done", "error"))
                        _persist_queue_locked()
                except ProviderError as pexc:
                    err_obj = pexc.to_dict()
                    err_obj["view"] = view_id
                    with jobs_lock:
                        st = jobs[job_id]
                        if job_id in job_cancel_flags:
                            for it in st["items"]:
                                if it["id"] == item_id:
                                    it["status"] = "cancelled"
                            break
                        st["error_items"].append(err_obj)
                        st["errors"].append(pexc.summary)
                        for it in st["items"]:
                            if it["id"] == item_id:
                                it["status"] = "error"
                                it["error"] = pexc.summary
                        st["completed"] = sum(1 for it in st["items"] if it["status"] in ("done", "error"))
                    _record_diag(
                        pid,
                        "error",
                        f"{char_id} ({view_id}): {pexc.summary}",
                        detail=pexc.raw_detail,
                        code=pexc.code,
                        action=pexc.action,
                    )
                except Exception as exc:
                    msg = f"{view_id}: {exc}"
                    with jobs_lock:
                        st = jobs[job_id]
                        if job_id in job_cancel_flags:
                            for it in st["items"]:
                                if it["id"] == item_id:
                                    it["status"] = "cancelled"
                            break
                        st["errors"].append(msg)
                        st["error_items"].append(
                            {"view": view_id, "summary": msg, "code": "unexpected_error", "action": "retry", "detail": str(exc)}
                        )
                        for it in st["items"]:
                            if it["id"] == item_id:
                                it["status"] = "error"
                                it["error"] = msg
                        st["completed"] = sum(1 for it in st["items"] if it["status"] in ("done", "error"))
                    _record_diag(pid, "error", f"{char_id} ({view_id}): {exc}", detail=str(exc), code="unexpected_error")

            with jobs_lock:
                st = jobs[job_id]
                cancelled = job_id in job_cancel_flags
                for it in st["items"]:
                    if it["status"] == "queued":
                        it["status"] = "cancelled"
                st["total"] = sum(1 for it in st["items"] if it["status"] != "cancelled")
                st["completed"] = sum(1 for it in st["items"] if it["status"] in ("done", "error"))
                st["current_view"] = ""
                st["current_item_id"] = None
                if cancelled:
                    st["status"] = "cancelled"
                    st["progress_detail"] = (
                        f"Cancelled ({len(st['generated_ids'])} saved)" if st["generated_ids"] else "Cancelled"
                    )
                elif not st["errors"] or st["generated_ids"]:
                    st["status"] = "done"
                    st["progress_detail"] = "Done" if not st["errors"] else f"Finished with {len(st['errors'])} error(s)"
                else:
                    st["status"] = "error"
                    st["progress_detail"] = f"Finished with {len(st['errors'])} error(s)"
                if background and source_gen_id and (cancelled or (st["errors"] and not st["generated_ids"])):
                    if any(e.get("code") == "connection_lost" for e in st["error_items"]):  # nothing is wrong with this picture, and the next one would fail just the same
                        grey_rest["until"] = time.monotonic() + GREY_REST_S
                    else:
                        _grey_failed(char_id, source_gen_id, True)
                job_specs.pop(job_id, None)
                if TUNNEL_MANAGER.pod():
                    gpu_guard.touch(TUNNEL_MANAGER.pod())
                _persist_queue_locked()

        return _enqueue_job(
            job_id,
            job_state,
            _worker,
            persist_spec=None if background else {"char_id": char_id, "body": body.model_dump()},
            background=background,
            only_if_idle=only_if_idle,
        )

    def _build_pair_request(char_id: str, gen_id: str, *, target_cov: str | None = None) -> tuple[GenerateRequest, str]:
        with project_write_lock:
            proj = pg_store.load(char_id)
            rec = next((g for g in proj.generations if g.id == gen_id), None)
            if not rec:
                raise HTTPException(status_code=404, detail="Generation not found")
            if rec.framing == "portrait":
                raise HTTPException(status_code=400, detail="Portrait shots do not have full-body SFW/NSFW pairs")
            if rec.framing == casting_sheet.FRAMING and rec.coverage_mode != "unobstructed_anatomy":
                raise HTTPException(status_code=400, detail="A casting sheet starts bare, and its grey version is made from that. Roll again to get both.")
            pid = rec.pair_id or f"pair-{secrets.token_hex(4)}"
            if not rec.pair_id:
                rec.pair_id = pid
                pg_store.save(proj)

        is_currently_bare = rec.coverage_mode == "unobstructed_anatomy"
        resolved_cov = target_cov or ("minimal_neutral_cover" if is_currently_bare else "unobstructed_anatomy")
        req = GenerateRequest(
            stage=rec.stage if rec.stage in ("explore", "confirm") else "explore",
            framing=rec.framing or "full_body",
            views=[rec.view or "front"],
            count=1,
            quality_tier=rec.quality_tier or "draft",
            provider_id=rec.provider or proj.active_provider,
            seed=rec.seed,
            seed_locked=True,
            seed_mode="same",
            pose_preset=rec.pose_preset or proj.active_pose,
            coverage_mode=resolved_cov,
            use_pose_guide=bool(rec.guide_used),
            include_studio_wear=(resolved_cov == "minimal_neutral_cover"),
            custom_positive=rec.prompt or proj.positive_template,
            custom_negative=rec.negative_prompt or proj.negative_prompt,
            parent_id=rec.id,
            face_crop_relpath=rec.face_crop_relpath,
            pair_id=pid,
            style_preset=sheet_casting.look_for(rec, proj),
        )
        return req, pid

    @app.post("/api/projects/{char_id}/generate")
    def start_generation(char_id: str, body: GenerateRequest):
        nonlocal last_active_char_id
        last_active_char_id = char_id
        snap = _submit_generation_job(char_id, body)
        return {"job": snap}

    @app.post("/api/projects/{char_id}/generations/{gen_id}/pair")
    def generate_opposite_pair(char_id: str, gen_id: str):
        """Render the matching SFW (grey studio wear) or NSFW (bare anatomy) half of an existing roll using the exact same seed."""
        nonlocal last_active_char_id
        last_active_char_id = char_id
        _grey_failed(char_id, gen_id, False)
        req, pid = _build_pair_request(char_id, gen_id)
        snap = _submit_generation_job(char_id, req, source_gen_id=gen_id)
        return {"job": snap, "pair_id": pid, "target_coverage": req.coverage_mode}

    @app.post("/api/projects/{char_id}/generations/{gen_id}/grow-master")
    def grow_draft_to_master(char_id: str, gen_id: str):
        """Refine an existing Draft casting sheet to Master (11008×5504) using sigma-0.75 img2img so the exact same person is preserved."""
        nonlocal last_active_char_id
        last_active_char_id = char_id
        proj = pg_store.load(char_id)
        rec = next((g for g in proj.generations if g.id == gen_id), None)
        if not rec:
            raise HTTPException(status_code=404, detail="Generation not found")
        if rec.framing != casting_sheet.FRAMING:
            raise HTTPException(status_code=400, detail="Only casting sheets can be grown to Master")
        if casting_sheet.tier(rec.quality_tier) == casting_sheet.TIER:
            raise HTTPException(status_code=400, detail="This roll is already at Master size")
        bare = rec
        if bare.coverage_mode != "unobstructed_anatomy":
            bare = next(
                (
                    g
                    for g in reversed(proj.generations)
                    if g.framing == casting_sheet.FRAMING
                    and g.coverage_mode == "unobstructed_anatomy"
                    and (g.id == rec.parent_id or (rec.pair_id and g.pair_id == rec.pair_id))
                ),
                None,
            )
            if bare is None:
                raise HTTPException(status_code=400, detail="Could not find the bare Draft sheet to grow from")
        req = GenerateRequest(
            stage="explore",
            framing=casting_sheet.FRAMING,
            views=["front"],
            count=1,
            quality_tier=casting_sheet.TIER,
            provider_id=bare.provider or proj.active_provider,
            seed=bare.seed,
            seed_locked=True,
            seed_mode="same",
            pose_preset=bare.pose_preset or proj.active_pose,
            coverage_mode="unobstructed_anatomy",
            use_pose_guide=False,
            include_studio_wear=False,
            dual_grey_and_nude=False,
            custom_positive=bare.prompt or proj.positive_template,
            custom_negative="",
            exact_prompt=bare.compiled_prompt or None,
            parent_id=bare.id,
            grow_from_draft=True,
            style_preset="sheets",
        )
        snap = _submit_generation_job(char_id, req, source_gen_id=bare.id)
        return {"job": snap, "source_gen_id": bare.id}

    @app.get("/api/projects/{char_id}/generations/{gen_id}/sheet-check")
    def sheet_check_of(char_id: str, gen_id: str):
        """The check of a roll that was drawn before there was one."""
        rec = next((g for g in pg_store.load(char_id).generations if g.id == gen_id), None)
        if not rec:
            raise HTTPException(status_code=404, detail="Generation not found")
        if not is_casting_roll(rec.stage, rec.view, rec.provider):
            return {"generation_id": gen_id, "check": None}
        if rec.sheet_check is None:
            found = check_for_sheets(pg_store.resolve_asset_path(char_id, rec.image_relpath), rec.framing)
            with project_write_lock:
                proj = pg_store.load(char_id)
                rec = next((g for g in proj.generations if g.id == gen_id), rec)
                rec.sheet_check = found
                pg_store.save(proj)
        return {"generation_id": gen_id, "check": rec.sheet_check}

    @app.get("/api/projects/{char_id}/generations/{gen_id}/beside/{other_id}")
    def rolls_beside(char_id: str, gen_id: str, other_id: str):
        """How far a roll is from another one: face, shape of the face, freckles and skin, read from their portraits. Read once for every roll."""
        from .sheets import identity

        known = {g.id: g for g in pg_store.load(char_id).generations}
        if gen_id not in known or other_id not in known:
            raise HTTPException(status_code=404, detail="Generation not found")
        read = []
        for g in (known[gen_id], known[other_id]):
            crop = pg_store.resolve_asset_path(char_id, g.face_crop_relpath) if g.face_crop_relpath else None
            if not crop or not crop.is_file():
                return {"lines": []}
            note = crop.parent / ".read" / f"{crop.name}.json"
            stamp = crop.stat().st_mtime_ns
            said = json.loads(note.read_text()) if note.is_file() else {}
            if said.get("of") != stamp:
                with reading_faces:
                    said = {"of": stamp, "read": identity.of_portrait(np.asarray(Image.open(crop).convert("RGB")))}
                note.parent.mkdir(exist_ok=True)
                atomic_write_json(note, said)
            read.append(said["read"])
        return {"lines": identity.two(*read) if all(read) else []}

    # ---------- Candidate Workbench API (In-Place Peel / Angle / Promote / Lock) ----------

    def _find_candidate_anchor(
        proj: CharacterProject,
        cand: CandidateRecord,
        preferred_view: str = "front",
        preferred_layers: tuple[str, ...] = ("bare", "studio_grey", "clothed", "bald_sculpt"),
    ) -> GenerationRecord | None:
        gen_by_id = {g.id: g for g in proj.generations}
        view_slots = cand.slots.get(preferred_view) or {}
        for lyr in preferred_layers:
            gid = view_slots.get(lyr)
            if gid and gid in gen_by_id:
                return gen_by_id[gid]
        if cand.root_generation_id in gen_by_id:
            return gen_by_id[cand.root_generation_id]
        for vmap in cand.slots.values():
            for gid in vmap.values():
                if gid in gen_by_id:
                    return gen_by_id[gid]
        return None

    def _ensure_candidate_face_crop(proj: CharacterProject, cand: CandidateRecord, anchor: GenerationRecord | None) -> str | None:
        if cand.face_crop_relpath:
            fp = pg_store.resolve_asset_path(proj.id, cand.face_crop_relpath)
            if fp.is_file():
                return cand.face_crop_relpath
        if anchor is None:
            return None
        ap = pg_store.resolve_asset_path(proj.id, anchor.image_relpath)
        if not ap.is_file():
            return None
        crop_rel = save_head_crop(pg_store, proj.id, anchor.id, ap.read_bytes(), (anchor.sheet_check or {}).get("fields"))
        if crop_rel:
            cand.face_crop_relpath = crop_rel
            anchor.face_crop_relpath = crop_rel
            pg_store.save(proj)
        return crop_rel

    @app.patch("/api/projects/{char_id}/candidates/{cand_id}")
    def patch_candidate(char_id: str, cand_id: str, body: CandidatePatchRequest):
        with project_write_lock:
            proj = pg_store.load(char_id)
            proj.ensure_candidates()
            cand = next((c for c in proj.candidates if c.id == cand_id), None)
            if not cand:
                raise HTTPException(status_code=404, detail="Candidate not found")
            if body.status is not None:
                if body.status not in ("candidate", "shortlisted", "locked", "archived"):
                    raise HTTPException(status_code=400, detail=f"Invalid candidate status '{body.status}'")
                cand.status = body.status
                # Mirror shortlist to root generation starred flag for compatibility
                root_g = next((g for g in proj.generations if g.id == cand.root_generation_id), None)
                if root_g:
                    root_g.starred = body.status in ("shortlisted", "locked")
            if body.label is not None:
                cand.label = body.label.strip() or cand.label
            if body.back_profile_note is not None:
                cand.back_profile_note = body.back_profile_note.strip()
            pg_store.save(proj)
            return {"candidate": cand.to_dict(), "project": proj.to_dict()}

    def forget_copies(char_id: str, rec: GenerationRecord) -> None:
        """What was made of a picture goes when the picture goes: its small copies, and the photographs cut out of a casting sheet."""
        small.forget(pg_store.resolve_asset_path(char_id, rec.image_relpath))
        shutil.rmtree(pg_store.resolve_asset_path(char_id, f"sheets/cast/{rec.id}"), ignore_errors=True)

    @app.delete("/api/projects/{char_id}/candidates/{cand_id}")
    def delete_candidate(char_id: str, cand_id: str):
        with project_write_lock:
            proj = pg_store.load(char_id)
            proj.ensure_candidates()
            cand = next((c for c in proj.candidates if c.id == cand_id), None)
            if not cand:
                raise HTTPException(status_code=404, detail="Candidate not found")
            gen_ids: set[str] = {cand.root_generation_id}
            for vmap in cand.slots.values():
                gen_ids.update(vmap.values())
            for g in list(proj.generations):
                if g.id in gen_ids or g.candidate_id == cand_id:
                    p = pg_store.resolve_asset_path(char_id, g.image_relpath)
                    if p.is_file():
                        p.unlink(missing_ok=True)
                    forget_copies(char_id, g)
                    if g.face_crop_relpath:
                        cp = pg_store.resolve_asset_path(char_id, g.face_crop_relpath)
                        if cp.is_file():
                            cp.unlink(missing_ok=True)
            proj.generations = [g for g in proj.generations if g.id not in gen_ids and g.candidate_id != cand_id]
            proj.candidates = [c for c in proj.candidates if c.id != cand_id]
            if proj.locked_candidate_id == cand_id:
                proj.locked_candidate_id = None
            if proj.hero_front_id in gen_ids:
                proj.hero_front_id = None
            for vid, gid in list(proj.turnaround_slots.items()):
                if gid in gen_ids:
                    proj.turnaround_slots.pop(vid, None)
            pg_store.save(proj)
            return {"deleted": cand_id, "project": proj.to_dict()}

    @app.post("/api/projects/{char_id}/candidates/{cand_id}/peel")
    def peel_candidate_layer(char_id: str, cand_id: str, body: CandidatePeelRequest):
        """Generate a new layer (clothed | studio_grey | bare | bald_sculpt) for this candidate using its Front anchor + Face Crop."""
        if body.target_layer not in ("clothed", "studio_grey", "bare", "bald_sculpt"):
            raise HTTPException(status_code=400, detail=f"Invalid target_layer '{body.target_layer}'")
        proj = pg_store.load(char_id)
        proj.ensure_candidates()
        cand = next((c for c in proj.candidates if c.id == cand_id), None)
        if not cand:
            raise HTTPException(status_code=404, detail="Candidate not found")

        anchor_order = {
            "bald_sculpt": ("bare", "studio_grey", "clothed"),
            "bare": ("studio_grey", "clothed", "bald_sculpt"),
            "studio_grey": ("bare", "clothed", "bald_sculpt"),
            "clothed": ("bare", "studio_grey", "bald_sculpt"),
        }[body.target_layer]
        anchor = _find_candidate_anchor(proj, cand, preferred_view=body.view, preferred_layers=anchor_order)
        if not anchor:
            raise HTTPException(status_code=400, detail="Candidate has no anchor generation to peel from")

        crop_rel = _ensure_candidate_face_crop(proj, cand, anchor) if body.include_face_crop else None
        layer_to_cov = {
            "clothed": "clothed_turnaround",
            "studio_grey": "minimal_neutral_cover",
            "bare": "unobstructed_anatomy",
            "bald_sculpt": "unobstructed_anatomy",
        }
        peel_notes = {
            "bald_sculpt": "Completely smooth bald hairless scalp with both ears fully visible; remove all scalp hair while preserving exact face, skull shape, body proportions, and skin.",
            "bare": "Remove all clothing completely to show unobstructed natural bare anatomy while keeping exact face, hair, body proportions, skin, and upright standing pose.",
            "studio_grey": "Dress in minimal fitted matte neutral grey studio underwear (fitted grey tank and briefs) while keeping exact face, hair, body proportions, and upright standing pose.",
            "clothed": "Keep the exact face, hair, body proportions, and upright standing pose while dressing in the character's outfit.",
        }
        note = " ".join(p for p in (peel_notes[body.target_layer], body.retry_note.strip()) if p)
        req = GenerateRequest(
            stage="confirm",
            framing=anchor.framing or "full_body",
            views=[body.view or "front"],
            count=1,
            quality_tier=body.quality_tier or "draft",
            provider_id=body.provider_id or anchor.provider or proj.active_provider,
            style_preset=sheet_casting.look_for(anchor, proj),
            seed=cand.seed,
            seed_locked=True,
            seed_mode="same",
            pose_preset=body.pose_preset or anchor.pose_preset or proj.active_pose,
            coverage_mode=layer_to_cov[body.target_layer],
            use_pose_guide=False,
            include_studio_wear=(body.target_layer == "studio_grey"),
            custom_positive=(body.custom_positive if body.custom_positive is not None else (anchor.prompt or cand.prompt_snapshot or proj.positive_template)),
            custom_negative=proj.negative_prompt,
            retry_note=note,
            parent_id=anchor.id if body.use_parent_ref else None,
            candidate_id=cand.id,
            layer=body.target_layer,
            back_profile_note=cand.back_profile_note or proj.dna.back_profile,
            face_crop_relpath=crop_rel,
            include_face_crop=body.include_face_crop,
        )
        snap = _submit_generation_job(char_id, req)
        return {"job": snap, "candidate_id": cand.id, "target_layer": body.target_layer}

    @app.post("/api/projects/{char_id}/candidates/{cand_id}/angle")
    def generate_candidate_angle(char_id: str, cand_id: str, body: CandidateAngleRequest):
        """Render a single angle preview (e.g. Left 90°, Right -90°, Back 180°) for this candidate without clobbering Turnaround slots."""
        if body.view not in VIEW_BY_ID:
            raise HTTPException(status_code=400, detail=f"Invalid view '{body.view}'")
        proj = pg_store.load(char_id)
        proj.ensure_candidates()
        cand = next((c for c in proj.candidates if c.id == cand_id), None)
        if not cand:
            raise HTTPException(status_code=404, detail="Candidate not found")

        if body.back_profile_note is not None:
            with project_write_lock:
                p2 = pg_store.load(char_id)
                p2.ensure_candidates()
                c2 = next((c for c in p2.candidates if c.id == cand_id), None)
                if c2:
                    c2.back_profile_note = body.back_profile_note.strip()
                    p2.dna.back_profile = body.back_profile_note.strip()
                    pg_store.save(p2)
                    proj = p2
                    cand = c2

        target_layer = body.layer or (
            "bald_sculpt"
            if "bald_sculpt" in (cand.slots.get("front") or {})
            else (
                "bare"
                if "bare" in (cand.slots.get("front") or {})
                else ("studio_grey" if "studio_grey" in (cand.slots.get("front") or {}) else "clothed")
            )
        )
        anchor = _find_candidate_anchor(proj, cand, preferred_view="front", preferred_layers=(target_layer, "bare", "studio_grey", "clothed", "bald_sculpt"))
        if not anchor:
            raise HTTPException(status_code=400, detail="Candidate has no Front anchor generation")
        if anchor.framing == casting_sheet.FRAMING:
            raise HTTPException(status_code=400, detail="This casting sheet already shows the front, the side and the back. The other angles come with the character sheets.")

        crop_rel = _ensure_candidate_face_crop(proj, cand, anchor) if body.include_face_crop else None
        layer_to_cov = {
            "clothed": "clothed_turnaround",
            "studio_grey": "minimal_neutral_cover",
            "bare": "unobstructed_anatomy",
            "bald_sculpt": "unobstructed_anatomy",
        }
        view_offset = list(VIEW_BY_ID.keys()).index(body.view)
        req = GenerateRequest(
            stage="confirm",
            framing="full_body",
            views=[body.view],
            count=1,
            quality_tier=body.quality_tier or "draft",
            provider_id=body.provider_id or anchor.provider or proj.active_provider,
            style_preset=sheet_casting.look_for(anchor, proj),
            seed=cand.seed + view_offset,
            seed_locked=True,
            seed_mode="same",
            pose_preset=anchor.pose_preset or proj.active_pose,
            coverage_mode=layer_to_cov.get(target_layer, "minimal_neutral_cover"),
            use_pose_guide=False,
            include_studio_wear=(target_layer == "studio_grey"),
            custom_positive=(body.custom_positive if body.custom_positive is not None else (anchor.prompt or cand.prompt_snapshot or proj.positive_template)),
            custom_negative=proj.negative_prompt,
            retry_note=body.retry_note,
            parent_id=anchor.id if body.use_parent_ref else None,
            candidate_id=cand.id,
            layer=target_layer,
            back_profile_note=cand.back_profile_note or proj.dna.back_profile,
            face_crop_relpath=crop_rel,
            include_face_crop=body.include_face_crop,
        )
        snap = _submit_generation_job(char_id, req)
        return {"job": snap, "candidate_id": cand.id, "view": body.view, "layer": target_layer}

    @app.post("/api/projects/{char_id}/candidates/{cand_id}/promote")
    def promote_candidate_fidelity(char_id: str, cand_id: str, body: CandidatePromoteRequest):
        """Promote a candidate's selected view & layer to Confirm (16.6 MP) or Master (47.6 MP)."""
        if body.quality_tier not in ("confirm", "master"):
            raise HTTPException(status_code=400, detail=f"Invalid quality_tier '{body.quality_tier}'")
        proj = pg_store.load(char_id)
        proj.ensure_candidates()
        cand = next((c for c in proj.candidates if c.id == cand_id), None)
        if not cand:
            raise HTTPException(status_code=404, detail="Candidate not found")

        target_layer = body.layer or "bare"
        anchor = _find_candidate_anchor(proj, cand, preferred_view=body.view, preferred_layers=(target_layer, "bare", "studio_grey", "clothed", "bald_sculpt"))
        if not anchor:
            raise HTTPException(status_code=400, detail="Candidate has no generation to promote")
        if anchor.framing == casting_sheet.FRAMING:
            raise HTTPException(status_code=400, detail="At another size the same words and seed give another person. Roll these words at Master and choose from those.")
        crop_rel = _ensure_candidate_face_crop(proj, cand, anchor) if body.include_face_crop else None
        # Larger, it has to be the same person: then the words are those of the roll to the letter, whatever they are called today.
        same_words = body.custom_positive is None or body.custom_positive.strip() == (anchor.prompt or "").strip()
        as_it_was = bool(anchor.compiled_prompt) and same_words and not body.retry_note.strip() and not body.use_parent_ref and not body.include_face_crop and target_layer == infer_generation_layer(anchor)
        req = GenerateRequest(
            stage="confirm",
            framing=anchor.framing or "full_body",
            views=[body.view or anchor.view or "front"],
            count=1,
            quality_tier=body.quality_tier,
            provider_id=body.provider_id or anchor.provider or proj.active_provider,
            style_preset=sheet_casting.style_of(anchor),
            exact_prompt=anchor.compiled_prompt if as_it_was else None,
            seed=anchor.seed,
            seed_locked=True,
            seed_mode="same",
            pose_preset=anchor.pose_preset or proj.active_pose,
            coverage_mode=anchor.coverage_mode,
            use_pose_guide=bool(anchor.guide_used),
            include_studio_wear=(target_layer == "studio_grey"),
            custom_positive=(body.custom_positive if body.custom_positive is not None else (anchor.prompt or cand.prompt_snapshot or proj.positive_template)),
            custom_negative=anchor.negative_prompt or proj.negative_prompt,
            retry_note=body.retry_note,
            parent_id=anchor.id if body.use_parent_ref else anchor.parent_id,
            candidate_id=cand.id,
            layer=target_layer,
            back_profile_note=cand.back_profile_note or proj.dna.back_profile,
            face_crop_relpath=crop_rel,
            include_face_crop=body.include_face_crop,
            reference_ids_override=list(anchor.reference_ids) if not body.use_parent_ref and anchor.reference_ids is not None else None,
        )
        snap = _submit_generation_job(char_id, req)
        return {"job": snap, "candidate_id": cand.id, "quality_tier": body.quality_tier}

    @app.post("/api/projects/{char_id}/candidates/{cand_id}/review-promotion")
    def review_candidate_promotion(char_id: str, cand_id: str, body: CandidatePromotionReviewRequest):
        """Accept a stepped-up high-res promotion or revert the slot back to the previous lower-res image."""
        with project_write_lock:
            proj = pg_store.load(char_id)
            proj.ensure_candidates()
            cand = next((c for c in proj.candidates if c.id == cand_id), None)
            if not cand:
                raise HTTPException(status_code=404, detail="Candidate not found")

            promo_key = f"{body.view}:{body.layer}"
            pending = cand.pending_promotions.get(promo_key)
            if not pending:
                raise HTTPException(status_code=404, detail="No pending high-res promotion to review on this layer")

            gen_by_id = {g.id: g for g in proj.generations}
            new_id = pending.get("new_id", "")
            prev_id = pending.get("prev_id", "")
            v_slots = cand.slots.setdefault(body.view, {})

            if body.decision == "accept":
                if new_id in gen_by_id:
                    v_slots[body.layer] = new_id
                    new_rec = gen_by_id[new_id]
                    if body.view == "front" and body.layer == "bare":
                        crop_rel = _ensure_candidate_face_crop(proj, cand, new_rec)
                        if crop_rel:
                            cand.face_crop_relpath = crop_rel
                        if proj.locked_candidate_id == cand.id:
                            proj.hero_front_id = new_id
                            new_rec.starred = True
                            if crop_rel and not cand.bald_face_crop_relpath:
                                proj.sculpt_face_crop_relpath = crop_rel
                cand.pending_promotions.pop(promo_key, None)
            else:
                if prev_id in gen_by_id:
                    v_slots[body.layer] = prev_id
                cand.pending_promotions.pop(promo_key, None)

            pg_store.save(proj)
            return {"decision": body.decision, "slot": promo_key, "project": proj.to_dict()}

    @app.post("/api/projects/{char_id}/candidates/{cand_id}/lock")
    def lock_candidate_identity(char_id: str, cand_id: str, body: CandidateLockRequest | None = None):
        """Lock this Candidate as the character's official Identity & ready-for-agent handoff anchor."""
        with project_write_lock:
            proj = pg_store.load(char_id)
            proj.ensure_candidates()
            cand = next((c for c in proj.candidates if c.id == cand_id), None)
            if not cand:
                raise HTTPException(status_code=404, detail="Candidate not found")

            if cand.pending_promotions.get("front:bare"):
                raise HTTPException(
                    status_code=409,
                    detail="Review and confirm (or revert) the new high-res Bare render before locking identity.",
                )

            bare_front_gid = (cand.slots.get("front") or {}).get("bare")
            gen_by_id = {g.id: g for g in proj.generations}
            bare_front = gen_by_id.get(bare_front_gid or "")
            if not bare_front or infer_generation_layer(bare_front) != "bare":
                raise HTTPException(
                    status_code=409,
                    detail="Generate and validate a Bare front render for this candidate before locking identity. Bare is required as the canonical reference for sheets, normals, depth, and skin.",
                )

            if bare_front.framing == casting_sheet.FRAMING and bare_front.quality_tier != casting_sheet.TIER:
                raise HTTPException(
                    status_code=409,
                    detail="This roll is a draft, good for settling the words. Roll the same words at Master and lock one of those: at another size the same words and seed give another person.",
                )

            for other in proj.candidates:
                if other.status == "locked" and other.id != cand_id:
                    other.status = "shortlisted"
            cand.status = "locked"
            proj.locked_candidate_id = cand.id
            proj.seed = cand.seed
            proj.seed_locked = True
            if cand.back_profile_note:
                proj.dna.back_profile = cand.back_profile_note

            hero = bare_front
            proj.hero_front_id = hero.id
            hero.starred = True
            crop_rel = _ensure_candidate_face_crop(proj, cand, hero)
            if cand.bald_face_crop_relpath:
                proj.sculpt_face_crop_relpath = cand.bald_face_crop_relpath
            elif crop_rel:
                proj.sculpt_face_crop_relpath = crop_rel

            # Auto-seed Signature Look #1 if the candidate has a clothed front render
            clothed_gid = (cand.slots.get("front") or {}).get("clothed")
            if clothed_gid and not any(lk.is_signature for lk in proj.looks):
                sig_look = LookPreset(
                    id=f"look-sig-{secrets.token_hex(3)}",
                    name="Signature Look (Casting)",
                    hair_style=proj.dna.hair or "Signature hair",
                    hair_color="",
                    outfit="Captured from locked Casting candidate",
                    preview_generation_id=clothed_gid,
                    is_signature=True,
                    source_candidate_id=cand.id,
                )
                proj.looks.insert(0, sig_look)
                if not proj.active_look_id:
                    proj.active_look_id = sig_look.id

            found = master_picture(pg_store, proj)
            if found and found[0].sheet_check is None and found[0].provider != "mock_studio":
                found[0].sheet_check = check_for_sheets(pg_store.resolve_asset_path(char_id, found[0].image_relpath), found[0].framing)
            pg_store.save(proj)
            for_sheets = {"generation_id": found[0].id, "check": found[0].sheet_check} if found else None
            return {"locked_candidate_id": cand.id, "hero_front_id": proj.hero_front_id, "for_sheets": for_sheets, "project": proj.to_dict()}

    def _restore_persisted_queue() -> None:
        if os.getenv("THRUM_OFFLINE") == "1" or not queue_persist_path.is_file():
            return
        try:
            raw = json.loads(queue_persist_path.read_text(encoding="utf-8"))
            saved = raw.get("jobs") or []
            resumed = 0
            for entry in saved:
                cid = entry.get("char_id")
                body_dict = entry.get("body")
                rem_items = entry.get("items") or []
                if not cid or not body_dict or not rem_items:
                    continue
                try:
                    _submit_generation_job(
                        cid,
                        GenerateRequest(**body_dict),
                        existing_job_id=entry.get("job_id"),
                        resume_items=rem_items,
                    )
                    resumed += 1
                except Exception:
                    continue
            if resumed:
                _record_diag("queue", "info", f"Resumed {resumed} queued render job(s) after server reload", code="queue_resumed")
        except Exception:
            pass

    _restore_persisted_queue()

    @app.get("/api/jobs")
    def list_jobs():
        with jobs_lock:
            running_ids = [jid for jid, st in jobs.items() if st.get("status") == "running"]
            queued_ids = [jid for jid in pending_queue if jid in jobs and jobs[jid].get("status") == "queued"]
            active_set = set(running_ids) | set(queued_ids)
            finished_ids = [jid for jid in jobs.keys() if jid not in active_set][-15:]
            ordered_ids = running_ids + queued_ids + list(reversed(finished_ids))
            ordered = [_snapshot_job_locked(jid) for jid in ordered_ids]
            pending_items = sum(
                sum(1 for it in j.get("items", []) if it.get("status") in ("running", "queued"))
                for j in ordered
                if j.get("status") in ("running", "queued")
            )
            return {
                "jobs": ordered,
                "queue_count": len(running_ids) + len(queued_ids),
                "pending_items_count": pending_items,
            }

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        with jobs_lock:
            if job_id not in jobs:
                raise HTTPException(status_code=404, detail="Job not found")
            return {"job": _snapshot_job_locked(job_id)}

    @app.post("/api/jobs/reorder")
    def reorder_jobs(body: ReorderJobsRequest):
        with queue_cv:
            requested = [jid for jid in body.job_ids if jid in pending_queue]
            remaining = [jid for jid in pending_queue if jid not in requested]
            pending_queue[:] = requested + remaining
            return {"ok": True, "pending_queue": list(pending_queue)}

    @app.post("/api/jobs/{job_id}/reorder")
    def reorder_job_items(job_id: str, body: ReorderJobItemsRequest):
        with jobs_lock:
            st = jobs.get(job_id)
            if not st:
                raise HTTPException(status_code=404, detail="Job not found")
            items = st.get("items", [])
            fixed_prefix = [it for it in items if it.get("status") != "queued"]
            queued_by_id = {it["id"]: it for it in items if it.get("status") == "queued"}
            reordered_queued = [queued_by_id.pop(iid) for iid in body.item_ids if iid in queued_by_id]
            reordered_queued.extend(queued_by_id.values())
            st["items"] = fixed_prefix + reordered_queued
            if st.get("status") == "queued" and reordered_queued:
                st["current_view"] = reordered_queued[0]["view"]
            return {"job": _snapshot_job_locked(job_id)}

    @app.delete("/api/jobs/{job_id}/items/{item_id}")
    def remove_job_item(job_id: str, item_id: str):
        with queue_cv:
            st = jobs.get(job_id)
            if not st:
                raise HTTPException(status_code=404, detail="Job not found")
            items = st.get("items", [])
            target = next((it for it in items if it["id"] == item_id), None)
            if not target:
                raise HTTPException(status_code=404, detail="Queue item not found")
            if target["status"] == "running":
                raise HTTPException(status_code=409, detail="Item is currently rendering; cancel the active job instead.")
            if target["status"] != "queued":
                raise HTTPException(status_code=400, detail=f"Item already {target['status']}")
            st["items"] = [it for it in items if it["id"] != item_id]
            active_remaining = [it for it in st["items"] if it["status"] in ("queued", "running")]
            st["total"] = sum(1 for it in st["items"] if it["status"] != "cancelled")
            if st["status"] == "queued" and not active_remaining:
                if job_id in pending_queue:
                    pending_queue.remove(job_id)
                job_workers.pop(job_id, None)
                st["status"] = "cancelled"
                st["progress_detail"] = "Removed from queue"
            elif st["status"] == "queued" and active_remaining:
                st["current_view"] = active_remaining[0]["view"]
            _persist_queue_locked()
            snap = _snapshot_job_locked(job_id)
        if snap["status"] == "cancelled":
            app.state.forget_sheet_job(job_id)
        return {"job": snap}

    @app.delete("/api/jobs/{job_id}")
    def cancel_job(job_id: str):
        """A job that waits is dropped. One that runs is told to stop, and its provider then ends its own picture on the card, never somebody else's."""
        with queue_cv:
            st = jobs.get(job_id)
            if not st:
                raise HTTPException(status_code=404, detail="Job not found")
            if st["status"] == "queued":
                if job_id in pending_queue:
                    pending_queue.remove(job_id)
                job_workers.pop(job_id, None)
                job_cancel_flags.add(job_id)
                for it in st.get("items", []):
                    if it["status"] == "queued":
                        it["status"] = "cancelled"
                st["status"] = "cancelled"
                st["current_view"] = ""
                st["progress_detail"] = "Cancelled"
            elif st["status"] == "running":
                job_cancel_flags.add(job_id)
                for it in st.get("items", []):
                    if it["status"] == "queued":
                        it["status"] = "cancelled"
                st["progress_detail"] = "Cancelling…"
            _persist_queue_locked()
            snap = _snapshot_job_locked(job_id)
        app.state.forget_sheet_job(job_id)  # or a restart would begin it again
        return {"job": snap}

    @app.post("/api/jobs/clear")
    def clear_finished_jobs():
        with jobs_lock:
            to_del = [jid for jid, st in jobs.items() if st.get("status") in ("done", "error", "cancelled")]
            for jid in to_del:
                jobs.pop(jid, None)
                job_cancel_flags.discard(jid)
            return {"ok": True, "cleared": len(to_del)}

    # ---------- Generation Curation (Star, Pin Hero, Pin Turnaround, Delete) ----------

    @app.patch("/api/projects/{char_id}/generations/{gen_id}")
    def patch_generation(char_id: str, gen_id: str, body: GenerationPatchRequest):
        proj = pg_store.load(char_id)
        rec = next((g for g in proj.generations if g.id == gen_id), None)
        if not rec:
            raise HTTPException(status_code=404, detail="Generation not found")

        if body.starred is not None:
            rec.starred = body.starred
        if body.pin_hero_front:
            for g in proj.generations:
                g.pinned_hero = False
            rec.pinned_hero = True
            proj.hero_front_id = gen_id
            proj.seed = rec.seed
            proj.seed_locked = True
        if body.pin_hero_portrait:
            proj.hero_portrait_id = gen_id
        if body.pin_turnaround_view and body.pin_turnaround_view in VIEW_BY_ID:
            proj.turnaround_slots[body.pin_turnaround_view] = gen_id
            rec.pinned_turnaround = True
        if body.assign_look_id:
            lk = next((x for x in proj.looks if x.id == body.assign_look_id), None)
            if lk:
                lk.preview_generation_id = gen_id

        pg_store.save(proj)
        return proj.to_dict()

    @app.delete("/api/projects/{char_id}/generations/{gen_id}")
    def delete_generation(char_id: str, gen_id: str):
        proj = pg_store.load(char_id)
        rec = next((g for g in proj.generations if g.id == gen_id), None)
        if not rec:
            raise HTTPException(status_code=404, detail="Generation not found")
        p = pg_store.resolve_asset_path(char_id, rec.image_relpath)
        for cand in (p, p.with_suffix(".json")):
            if cand.is_file():
                cand.unlink()
        forget_copies(char_id, rec)
        proj.generations = [g for g in proj.generations if g.id != gen_id]
        if proj.hero_front_id == gen_id:
            proj.hero_front_id = None
        if proj.hero_portrait_id == gen_id:
            proj.hero_portrait_id = None
        proj.turnaround_slots = {k: v for k, v in proj.turnaround_slots.items() if v != gen_id}
        pg_store.save(proj)
        return proj.to_dict()

    # ---------- Perception Maps (Normal + Depth) ----------

    @app.post("/api/projects/{char_id}/maps")
    def generate_maps(char_id: str, body: PerceptionMapsRequest):
        proj = pg_store.load(char_id)
        target_views = [v for v in (body.views or list(proj.turnaround_slots.keys())) if v in proj.turnaround_slots]
        if not target_views:
            raise HTTPException(status_code=400, detail="Generate turnaround views first before predicting normal/depth maps.")

        pid = body.provider_id or proj.active_provider
        job_id = f"maps-{secrets.token_hex(4)}"
        map_items = [
            {
                "id": f"it-{secrets.token_hex(4)}",
                "view": vid,
                "kind": kind,
                "label": f"{vid} ({kind})",
                "status": "queued",
                "error": None,
            }
            for vid in target_views
            for kind in ("normal", "depth")
        ]
        job_state = {
            "id": job_id,
            "character_id": char_id,
            "character_title": proj.title,
            "stage": "maps",
            "provider": pid,
            "status": "queued",
            "total": len(map_items),
            "completed": 0,
            "current_view": map_items[0]["label"] if map_items else "",
            "current_item_id": None,
            "progress_detail": "Queued…",
            "items": map_items,
            "generated_ids": [],
            "errors": [],
            "error_items": [],
            "created_at": utc_now_iso(),
        }

        def _worker() -> None:
            _update_job(job_id, status="running", progress_detail="Predicting normal & depth maps…")
            while True:
                with jobs_lock:
                    st = jobs.get(job_id)
                    if not st or job_id in job_cancel_flags:
                        if st:
                            for it in st["items"]:
                                if it["status"] == "queued":
                                    it["status"] = "cancelled"
                        break
                    nxt = next((it for it in st["items"] if it["status"] == "queued"), None)
                    if nxt is None:
                        break
                    nxt["status"] = "running"
                    item_id = nxt["id"]
                    vid = nxt["view"]
                    kind = nxt["kind"]
                    st["current_view"] = nxt["label"]
                    st["current_item_id"] = item_id
                    st["total"] = sum(1 for it in st["items"] if it["status"] != "cancelled")
                    st["completed"] = sum(1 for it in st["items"] if it["status"] in ("done", "error"))
                try:
                    cur_proj = pg_store.load(char_id)
                    gid = cur_proj.turnaround_slots.get(vid)
                    rec = next((g for g in cur_proj.generations if g.id == gid), None)
                    if rec:
                        src_img = pg_store.resolve_asset_path(char_id, rec.image_relpath)
                        maps_dir = pg_store.resolve_asset_path(char_id, "maps")
                        maps_dir.mkdir(parents=True, exist_ok=True)
                        dest = maps_dir / f"{vid}_{kind}.png"
                        generate_perception_map_for_view(
                            dest, src_img, subject_id=char_id, map_kind=kind, provider_id=pid
                        )
                        with project_write_lock:
                            fresh_proj = pg_store.load(char_id)
                            fresh_proj.turnaround_maps.setdefault(vid, {})[kind] = f"maps/{vid}_{kind}.png"
                            pg_store.save(fresh_proj)
                    with jobs_lock:
                        st = jobs[job_id]
                        for it in st["items"]:
                            if it["id"] == item_id:
                                it["status"] = "done"
                        st["completed"] = sum(1 for it in st["items"] if it["status"] in ("done", "error"))
                except Exception as exc:
                    with jobs_lock:
                        st = jobs[job_id]
                        st["errors"].append(f"{vid}_{kind}: {exc}")
                        for it in st["items"]:
                            if it["id"] == item_id:
                                it["status"] = "error"
                                it["error"] = str(exc)
                        st["completed"] = sum(1 for it in st["items"] if it["status"] in ("done", "error"))

            with jobs_lock:
                st = jobs[job_id]
                cancelled = job_id in job_cancel_flags
                for it in st["items"]:
                    if it["status"] == "queued":
                        it["status"] = "cancelled"
                st["total"] = sum(1 for it in st["items"] if it["status"] != "cancelled")
                st["completed"] = sum(1 for it in st["items"] if it["status"] in ("done", "error"))
                st["current_view"] = ""
                st["current_item_id"] = None
                st["status"] = "cancelled" if cancelled else ("done" if not st["errors"] else "error")
                st["progress_detail"] = "Cancelled" if cancelled else ("Done" if not st["errors"] else f"{len(st['errors'])} error(s)")

        snap = _enqueue_job(job_id, job_state, _worker)
        return {"job": snap}

    # ---------- Character sheets ----------

    card_seen: dict[str, Any] = {}

    def _card() -> dict[str, Any]:
        """The rented machine this studio draws on: `id`, `gpu` and `cost_per_hr`. Empty when there is none."""
        pod_id = TUNNEL_MANAGER.pod()
        if not pod_id or offline(TUNNEL_MANAGER.endpoint_url):
            return {}
        if card_seen.get("id") != pod_id or time.monotonic() - card_seen.get("at", 0) > 60:
            try:
                pod = next((p for p in list_machines() if p.get("id") == pod_id), None)
            except Exception:
                return {"id": pod_id, "gpu": "", "cost_per_hr": 0.0}
            card_seen.update(id=pod_id, at=time.monotonic(), found=pod if pod and pod.get("status") == "RUNNING" else {})
        return card_seen["found"]

    def _card_in_use() -> tuple[str, float]:
        card = _card()
        return card.get("id", ""), float(card.get("cost_per_hr") or 0)

    @app.get("/api/casting/cost")
    def casting_cost():
        """Seconds for one roll on the machine in use, for the Casting page. `gpu` is empty when the studio has none; the numbers are those of an A40 then."""
        card = _card()
        gpu = card.get("gpu") or "NVIDIA A40"
        found = {what: dict(zip(("seconds", "known"), machines.seconds_on(gpu, what))) for what in ("draft", "master", "grey")}
        return {"gpu": card.get("gpu") or "", "usd_per_hour": float(card.get("cost_per_hr") or 0), **found}

    sheets = add_sheet_routes(
        app,
        SimpleNamespace(
            store=pg_store,
            jobs=jobs,
            lock=jobs_lock,
            enqueue=_enqueue_job,
            cancelled=lambda job_id: job_id in job_cancel_flags,
            diag=_record_diag,
            pod=_card_in_use,
            gpu=lambda: str(_card().get("gpu") or ""),
            pace=lambda: (machines.seconds_on(_card().get("gpu") or "NVIDIA A40", "master")[0] or 270) / machines.MEASURED["NVIDIA A40"]["master"],
            free_card=lambda: reset_h3_vram(_resolve_h3_endpoint(), interrupt=False),
            card_draws=lambda: any((t := get_h3_gpu_telemetry(_resolve_h3_endpoint())).get(k) for k in ("queue_running", "queue_pending")),
        ),
        sheets,
    )

    # ---------- Pre-Sculpt Reference Audit & Gated Handoff ----------

    @app.get("/api/projects/{char_id}/audit")
    def audit_project(char_id: str, sheet: bool = False):
        try:
            return audit_project_turnaround(pg_store, char_id, write_report=True, write_sheet=sheet)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Project not found")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/projects/{char_id}/export-sculpt")
    def export_sculpt(char_id: str, body: ExportSculptRequest | None = None):
        opts = body or ExportSculptRequest()
        try:
            audit_report = audit_project_turnaround(
                pg_store,
                char_id,
                write_report=True,
                write_sheet=opts.generate_sheet,
            )
            gate_ok = bool(audit_report.get("gate_passed")) or bool(audit_report.get("is_mock_only"))
            if not gate_ok:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "message": (
                            f"Pre-sculpt reference audit gate BLOCKED export ({audit_report.get('blocking_count')} "
                            f"blocking issue(s)). Fix failing views; overrides are disabled."
                        ),
                        "audit": audit_report,
                    },
                )
            manifest = pg_store.export_sculpt_package(
                char_id,
                audit_report=audit_report,
            )
            return manifest
        except HTTPException:
            raise
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Project not found")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ---------- Providers & RunPod ----------

    @app.get("/api/providers")
    def get_providers():
        return {"providers": list_providers_info()}

    @app.put("/api/providers/{provider_id}")
    def put_provider(provider_id: str, body: ProviderConfigPatch):
        try:
            out = update_provider_config(provider_id, body.config)
            _kick_idle_grey_backfill()
            return out
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/providers/minimax_h3/test")
    def test_h3(body: ProviderConfigPatch):
        ep = str(body.config.get("endpoint_url") or "")
        return check_comfy_h3_health(ep)

    @app.get("/api/runpod/overview")
    def runpod_overview():
        ov = get_runpod_overview()
        mine, guard = TUNNEL_MANAGER.pod(), _auto_shutoff_snapshot()
        for p in ov["pods"]:
            seen = guard["machines"].get(p["id"], {})
            p.update(drawn_here=p["id"] == mine, users=machines.users(p["id"]), state=seen.get("state", ""), idle_min=seen.get("idle_min"), idle_ends_min=seen.get("remaining_min"),
                     ends_by=seen.get("ends_by", ""), limit_min=seen.get("limit_min"), end_at=seen.get("end_at"), watchdog_said=seen.get("said", ""))
            if p["drawn_here"] and p["status"] == "RUNNING" and p.get("started_at"):
                p["drew_s"] = drew_since(p["started_at"])
        ov["gpu_telemetry"] = get_h3_gpu_telemetry(_resolve_h3_endpoint())
        ov["auto_shutoff"] = guard
        return ov

    counted: dict[str, tuple[float, float]] = {}

    def drew_since(begun: str) -> float:
        """For how many seconds pictures of this studio were drawn since the card was started: what has come of the money. Counted anew once a minute at most."""
        known = counted.get(begun)
        if known and time.monotonic() - known[0] < 60:
            return known[1]
        start, total = datetime.fromisoformat(begun.replace("Z", "+00:00")), 0.0
        for d in pg_store.root.iterdir():
            files = [d / "project.json", *d.glob("sheets/*/*/run.json")]
            for f in files:
                try:
                    if f.stat().st_mtime < start.timestamp():
                        continue
                    said = json.loads(f.read_text())
                    rows = [(g.get("created_at"), g.get("duration_s")) for g in said.get("generations", [])] if f.name == "project.json" else [(said.get("created_at"), sum(a.get("seconds") or 0 for o in said.get("orders", []) for a in o.get("attempts", [])))]
                    total += sum(s for at, s in rows if at and s and datetime.fromisoformat(at.replace("Z", "+00:00")) >= start)
                except (OSError, ValueError):
                    continue
        counted.clear()
        counted[begun] = (time.monotonic(), round(total, 1))
        return round(total, 1)

    @app.get("/api/runpod/auto-shutoff")
    def get_auto_shutoff():
        return _auto_shutoff_snapshot()

    @app.put("/api/runpod/auto-shutoff")
    def put_auto_shutoff(body: dict[str, Any]):
        try:
            gpu_guard.update(body)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"That setting makes no sense: {exc}")
        return _auto_shutoff_snapshot()

    @app.post("/api/runpod/keep-alive")
    def keep_alive_gpu(pod_id: str | None = None):
        """Start the idle time of one pod again: `pod_id`, or else the one the Playground is connected to. Never of all, or one
        program that calls this now and then would keep everybody's forgotten machines running."""
        if pod_id or TUNNEL_MANAGER.pod():
            gpu_guard.touch(pod_id or TUNNEL_MANAGER.pod())
        return _auto_shutoff_snapshot()

    @app.get("/api/diagnostics")
    def get_diagnostics():
        with jobs_lock:
            ev = list(diagnostics)
        return {
            "events": ev,
            "gpu_telemetry": get_h3_gpu_telemetry(_resolve_h3_endpoint()),
        }

    @app.post("/api/runpod/free-vram")
    def runpod_free_vram(body: dict[str, Any] | None = None):
        interrupt = bool((body or {}).get("interrupt", False))
        try:
            res = reset_h3_vram(_resolve_h3_endpoint(), interrupt=interrupt)
            telem = res.get("telemetry") or {}
            _record_diag(
                "gpu",
                "info",
                f"Cleared GPU VRAM ({telem.get('vram_free_gb', '?')} GB free)",
                code="vram_reset",
            )
            return res
        except Exception as exc:
            _record_diag("gpu", "error", f"Failed to clear GPU VRAM: {exc}", detail=str(exc), code="vram_reset_failed")
            raise HTTPException(status_code=400, detail=str(exc))

    choice_seen: dict[str, Any] = {}

    @app.get("/api/runpod/catalog")
    def runpod_catalog(refresh: bool = False):
        """The cards to choose from, with what a casting roll and all character sheets take on each."""
        try:
            if refresh or time.monotonic() - choice_seen.get("at", -99) > 45:
                got = gpu_choice()
                everything = sheets.all_seconds()  # as on an A40 (includes 48 GB text<->image swaps on ref sheets)
                for g in got["gpus"]:
                    m_sec = g["master"]["seconds"]
                    swap = float(g.get("swap_factor") or 1.0)
                    s = round(everything * swap * m_sec / machines.MEASURED["NVIDIA A40"]["master"]) if m_sec else None
                    g["sheets"] = {"seconds": s, "usd": round(s / 3600 * g["price"], 3) if s else None, "known": "estimate" if s else ""}
                choice_seen.update(at=time.monotonic(), found=got)
            return choice_seen["found"]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/runpod/pods")
    def get_runpod_pods():
        return list_runpod_pods()

    @app.get("/api/runpod/global-volumes")
    def get_runpod_global_volumes():
        return {"global_volumes": list_global_volumes()}

    @app.post("/api/runpod/global-volumes")
    def create_runpod_global_volume():
        try:
            return {"global_volume": ensure_global_volume()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/runpod/start")
    def runpod_start(body: GpuStartRequest):
        """Rents the card that was chosen, or wakes a machine that was stopped, and moves this studio there once it is ready. Machines that run already are left alone."""
        if BOOTSTRAP_STATE.snapshot().get("active"):
            raise HTTPException(status_code=409, detail="Another machine is still being set up. Wait until it is ready.")
        try:
            later = None
            if body.pod_id:
                pod, later = pod_lifecycle_action(body.pod_id, "start", lease_minutes=body.lease_minutes)["pod"], body.lease_minutes
            else:
                pod = create_h3_pod(
                    gpu_id=body.gpu_id,
                    datacenter_id=body.datacenter_id,
                    lease_minutes=body.lease_minutes,
                    confirm_explicit_gpu=body.price_agreed,
                    wishes=gpu_guard.wishes({"id": "", "name": OURS}),
                )
        except Exception as exc:
            said = _clean_runpod_error(exc)
            if any(k in said.lower() for k in ("no longer any instances", "not enough free gpus", "no available")):
                choice_seen.clear()
                said = "The place of this machine is taken at the moment. Start a new one instead." if body.pod_id else f"{body.gpu_id.removeprefix('NVIDIA ')} has just sold out. Choose another card."
            _record_diag("gpu", "error", said, detail=str(exc), code="gpu_start_failed")
            raise HTTPException(status_code=400, detail=said)
        _record_diag("gpu", "info", f"{'Woke' if body.pod_id else 'Rented'} {pod.get('gpu')} ({pod.get('id')})")
        return {"pod": pod, "bootstrap": start_h3_bootstrap(pod["id"], on_ssh=lambda at: gpu_guard.protect(at, later))}

    @app.post("/api/runpod/pods/{pod_id}/action")
    def runpod_pod_action(pod_id: str, body: RunPodActionRequest):
        try:
            return pod_lifecycle_action(pod_id, body.action, lease_minutes=body.lease_minutes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.patch("/api/runpod/pods/{pod_id}/lease")
    def runpod_pod_lease(pod_id: str, body: dict[str, Any]):
        """Move the latest end of a machine to `lease_minutes` from now."""
        try:
            pod = next((p for p in list_machines() if p["id"] == pod_id and p["status"] == "RUNNING"), None)
            if not pod:
                raise RuntimeError("This machine is not running any more.")
            at = gpu_guard.move_end(pod, int(body.get("lease_minutes") or 60))
            return {"ok": True, "pod_id": pod_id, "end_at": at, "lease_minutes": round((at - time.time()) / 60)}
        except Exception as exc:
            _record_diag("gpu", "error", f"The latest end could not be moved: {exc}", detail=str(exc))
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/runpod/pods/{pod_id}/watchdog")
    def runpod_pod_watchdog(pod_id: str):
        """Give a machine that somebody else rented its own watchdog."""
        pod = next((p for p in list_machines() if p["id"] == pod_id and p["status"] == "RUNNING"), None)
        if not pod:
            raise HTTPException(status_code=404, detail="This machine is not running any more.")
        if not (own := gpu_guard.protect(pod)):
            raise HTTPException(status_code=400, detail="The watchdog could not be put on this machine: it does not let this studio in, or cannot reach RunPod.")
        return own

    def _clean_runpod_error(exc: Exception) -> str:
        raw = str(exc).strip()
        # Extract RunPod JSON {"detail": "..."} cleanly instead of leaking HTTP/JSON blobs
        if "{" in raw and "}" in raw:
            try:
                blob = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
                detail = str(blob.get("detail") or blob.get("message") or "").strip()
                if detail:
                    return detail
            except Exception:
                pass
        return raw[:220]

    @app.post("/api/diagnostics/clear")
    def clear_diagnostics():
        with jobs_lock:
            diagnostics.clear()
        return {"ok": True}

    @app.post("/api/runpod/pods/{pod_id}/connect")
    def runpod_connect(pod_id: str):
        """This studio draws on that machine from the next job on. Where the image engine is not running yet, it is set up first."""
        try:
            address = f"http://127.0.0.1:{TUNNEL_MANAGER.open(pod_id)}"
            health = check_comfy_h3_health(address)
            if health.get("has_h3_node"):
                card_seen.clear()
                tunnel = TUNNEL_MANAGER.connect(pod_id)
                _kick_idle_grey_backfill()
                return {"ready": True, "tunnel": tunnel, "health": health}
        except Exception:
            pass  # a machine that has only just begun does not answer yet
        snap = BOOTSTRAP_STATE.snapshot()
        if snap.get("active"):
            if snap.get("pod_id") == pod_id:
                # Same machine is already setting up — return its live progress idempotently instead of a misleading 409 error!
                return {"ready": False, "bootstrap": snap}
            raise HTTPException(
                status_code=409,
                detail=f"Machine {snap.get('pod_id')} is currently finishing setup. Wait a moment for it to finish before setting up a second uninitialized machine.",
            )
        try:
            return {"ready": False, "bootstrap": start_h3_bootstrap(pod_id, on_ssh=gpu_guard.protect)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/runpod/pods/{pod_id}/logs")
    def runpod_pod_logs(pod_id: str):
        try:
            return fetch_pod_logs(pod_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/runpod/bootstrap")
    def runpod_bootstrap_status():
        boot = BOOTSTRAP_STATE.snapshot()
        tunnel = TUNNEL_MANAGER.status()
        if not boot.get("active") and tunnel.get("connected"):
            _kick_idle_grey_backfill()
        return {"bootstrap": boot, "tunnel": tunnel}


    # ---------- Safe Asset & Pose Guide Serving ----------

    @app.get("/api/files/{char_id}/{relpath:path}")
    def serve_project_file(char_id: str, relpath: str, w: int | None = None, bare: bool = False):
        """A file, or with `w` a small copy of a picture that is at least that wide. What shows a bare body comes covered (shield.py) unless `bare` is asked for, which only the SFW switch does."""
        try:
            p = pg_store.resolve_asset_path(char_id, relpath)
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not p.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        if not bare and p.suffix.lower() in shield.PICTURES:
            rel = p.relative_to(pg_store.resolve_asset_path(char_id, ".")).as_posix()  # as the file lies there, not as it was asked for
            rec = next((g for g in pg_store.records(char_id) if g.image_relpath == rel), None) if rel.startswith("generations/") else None
            try:
                copy = shield.covered(p, rel, rec, w)
            except Exception:  # noqa: BLE001  rather no picture than a bare one
                raise HTTPException(status_code=503, detail="The cover for this picture could not be made")
            if copy:
                return FileResponse(copy, headers={"Cache-Control": "no-cache", "X-Covered": "1"})
        if w:
            try:
                p = small.small(p, w)
            except OSError:
                pass  # the picture itself, then
        return FileResponse(p)

    @app.get("/api/guides/{style}/{view_id}")
    def serve_guide(style: str, view_id: str):
        if view_id not in VIEW_BY_ID:
            raise HTTPException(status_code=404, detail="Unknown view")
        p = resolve_guide_path(view_id, guide_style=style, provider_id="nano_banana")
        if not p or not p.is_file():
            raise HTTPException(status_code=404, detail="Guide image not available")
        return FileResponse(p)

    return app


app = create_app()
