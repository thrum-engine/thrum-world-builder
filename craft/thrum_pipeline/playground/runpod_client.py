"""Full RunPod REST v2 client + MiniMax H3 pod provisioner, SSH tunnel manager, and spend/quota monitor.

All credentials stay strictly on the local controller (`.env`). Zero keys are ever copied to a pod.
Every pod ends itself when its work is done, and at the latest at a set time (watchdog.py runs on it from its start). Behind that lies a server-side `stopAt`, so an idle or forgotten pod cannot
bleed account credits.
"""

from __future__ import annotations

import base64
import gzip
import ipaddress
import json
import os
import secrets
import shutil
import subprocess as sp
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from ..contract import ROOT
from . import machines
from .storage import load_custom_provider_configs

RUNPOD_V2_BASE = "https://api.runpod.io/v2"
H3_LOCK_PATH = ROOT / "proof" / "83-body" / "h3-models.json"
RUNPOD_STATE_DIR = ROOT / "workspace" / "playground" / "_runpod"
DEFAULT_H3_IMAGE = "runpod/pytorch:1.2.0-cu1281-torch291-ubuntu2404"
DEFAULT_DISK_GB = 100
DEFAULT_EPHEMERAL_DISK_GB = 180
DEFAULT_GLOBAL_VOLUME_NAME = "thrum-h3-models"
GLOBAL_VOLUME_MOUNT_PATH = "/workspace/thrum-models"
DISK_RATE_PER_GB_MONTH = 0.10

# Non-excluded datacenters eligible for MiniMax H3 Community License (outside US, EU, UK, South Korea)
H3_ELIGIBLE_DCS: tuple[str, ...] = (
    "CA-MTL-1",
    "CA-MTL-3",
    "CA-MTL-4",
    "CA-WPG-1",
    "EUR-IS-1",
    "EUR-IS-2",
    "EUR-IS-3",
    "EUR-IS-4",
    "EUR-IS-5",
    "EUR-NO-1",
    "EUR-NO-2",
    "AP-JP-1",
    "AP-IN-1",
    "AP-IN-2",
    "OC-AU-1",
)

# Explicit GPU approval policy:
#   - auto: Tier 1 standard 48 GB GPUs (<= ~$1.10/hr) — pre-approved with bounded stopAt lease
#   - auto_burst: Tier 2 80 GB A100 GPUs (~$2.09-$2.19/hr) — pre-approved for 48 MP multi-ref bursts
#   - explicit: Tier 3/4 experimental or premium GPUs (> $2.50/hr) — require explicit approval every time
AUTO_APPROVED_GPUS: frozenset[str] = frozenset({
    "NVIDIA A40",
    "NVIDIA RTX A6000",
    "NVIDIA L40",
    "NVIDIA L40S",
    "NVIDIA RTX 6000 Ada Generation",
    "NVIDIA RTX PRO 5000 Blackwell",
    "NVIDIA GeForce RTX 5090",
})
AUTO_BURST_GPUS: frozenset[str] = frozenset({
    "NVIDIA A100 80GB PCIe",
    "NVIDIA A100-SXM4-80GB",
    "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
    "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
})


def classify_gpu_approval(gpu_id: str, secure_price_hr: float | None = None) -> dict[str, str]:
    if gpu_id in AUTO_APPROVED_GPUS:
        return {"policy": "auto", "label": "Pre-approved · Tier 1"}
    if gpu_id in AUTO_BURST_GPUS:
        return {"policy": "auto_burst", "label": "48–61MP No-Swap · Tier 2"}
    if secure_price_hr is not None and secure_price_hr <= 1.45:
        return {"policy": "auto", "label": "Pre-approved · Tier 1"}
    return {"policy": "explicit", "label": "Explicit Approval Required"}


REMOTE_BOOTSTRAP_SCRIPT = r'''"""Remote MiniMax-H3-Image ComfyUI bootstrapper for Thrum Character Playground."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
from urllib.request import urlopen

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
HERE = Path("/root/thrum_h3")
COMFY = HERE / "ComfyUI"
GLOBAL_CACHE = Path("/workspace/thrum-models/h3")
LOCK = json.loads((HERE / "h3-models.json").read_bytes())
SERVER = "http://127.0.0.1:8188"
COMFY_TGZ_SHA = "3b1c1e5d05fe2eecd38e9b9e1d02c1a886f16f25e0be17856b9699eb696bf1bf"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(*args, **kw):
    sp.run(args, check=True, **kw)


def _download_verified(relpath: str, target: Path, spec: dict) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://huggingface.co/{LOCK["repo"]}/resolve/{LOCK["revision"]}/{relpath}'
    tmp = target.with_suffix(".part")
    print(f"[download] {relpath} ({spec['size'] / 1e9:.2f} GB) -> {target}...", flush=True)
    run("curl", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
        "--connect-timeout", "30", "--max-time", "1500", "--output", str(tmp), url)
    if tmp.stat().st_size != spec["size"] or digest(tmp) != spec["sha256"]:
        raise ValueError(f"Checksum mismatch on {relpath}")
    tmp.replace(target)


def fetch(relpath: str) -> None:
    import shutil
    spec = LOCK["files"][relpath]
    dest = COMFY / "models" / relpath
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Prefer mounted RunPod Global Volume (/workspace/thrum-models/h3) as persistent cross-region cache,
    # then stage onto local NVMe container disk so ComfyUI uses fast_disk=True instead of FUSE streaming.
    if Path("/workspace/thrum-models").is_dir():
        cached = GLOBAL_CACHE / relpath
        if cached.is_file() and cached.stat().st_size == spec["size"]:
            print(f"[global-volume] Cache hit for {relpath} ({cached})", flush=True)
        else:
            _download_verified(relpath, cached, spec)
        if dest.is_symlink():
            dest.unlink()
        if not dest.is_file() or dest.stat().st_size != spec["size"]:
            t_cp = time.monotonic()
            print(f"[stage-nvme] Copying {relpath} from Global Volume to local NVMe...", flush=True)
            tmp = dest.with_suffix(".part")
            with cached.open("rb") as src_f, tmp.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, length=8 * 1024 * 1024)
            tmp.replace(dest)
            mb_s = (spec["size"] / 1e6) / max(0.1, time.monotonic() - t_cp)
            print(f"[verified] {relpath} (staged on NVMe from Global Volume at {mb_s:.0f} MB/s)", flush=True)
            return
        print(f"[verified] {relpath} (already staged on NVMe)", flush=True)
        return

    if not dest.exists():
        _download_verified(relpath, dest, spec)
    elif digest(dest) != spec["sha256"]:
        raise ValueError(f"Existing file checksum mismatch on {relpath}")
    print(f"[verified] {relpath}", flush=True)


def comfy_ready() -> bool:
    try:
        with urlopen(SERVER + "/object_info/MiniMaxH3ImageConditioning", timeout=4) as resp:
            return b"MiniMaxH3ImageConditioning" in resp.read()
    except OSError:
        return False


def main() -> None:
    t0 = time.monotonic()
    if comfy_ready():
        print("H3_COMFY_READY (already running)", flush=True)
        return

    import torch
    assert torch.cuda.is_available(), "CUDA unavailable on pod"
    # Execute a real GPU tensor op to verify driver + kernel architecture compatibility (e.g. Blackwell sm_120) up front
    _probe = (torch.zeros(1, device="cuda") + 1).item()
    assert _probe == 1.0, "CUDA kernel execution check failed"
    print(f"[gpu] {torch.cuda.get_device_name()} | PyTorch {torch.__version__} | CUDA kernel ok", flush=True)

    # 1. Fetch pinned ComfyUI
    if not (COMFY / "main.py").exists():
        print("[comfyui] Downloading pinned ComfyUI...", flush=True)
        url = "https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/" + LOCK["comfyui"]
        tgz = HERE / "comfy.tgz"
        run("curl", "-fsSL", "--proto", "=https", url, "-o", str(tgz))
        if digest(tgz) != COMFY_TGZ_SHA:
            raise ValueError("ComfyUI tarball hash mismatch")
        COMFY.mkdir(parents=True, exist_ok=True)
        run("tar", "-xzf", str(tgz), "-C", str(COMFY), "--strip-components=1")
    print(f"[comfyui] Ready in {time.monotonic()-t0:.1f}s", flush=True)

    # 2. Parallel download/stage of pinned H3 weights + fast uv pip requirements (keeping container's native CUDA torch!)
    reqs_filtered = HERE / "requirements_no_torch.txt"
    skip_pkgs = {"torch", "torchvision", "torchaudio"}
    kept_lines = [
        ln for ln in (COMFY / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
        and ln.strip().split("[")[0].split("=")[0].split(">")[0].split("<")[0].split("~")[0].strip().lower() not in skip_pkgs
    ]
    reqs_filtered.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")

    with ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(fetch, p) for p in LOCK["files"]]
        print("[deps] Installing ComfyUI Python dependencies (preserving container CUDA PyTorch)...", flush=True)
        uv_bin = shutil.which("uv")
        if uv_bin:
            run(uv_bin, "pip", "install", "--python", sys.executable, "-q", "-r", str(reqs_filtered))
        else:
            run(sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary", "-q", "-r", str(reqs_filtered))
        for f in futures:
            f.result()
    print(f"[weights] All 3 MiniMax H3 weights & dependencies verified in {time.monotonic()-t0:.1f}s", flush=True)

    # 3. Launch loopback ComfyUI (accessible locally on pod & via controller SSH tunnel)
    if not comfy_ready():
        print("[comfyui] Starting loopback ComfyUI server on 127.0.0.1:8188...", flush=True)
        logf = (HERE / "comfy.log").open("w")
        sp.Popen(
            [sys.executable, "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188",
             "--disable-all-custom-nodes", "--disable-metadata"],
            cwd=COMFY, stdout=logf, stderr=sp.STDOUT, start_new_session=True,
        )
        for _ in range(120):
            if comfy_ready():
                print(f"H3_COMFY_READY in {time.monotonic()-t0:.1f}s", flush=True)
                return
            time.sleep(2)
        raise RuntimeError("Timed out waiting for ComfyUI MiniMaxH3ImageConditioning node")


if __name__ == "__main__":
    main()
'''


def load_env_secret(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    env_path = ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith(f"{name}="):
                return s.split("=", 1)[1].strip().strip("\"'")
    return ""


def has_runpod_key() -> bool:
    return bool(load_env_secret("RUNPOD_API_KEY"))


def _require_online_key() -> str:
    if os.getenv("THRUM_OFFLINE") == "1":
        raise RuntimeError("RunPod calls are disabled while THRUM_OFFLINE=1.")
    tok = load_env_secret("RUNPOD_API_KEY")
    if not tok:
        raise RuntimeError("RUNPOD_API_KEY is not set in environment or .env.")
    return tok


def _rp_request(method: str, path: str, *, body: dict[str, Any] | None = None, timeout: tuple[int, int] = (10, 35)) -> Any:
    token = _require_online_key()
    url = f"{RUNPOD_V2_BASE}/{path.lstrip('/')}"
    r = requests.request(
        method,
        url,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json=body,
        timeout=timeout,
        allow_redirects=False,
    )
    if r.status_code == 404 and method == "GET" and path.startswith("pods/"):
        return None
    if not r.ok:
        detail = r.text[:320].replace(token, "[redacted]")
        raise RuntimeError(f"RunPod {method} /{path} HTTP {r.status_code}: {detail}")
    if r.status_code == 204 or not r.content:
        return {}
    return r.json()


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


OURS = "thrum-h3-"  # how the machines are called that a studio rents


def _summarize_pod(p: dict[str, Any], now_dt: datetime) -> dict[str, Any]:
    pid = p.get("id", "")
    status = str(p.get("status") or "UNKNOWN").upper()
    gpu_obj = p.get("gpu") if isinstance(p.get("gpu"), dict) else {}
    gpu_id = gpu_obj.get("id") or str(p.get("gpu") or "GPU")
    gpu_mem = gpu_obj.get("memory")
    gpu_count = int(gpu_obj.get("count") or 1)
    cost_hr = float(p.get("cost") or 0.0)
    disk_gb = float(p.get("disk") or 0.0)
    disk_hr = round(disk_gb * DISK_RATE_PER_GB_MONTH / 720.0, 4) if status == "RUNNING" else 0.0  # a stopped machine's own disk is emptied and not charged
    total_hr = round((cost_hr if status == "RUNNING" else 0.0) + disk_hr, 4)

    started = _parse_iso(p.get("startedAt") or p.get("createdAt"))
    stop_at = _parse_iso(p.get("stopAt"))
    elapsed_min = 0.0
    if started and status == "RUNNING":
        elapsed_min = max(0.0, (now_dt - started).total_seconds() / 60.0)
    est_session_usd = round((cost_hr + disk_hr) * (elapsed_min / 60.0), 4) if status == "RUNNING" else 0.0
    remaining_min = None
    if stop_at and status == "RUNNING":
        remaining_min = round(max(0.0, (stop_at - now_dt).total_seconds() / 60.0), 1)

    ssh_direct = (p.get("ssh") or {}).get("direct")
    ssh_ready = bool(ssh_direct and ssh_direct.get("host") and ssh_direct.get("port"))
    return {
        "id": pid,
        "name": p.get("name", pid),
        "ours": str(p.get("name") or "").startswith(OURS),
        "status": status,
        "actions": list(p.get("actions") or []),
        "gpu": gpu_id,
        "gpu_count": gpu_count,
        "gpu_memory_gb": gpu_mem,
        "datacenter": p.get("dataCenterId") or "",
        "cloud": p.get("cloud") or "SECURE",
        "disk_gb": int(disk_gb),
        "cost_per_hr": round(cost_hr, 4),
        "disk_per_hr": disk_hr,
        "total_per_hr": total_hr,
        "elapsed_min": round(elapsed_min, 1),
        "est_session_usd": est_session_usd,
        "created_at": p.get("createdAt"),
        "started_at": p.get("startedAt"),
        "stop_at": p.get("stopAt"),
        "remaining_min": remaining_min,
        "ssh_ready": ssh_ready,
        "ssh_direct": ssh_direct,
        "comfy_proxy_url": f"https://{pid}-8188.proxy.runpod.net" if pid else "",
    }


def get_runpod_overview() -> dict[str, Any]:
    """Fetch live account balance, spend limits/quota, 30d/today billing, pods, and active tunnel status."""
    configured = has_runpod_key()
    if os.getenv("THRUM_OFFLINE") == "1":
        return {
            "online": False,
            "configured": configured,
            "note": "Offline mode (THRUM_OFFLINE=1)",
            "balance_usd": None,
            "billing_mode": None,
            "spend_rate": {"current": 0.0, "limit": None},
            "spend_today_usd": 0.0,
            "spend_30d_usd": 0.0,
            "pods": [],
            "tunnel": TUNNEL_MANAGER.status(),
            "bootstrap": BOOTSTRAP_STATE.snapshot(),
        }
    if not configured:
        return {
            "online": False,
            "configured": False,
            "note": "Set RUNPOD_API_KEY in .env to enable RunPod GPU control.",
            "balance_usd": None,
            "billing_mode": None,
            "spend_rate": {"current": 0.0, "limit": None},
            "spend_today_usd": 0.0,
            "spend_30d_usd": 0.0,
            "pods": [],
            "tunnel": TUNNEL_MANAGER.status(),
            "bootstrap": BOOTSTRAP_STATE.snapshot(),
        }

    now_dt = datetime.now(timezone.utc)
    errors: list[str] = []

    balance_usd = None
    billing_mode = None
    try:
        bal = _rp_request("GET", "billing/balance")
        balance_usd = round(float(bal.get("balanceAmount", 0.0)), 2)
        billing_mode = bal.get("billingMode")
    except Exception as exc:
        errors.append(f"balance: {exc}")

    spend_rate = {"current": 0.0, "limit": None}
    serverless_limit = None
    try:
        lim = _rp_request("GET", "account/limits")
        sr = lim.get("spendRate") or {}
        spend_rate = {
            "current": round(float(sr.get("current", 0.0)), 4),
            "limit": float(sr["limit"]) if sr.get("limit") is not None else None,
        }
        serverless_limit = (lim.get("serverlessWorkers") or {}).get("limit")
    except Exception as exc:
        errors.append(f"limits: {exc}")

    spend_30d_usd = 0.0
    spend_today_usd = 0.0
    spend_gpu_30d = 0.0
    spend_disk_30d = 0.0
    try:
        bill = _rp_request("GET", "billing")
        totals = (bill.get("metadata") or {}).get("totals") or {}
        spend_30d_usd = round(float(totals.get("totalAmount", 0.0)), 2)
        spend_gpu_30d = round(float(totals.get("podGpuAmount", 0.0)), 2)
        spend_disk_30d = round(float(totals.get("podDiskAmount", 0.0)), 2)
        today_prefix = now_dt.strftime("%Y-%m-%d")
        for rec in bill.get("records") or []:
            st = str(rec.get("startTime") or "")
            if st.startswith(today_prefix):
                spend_today_usd += float(rec.get("totalAmount", 0.0))
        spend_today_usd = round(spend_today_usd, 2)
    except Exception as exc:
        errors.append(f"billing: {exc}")

    pods: list[dict[str, Any]] = []
    try:
        pdata = _rp_request("GET", "pods")
        raw_pods = pdata if isinstance(pdata, list) else pdata.get("pods", [])
        pods = [_summarize_pod(p, now_dt) for p in raw_pods]
    except Exception as exc:
        errors.append(f"pods: {exc}")

    global_volumes: list[dict[str, Any]] = []
    try:
        gv = _rp_request("GET", "global-volumes")
        global_volumes = list(gv.get("globalVolumes") or [])
    except Exception as exc:
        errors.append(f"global_volumes: {exc}")

    running_pods = [p for p in pods if p["status"] == "RUNNING"]
    active_hourly_usd = round(sum(p["total_per_hr"] for p in running_pods), 4)

    return {
        "online": len(errors) < 4,
        "configured": True,
        "balance_usd": balance_usd,
        "billing_mode": billing_mode,
        "spend_rate": spend_rate,
        "serverless_limit": serverless_limit,
        "spend_today_usd": spend_today_usd,
        "spend_30d_usd": spend_30d_usd,
        "spend_gpu_30d_usd": spend_gpu_30d,
        "spend_disk_30d_usd": spend_disk_30d,
        "active_hourly_usd": active_hourly_usd,
        "running_count": len(running_pods),
        "pods": pods,
        "global_volumes": global_volumes,
        "tunnel": TUNNEL_MANAGER.status(),
        "bootstrap": BOOTSTRAP_STATE.snapshot(),
        "errors": errors,
    }


def list_global_volumes() -> list[dict[str, Any]]:
    if os.getenv("THRUM_OFFLINE") == "1" or not has_runpod_key():
        return []
    res = _rp_request("GET", "global-volumes")
    return list(res.get("globalVolumes") or [])


def ensure_global_volume(name: str = DEFAULT_GLOBAL_VOLUME_NAME) -> dict[str, Any]:
    existing = list_global_volumes()
    found = next((v for v in existing if v.get("name") == name), None)
    if found:
        return found
    return _rp_request("POST", "global-volumes", body={"name": name})


def list_runpod_pods() -> dict[str, Any]:
    """Backwards-compatible summary wrapper."""
    ov = get_runpod_overview()
    return {
        "online": ov["online"],
        "configured": ov["configured"],
        "pods": ov["pods"],
        "balance_usd": ov["balance_usd"],
        "active_hourly_usd": ov.get("active_hourly_usd", 0.0),
        "note": ov.get("note"),
        "error": "; ".join(ov.get("errors", [])) if ov.get("errors") else None,
    }


_STOCK_FALLBACK = "query { gpuTypes { id lowestPrice(input: {gpuCount: 1, secureCloud: true}) { stockStatus } } }"
_STOCK_RANK = {"High": 3, "Medium": 2, "Low": 1}


def _fetch_dc_stock_chunk(token: str, chunk: list[tuple[str, bool]]) -> list[tuple[str, str, str, bool]]:
    fields = "\n".join(
        f'dc_{i}: gpuTypes {{ id lowestPrice(input: {{gpuCount: 1, secureCloud: true, dataCenterId: "{dc_id}"}}) {{ stockStatus }} }}'
        for i, (dc_id, _) in enumerate(chunk)
    )
    for attempt in range(3):
        r = requests.post(
            "https://api.runpod.io/graphql",
            json={"query": "query {\n" + fields + "\n}"},
            headers={"Authorization": f"Bearer {token}"},
            timeout=15,
        )
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            time.sleep(0.5 * (attempt + 1))
            continue
        r.raise_for_status()
        payload = r.json()
        if payload.get("errors") and attempt < 2:
            time.sleep(0.5 * (attempt + 1))
            continue
        data = payload.get("data") or {}
        hits: list[tuple[str, str, str, bool]] = []
        for i, (dc_id, gnet) in enumerate(chunk):
            for g in data.get(f"dc_{i}") or []:
                st = (g.get("lowestPrice") or {}).get("stockStatus")
                if st in _STOCK_RANK:
                    hits.append((g["id"], dc_id, st, gnet))
        return hits
    return []


def gpu_stock() -> dict[str, dict[str, Any]]:
    """Real global Secure Cloud stock queried per datacenter across all RunPod regions (~2s parallel chunks).

    Returns `{gpu_id: {"level": "High"|"Medium"|"Low"|None, "regions": [{"id": dc_id, "stock": st, "global_net": bool}, ...]}}`.
    """
    from concurrent.futures import ThreadPoolExecutor

    token = _require_online_key()
    try:
        dcs = _rp_request("GET", "catalog/datacenters").get("dataCenters") or []
        dc_meta = [(str(d["id"]), bool(d.get("globalNetwork"))) for d in dcs if d.get("id")]
        if dc_meta:
            chunks = [dc_meta[i : i + 8] for i in range(0, len(dc_meta), 8)]
            with ThreadPoolExecutor(max_workers=5) as pool:
                all_hits = [
                    hit
                    for sub in pool.map(lambda c: _fetch_dc_stock_chunk(token, c), chunks)
                    for hit in sub
                ]
            per_gpu: dict[str, list[dict[str, Any]]] = {}
            for gid, dc_id, st, global_net in all_hits:
                per_gpu.setdefault(gid, []).append(
                    {"id": dc_id, "stock": st, "global_net": global_net}
                )
            out: dict[str, dict[str, Any]] = {}
            for gid, regions in per_gpu.items():
                regions.sort(key=lambda r: (-_STOCK_RANK.get(r["stock"], 0), not r["global_net"], r["id"]))
                out[gid] = {"level": regions[0]["stock"], "regions": regions}
            return out
    except (requests.RequestException, ValueError, RuntimeError):
        pass

    # Fallback if per-datacenter batch is temporarily unreachable
    got = requests.post(
        "https://api.runpod.io/graphql",
        json={"query": _STOCK_FALLBACK},
        headers={"Authorization": f"Bearer {token}"},
        timeout=20,
    )
    got.raise_for_status()
    return {
        g["id"]: {"level": (g.get("lowestPrice") or {}).get("stockStatus"), "regions": []}
        for g in ((got.json().get("data") or {}).get("gpuTypes") or [])
    }


def gpu_choice() -> dict[str, Any]:
    """The cards the image model runs on: price, global per-datacenter stock, and workflow time/cost."""
    if os.getenv("THRUM_OFFLINE") == "1" or not has_runpod_key():
        gpus = [{"id": gid, "memory_gb": 48, "price": price, "approval": classify_gpu_approval(gid)["policy"]} for gid, price in (("NVIDIA A40", 0.59), ("NVIDIA L40S", 1.09))]
        return {"online": False, "gpus": machines.choice(gpus, {})}
    gpus = []
    for g in _rp_request("GET", "catalog/gpus").get("gpus", []):
        price = (g.get("price") or {}).get("secure")
        if g.get("manufacturer") == "NVIDIA" and g.get("secure") and price:
            gpus.append({"id": g["id"], "memory_gb": int(g.get("memory") or 0), "price": round(float(price), 2), "approval": classify_gpu_approval(g["id"], float(price))["policy"]})
    try:
        stock = gpu_stock()
    except (requests.RequestException, ValueError, RuntimeError):
        stock = {}
    return {"online": True, "gpus": machines.choice(gpus, stock)}


# ---------- Local Controller SSH Key & Transport ----------


def ensure_ssh_key() -> tuple[Path, str]:
    """Create or load the local controller's dedicated RunPod ed25519 keypair."""
    RUNPOD_STATE_DIR.mkdir(parents=True, exist_ok=True)
    key_path = RUNPOD_STATE_DIR / "id_ed25519"
    pub_path = key_path.with_suffix(".pub")
    if not key_path.is_file() or not pub_path.is_file():
        sp.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-f", str(key_path), "-N", "", "-C", "thrum-playground-h3"],
            check=True,
        )
        os.chmod(key_path, 0o600)
    return key_path, pub_path.read_text(encoding="utf-8").strip()


def _ssh_args_for_pod(pod_data: dict[str, Any]) -> tuple[list[str], list[str], str]:
    direct = (pod_data.get("ssh") or {}).get("direct")
    if not direct or not direct.get("host") or not direct.get("port"):
        raise RuntimeError("Direct SSH endpoint not ready yet — wait ~30–90s while the container starts.")
    host_ip = str(ipaddress.ip_address(direct["host"]))
    port = str(int(direct["port"]))
    key_path, _ = ensure_ssh_key()
    hosts_file = RUNPOD_STATE_DIR / "known_hosts"
    common = [
        "-i", str(key_path),
        "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=12",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", f"UserKnownHostsFile={hosts_file}",
    ]
    if pod_data.get("id"):  # RunPod gives the address of a machine that is gone to a new one, which then would be taken for an impostor and refused
        common += ["-o", f"HostKeyAlias=runpod-{pod_data['id']}", "-o", "CheckHostIP=no"]
    target = f"root@{host_ip}"
    return (["ssh", *common, "-p", port, target], ["scp", "-q", *common, "-P", port], target)


# ---------- Pod Create / Start / Stop / Terminate ----------


def _filter_dcs_for_scope(dc_ids: list[str], scope: str | None) -> list[str]:
    if not scope or scope == "ANY":
        return dc_ids
    if scope == "H3_GLOBAL":
        allowed = set(H3_ELIGIBLE_DCS)
        return [d for d in dc_ids if d in allowed]
    if scope == "EUROPE":
        return [d for d in dc_ids if d.startswith(("EU-", "EUR-"))]
    if scope == "NORTH_AMERICA":
        return [d for d in dc_ids if d.startswith(("CA-", "US-"))]
    if scope == "APAC":
        return [d for d in dc_ids if d.startswith(("AP-", "OC-"))]
    return [d for d in dc_ids if d == scope]


# ---------- The watchdog on every machine (watchdog.py) ----------

WATCHDOG_AT = "/root/.thrum_watchdog"
_WATCHDOG_LOOP = f"while :; do python3 {WATCHDOG_AT}/watchdog.py; sleep 5; done"
# The machine's own start script (/start.sh, the image's command) runs whatever becomes of the watchdog.
_WATCHDOG_START = (
    f'mkdir -p {WATCHDOG_AT}; echo "$THRUM_WATCHDOG" | base64 -d | gzip -dc > {WATCHDOG_AT}/watchdog.py; '
    f"(setsid bash -c '{_WATCHDOG_LOOP}' </dev/null >{WATCHDOG_AT}/log 2>&1 &); exec /start.sh"
)
LEASE_MOST = 3 * 24 * 60  # minutes
FIRST_STOP = 120  # minutes: RunPod's own stop time until the watchdog has been seen at work, which moves it behind its latest end


def watchdog_packed() -> str:
    return base64.b64encode(gzip.compress((Path(__file__).parent / "watchdog.py").read_bytes(), mtime=0)).decode()


def _say(wishes: dict[str, Any]) -> str:
    return f"python3 {WATCHDOG_AT}/watchdog.py say {base64.b64encode(json.dumps(wishes).encode()).decode()}"


def _ssh_to(pod: dict[str, Any]) -> list[str] | None:
    direct = pod.get("ssh_direct") or ((_rp_request("GET", f"pods/{pod['id']}") or {}).get("ssh") or {}).get("direct")  # the list of all pods leaves it out
    return _ssh_args_for_pod({"id": pod.get("id"), "ssh": {"direct": direct}})[0] if direct and direct.get("host") and direct.get("port") else None


def _own_state(said: str) -> dict[str, Any] | None:
    """What a watchdog says of itself, if it has looked at its machine in the last two minutes."""
    try:
        own = json.loads(said.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None
    return own if isinstance(own, dict) and own.get("age_s", 1e9) < 120 and "can_end" in own else None


def put_watchdog(pod: dict[str, Any], wishes: dict[str, Any], wait_s: float = 45.0) -> dict[str, Any] | None:
    """Place the watchdog on a running machine and start it. Its first state, or nothing when it does not answer."""
    ssh = _ssh_to(pod)
    if not ssh:
        raise RuntimeError("the machine has no SSH address yet")
    if "end_at" not in wishes and (stop := _parse_iso(pod.get("stop_at"))):
        wishes = {**wishes, "end_at": stop.timestamp()}  # a machine rented without one keeps the end it has
    place = f"mkdir -p {WATCHDOG_AT} && base64 -d | gzip -dc > {WATCHDOG_AT}/new.py && mv {WATCHDOG_AT}/new.py {WATCHDOG_AT}/watchdog.py && {_say(wishes)}"
    got = sp.run([*ssh, place], input=watchdog_packed(), capture_output=True, text=True, timeout=60)
    if got.returncode not in (0, 3):  # 3: it is in its place and nobody watches yet
        raise RuntimeError((got.stderr or got.stdout).strip()[-200:] or "SSH failed")
    if not _own_state(got.stdout):
        sp.run([*ssh, f"setsid -f bash -c '{_WATCHDOG_LOOP}' </dev/null >{WATCHDOG_AT}/log 2>&1"], check=True, capture_output=True, text=True, timeout=40)
    until = time.monotonic() + wait_s
    while time.monotonic() < until:
        time.sleep(3)
        if own := _own_state(sp.run([*ssh, _say({})], capture_output=True, text=True, timeout=40).stdout):
            return own
    return None


def stop_behind(pod: dict[str, Any], when: float) -> None:
    """RunPod's own stop time of a machine, moved to `when` if it is not about there already."""
    now = _parse_iso(pod.get("stop_at"))
    if now and abs(now.timestamp() - when) < 120:
        return
    iso = datetime.fromtimestamp(when, timezone.utc).isoformat(timespec="seconds")
    _rp_request("PATCH", f"pods/{pod['id']}", body={"stopAt": iso})
    pod["stop_at"] = iso


def create_h3_pod(
    *,
    gpu_id: str = "NVIDIA A40",
    datacenter_id: str | None = "ANY",
    lease_minutes: int = 60,
    disk_gb: int = DEFAULT_DISK_GB,
    cloud: str = "SECURE",
    name: str | None = None,
    global_volume_id: str | None = "auto",
    confirm_explicit_gpu: bool = False,
    wishes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rent a GPU that ends itself: when it has nothing to do, as `wishes` say (`GpuGuard.wishes`), and `lease_minutes` after its start at the latest."""
    appr = classify_gpu_approval(gpu_id)
    if appr["policy"] == "explicit" and not confirm_explicit_gpu:
        raise ValueError(
            f"GPU '{gpu_id}' requires explicit approval ({appr['label']}). "
            "Pass confirm_explicit_gpu=True after confirming the hourly rate."
        )

    lease_minutes = max(15, min(LEASE_MOST, int(lease_minutes)))
    _, pub_key = ensure_ssh_key()
    pod_name = (name or f"{OURS}{secrets.token_hex(3)}").strip()[:48]
    expiry = datetime.now(timezone.utc) + timedelta(minutes=min(lease_minutes + 10, FIRST_STOP))
    stop_iso = expiry.isoformat(timespec="seconds")

    # RunPod Global Volumes (S3/GeeseFS-backed) are region-independent and mount in EVERY RunPod datacenter worldwide.
    resolved_gv_id: str | None = None
    if global_volume_id == "auto":
        try:
            gv = ensure_global_volume(DEFAULT_GLOBAL_VOLUME_NAME)
            resolved_gv_id = gv.get("id")
        except Exception:
            gvols = list_global_volumes()
            found = next((v for v in gvols if v.get("name") == DEFAULT_GLOBAL_VOLUME_NAME), None)
            if found:
                resolved_gv_id = found.get("id")
    elif global_volume_id and global_volume_id != "none":
        resolved_gv_id = global_volume_id

    # Target real in-stock datacenters matching the requested region scope (if any)
    selected_dcs: list[str] | None = None
    scope = (datacenter_id or "ANY").strip()
    try:
        in_stock_dcs = [r["id"] for r in ((gpu_stock().get(gpu_id) or {}).get("regions") or [])]
    except Exception:
        in_stock_dcs = []

    if in_stock_dcs:
        scoped = _filter_dcs_for_scope(in_stock_dcs, scope)
        if scope not in ("", "ANY") and not scoped:
            raise RuntimeError(f"No {gpu_id.removeprefix('NVIDIA ')} stock in region scope '{scope}' right now.")
        selected_dcs = scoped
    elif scope == "H3_GLOBAL":
        selected_dcs = list(H3_ELIGIBLE_DCS)
    elif scope not in ("", "ANY", "EUROPE", "NORTH_AMERICA", "APAC"):
        selected_dcs = [scope]

    # Remote bootstrap copies 49.3 GB (47.1 GiB) of weights from Global Volume onto local NVMe for fast mmap;
    # keep >= 100 GB container disk even when Global Volume is attached so NVMe staging never hits ENOSPC.
    min_disk = 100 if resolved_gv_id else 120
    disk_gb = max(min_disk, min(300, int(disk_gb)))

    spec: dict[str, Any] = {
        "name": pod_name,
        "image": DEFAULT_H3_IMAGE,
        "disk": disk_gb,
        "ports": ["22/tcp", "8188/http"],
        "cloud": cloud if cloud in ("SECURE", "COMMUNITY") else "SECURE",
        "gpu": {"id": gpu_id, "count": 1},
        "stopAt": stop_iso,
        "cmd": ["bash", "-c", _WATCHDOG_START],
        "env": {"PUBLIC_KEY": pub_key, "THRUM_WATCHDOG": watchdog_packed(), "THRUM_WATCHDOG_WANTS": json.dumps({**(wishes or {}), "lease_min": lease_minutes})},
    }
    if resolved_gv_id:
        spec["mounts"] = {"global": [{"volumeId": resolved_gv_id, "path": GLOBAL_VOLUME_MOUNT_PATH}]}
    if selected_dcs:
        spec["dataCenterIds"] = selected_dcs

    created = _rp_request("POST", "pods", body=spec, timeout=(15, 60))
    # Verify RunPod actually recorded the server-side stopAt deadline; patch explicitly if omitted
    if isinstance(created, dict) and created.get("id") and not created.get("stopAt"):
        try:
            patched = _rp_request("PATCH", f"pods/{created['id']}", body={"stopAt": stop_iso})
            if isinstance(patched, dict):
                created = patched
        except Exception:
            pass
    return _summarize_pod(created, datetime.now(timezone.utc))


def pod_lifecycle_action(pod_id: str, action: str, *, lease_minutes: int | None = 60) -> dict[str, Any]:
    """Run start | stop | restart | terminate on a specific RunPod pod."""
    act = action.lower().strip()
    if act not in ("start", "stop", "restart", "terminate", "delete"):
        raise ValueError(f"Unsupported pod action '{action}'")

    # Close active tunnel if we are stopping/terminating the tunneled pod
    if act in ("stop", "terminate", "delete"):
        TUNNEL_MANAGER.close(pod_id)

    if act in ("terminate", "delete"):
        _rp_request("DELETE", f"pods/{pod_id}")
        return {"ok": True, "pod_id": pod_id, "action": "terminate"}

    body: dict[str, Any] = {"action": act}
    if act == "start" and lease_minutes:
        expiry = datetime.now(timezone.utc) + timedelta(minutes=max(15, min(FIRST_STOP, int(lease_minutes))))
        body["stopAt"] = expiry.isoformat(timespec="seconds")

    updated = _rp_request("POST", f"pods/{pod_id}/action", body=body)
    return {"ok": True, "pod_id": pod_id, "action": act, "pod": _summarize_pod(updated, datetime.now(timezone.utc))}


# What a machine has done, as it says itself: how busy its cards are over four seconds, the processor time and the network
# traffic of its container since it started.
_WORK_PROBE = (
    "for i in 1 2 3 4; do nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits; sleep 1; done 2>/dev/null | sort -n | tail -1; echo; "
    "awk '/^usage_usec/{print $2/1e6}' /sys/fs/cgroup/cpu.stat 2>/dev/null || awk '{print $1/1e9}' /sys/fs/cgroup/cpuacct/cpuacct.usage; echo; "
    "sed 's/:/ /' /proc/net/dev | awk 'NR>2 && $1!=\"lo\"{s+=$2+$10} END{print s/1e6}'"
)


def list_machines() -> list[dict[str, Any]]:
    """Every pod of the account, without the rest of the overview."""
    data = _rp_request("GET", "pods")
    now = datetime.now(timezone.utc)
    return [_summarize_pod(p, now) for p in (data if isinstance(data, list) else (data or {}).get("pods", []))]


def probe_pod_work(pod: dict[str, Any], wishes: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """What a pod is doing, whoever rented it. One with a watchdog hears the `wishes` and answers with the watchdog's state as `own`. Any other answers how busy it is:
    `gpu_pct`, `cpu_s` and `net_mb` (both since it started). None if it can't be asked."""
    ssh = _ssh_to(pod)
    if not ssh:
        return None
    got = sp.run([*ssh, f"if [ -f {WATCHDOG_AT}/watchdog.py ] && {_say(wishes or {})}; then :; else {_WORK_PROBE}; fi"], capture_output=True, text=True, timeout=40)
    lines = [line for line in got.stdout.splitlines() if line.strip()]
    if lines and (own := _own_state(lines[0])):
        return {"own": own}
    numbers = [n for line in lines if not line.startswith("{") for n in line.split()]
    if got.returncode != 0 or len(numbers) != 3:
        return None
    return dict(zip(("gpu_pct", "cpu_s", "net_mb"), (float(n) for n in numbers)))


def stop_or_delete_runpod_pod(pod_id: str, *, delete: bool = True) -> dict[str, Any]:
    return pod_lifecycle_action(pod_id, "terminate" if delete else "stop")


# ---------- Connections: one for every machine, so that several can be drawn on at once (machines.py) ----------


def _ssh_for(pod_id: str) -> list[str]:
    pod_data = _rp_request("GET", f"pods/{pod_id}")
    if not pod_data:
        raise RuntimeError(f"There is no machine {pod_id} any more")
    return _ssh_args_for_pod(pod_data)[0]


TUNNEL_MANAGER = machines.Tunnels(_ssh_for)


def provider_configs() -> dict[str, Any]:
    """The saved settings of the image models, with the machine this studio draws on in place of a saved address."""
    saved = load_custom_provider_configs()
    if address := TUNNEL_MANAGER.endpoint_url:
        saved["minimax_h3"] = {**saved.get("minimax_h3", {}), "endpoint_url": address}
    return saved


# ---------- Async MiniMax H3 Pod Bootstrapper ----------


class BootstrapTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "active": False,
            "pod_id": None,
            "phase": "idle",  # idle | waiting_ssh | uploading | downloading | starting_comfy | connecting_tunnel | ready | error
            "message": "",
            "logs": "",
            "endpoint_url": None,
            "started_at": None,
        }

    def update(self, **patch: Any) -> None:
        with self._lock:
            self._state.update(patch)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
        st = snap.get("started_at")
        snap["elapsed_s"] = int(max(0.0, time.monotonic() - st)) if (snap.get("active") and isinstance(st, (int, float))) else 0
        snap.pop("started_at", None)
        return snap


BOOTSTRAP_STATE = BootstrapTracker()


def start_h3_bootstrap(pod_id: str, on_ready_callback=None, on_ssh: Callable[[dict[str, Any]], Any] | None = None) -> dict[str, Any]:
    """Upload pinned H3 setup script + model manifest, start remote setup, open SSH tunnel, and verify H3 node. `on_ssh` gets the machine as soon as it can be spoken to."""
    if not H3_LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing pinned MiniMax H3 manifest: {H3_LOCK_PATH}")

    boot_t0 = time.monotonic()
    BOOTSTRAP_STATE.update(
        active=True,
        pod_id=pod_id,
        phase="waiting_ssh",
        message="Waiting for RunPod to boot the GPU container (typically 1–2 min on a fresh pod)…",
        logs="",
        endpoint_url=None,
        started_at=boot_t0,
    )

    def _worker() -> None:
        try:
            # 1. Wait up to 7 min for direct SSH to come online (cold hosts pulling the 20 GB PyTorch image can take 3–5 min)
            pod_data = None
            for _ in range(105):
                pod_data = _rp_request("GET", f"pods/{pod_id}")
                if not pod_data:
                    raise RuntimeError("Pod disappeared before SSH became ready")
                st = str(pod_data.get("status", "")).upper()
                if st in ("EXITED", "TERMINATED", "ERROR"):
                    raise RuntimeError(f"Pod entered {st} state")
                direct = (pod_data.get("ssh") or {}).get("direct")
                if st == "RUNNING" and direct and direct.get("host") and direct.get("port"):
                    break
                elapsed = int(time.monotonic() - boot_t0)
                if elapsed >= 60:
                    BOOTSTRAP_STATE.update(
                        message=f"RunPod is still pulling the GPU image on this host ({elapsed}s elapsed — cold hosts can take 2–4 min)…"
                    )
                else:
                    BOOTSTRAP_STATE.update(
                        message=f"Waiting for RunPod to boot the GPU container ({elapsed}s elapsed)…"
                    )
                time.sleep(4)
            else:
                raise RuntimeError("RunPod host did not publish SSH within 7 min — check pod status before creating another.")

            ssh_cmd, scp_cmd, target = _ssh_args_for_pod(pod_data)

            # Wait briefly for sshd to accept connections
            since, said = time.monotonic(), ""
            while time.monotonic() - since < 180:  # the address is published before the container is there
                chk = sp.run(ssh_cmd + ["echo ok"], capture_output=True, text=True)
                if chk.returncode == 0:
                    break
                said = (chk.stderr.strip().splitlines() or [""])[-1][:200]
                BOOTSTRAP_STATE.update(message=f"Waiting until the machine lets this studio in ({round(time.monotonic() - since)} s)…")
                time.sleep(3)
            else:
                raise RuntimeError(f"The machine did not let this studio in within 3 minutes: {said or 'no answer'}")

            if on_ssh:
                on_ssh(_summarize_pod(pod_data, datetime.now(timezone.utc)))

            # 2. Check if ComfyUI is already ready OR if bootstrap_h3.py is already running on the pod
            #    (use '[b]ootstrap_h3.py' character class so pgrep -f never matches its own /bin/sh -c command!).
            already = sp.run(
                ssh_cmd
                + [
                    "if curl -fsS --max-time 3 http://127.0.0.1:8188/object_info/MiniMaxH3ImageConditioning 2>/dev/null | grep -q MiniMaxH3ImageConditioning; then echo COMFY_UP; "
                    "elif pgrep -f '[b]ootstrap_h3.py' >/dev/null 2>&1; then echo BOOT_RUNNING; "
                    "else echo NEED_BOOT; fi"
                ],
                capture_output=True,
                text=True,
                timeout=20,
            ).stdout.strip()

            if "NEED_BOOT" in already or not already:
                BOOTSTRAP_STATE.update(phase="uploading", message="Preparing MiniMax H3 setup on GPU…")
                RUNPOD_STATE_DIR.mkdir(parents=True, exist_ok=True)
                local_script = RUNPOD_STATE_DIR / "bootstrap_h3.py"
                local_script.write_text(REMOTE_BOOTSTRAP_SCRIPT, encoding="utf-8")

                sp.run(ssh_cmd + ["mkdir -p /root/thrum_h3"], check=True)
                sp.run(scp_cmd + [str(local_script), str(H3_LOCK_PATH), f"{target}:/root/thrum_h3/"], check=True)

                BOOTSTRAP_STATE.update(
                    phase="downloading",
                    message="Loading MiniMax H3 model weights onto GPU (~2–3 min via Global Volume)…",
                )
                sp.run(
                    ssh_cmd
                    + [
                        "cd /root/thrum_h3 && "
                        "(test -d env || python3 -m venv --system-site-packages env) && "
                        "setsid -f env/bin/python -u bootstrap_h3.py </dev/null >setup.log 2>&1"
                    ],
                    check=True,
                    timeout=45,
                )
            elif "BOOT_RUNNING" in already:
                BOOTSTRAP_STATE.update(
                    phase="downloading",
                    message="Re-attached to active MiniMax H3 setup on GPU…",
                )

            # 4. Poll setup.log until H3_COMFY_READY appears (up to 18 min for cold download)
            for _ in range(220):
                tail = sp.run(
                    ssh_cmd + ["tail -c 2500 /root/thrum_h3/setup.log 2>/dev/null || true"],
                    capture_output=True,
                    text=True,
                ).stdout
                BOOTSTRAP_STATE.update(logs=tail[-1800:])
                if "H3_COMFY_READY" in tail:
                    break
                if "Traceback (most recent call last):" in tail or "Checksum mismatch" in tail:
                    raise RuntimeError("Remote MiniMax H3 setup failed — open Pod & Render Activity Log or Pod Logs for details.")
                verified_cnt = tail.count("[verified]")
                if "[comfyui] Starting loopback" in tail:
                    BOOTSTRAP_STATE.update(phase="starting_comfy", message="Starting MiniMax H3 inference engine (~15s)…")
                elif "[weights]" in tail:
                    BOOTSTRAP_STATE.update(phase="starting_comfy", message="All 3 model weights verified! Starting MiniMax H3 engine…")
                elif "[stage-nvme]" in tail or "[global-volume]" in tail or verified_cnt > 0:
                    BOOTSTRAP_STATE.update(
                        phase="downloading",
                        message=f"Staging & verifying MiniMax H3 weights onto fast GPU NVMe ({verified_cnt}/3 verified · ~2–3 min)…",
                    )
                elif "[deps]" in tail:
                    BOOTSTRAP_STATE.update(phase="downloading", message="Installing Python dependencies on GPU…")
                time.sleep(5)
            else:
                raise RuntimeError("Timed out waiting for MiniMax H3 setup on pod.")

            # 5. Open SSH tunnel and verify MiniMaxH3ImageConditioning responds locally!
            BOOTSTRAP_STATE.update(phase="connecting_tunnel", message="Connecting local studio link to GPU…")
            tinfo = TUNNEL_MANAGER.connect(pod_id)
            ep = tinfo["endpoint_url"]
            health = check_comfy_h3_health(ep)
            if not health.get("has_h3_node"):
                raise RuntimeError(f"The image engine at {ep} does not answer as it should: {health}")

            if on_ready_callback:
                on_ready_callback(ep)

            BOOTSTRAP_STATE.update(
                active=False,
                phase="ready",
                message=f"MiniMax H3 is live & wired to {ep}!",
                endpoint_url=ep,
            )
        except Exception as exc:
            BOOTSTRAP_STATE.update(
                active=False,
                phase="error",
                message=str(exc),
            )

    threading.Thread(target=_worker, daemon=True, name=f"h3-boot-{pod_id}").start()
    return BOOTSTRAP_STATE.snapshot()


def fetch_pod_logs(pod_id: str) -> dict[str, Any]:
    pod_data = _rp_request("GET", f"pods/{pod_id}")
    if not pod_data:
        raise RuntimeError(f"Pod {pod_id} not found")
    ssh_cmd, _, _ = _ssh_args_for_pod(pod_data)
    out = sp.run(
        ssh_cmd
        + [
            "echo '=== GPU ===' && nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || true; "
            "echo '=== setup.log ===' && tail -n 25 /root/thrum_h3/setup.log 2>/dev/null || true; "
            "echo '=== comfy.log ===' && tail -n 25 /root/thrum_h3/comfy.log 2>/dev/null || true"
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    return {"pod_id": pod_id, "logs": out.stdout or out.stderr}


def h3_model_lock_summary() -> dict[str, Any]:
    if not H3_LOCK_PATH.is_file():
        return {"present": False, "files": {}}
    data = json.loads(H3_LOCK_PATH.read_text(encoding="utf-8"))
    return {
        "present": True,
        "repo": data.get("repo"),
        "revision": data.get("revision"),
        "files": {Path(k).parent.name: Path(k).name for k in data.get("files", {})},
    }


def offline(endpoint: str = "") -> bool:
    """Whether nothing may leave this Mac. The made-up card of a trial (trial.py) is on this Mac, so that one may be asked."""
    return os.getenv("THRUM_OFFLINE") == "1" and not (endpoint and endpoint.rstrip("/") == os.getenv("THRUM_TRIAL_CARD"))


def get_h3_gpu_telemetry(endpoint_url: str) -> dict[str, Any]:
    """Read live GPU VRAM, host RAM, and queue depth from the MiniMax H3 inference engine."""
    url = (endpoint_url or "").strip().rstrip("/")
    if not url or offline(url):
        return {"reachable": False, "vram_pressure": "unknown", "queue_running": 0, "queue_pending": 0}
    try:
        sr = requests.get(f"{url}/system_stats", timeout=(3, 5))
        if not sr.ok:
            return {
                "reachable": False,
                "endpoint": url,
                "vram_pressure": "unknown",
                "error": f"Engine returned HTTP {sr.status_code}",
            }
        stats = sr.json()
        devs = stats.get("devices") or []
        d0 = devs[0] if devs else {}
        v_tot = int(d0.get("vram_total") or 0)
        v_free = int(d0.get("vram_free") or 0)
        v_used = max(0, v_tot - v_free)
        v_pct = round((v_used / v_tot) * 100.0, 1) if v_tot > 0 else 0.0
        v_free_gb = round(v_free / (1024**3), 2)
        v_tot_gb = round(v_tot / (1024**3), 1)
        v_used_gb = round(v_used / (1024**3), 1)
        if v_tot > 0 and v_free_gb < 1.2:
            pressure = "critical"
        elif v_tot > 0 and v_free_gb < 4.5:
            pressure = "high"
        else:
            pressure = "ok"

        sys_info = stats.get("system") or {}
        ram_tot_gb = round(int(sys_info.get("ram_total") or 0) / (1024**3), 1)
        ram_free_gb = round(int(sys_info.get("ram_free") or 0) / (1024**3), 1)

        q_run, q_pend = 0, 0
        try:
            qr = requests.get(f"{url}/queue", timeout=(2, 4))
            if qr.ok:
                qj = qr.json()
                q_run = len(qj.get("queue_running") or [])
                q_pend = len(qj.get("queue_pending") or [])
        except Exception:
            pass

        gpu_raw = str(d0.get("name") or "GPU")
        gpu_clean = gpu_raw.split(":")[1].strip() if ":" in gpu_raw else gpu_raw
        return {
            "reachable": True,
            "endpoint": url,
            "gpu_name": gpu_clean,
            "vram_total_gb": v_tot_gb,
            "vram_used_gb": v_used_gb,
            "vram_free_gb": v_free_gb,
            "vram_pct": v_pct,
            "vram_pressure": pressure,
            "ram_total_gb": ram_tot_gb,
            "ram_free_gb": ram_free_gb,
            "queue_running": q_run,
            "queue_pending": q_pend,
        }
    except Exception as exc:
        return {
            "reachable": False,
            "endpoint": url,
            "vram_pressure": "unknown",
            "queue_running": 0,
            "queue_pending": 0,
            "error": str(exc)[:180],
        }


def reset_h3_vram(endpoint_url: str, *, interrupt: bool = False) -> dict[str, Any]:
    """Free GPU VRAM cache (and optionally interrupt a wedged render) without stopping the pod."""
    url = (endpoint_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("No MiniMax H3 endpoint URL configured")
    if offline(url):
        return {"ok": True, "offline": True, "telemetry": get_h3_gpu_telemetry(url)}
    if interrupt:
        try:
            requests.post(f"{url}/interrupt", timeout=(5, 10))
        except Exception:
            pass
    fr = requests.post(
        f"{url}/free",
        json={"unload_models": True, "free_memory": True},
        timeout=(5, 20),
    )
    fr.raise_for_status()
    time.sleep(0.5)
    return {"ok": True, "interrupted": interrupt, "telemetry": get_h3_gpu_telemetry(url)}


def check_comfy_h3_health(endpoint_url: str) -> dict[str, Any]:
    url = endpoint_url.strip().rstrip("/")
    if not url:
        return {"reachable": False, "has_h3_node": False, "error": "No ComfyUI endpoint URL set"}
    if os.getenv("THRUM_OFFLINE") == "1":
        return {"reachable": False, "has_h3_node": False, "error": "Offline mode (THRUM_OFFLINE=1)"}
    try:
        r = requests.get(f"{url}/object_info/MiniMaxH3ImageConditioning", timeout=(5, 10))
        if r.ok and "MiniMaxH3ImageConditioning" in r.text:
            return {"reachable": True, "has_h3_node": True, "endpoint": url}
        r2 = requests.get(f"{url}/system_stats", timeout=(5, 10))
        return {
            "reachable": r2.ok,
            "has_h3_node": False,
            "endpoint": url,
            "note": "ComfyUI reachable, but MiniMaxH3ImageConditioning node not detected yet.",
        }
    except Exception as exc:
        return {"reachable": False, "has_h3_node": False, "endpoint": url, "error": str(exc)[:180]}
