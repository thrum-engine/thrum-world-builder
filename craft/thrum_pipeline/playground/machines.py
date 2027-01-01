"""Rented machines, several at a time: which one this studio draws on, who else draws where, and what each type of card is good for.

Every machine has a connection (an SSH tunnel) of its own, on a port of its own. So one studio can draw on one machine while another studio, or an agent, draws on a second one.
`workspace/playground/_machines.json` is shared by everybody on this Mac: the connections, who draws where, and how long pictures took on which card.
"""

from __future__ import annotations

import fcntl
import json
import os
import socket
import subprocess as sp
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from typing import Any

from ..contract import ROOT

BOOK = ROOT / "workspace" / "playground" / "_machines.json"
OLD = ROOT / "workspace" / "playground" / "_tunnel.json"  # until 31 December 2026 there was one connection for everybody, at port 18188
PORTS = range(18190, 18290)
KEEP = 9  # so many of the last times are kept for a card and a kind of picture


def studio() -> str:
    """A studio is known by the port it is opened at."""
    return os.getenv("THRUM_STUDIO_PORT", "5210")


def read(path: Path | None = None) -> dict[str, Any]:
    try:
        got = json.loads((path or BOOK).read_text())
    except (OSError, ValueError):
        got = {}
    return {k: got.get(k) or {} for k in ("tunnels", "studios", "users", "times")}


@contextmanager
def changed(path: Path | None = None):
    """The book, to be changed: nobody else writes meanwhile."""
    path = path or BOOK
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        got = read(path)
        yield got
        new = path.with_suffix(".new")
        new.write_text(json.dumps(got, indent=1))
        new.replace(path)


def listens(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def alive(tunnel: dict[str, Any] | None) -> bool:
    try:
        os.kill(int((tunnel or {})["pid"]), 0)
        return listens(int(tunnel["port"]))
    except (OSError, KeyError, TypeError, ValueError):
        return False


class Tunnels:
    """`ssh_for(machine)` gives the ssh command to it, with the host as the last word."""

    def __init__(self, ssh_for: Callable[[str], list[str]], book: Path | None = None) -> None:
        self.ssh_for, self.book, self.error = ssh_for, book, None

    def open(self, pod_id: str) -> int:
        """The local port of a machine's image engine. Opens the connection if nobody has."""
        if self.book is None and os.getenv("THRUM_OFFLINE") == "1":
            raise RuntimeError("Offline mode: no machine is contacted")
        kept = read(self.book)["tunnels"].get(pod_id)
        if alive(kept):
            return int(kept["port"])
        command = self.ssh_for(pod_id)
        with changed(self.book) as b:
            kept = b["tunnels"].get(pod_id)
            if alive(kept):
                return int(kept["port"])
            taken = {int(t["port"]) for t in b["tunnels"].values() if alive(t)}
            port = next(p for p in (*([int(kept["port"])] if kept else []), *PORTS) if p not in taken and not listens(p))  # the same as before a break, if it is free: a picture may still be waited for there
            said = (self.book or BOOK).parent / "_runpod" / f"tunnel_{pod_id}.log"
            said.parent.mkdir(exist_ok=True)
            with open(said, "w") as log:  # not a pipe: the connection outlives the program that opened it, which a hot reload ends
                proc = sp.Popen([*command[:-1], "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3", "-L", f"127.0.0.1:{port}:127.0.0.1:8188", command[-1]],
                                stdin=sp.DEVNULL, stdout=log, stderr=log, start_new_session=True)
            for _ in range(75):
                if proc.poll() is not None or listens(port):
                    break
                time.sleep(0.2)
            if proc.poll() is not None or not listens(port):
                proc.kill()
                self.error = said.read_text(errors="ignore").strip()[-300:] or "no answer"
                raise RuntimeError(f"No connection to the machine: {self.error}")
            b["tunnels"] = {k: t for k, t in b["tunnels"].items() if alive(t)} | {pod_id: {"port": port, "pid": proc.pid}}
            self.error = None
            return port

    def connect(self, pod_id: str) -> dict[str, Any]:
        """From now on this studio draws on that machine. Whoever draws on another one is not touched."""
        self.open(pod_id)
        with changed(self.book) as b:
            b["studios"][studio()] = pod_id
        return self.status()

    def mend(self) -> bool:
        """Opens the connection to this studio's machine again if it broke, for example while the Mac slept."""
        pod_id, tunnel = self._mine()
        if not pod_id or alive(tunnel):
            return False
        self.connect(pod_id)
        return True

    def disconnect(self) -> dict[str, Any]:
        with changed(self.book) as b:
            b["studios"][studio()] = ""
        return self.status()

    def close(self, pod_id: str) -> None:
        """The machine is given back."""
        with changed(self.book) as b:
            gone = b["tunnels"].pop(pod_id, None)
            b["studios"] = {s: ("" if p == pod_id else p) for s, p in b["studios"].items()}
            b["users"].pop(pod_id, None)
        if alive(gone):
            os.kill(int(gone["pid"]), 15)

    def _mine(self) -> tuple[str, dict[str, Any] | None]:
        if self.book is None and os.getenv("THRUM_OFFLINE") == "1":
            return "", None
        b = read(self.book)
        if studio() in b["studios"]:
            pod_id = b["studios"][studio()]
            return pod_id, b["tunnels"].get(pod_id)
        if self.book is None and studio() == "5210":
            try:
                old = json.loads(OLD.read_text())
                return str(old["pod_id"]), old
            except (OSError, ValueError, KeyError):
                pass
        return "", None

    def pod(self) -> str:
        """The machine this studio draws on, if the connection to it stands."""
        pod_id, tunnel = self._mine()
        return pod_id if pod_id and alive(tunnel) else ""

    @property
    def endpoint_url(self) -> str:
        pod_id, tunnel = self._mine()
        return f"http://127.0.0.1:{tunnel['port']}" if pod_id and alive(tunnel) else ""

    def status(self) -> dict[str, Any]:
        pod_id, tunnel = self._mine()
        on = bool(pod_id) and alive(tunnel)
        return {"connected": on, "pod_id": pod_id if on else None, "local_port": tunnel["port"] if on else None, "endpoint_url": f"http://127.0.0.1:{tunnel['port']}" if on else None, "error": self.error}


def use(pod_id: str, who: str, what: str, minutes: int, book: Path | None = None) -> None:
    """An agent says that it draws on a machine, so that the panel can show it."""
    with changed(book) as b:
        b["users"][pod_id] = {"who": who, "what": what, "until": time.time() + 60 * minutes}


def users(pod_id: str, book: Path | None = None) -> list[str]:
    """Who draws on a machine, besides this studio."""
    b = read(book)
    out = [f"the studio at port {s}" for s, p in b["studios"].items() if p == pod_id and s != studio() and listens(int(s))]
    said = b["users"].get(pod_id)
    return ([f"{said['who']}: {said['what']}"] if said and said["until"] > time.time() else []) + out


# ---------- What a type of card is good for ----------

# Measured baselines (seconds) on 31 December 2026:
# - `draft`: 6 MP casting sheet when rolling another seed of the *unchanged* prompt (no Qwen3-VL re-encode / no swap)
# - `grey`:  6 MP reference/edit pass (or changed-prompt draft) which runs Qwen3-VL (25.9 GB) + H3 DiT (20.0 GB)
#            -> forces two 20-26 GB PCIe RAM<->VRAM swaps on 32-48 GB cards, vs. ZERO swap on 80 GB+ cards!
# - `master`: 61 MP words-only sheet
MEASURED = {
    "NVIDIA A40": {"draft": 20, "master": 270, "grey": 52},
    "NVIDIA L40S": {"draft": 8, "master": 130, "grey": 38},
    "NVIDIA GeForce RTX 5090": {"draft": 6, "master": 165, "grey": 24},  # 32 GB GDDR7: fast 6 MP compute, but swaps 46 GB via RAM on every prompt/ref & streams DynamicVRAM at 61 MP
}
# Relative compute ratio vs. a measured reference card, grounded in dense INT8/BF16 Tensor TOPS & memory bandwidth.
# Crucial: NVIDIA L40 (181 dense BF16 TFLOPS / 362 INT8 TOPS, 300W viz SKU) has HALF the dense tensor speed of L40S!
LIKE = {
    "NVIDIA RTX A6000": ("NVIDIA A40", 1.0),
    "NVIDIA L40": ("NVIDIA L40S", 2.10),  # >2x slower than L40S due to halved dense Tensor Cores
    "NVIDIA RTX 6000 Ada Generation": ("NVIDIA L40S", 1.0),  # 364 dense BF16 TFLOPS, 960 GB/s
    "NVIDIA RTX PRO 5000 Blackwell": ("NVIDIA L40S", 1.12),  # 48 GB GDDR7 1.34 TB/s, 300W
    "NVIDIA A100 80GB PCIe": ("NVIDIA A40", 0.63),  # measured on character sheets; 80 GB holds both models
    "NVIDIA A100-SXM4-80GB": ("NVIDIA A40", 0.63),
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": ("NVIDIA L40S", 0.54),  # ~70s; 96 GB GDDR7 1.6 TB/s, ~1000 BF16 TFLOPS
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": ("NVIDIA L40S", 0.52),  # ~68s; 96 GB GDDR7 1.8 TB/s
    "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition": ("NVIDIA L40S", 0.62),
    "NVIDIA H100 PCIe": ("NVIDIA L40S", 0.62),  # ~81s; 80 GB HBM3 2.0 TB/s
    "NVIDIA H100 NVL": ("NVIDIA L40S", 0.48),  # ~62s; 94 GB HBM3 3.9 TB/s
    "NVIDIA H100 80GB HBM3": ("NVIDIA L40S", 0.46),  # ~60s; 80 GB HBM3 3.35 TB/s
    "NVIDIA H200 NVL": ("NVIDIA L40S", 0.45),  # ~58s; 143 GB HBM3e
    "NVIDIA H200": ("NVIDIA L40S", 0.44),  # ~57s; 141 GB HBM3e 4.8 TB/s
    "NVIDIA B200": ("NVIDIA L40S", 0.34),  # ~44s; 180 GB HBM3e 8.0 TB/s
    "NVIDIA B300 SXM6 AC": ("NVIDIA L40S", 0.32),
}
# Extra PCIe RAM<->VRAM swap penalty (seconds) paid whenever prompt text changes on < 80 GB cards
# (80 GB+ cards keep both 25.9 GB Qwen3-VL and 20.0 GB H3 DiT resident in VRAM simultaneously -> 0s swap!).
PROMPT_SWAP_PENALTY_S = {
    32: 17.0,  # 32 GB (RTX 5090): must swap 25.9 GB Qwen3-VL <-> 20.0 GB H3 DiT through pinned host RAM on every prompt edit
    48: 16.0,  # 48 GB (L40S, A40, etc.): 25.9 + 20.0 = 45.9 GB + activations > 48 GB -> swaps on prompt/ref changes
    80: 0.0,   # 80 GB+ (PRO 6000 96 GB, A100, H100, H200, B200): zero model swap!
}
STOCK = {"High": "plenty", "Medium": "some", "Low": "few"}
MOST = 10.0  # dollars an hour; show up to B200/B300 as explicit-confirm emergency stock when cheaper tiers sell out
ALLOW_32GB = frozenset({"NVIDIA GeForce RTX 5090"})


def fits_h3_workflow(gpu_id: str, memory_gb: int) -> bool:
    """True when a card can run 48–61 MP MiniMax H3 Image + Qwen3-VL-32B without PCIe layer-streaming stalls."""
    if " MIG " in gpu_id:
        return False
    return memory_gb >= 48 or gpu_id in ALLOW_32GB


def vram_fit_profile(memory_gb: int) -> tuple[str, float, float]:
    """(Human workflow note, 7-sheet swap multiplier vs 48 GB A40, per-prompt-edit swap penalty seconds)."""
    if memory_gb >= 80:
        # 47.0 GB total weights (25.9 GB Qwen3-VL + 20.0 GB H3 DiT + 1.1 GB VAE) stay resident in VRAM together.
        return "Holds both models · 0s swap", 0.78, PROMPT_SWAP_PENALTY_S[80]
    if memory_gb >= 48:
        return "Swaps 46 GB on prompt/ref (+16s)", 1.00, PROMPT_SWAP_PENALTY_S[48]
    return "Tight 32 GB · swaps via RAM (+17s)", 1.25, PROMPT_SWAP_PENALTY_S[32]


def _short_card_name(gpu_id: str) -> str:
    return (
        gpu_id.removeprefix("NVIDIA ")
        .removeprefix("GeForce ")
        .replace(" Blackwell Server Edition", " Blackwell")
        .replace(" Blackwell Workstation Edition", " Blackwell WK")
        .replace(" Blackwell Max-Q Workstation Edition", " Blackwell Max-Q")
        .replace(" 80GB HBM3", " SXM")
        .replace(" Generation", "")
        .replace("-80GB", "")
        .replace(" 80GB", "")
    )


def _unpack_stock(entry: Any, has_stock_map: bool) -> tuple[str, list[str]]:
    """Support both legacy `stock[id] = 'Low'|None` and per-datacenter `{'level': 'Low', 'regions': [...]}`."""
    if isinstance(entry, dict):
        level = entry.get("level") or ""
        raw_regions = entry.get("regions") or []
        regions = [r["id"] if isinstance(r, dict) else str(r) for r in raw_regions if r]
        if not level and regions:
            level = "Low"
        mapped = STOCK.get(level, "none" if has_stock_map else "")
        return mapped, regions
    level = entry or ""
    return STOCK.get(level, "none" if has_stock_map else ""), []


def took(gpu: str, what: str, seconds: float, book: Path | None = None) -> None:
    """A picture was drawn: the next choice of a card can rest on that."""
    if gpu and seconds > 0:
        with changed(book) as b:
            kept = b["times"].setdefault(gpu, {}).setdefault(what, [])
            b["times"][gpu][what] = (kept + [round(seconds, 1)])[-KEEP:]


def _is_no_swap_gpu(gpu: str) -> bool:
    return any(tok in gpu for tok in ("A100", "H100", "H200", "B200", "B300", "PRO 6000 Blackwell"))


def seconds_on(gpu: str, what: str, book: Path | None = None) -> tuple[float | None, str]:
    """How long a picture takes on a card, and whether that is known: "measured", "estimate" or ""."""
    own = read(book)["times"].get(gpu, {}).get(what)
    if own and len(own) >= 3:
        return float(median(own)), "measured"
    if what in MEASURED.get(gpu, {}):
        return float(MEASURED[gpu][what]), "measured"
    if gpu in LIKE:
        same, share = LIKE[gpu]
        # For `grey` (reference pass) on 80 GB+ no-swap cards, do NOT scale L40S/A40's 30s PCIe swap penalty —
        # both models are already in VRAM, so reference passes take ~1.9x pure words-only draft compute!
        if what == "grey" and _is_no_swap_gpu(gpu):
            d_sec, _ = seconds_on(gpu, "draft", book)
            return (round(d_sec * 1.9, 1), "estimate") if d_sec else (None, "")
        found, _ = seconds_on(same, what, book)
        return (round(found * share, 1), "estimate") if found else (None, "")
    return None, ""


def choice(gpus: list[dict[str, Any]], stock: dict[str, Any], book: Path | None = None) -> list[dict[str, Any]]:
    """Workflow-suited cards with real region availability, swap-aware interactive times, and honest guidance."""
    out = []
    has_stock = bool(stock)
    for g in gpus:
        mem = int(g.get("memory_gb") or 0)
        if not fits_h3_workflow(g["id"], mem) or not g.get("price") or g["price"] > MOST:
            continue
        name = _short_card_name(g["id"])
        stock_code, regions = _unpack_stock(stock.get(g["id"]), has_stock)
        vram_note, swap_factor, prompt_swap_s = vram_fit_profile(mem)
        row: dict[str, Any] = {
            "id": g["id"],
            "name": name,
            "memory_gb": mem,
            "vram_note": vram_note,
            "swap_factor": swap_factor,
            "prompt_swap_s": prompt_swap_s,
            "price": g["price"],
            "approval": g["approval"],
            "stock": stock_code,
            "regions": regions,
            "region_count": len(regions),
            "tags": [],
            "warn_tags": [],
        }
        d_raw, d_known = seconds_on(g["id"], "draft", book)
        # `draft` shown in the picker reflects interactive prompt-editing (including RAM<->VRAM swap on <80 GB cards!),
        # while `seed_seconds` records warm same-prompt seed-rolling speed for tooltip transparency.
        d_edit = round(d_raw + prompt_swap_s, 1) if d_raw is not None else None
        row["draft"] = {
            "seconds": d_edit,
            "seed_seconds": d_raw,
            "usd": round(d_edit / 3600 * g["price"], 4) if d_edit else None,
            "known": d_known if prompt_swap_s == 0 else ("measured" if g["id"] in MEASURED else d_known),
        }
        m_sec, m_known = seconds_on(g["id"], "master", book)
        row["master"] = {
            "seconds": m_sec,
            "usd": round(m_sec / 3600 * g["price"], 4) if m_sec else None,
            "known": m_known,
        }
        # Effective 7-sheet workflow cost metric (proportional to master_usd * swap_factor)
        row["_workflow_usd"] = round((row["master"]["usd"] or 99.0) * swap_factor, 4)
        row["_workflow_sec"] = round((m_sec or 9999.0) * swap_factor, 1)

        if mem < 48:
            row["warn_tags"].append("32 GB tight VRAM · swaps every prompt")
        elif g["id"] == "NVIDIA L40":
            row["warn_tags"].append("Half L40S tensor speed")
        elif g["price"] >= 3.50:
            row["warn_tags"].append("High $/h · fast fallback")
        out.append(row)

    # Never award positive recommendation badges to < 48 GB tight-VRAM cards unless nothing >= 48 GB is in stock
    in_stock = [r for r in out if r["stock"] != "none" and r["master"]["usd"] is not None]
    eligible = [r for r in in_stock if r["memory_gb"] >= 48] or in_stock
    if eligible:
        # 1. Recommended for interactive workflow: best blend of zero-swap interactive draft + 7-sheet cost/time
        rec_pool = [r for r in eligible if r["price"] <= 3.25] or eligible
        recommended = min(
            rec_pool,
            key=lambda r: (
                round(r["_workflow_usd"] + (r["_workflow_sec"] / 3600.0) * 0.55 + (r["prompt_swap_s"] / 3600.0) * 1.20, 4),
                r["price"],
            ),
        )
        recommended["tags"].append("Recommended" if recommended["memory_gb"] >= 80 else "Best available")

        # 2. Cheapest per picture / sheet batch (accounting for multi-ref swap overhead!)
        cheapest = min(eligible, key=lambda r: (round(r["_workflow_usd"], 3), r["_workflow_sec"]))
        if "Cheapest per picture" not in cheapest["tags"]:
            cheapest["tags"].append("Cheapest per picture")

        # 3. Lowest hourly burn (for slow prompt writing / idle thinking)
        lowest_hr = min(eligible, key=lambda r: (r["price"], r["_workflow_sec"]))
        if "Lowest price an hour" not in lowest_hr["tags"]:
            lowest_hr["tags"].append("Lowest price an hour")

        # Flag cards that are strictly dominated on real swap-adjusted workflow speed & cost by an in-stock card
        for r in out:
            if r["master"]["usd"] is None or r["master"]["seconds"] is None:
                continue
            dominators = [
                b for b in eligible
                if b["id"] != r["id"]
                and b["_workflow_sec"] <= r["_workflow_sec"] * 0.80
                and b["_workflow_usd"] <= r["_workflow_usd"] * 0.90
                and (b["draft"]["seconds"] or 999) <= (r["draft"]["seconds"] or 999)
            ]
            if dominators:
                best_dom = min(dominators, key=lambda b: (b["_workflow_usd"], b["_workflow_sec"]))
                note = f"Slower & costlier/pic than {best_dom['name']}"
                if note not in r["warn_tags"] and len(r["warn_tags"]) < 2:
                    r["warn_tags"].append(note)

    def _rank_key(r: dict[str, Any]) -> tuple[Any, ...]:
        sold_out = r["stock"] == "none"
        unknown = r["master"]["usd"] is None
        tight_32gb = r["memory_gb"] < 48
        # Rank by real swap-adjusted workflow cost + wait time + interactive prompt-edit responsiveness
        blended = round(
            r["_workflow_usd"]
            + (r["_workflow_sec"] / 3600.0) * 0.50
            + (r["prompt_swap_s"] / 3600.0) * 1.10,
            4,
        )
        return (sold_out, unknown, r["price"] >= 3.50, tight_32gb, blended, r["price"])

    out.sort(key=_rank_key)
    for r in out:
        r.pop("_workflow_usd", None)
        r.pop("_workflow_sec", None)

    return out
