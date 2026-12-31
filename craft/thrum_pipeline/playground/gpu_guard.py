"""Shut down rented GPUs that have stopped working, each judged by its own work.

A machine is working while its graphics card, its processor or its network is busy, whoever rented it and whatever it runs.
Jobs of the Playground count as well. Only a machine that has been seen doing nothing for the whole idle time is shut down.
Time in which a machine could not be asked is not idle time: such a machine is left alone and reported, and still ends at its
own stop time at RunPod.

The settings are in `workspace/playground/_gpu_guard.json` and take effect as soon as the file changes:

    idle_timeout_min   minutes without work before a machine is shut down; 0 turns this off
    idle_action        "terminate" deletes it; "stop" pauses it and keeps its disk, which goes on costing a little
    hard_cutoff_min    the stop time a machine launched by the Playground is given at RunPod
    pods               another idle time for some machines, by name or id: {"thrum-motion-*": 45, "my-training": 0}; 0 is never
    busy               the least that counts as work: {"gpu_pct": 5, "cpu_cores": 0.25, "net_mb_per_min": 20}
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Callable, Iterable

from ..receipts import atomic_write_json

EVERY_S = 60  # between two looks at the machines
DEFAULTS: dict[str, Any] = {
    "idle_timeout_min": 15,
    "idle_action": "terminate",
    "hard_cutoff_min": 120,
    "pods": {},
    "busy": {"gpu_pct": 5.0, "cpu_cores": 0.25, "net_mb_per_min": 20.0},
}


def _minutes(value: Any) -> int:
    """An idle time: 0 for never, else 3 minutes to 6 hours."""
    v = int(float(value or 0))
    return 0 if v <= 0 else max(3, min(360, v))


def checked(raw: dict[str, Any], base: dict[str, Any] = DEFAULTS) -> dict[str, Any]:
    """`base` with whatever in `raw` makes sense."""
    out = {**base, "pods": dict(base["pods"]), "busy": dict(base["busy"])}
    if "idle_timeout_min" in raw:
        out["idle_timeout_min"] = _minutes(raw["idle_timeout_min"])
    if raw.get("idle_action") in ("terminate", "stop"):
        out["idle_action"] = raw["idle_action"]
    if raw.get("hard_cutoff_min") is not None:
        out["hard_cutoff_min"] = max(15, min(360, int(raw["hard_cutoff_min"])))
    if isinstance(raw.get("pods"), dict):
        out["pods"] = {str(k): _minutes(v) for k, v in raw["pods"].items() if v is not None and str(k).strip()}
    if isinstance(raw.get("busy"), dict):
        out["busy"] |= {k: max(0.0, float(v)) for k, v in raw["busy"].items() if k in out["busy"] and v is not None}
    return out


class GpuGuard:
    """Looks at every running machine once a minute and ends those that have been idle for too long."""

    def __init__(
        self,
        config_path: Path,
        *,
        machines: Callable[[], list[dict[str, Any]]],
        probe: Callable[[dict[str, Any]], dict[str, float] | None],
        end: Callable[[str, str], Any],
        note: Callable[[str, str, str], None],
        in_use: Callable[[], Iterable[str]] = tuple,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.path, self.machines, self.probe, self.end, self.note, self.in_use, self.clock = config_path, machines, probe, end, note, in_use, clock
        self.lock = threading.RLock()
        self.seen: dict[str, dict[str, Any]] = {}
        self._config, self._stamp = checked({}), None

    # ---------- settings ----------
    @property
    def config(self) -> dict[str, Any]:
        """The settings as the file has them now. A file that can't be read changes nothing."""
        with self.lock:
            try:
                stamp = self.path.stat().st_mtime_ns
                if stamp != self._stamp:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    self._config, self._stamp = checked(raw if isinstance(raw, dict) else {}), stamp
            except FileNotFoundError:
                self._config, self._stamp = checked({}), None
            except (OSError, ValueError, TypeError):
                pass
            return self._config

    def update(self, patch: dict[str, Any]) -> None:
        """Change some settings. In `pods`, a limit of null forgets that machine's own."""
        with self.lock:
            now = self.config
            patch = dict(patch)
            if isinstance(patch.get("pods"), dict):
                patch["pods"] = {k: v for k, v in {**now["pods"], **patch["pods"]}.items() if v is not None}
            self._config = checked(patch, now)
            atomic_write_json(self.path, self._config)
            self._stamp = self.path.stat().st_mtime_ns

    def limit(self, pod: dict[str, Any]) -> int:
        """This machine's idle time in minutes: its own by id, by name, by the longest pattern that fits, or everybody's."""
        cfg, name = self.config, str(pod.get("name") or "")
        if cfg["idle_timeout_min"] <= 0:
            return 0
        for key in (pod["id"], name):
            if key in cfg["pods"]:
                return cfg["pods"][key]
        fits = [k for k in cfg["pods"] if fnmatchcase(name, k)]
        return cfg["pods"][max(fits, key=len)] if fits else cfg["idle_timeout_min"]

    # ---------- watching ----------
    def touch(self, pod_id: str) -> None:
        """Somebody says this machine is in use."""
        with self.lock:
            if pod_id in self.seen:
                self.seen[pod_id]["idle_s"] = 0.0

    def check(self) -> list[str]:
        """One look at all machines. Returns the ids of those it ended."""
        running = [p for p in self.machines() if p.get("status") == "RUNNING"]
        with self.lock:
            self.seen = {p["id"]: self.seen.get(p["id"], {"idle_s": 0.0, "reading": None, "state": "new", "warned": False}) for p in running}
        if not running or self.config["idle_timeout_min"] <= 0:
            return []
        with ThreadPoolExecutor(min(8, len(running))) as pool:
            readings = list(pool.map(self._ask, running))
        used, ended = set(self.in_use()), []
        for pod, reading in zip(running, readings):
            with self.lock:
                rec = self.seen.get(pod["id"])
                if rec is None:
                    continue
                rec["name"] = str(pod.get("name") or "")
                self._judge(rec, reading, pod["id"] in used)
                limit, idle_s = self.limit(pod), rec["idle_s"]
            if rec["state"] == "unknown" and not pod.get("stop_at") and not rec["warned"]:
                rec["warned"] = True
                self.note("warn", f"{pod.get('gpu', 'GPU')} ({pod.get('name')}) can't be checked for work and has no stop time. It is left running.", "idle_unknown")
            if limit <= 0 or rec["state"] != "idle" or idle_s < limit * 60:
                continue
            action = self.config["idle_action"]
            try:
                self.end(pod["id"], action)
            except Exception as exc:
                self.note("error", f"Idle auto-shutoff failed for {pod['id']}: {exc}", "idle_shutoff_failed")
                continue
            ended.append(pod["id"])
            self.note("warn", f"{'Paused' if action == 'stop' else 'Shut down'} {pod.get('gpu', 'GPU')} ({pod.get('name')}): it had done nothing for {idle_s / 60:.0f} minutes.", "idle_auto_shutoff")
        return ended

    def _ask(self, pod: dict[str, Any]) -> dict[str, float] | None:
        try:
            got = self.probe(pod)
        except Exception:
            got = None
        return None if got is None else {**got, "at": self.clock()}

    def _judge(self, rec: dict[str, Any], reading: dict[str, float] | None, used: bool) -> None:
        before, least = rec["reading"], self.config["busy"]
        if used:
            rec.update(idle_s=0.0, state="working", reading=reading or before)
            return
        if reading is None:
            rec["state"], rec["reading"] = "unknown", None
            return
        rec["reading"] = reading
        gap = reading["at"] - before["at"] if before else 0.0
        work = {"gpu_pct": reading["gpu_pct"]}
        # After a long gap, such as this computer having slept, nobody knows what the machine did meanwhile.
        if 0 < gap <= 4 * EVERY_S:
            work["cpu_cores"] = (reading["cpu_s"] - before["cpu_s"]) / gap
            work["net_mb_per_min"] = (reading["net_mb"] - before["net_mb"]) / gap * 60
        rec["work"] = {k: round(max(0.0, v), 2) for k, v in work.items()}
        if any(v >= least[k] for k, v in work.items()):
            rec.update(idle_s=0.0, state="working")
        elif len(work) > 1:
            rec.update(idle_s=rec["idle_s"] + gap, state="idle")
        elif rec["state"] == "working":
            rec["state"] = "unknown"

    def run(self, ready: Callable[[], bool]) -> None:
        """Look once a minute, for as long as the program runs."""
        while True:
            time.sleep(EVERY_S)
            try:
                if ready():
                    self.check()
            except Exception as exc:
                self.note("error", f"Could not check the GPUs for work: {exc}", "idle_check_failed")

    # ---------- for the page ----------
    def snapshot(self, pod_id: str | None = None) -> dict[str, Any]:
        """The settings, every machine's state, and the countdown of `pod_id`, or else of whichever would go first."""
        cfg = self.config
        with self.lock:
            pods = {}
            for key, rec in self.seen.items():
                limit = self.limit({"id": key, "name": rec.get("name", "")})
                left = max(0.0, limit * 60 - rec["idle_s"]) if limit > 0 else None
                pods[key] = {"state": rec["state"], "idle_min": round(rec["idle_s"] / 60, 1), "limit_min": limit, "remaining_min": None if left is None else round(left / 60, 1), "work": rec.get("work")}
        waiting = [p for p in pods.values() if p["remaining_min"] is not None]
        one = pods.get(pod_id) if pod_id else min(waiting, key=lambda p: p["remaining_min"], default=None)
        left = one["remaining_min"] if one else (float(cfg["idle_timeout_min"]) if cfg["idle_timeout_min"] > 0 else None)
        return {
            **cfg,
            "idle_seconds": int((one["idle_min"] if one else 0) * 60),
            "idle_remaining_s": None if left is None else int(left * 60),
            "idle_remaining_min": left,
            "busy": bool(one and one["state"] == "working"),
            "machines": pods,
        }
