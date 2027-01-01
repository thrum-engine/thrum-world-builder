"""Rented GPUs end when their work is done, each judged by its own work.

A machine this studio starts carries its own watchdog (watchdog.py): it ends the machine after the idle time, and at the latest at the set end, whether or not
this computer is awake. Here the studio looks at every machine once a minute, tells its watchdog what was set and whether there is more work for it, puts a
watchdog on a machine of its own that lost it, and ends a machine itself only where the watchdog should have done so and did not.

A machine somebody else rented has no watchdog unless the owner of the studio puts one there. It is judged from here, as long as this computer is awake: it is
working while its graphics card, its processor or its network is busy. Time in which it could not be asked is not idle time: such a machine is left alone and
reported, and still ends at its stop time at RunPod.

The settings are in `workspace/playground/_gpu_guard.json` and take effect as soon as the file changes:

    idle_timeout_min   minutes without work before a machine is shut down; 0 turns this off
    idle_action        "terminate" deletes it; "stop" pauses it and keeps its disk, which goes on costing a little
    hard_cutoff_min    the latest end of a machine the Playground starts, in minutes from then, whatever it is doing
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
LONGEST = 3 * 24 * 60  # minutes: no machine gets a later end
ALONE = 6 * 60  # and none without a watchdog of its own a later one than this
OVERDUE_S = 240  # a watchdog has this long to end its machine before the studio does it
AGAIN_S = 300  # after a watchdog could not be put on a machine
MORE_WORK_S = 300  # how long a watchdog believes the studio that there is more work, in case the studio goes silent
DEFAULTS: dict[str, Any] = {
    "idle_timeout_min": 15,
    "idle_action": "terminate",
    "hard_cutoff_min": 720,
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
        out["hard_cutoff_min"] = max(15, min(LONGEST, int(raw["hard_cutoff_min"])))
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
        probe: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any] | None],
        end: Callable[[str, str], Any],
        note: Callable[[str, str, str], None],
        in_use: Callable[[], Iterable[str]] = tuple,
        clock: Callable[[], float] = time.time,
        put: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None,
        net: Callable[[dict[str, Any], float], Any] | None = None,
    ) -> None:
        """`probe(machine, wishes)` asks a machine and tells its watchdog the wishes, `put` places a watchdog on one, `net` moves RunPod's own stop time behind its end."""
        self.path, self.machines, self.probe, self.end, self.note, self.in_use, self.clock = config_path, machines, probe, end, note, in_use, clock
        self.put, self.net = put, net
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
                self.seen[pod_id].update(idle_s=0.0, touched=self.clock())

    def wishes(self, pod: dict[str, Any], used: bool = False) -> dict[str, Any]:
        """What the watchdog of this machine should go by."""
        cfg, more = self.config, self.clock() + MORE_WORK_S if used else 0
        touched = (self.seen.get(pod["id"]) or {}).get("touched", 0)
        return {"limit_min": self.limit(pod), "action": cfg["idle_action"], "busy": cfg["busy"], "used_until": max(more, touched + 2 * EVERY_S if touched else 0)}

    def check(self) -> list[str]:
        """One look at all machines. Returns the ids of those it ended."""
        running = [p for p in self.machines() if p.get("status") == "RUNNING"]
        with self.lock:
            gone = [v for k, v in self.seen.items() if k not in {p["id"] for p in running}]
            self.seen = {p["id"]: self.seen.get(p["id"], {"idle_s": 0.0, "reading": None, "state": "new", "warned": False}) for p in running}
        for rec in gone:
            self._say_goodbye(rec)
        if not running:
            return []
        used, ended = set(self.in_use()), []
        with ThreadPoolExecutor(min(8, len(running))) as pool:
            readings = list(pool.map(lambda p: self._ask(p, self.wishes(p, p["id"] in used)), running))
        for pod, reading in zip(running, readings):
            own = (reading or {}).get("own")
            with self.lock:
                rec = self.seen.get(pod["id"])
                if rec is None:
                    continue
                rec["name"], rec["gpu"], rec["limit"] = str(pod.get("name") or ""), pod.get("gpu", "GPU"), self.limit(pod)
                self._judge(rec, None if own else reading, pod["id"] in used, own, reading is not None)
                limit, idle_s = self.limit(pod), rec["idle_s"]
            if rec.get("own"):
                if reading is not None and self._overdue(pod, rec["own"], limit):
                    ended.append(pod["id"])
                continue
            if self.put and reading is not None and pod.get("ours") and self.clock() - rec.get("put", 0) >= AGAIN_S:
                self.protect(pod)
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

    def _say_goodbye(self, rec: dict[str, Any]) -> None:
        """A machine that ended itself is gone from the page from one moment to the next: say that it was no fault, and why."""
        own, near = rec.get("own") or {}, 3 * EVERY_S
        if not own.get("can_end"):
            return
        why = ""
        if own.get("end_at") and self.clock() >= own["end_at"] - near:
            why = "its latest end had come"
        elif rec["state"] == "idle" and 0 < rec.get("limit", 0) * 60 <= rec["idle_s"] + near:
            why = f"it had had no work for {rec['limit']} minutes"
        if why:
            self.note("info", f"{rec.get('gpu', 'GPU')} ({rec.get('name')}) has switched itself off: {why}.", "ended_itself")

    def protect(self, pod: dict[str, Any], minutes: float | None = None) -> dict[str, Any] | None:
        """See that this machine has a watchdog at work: the one it was started with, or one put there now. `minutes` from now is its latest end, if that is to be
        another than it knows. RunPod's own stop time goes behind it. Gives the watchdog's state, or nothing when it did not work out."""
        with self.lock:
            rec = self.seen.setdefault(pod["id"], {"idle_s": 0.0, "reading": None, "state": "new", "warned": False})
            rec["put"], rec["name"], first = self.clock(), str(pod.get("name") or ""), not rec.get("put")
        wishes = self.wishes(pod, pod["id"] in set(self.in_use()))
        if minutes:
            wishes["end_at"] = self.clock() + 60 * min(LONGEST, max(15, minutes))
        try:
            own = (self._ask(pod, wishes) or {}).get("own") or self.put(pod, wishes)
            if not own or not own.get("can_end"):
                raise RuntimeError((own or {}).get("said") or "it does not answer")
        except Exception as exc:
            if first:
                self.note("warn", f"{pod.get('gpu', 'GPU')} ({pod.get('name')}) could not be given its own watchdog, so it is only watched from this computer: {str(exc)[:200]}", "watchdog_failed")
            return None
        own = {**own, "end_at": wishes.get("end_at") or own.get("end_at") or 0}
        with self.lock:
            self._judge(rec, None, False, own)
        self._behind(pod, own)
        if first:
            self.note("info", f"{pod.get('gpu', 'GPU')} ({pod.get('name')}) ends itself when its work is done.", "watchdog_on")
        return own

    def move_end(self, pod: dict[str, Any], minutes: float) -> float:
        """A new latest end for this machine, `minutes` from now. Returns when that is."""
        with self.lock:
            own = (self.seen.get(pod["id"]) or {}).get("own")
        if (own or pod.get("ours")) and (got := self.protect(pod, minutes)):
            return got["end_at"]
        if own:
            raise RuntimeError("The machine does not answer at the moment. Try again in a minute.")
        at = self.clock() + 60 * min(ALONE, max(15, minutes))
        self.net(pod, at)
        return at

    def _behind(self, pod: dict[str, Any], own: dict[str, Any]) -> None:
        """RunPod's own stop time lies ten minutes after the latest end the machine knows itself, in case the machine hangs."""
        if not (self.net and own.get("end_at") and own.get("can_end")):
            return
        try:
            self.net(pod, own["end_at"] + 600)
        except Exception as exc:
            self.note("warn", f"RunPod's stop time of {pod.get('name')} could not be moved: {str(exc)[:200]}", "stop_time_failed")

    def _overdue(self, pod: dict[str, Any], own: dict[str, Any], limit: int) -> bool:
        """A watchdog that should have ended its machine and could not: then the studio does it."""
        self._behind(pod, own)
        grace = OVERDUE_S if own.get("can_end") else 0
        late = limit > 0 and own["idle_s"] >= limit * 60 + grace or own.get("end_at") and self.clock() >= own["end_at"] + grace
        if not late:
            return False
        try:
            self.end(pod["id"], self.config["idle_action"])
        except Exception as exc:
            self.note("error", f"Idle auto-shutoff failed for {pod['id']}: {exc}", "idle_shutoff_failed")
            return False
        self.note("warn", f"Shut down {pod.get('gpu', 'GPU')} ({pod.get('name')}) from here: it was due to end itself and did not ({own.get('said') or 'no reason given'}).", "idle_auto_shutoff")
        return True

    def _ask(self, pod: dict[str, Any], wishes: dict[str, Any]) -> dict[str, Any] | None:
        try:
            got = self.probe(pod, wishes)
        except Exception:
            got = None
        return None if got is None else {**got, "at": self.clock()}

    def _judge(self, rec: dict[str, Any], reading: dict[str, float] | None, used: bool, own: dict[str, Any] | None = None, answered: bool = False) -> None:
        if own:
            rec.update(own=own, own_at=self.clock(), idle_s=own["idle_s"], state=own["state"], work=own.get("work"), reading=None)
            return
        if answered or self.clock() - rec.get("own_at", 0) > OVERDUE_S:  # a machine that did not answer once still has its watchdog
            rec["own"] = None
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
        """Look once a minute, for as long as the program runs, and for the first time right after it has started: the page shows nothing about a machine before that."""
        pause = 3.0
        while True:
            time.sleep(pause)
            pause = EVERY_S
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
                own = rec.get("own")
                by = "itself" if own and own.get("can_end") else "studio" if limit > 0 and rec["state"] != "unknown" else "nobody"
                pods[key] = {"state": rec["state"], "idle_min": round(rec["idle_s"] / 60, 1), "limit_min": limit, "remaining_min": None if left is None else round(left / 60, 1), "work": rec.get("work"),
                             "ends_by": by, "end_at": (own or {}).get("end_at") or None, "said": (own or {}).get("said") or ""}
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
