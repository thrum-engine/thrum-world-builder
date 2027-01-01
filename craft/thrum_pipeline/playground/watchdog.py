"""Runs on a rented machine and ends it, whether or not anybody outside is watching: after a while without work, and at the latest at a set time.

It starts together with the machine (`runpod_client.create_h3_pod` hands it over in the start command) and needs nothing but Python. It ends the machine with
`runpodctl` and the key RunPod gives every machine for itself; no key of the account is on the machine. The studio speaks to it through two files beside it:

    wants.json   `limit_min` minutes without work before the end (0 is never), `lease_min` minutes from its start to the latest end or `end_at` if that was
                 moved since, `action` ("terminate" deletes the machine, "stop" only pauses it), `used_until` while the studio has more work for it although the
                 machine itself stands still, and `busy`, the least that counts as work
    state.json   what it saw last, for the page

    watchdog.py                 watch, until the machine ends
    watchdog.py say <base64>    take over new wishes (JSON) and print the state; fails when nobody is watching
"""

from __future__ import annotations

import base64
import fcntl
import json
import os
import subprocess as sp
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(os.environ.get("THRUM_WATCHDOG_AT", "/root/.thrum_watchdog"))
PROC = Path(os.environ.get("THRUM_WATCHDOG_PROC", "/proc"))
LOOK_S = float(os.environ.get("THRUM_WATCHDOG_LOOK_S", 20))  # between two looks at the machine
WANTS = {"limit_min": 15, "lease_min": 0, "end_at": 0, "action": "terminate", "used_until": 0, "busy": {"gpu_pct": 5.0, "cpu_cores": 0.25, "net_mb_per_min": 20.0}}


def own_names() -> dict[str, str]:
    """RunPod's variables, which only the first process of the machine is sure to have, over this process's own."""
    out = dict(os.environ)
    try:
        for line in (PROC / "1" / "environ").read_bytes().split(b"\0"):
            k, _, v = line.decode(errors="replace").partition("=")
            if k.startswith(("RUNPOD_", "THRUM_")):
                out[k] = v
    except OSError:
        pass
    return out


def read(name: str) -> dict:
    try:
        got = json.loads((HERE / name).read_text())
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def write(name: str, what: dict) -> None:
    new = HERE / f"{name}.{os.getpid()}"
    new.write_text(json.dumps(what))
    new.replace(HERE / name)


def wants(env: dict[str, str]) -> dict:
    """What the machine was started with, and what the studio has said since."""
    try:
        first = json.loads(env.get("THRUM_WATCHDOG_WANTS") or "{}")
    except ValueError:
        first = {}
    out = {**WANTS}
    for more in (first, read("wants.json")):
        out.update({k: v for k, v in more.items() if k in WANTS and v is not None})
    out["busy"] = {**WANTS["busy"], **(out["busy"] if isinstance(out["busy"], dict) else {})}
    return out


# ---------- what the machine does ----------


def measured() -> dict:
    """`gpu_pct` now, `cpu_s` and `net_mb` since the machine started. This program's own time is not work."""
    gpu = 0.0
    for k in range(2):
        time.sleep(k)
        try:
            said = sp.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
            gpu = max([gpu, *(float(x) for x in said.split() if x.replace(".", "", 1).isdigit())])
        except (OSError, sp.SubprocessError):
            break
    cpu = 0.0
    for name, unit in (("cpu.stat", 1e-6), ("cpuacct/cpuacct.usage", 1e-9)):
        try:
            words = Path(os.environ.get("THRUM_WATCHDOG_CGROUP", "/sys/fs/cgroup"), name).read_text().split()
            cpu = float(words[words.index("usage_usec") + 1] if name == "cpu.stat" else words[0]) * unit
            break
        except (OSError, ValueError, IndexError):
            continue
    net = 0.0
    try:
        for line in (PROC / "net" / "dev").read_text().splitlines()[2:]:
            card, _, rest = line.partition(":")
            if card.strip() != "lo":
                net += (float(rest.split()[0]) + float(rest.split()[8])) / 1e6
    except (OSError, ValueError, IndexError):
        pass
    return {"gpu_pct": gpu, "cpu_s": max(0.0, cpu - sum(os.times()[:4])), "net_mb": net}


def judged(seen: dict, reading: dict, gap: float, want: dict, now: float) -> dict:
    """`seen` (`idle_s` and the last `reading`) after one more look `gap` seconds later. Any kind of work starts the idle time again."""
    before, work = seen.get("reading"), {"gpu_pct": reading["gpu_pct"]}
    if before and gap > 0:
        work["cpu_cores"] = max(0.0, reading["cpu_s"] - before["cpu_s"]) / gap
        work["net_mb_per_min"] = max(0.0, reading["net_mb"] - before["net_mb"]) / gap * 60
    busy = now < want["used_until"] or any(v >= want["busy"][k] for k, v in work.items())
    idle = 0.0 if busy or not before else seen.get("idle_s", 0.0) + min(gap, 3 * LOOK_S)  # a program that was held up for long did not see what went on
    return {"reading": reading, "work": {k: round(v, 2) for k, v in work.items()}, "idle_s": idle, "state": "working" if busy else "idle"}


def why_end(seen: dict, want: dict, now: float, born: float) -> tuple[str, float]:
    """Why the machine has to end now, or nothing, and the time of its latest end (0: none)."""
    last = float(want["end_at"] or (born + 60 * want["lease_min"] if want["lease_min"] else 0))
    if last and now >= last:
        return "its latest end was reached", last
    if want["limit_min"] and seen["idle_s"] >= 60 * want["limit_min"]:
        return f"it had done nothing for {seen['idle_s'] / 60:.0f} minutes", last
    return "", last


# ---------- the end ----------


def asked(words: list[str], env: dict[str, str]) -> tuple[bool, str]:
    try:
        got = sp.run(["runpodctl", *words], env=env, capture_output=True, text=True, timeout=60)
        return got.returncode == 0, (got.stdout + got.stderr).strip()[-200:]
    except (OSError, sp.SubprocessError) as exc:
        return False, f"{type(exc).__name__}"


def over_http(method: str, env: dict[str, str]) -> tuple[bool, str]:
    """The same without `runpodctl`, for an image that lacks it."""
    ask = urllib.request.Request(f"https://api.runpod.io/v2/pods/{env.get('RUNPOD_POD_ID', '')}", method=method, headers={"Authorization": f"Bearer {env.get('RUNPOD_API_KEY', '')}"})
    try:
        with urllib.request.urlopen(ask, timeout=30) as got:
            return got.status < 300, f"HTTP {got.status}"
    except OSError as exc:
        return False, str(exc)[-200:]


def reaches(env: dict[str, str]) -> tuple[bool, str]:
    """Can this machine speak to RunPod about itself? Without that it cannot end itself either."""
    pod, said = env.get("RUNPOD_POD_ID", ""), "RunPod gave this machine no name or key"
    if not pod or not env.get("RUNPOD_API_KEY"):
        return False, said
    for words in (["pod", "get", pod], ["get", "pod", pod]):  # the newer and the older form
        ok, said = asked(words, env)
        if ok and pod in said:
            return True, ""
    ok, more = over_http("GET", env)
    return ok, "" if ok else f"{said} / {more}"


def ways(action: str, env: dict[str, str]) -> list:
    """How the machine can be ended, the best way first. Where deleting it is refused, stopping it also ends the cost."""
    pod = env.get("RUNPOD_POD_ID", "")
    forms = {"terminate": [["pod", "delete", pod], ["remove", "pod", pod]], "stop": [["pod", "stop", pod], ["stop", "pod", pod]]}
    tell = lambda words: (" ".join(words[:-1]), lambda: asked(words, env))
    web = [("over http", lambda: over_http("DELETE", env))] if action == "terminate" else []
    return [tell(w) for w in forms[action]] + web + ([tell(w) for w in forms["stop"]] if action == "terminate" else [])


def end(want: dict, env: dict[str, str], note, wait: float = 45.0) -> None:
    """Try every way until the machine is gone, and with it this program."""
    while True:
        for name, go in ways("stop" if want["action"] == "stop" else "terminate", env):
            ok, said = go()
            note(f"{name}: {'asked for' if ok else said or 'refused'}")
            if ok:
                time.sleep(wait)  # RunPod takes the machine away within seconds
        time.sleep(wait)


def watch() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    lock = (HERE / "lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX)  # a second one waits here until the first is gone
    mine, env = Path(__file__).stat().st_mtime_ns, own_names()
    before = read("state.json")
    fresh = time.time() - before.get("at", 0) < 180  # started again in between: the idle time goes on
    born = before.get("born") or time.time()
    seen, then = {"idle_s": before.get("idle_s", 0.0) if fresh else 0.0}, time.monotonic()
    can, said = reaches(env)
    told = {"born": born, "can_end": can, "said": said}
    while Path(__file__).stat().st_mtime_ns == mine:  # a newer one was put here: the loop around this program starts that
        if not can and time.time() - before.get("asked", 0) > 300:
            before["asked"] = time.time()
            can, said = reaches(env)
            told.update(can_end=can, said=said)
        want, reading, at = wants(env), measured(), time.monotonic()
        seen, then = judged(seen, reading, at - then, want, time.time()), at
        why, last = why_end(seen, want, time.time(), born)
        tell = lambda state, **more: write("state.json", {**told, "at": time.time(), "state": state, "idle_s": round(seen["idle_s"], 1), "limit_min": want["limit_min"], "end_at": last, "action": want["action"], "work": seen["work"], "version": version(), **more})
        if why:
            tell("ending", why=why)
            end(want, env, lambda s: tell("ending", why=why, said=s))
        tell(seen["state"])
        time.sleep(LOOK_S)


def version() -> str:
    import hashlib

    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def say(new: dict) -> dict:
    """Take over what the studio wishes now, and give back the state with its age in seconds."""
    HERE.mkdir(parents=True, exist_ok=True)
    new = {k: v for k, v in new.items() if k in WANTS}
    if new:
        write("wants.json", {**read("wants.json"), **new})
    state = read("state.json")
    return {**state, "age_s": round(time.time() - state["at"], 1)} if "at" in state else {"version": version()}


if __name__ == "__main__":
    if sys.argv[1:2] == ["say"]:
        state = say(json.loads(base64.b64decode(sys.argv[2])) if len(sys.argv) > 2 else {})
        print(json.dumps(state))
        sys.exit(0 if state.get("age_s", 1e9) < 120 else 3)  # 3: nobody is watching
    else:
        watch()
