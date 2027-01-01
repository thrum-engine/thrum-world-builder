"""Rent, prepare and return the GPUs that make the study pictures. Several at once, each on its own.

    pods up [count] [--minutes 90] [--gpu "NVIDIA A40"] [--films]     PAID. Rent and prepare (runs until all are ready). --films: fetch the video model at the same time, and make films rather than stills
    pods up 1 --wait 60                                               the same, but if no approved card is free, keep asking for an hour
    pods status                                                       what the provider says about ours
    pods extend <id> <minutes>                                        move the server-side stop time: so many minutes from now
    pods down <id>|all                                                delete ours, confirm they are gone, write the ledger

What may be rented stands in <pictures>/limits.json: {"most_at_once": 2, "most_per_hour": 1.12, "cap": 25.36, "orders": "who allowed what, and when"}. `cap` is the sum of everything ever spent here.
Without that file nothing can be rented. Raise it only with the owner's yes, and set most_at_once back to 0 afterwards.
State is in pods.json, the bill in LEDGER.md. Only machines listed in pods.json are ever touched. No key leaves this computer. Paid calls need THRUM_OFFLINE unset for the command.
"""

from __future__ import annotations

import fcntl
import json
import os
import secrets
import signal
import subprocess as sp
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import PICTURES
from ....playground.runpod_client import (
    DEFAULT_GLOBAL_VOLUME_NAME, DEFAULT_H3_IMAGE, GLOBAL_VOLUME_MOUNT_PATH, H3_ELIGIBLE_DCS, H3_LOCK_PATH, REMOTE_BOOTSTRAP_SCRIPT,
    _rp_request, ensure_ssh_key, list_global_volumes)

STATE, LEDGER = PICTURES / "pods.json", PICTURES / "LEDGER.md"
KEEP, LIMITS = PICTURES / "state", PICTURES / "limits.json"
DISK_HOUR = 100 * 0.10 / 720
# Cards with 48 GB that the project already approves, quickest first, with the price we expect.
GPUS = {"NVIDIA L40S": 1.09, "NVIDIA RTX 6000 Ada Generation": 1.09, "NVIDIA L40": 0.82, "NVIDIA RTX A6000": 0.69, "NVIDIA A40": 0.59}
WITH_VOLUME = ["CA-MTL-1", "CA-MTL-3", "EUR-IS-2", "EUR-IS-4", "OC-AU-1"]  # regions that can mount the shared weights
WITHOUT = [d for d in H3_ELIGIBLE_DCS if d not in WITH_VOLUME]
FLAGS = '"--disable-all-custom-nodes", "--disable-metadata"'
# What the picture program may keep in the 50 GB of memory these machines have: the models, until less than 12 GB are free. A film of 243 pictures needs 3 GB for each copy of itself when it is unpacked, and
# with everything kept (--cache-lru 60) the provider ended the program at that moment. --cache-none does not help: it keeps the text model all the same.
CACHE = ("--cache-ram", "12", "--whitelist-custom-nodes", "thrum_even.py")
NODES = "/root/thrum_h3/ComfyUI/custom_nodes/"  # our one node (even.py) lies there before the picture program does


def limits() -> dict:
    return {"most_at_once": 0, "most_per_hour": 0, "cap": 0, "orders": "", **(json.loads(LIMITS.read_text()) if LIMITS.is_file() else {})}


@contextmanager
def state():
    KEEP.mkdir(parents=True, exist_ok=True)
    with (KEEP / "pods.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pods = json.loads(STATE.read_text()) if STATE.is_file() else {}
        yield pods
        STATE.write_text(json.dumps(pods, indent=1))


def pods() -> dict:
    with state() as p:
        return json.loads(json.dumps(p))


def cost(p: dict) -> float:
    return ((p.get("ended") or time.time()) - p["started"]) / 3600 * (p["rate"] + DISK_HOUR)


def spent() -> float:
    return sum(cost(p) for p in pods().values())


def ledger() -> None:
    rows = ["# What the pictures cost", "", " ".join([limits()["orders"], "Written by `pods`; prices are the provider's, plus temporary disk."]).strip(), "",
            "| Machine | Card | Region | $ an hour | Rented | Server stop time | Returned | Minutes | Cost |", "| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: |"]
    clock = lambda t: time.strftime("%d %b %H:%M", time.localtime(t)) if t else "running"
    all_ = pods()
    for i, p in all_.items():
        rows.append(f"| {i} | {p['gpu'].replace('NVIDIA ', '')} | {p['dc']} | {p['rate']:.2f} | {clock(p['started'])} | {clock(p['stop'])} | {clock(p.get('ended'))} | {((p.get('ended') or time.time()) - p['started']) / 60:.0f} | ${cost(p):.2f} |")
    over = all(p.get("ended") for p in all_.values())
    rows += ["", f"**{'Final cost' if over else 'Total so far'}: ${sum(cost(p) for p in all_.values()):.2f}**" + ("" if over else f" (as of {time.strftime('%d %b %H:%M')})"), ""]
    notes = KEEP / "ledger_notes.txt"
    rows += [notes.read_text()] if over and notes.is_file() else []
    LEDGER.write_text("\n".join(rows))


def ssh(pod: str) -> tuple[list[str], list[str], str]:
    raw = _rp_request("GET", f"pods/{pod}") or {}
    d = (raw.get("ssh") or {}).get("direct") or {}
    if not d.get("host") or not d.get("port"):
        raise RuntimeError("no address yet")
    key, _ = ensure_ssh_key()
    common = ["-i", str(key), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-o", "StrictHostKeyChecking=accept-new",
              "-o", f"UserKnownHostsFile={KEEP / ('hosts_' + pod)}"]
    who = f"root@{d['host']}"
    return ["ssh", *common, "-p", str(int(d["port"])), who], ["scp", "-q", *common, "-P", str(int(d["port"]))], who


def rent(minutes: int, gpu: str | None = None) -> str:
    may, live = limits(), [p for p in pods().values() if not p.get("ended")]
    if len(live) >= may["most_at_once"]:
        raise SystemExit(f"as many machines as {LIMITS} allows are running already: {may['most_at_once']}")
    if spent() + sum(p["rate"] for p in live) * 0.5 > may["cap"]:
        raise SystemExit(f"too close to the spending cap of ${may['cap']:.2f} in {LIMITS}")
    _, pub = ensure_ssh_key()
    volume = next((v["id"] for v in list_global_volumes() if v.get("name") == DEFAULT_GLOBAL_VOLUME_NAME), None)
    stop = time.time() + minutes * 60
    for where, mount in ((WITH_VOLUME, True), (WITHOUT, False)):
        for card, price in ({gpu: GPUS[gpu]} if gpu else GPUS).items():
            if price > may["most_per_hour"]:
                continue
            spec = {"name": f"thrum-studies-{secrets.token_hex(3)}", "image": DEFAULT_H3_IMAGE, "disk": 100, "ports": ["22/tcp"], "cloud": "SECURE", "gpu": {"id": card, "count": 1}, "dataCenterIds": where,
                    "stopAt": datetime.fromtimestamp(stop, timezone.utc).isoformat(timespec="seconds"), "env": {"PUBLIC_KEY": pub}}
            if mount and volume:
                spec["mounts"] = {"global": [{"volumeId": volume, "path": GLOBAL_VOLUME_MOUNT_PATH}]}
            try:
                made = _rp_request("POST", "pods", body=spec, timeout=(15, 60))
            except RuntimeError as e:
                print(f"  {card} {'with' if mount else 'without'} volume: {str(e)[-110:]}", flush=True)
                continue
            rate = float(made.get("cost") or made.get("costPerHr") or price)
            with state() as p:
                port = next(n for n in range(18201, 18240) if n not in [q["port"] for q in p.values() if not q.get("ended")])
                p[made["id"]] = {"gpu": card, "rate": rate, "dc": made.get("dataCenterId") or "?", "started": time.time(), "stop": stop, "port": port, "ready": False}
            if rate > may["most_per_hour"]:
                down(made["id"])
                raise SystemExit(f"{card} came at ${rate}; returned it")
            ledger()
            print(f"rented {made['id']} {card} ${rate}/h, stops by itself in {minutes} min", flush=True)
            return made["id"]
    raise RuntimeError("no approved card is free in the regions the licence allows")


def in_stock() -> list[tuple[str, str]]:
    """(card, region) of the approved cards that are free right now, quickest first; asking costs nothing."""
    import requests
    from ....playground.runpod_client import _require_online_key
    cards = [c for c, price in GPUS.items() if price <= limits()["most_per_hour"]]
    ask = " ".join(f'd{i}_{k}: gpuTypes(input:{{id:"{c}"}}) {{ lowestPrice(input:{{gpuCount:1, secureCloud:true, dataCenterId:"{d}"}}) {{ stockStatus }} }}' for i, d in enumerate(H3_ELIGIBLE_DCS) for k, c in enumerate(cards))
    r = requests.post("https://api.runpod.io/graphql", headers={"Authorization": f"Bearer {_require_online_key()}"}, json={"query": f"query {{ {ask} }}"}, timeout=(10, 40))
    found = (r.json().get("data") or {}) if r.ok else {}
    free = [(c, d) for k, c in enumerate(cards) for i, d in enumerate(H3_ELIGIBLE_DCS) if any((v.get("lowestPrice") or {}).get("stockStatus") for v in found.get(f"d{i}_{k}") or [])]
    return sorted(free, key=lambda t_: t_[1] not in WITH_VOLUME)  # regions with the shared weights first: the others must download them


def patient(minutes: int, wait: float) -> str:
    """Ask every 12 seconds until one of the approved cards is free, for at most `wait` minutes."""
    t0, said = time.time(), 0.0
    while time.time() - t0 < wait * 60:
        try:
            free = in_stock()
        except Exception as e:  # a lost connection is no reason to stop asking
            free = []
            print(f"  {type(e).__name__}", flush=True)
        for card in dict.fromkeys(c for c, _ in free):
            print(f"  {time.strftime('%H:%M:%S')} free: {card} in {[d for c, d in free if c == card]}", flush=True)
            try:
                return rent(minutes, card)
            except RuntimeError as e:
                print(f"  {str(e)[:80]}", flush=True)
        if time.time() - said > 300:
            said = time.time()
            print(f"  {time.strftime('%H:%M:%S')} no approved card is free", flush=True)
        time.sleep(12)
    raise RuntimeError(f"no approved card came free in {wait:g} minutes")


def prepare(pod: str) -> None:
    t0 = time.time()
    say = lambda m: print(f"  [{pod} {time.time() - t0:4.0f}s] {m}", flush=True)
    for _ in range(90):
        try:
            sh, cp, who = ssh(pod)
            if sp.run([*sh, "nvidia-smi -L"], capture_output=True, timeout=30).returncode == 0:
                break
        except (RuntimeError, sp.TimeoutExpired):
            pass
        time.sleep(5)
    else:
        raise RuntimeError(f"{pod} never answered")
    dc = (_rp_request("GET", f"pods/{pod}") or {}).get("dataCenterId") or "?"
    with state() as p:
        p[pod]["dc"] = dc
    say(f"answers, {dc}")
    script = KEEP / "bootstrap.py"
    assert FLAGS in REMOTE_BOOTSTRAP_SCRIPT
    script.write_text(REMOTE_BOOTSTRAP_SCRIPT.replace(FLAGS, FLAGS + "".join(f', "{c}"' for c in CACHE)))
    sp.run([*sh, f"mkdir -p {NODES}"], check=True)
    sp.run([*cp, str(Path(__file__).with_name("even.py")), f"{who}:{NODES}thrum_even.py"], check=True)
    sp.run([*cp, str(script), str(H3_LOCK_PATH), f"{who}:/root/thrum_h3/"], check=True)
    sp.run([*sh, "cd /root/thrum_h3 && (test -d env || python3 -m venv --system-site-packages env) && setsid -f env/bin/python -u bootstrap.py </dev/null >setup.log 2>&1"], check=True, timeout=60)
    last = ""
    for _ in range(300):
        try:
            tail = sp.run([*sh, "tail -c 1500 /root/thrum_h3/setup.log"], capture_output=True, text=True, timeout=30).stdout
        except sp.TimeoutExpired:
            tail = ""
        line = tail.strip().splitlines()[-1][:150] if tail.strip() else ""
        if line != last:
            say(line)
            last = line
        if "H3_COMFY_READY" in tail:
            break
        if "Traceback" in tail or "mismatch" in tail:
            raise RuntimeError(f"{pod} setup failed:\n{tail}")
        time.sleep(4)
    else:
        raise RuntimeError(f"{pod} setup never finished")
    with state() as p:
        p[pod]["ready"] = True
        p[pod]["ready_after"] = round(time.time() - p[pod]["started"])
    say("ready")


def revive(pod: str) -> bool:
    """Start the picture program again if it has ended. The provider ends it when it takes more memory than the machine has."""
    try:
        sh, _, _ = ssh(pod)
        say = sp.run([sh[0], "-n", *sh[1:], "cd /root/thrum_h3/ComfyUI && (pgrep -f '^[^ ]*python -u main.py' >/dev/null && echo runs || (setsid -f ../env/bin/python -u main.py --listen 127.0.0.1 --port 8188 --disable-all-custom-nodes "
                      f"--disable-metadata {' '.join(CACHE)} </dev/null >../comfy.log 2>&1; echo started))"], capture_output=True, text=True, timeout=60, stdin=sp.DEVNULL).stdout
    except (sp.TimeoutExpired, RuntimeError):
        return False
    if "started" in say:
        print(f"{time.strftime('%H:%M:%S')} the picture program on {pod} had ended, started again", flush=True)
    return "started" in say


def tunnel(pod: str) -> sp.Popen:
    sh, _, _ = ssh(pod)
    port = pods()[pod]["port"]
    for line in sp.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout.splitlines():
        pid, parent, command = line.split(None, 2)
        if parent == "1" and f"hosts_{pod}" in command and "ExitOnForwardFailure" in command:  # left over from a run that was ended: it would keep the port
            os.kill(int(pid), signal.SIGTERM)
            time.sleep(1)
    return sp.Popen([*sh[:-1], "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", "-L", f"127.0.0.1:{port}:127.0.0.1:8188", sh[-1]], stdout=sp.DEVNULL, stderr=sp.DEVNULL)


def down(pod: str) -> None:
    p = pods()[pod]
    if p.get("ended"):
        print(pod, "was returned already")
        return
    _rp_request("DELETE", f"pods/{pod}")
    for _ in range(20):
        if _rp_request("GET", f"pods/{pod}") is None:
            break
        time.sleep(2)
    else:
        print(f"WARNING: the provider still lists {pod}")
        return
    with state() as q:
        q[pod]["ended"] = time.time()
        q[pod]["ready"] = False
    ledger()
    print(f"{pod} is gone, ${cost(pods()[pod]):.2f}", flush=True)


def main() -> None:
    cmd, *rest = sys.argv[1:]
    opt = {rest[i][2:]: rest[i + 1] for i in range(len(rest) - 1) if rest[i].startswith("--")}
    if cmd == "up":
        n = int(rest[0]) if rest and rest[0].isdigit() else 1
        got = []
        for _ in range(n):
            try:
                got.append(patient(int(opt.get("minutes", 90)), float(opt["wait"])) if "wait" in opt else rent(int(opt.get("minutes", 90)), opt.get("gpu")))
            except RuntimeError as e:
                print(e)
                break
        ts = [threading.Thread(target=prepare, args=(g,)) for g in got]
        if "--films" in rest:
            from . import video_files
            with state() as p:
                for g in got:
                    p[g]["clips"] = True
            ts += [threading.Thread(target=video_files.fetch, args=(g,)) for g in got]
        [t.start() for t in ts]
        [t.join() for t in ts]
        ledger()
    elif cmd == "status":
        for i, p in pods().items():
            raw = None if p.get("ended") else _rp_request("GET", f"pods/{i}")
            print(i, p["gpu"], p["dc"], "returned" if p.get("ended") else (raw or {}).get("status", "GONE"), "ready" if p["ready"] else "", f"${cost(p):.2f}", f"stops in {(p['stop'] - time.time()) / 60:.0f} min" if not p.get("ended") else "")
        print(f"total ${spent():.2f}")
        ledger()
    elif cmd == "extend":
        stop = time.time() + int(rest[1]) * 60
        assert rest[0] in pods()
        _rp_request("PATCH", f"pods/{rest[0]}", body={"stopAt": datetime.fromtimestamp(stop, timezone.utc).isoformat(timespec="seconds")})
        with state() as p:
            p[rest[0]]["stop"] = stop
        ledger()
    elif cmd == "down":
        for i in [i for i, p in pods().items() if not p.get("ended")] if rest[0] == "all" else [rest[0]]:
            down(i)


if __name__ == "__main__":
    main()
