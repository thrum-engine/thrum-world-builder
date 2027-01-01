"""Rent one GPU for the heavy steps, use it, and give it back.

    python -m thrum_pipeline.sculpt.joint.pod up [minutes] [card] | ready | page <id…> | run "<command>" | push <local> <remote> | pull <remote> <local> | down
    python -m thrum_pipeline.sculpt.joint.pod do "<command>" --with <paths> --get <paths>

`ready` installs what the pipeline needs and brings the code and the body model. `do` brings the code as it is now and the files of `--with`, runs the
command in the pipeline's folder there, and fetches the files of `--get`; all paths are relative to `craft/`, the same here and there.

The rental carries a server-side stop time, so a crash here cannot leave it running. Its id is kept in
`workspace/joint/pod.json`; `down` deletes only that machine.
"""

from __future__ import annotations

import base64
import json
import os
import secrets
import shlex
import subprocess as sp
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ...contract import ROOT
from ...playground.runpod_client import DEFAULT_H3_IMAGE, _rp_request, _ssh_args_for_pod, classify_gpu_approval, ensure_ssh_key

STATE = ROOT / "workspace/joint" / f"{os.environ.get('THRUM_POD', 'pod')}.json"  # another name for a second machine beside the first: THRUM_POD=pod2
# Secure-cloud list prices per hour on 29 December 2026; the project pre-approves anything up to $1.15.
GPUS = {"NVIDIA L40S": 1.09, "NVIDIA GeForce RTX 4090": 0.69, "NVIDIA GeForce RTX 5090": 0.99, "NVIDIA L40": 0.82, "NVIDIA RTX 6000 Ada Generation": 1.09,
        "NVIDIA A40": 0.59, "NVIDIA RTX A6000": 0.69, "NVIDIA RTX A5000": 0.27, "NVIDIA GeForce RTX 3090": 0.46}


def _pod() -> dict:
    return json.loads(STATE.read_text())


def up(minutes: str = "120", first: str = "") -> None:
    if STATE.is_file():
        raise SystemExit(f"already renting {_pod()['id']}; run down first")
    _, pub = ensure_ssh_key()
    for gpu, price in sorted(GPUS.items(), key=lambda g: first.lower() not in g[0].lower()):
        if classify_gpu_approval(gpu, price)["policy"] != "auto":
            continue
        spec = {"name": f"thrum-maps-{secrets.token_hex(3)}", "image": DEFAULT_H3_IMAGE, "disk": 80, "ports": ["22/tcp"], "cloud": "SECURE", "gpu": {"id": gpu, "count": 1},
                "stopAt": (datetime.now(timezone.utc) + timedelta(minutes=int(minutes))).isoformat(timespec="seconds"), "env": {"PUBLIC_KEY": pub, "NVIDIA_DRIVER_CAPABILITIES": "all"}}  # all: to draw as well, not only to compute
        try:
            made = _rp_request("POST", "pods", body=spec, timeout=(15, 60))
        except RuntimeError as e:
            print(f"{gpu}: {str(e)[:160]}")
            continue
        rate = float(made.get("costPerHr") or made.get("cost_per_hr") or price)
        STATE.write_text(json.dumps({"id": made["id"], "gpu": gpu, "rate": rate, "started": time.time()}))
        print("rented", gpu, made["id"], flush=True)
        break
    else:
        raise SystemExit("no pre-approved GPU is free")
    for _ in range(80):
        time.sleep(6)
        try:
            ssh, _, _ = _ssh_args_for_pod(_rp_request("GET", f"pods/{_pod()['id']}"))
            if sp.run([*ssh, "nvidia-smi -L"], capture_output=True, timeout=30).returncode == 0:
                print("ready", round(time.time() - _pod()["started"]), "s")
                return
        except (RuntimeError, sp.TimeoutExpired, KeyError):
            pass
    raise SystemExit("machine never answered; run down")


def _ssh():
    return _ssh_args_for_pod(_rp_request("GET", f"pods/{_pod()['id']}"))


def run(command: str) -> int:
    ssh, _, _ = _ssh()
    return sp.run([*ssh, command]).returncode


def steady(command: str) -> int:
    """Run something long so that a dropped line does not end it: it goes on by itself on the machine, and what it says is read from a file every few seconds."""
    name, packed = f"/root/jobs/{time.time_ns()}", base64.b64encode(command.encode()).decode()
    start = f"mkdir -p /root/jobs; echo {packed} | base64 -d > {name}.sh; setsid nohup bash -c 'echo $$ > {name}.pid; bash {name}.sh > {name}.log 2>&1; echo $? > {name}.exit' > /dev/null 2>&1 < /dev/null & sleep 0.3; test -e {name}.pid"
    ssh, _, _ = _ssh()
    if sp.run([*ssh, start]).returncode:
        raise SystemExit("could not start it")
    at, silent = 0, 0
    try:
        while True:
            try:
                got = sp.run([*ssh, f"tail -c +{at + 1} {name}.log; echo; cat {name}.exit 2>/dev/null || echo running"], capture_output=True, timeout=60)
                if got.returncode:
                    raise ConnectionError
            except (sp.TimeoutExpired, ConnectionError):
                silent += 1
                if silent > 30:
                    raise SystemExit("the machine no longer answers") from None
                time.sleep(6)
                continue
            silent = 0
            text, _, state = got.stdout.rstrip(b"\n").rpartition(b"\n")
            text = text if state == b"running" or state.isdigit() else got.stdout
            sys.stdout.buffer.write(text)
            sys.stdout.flush()
            at += len(text)
            if state.isdigit():
                return int(state)
            time.sleep(4)
    except (KeyboardInterrupt, SystemExit):
        sp.run([*ssh, f"kill -TERM -- -$(cat {name}.pid)"], capture_output=True)
        raise


def push(local: str, remote: str) -> None:
    _, scp, target = _ssh()
    sp.run([*scp, "-r", local, f"{target}:{remote}"], check=True)


def pull(remote: str, local: str) -> None:
    _, scp, target = _ssh()
    sp.run([*scp, "-r", f"{target}:{remote}", local], check=True)


CODE = ["thrum_pipeline", "scripts", ".cache/gnm/models", ".cache/gnm/gnm", ".cache/body83", ".cache/face_landmarker.task"]


def changed(paths: list[str], there: str) -> list[str]:
    """Which files under `paths` the machine does not have as they are here. there: what `find` said about its own, one line each: name, size, time."""
    have = {}
    for line in there.splitlines():
        name, size, when = line.rsplit(" ", 2)
        have[name] = (int(size), int(float(when)))
    here = []
    for p in paths:
        top = ROOT / p
        if not top.exists():
            raise SystemExit(f"{p} does not exist")
        for f in [top] if top.is_file() else sorted(top.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".blend" and f.name != ".DS_Store":
                here.append(f)
    return [str(f.relative_to(ROOT)) for f in here if have.get(str(f.relative_to(ROOT))) != ((st := f.stat()).st_size, int(st.st_mtime))]


def send(paths: list[str]) -> None:
    ssh, _, _ = _ssh()
    paths = [str(Path(p)) for p in paths]
    ask = sp.run([*ssh, "mkdir -p /root/craft && cd /root/craft && find -L " + " ".join(map(shlex.quote, paths)) + " -type f -printf '%p %s %T@\\n' 2>/dev/null; true"], capture_output=True, text=True, check=True)
    names = changed(paths, ask.stdout)
    if not names:
        return
    tar = sp.Popen(["tar", "czf", "-", "--null", "-T", "/dev/stdin"], cwd=ROOT, stdin=sp.PIPE, stdout=sp.PIPE, env={**os.environ, "COPYFILE_DISABLE": "1"})
    threading.Thread(target=lambda: (tar.stdin.write(b"\0".join(n.encode() for n in names) + b"\0"), tar.stdin.close()), daemon=True).start()
    # Received whole first, then unpacked at once and never while pod_draw.sh takes its copy of the page.
    sp.run([*ssh, "mkdir -p /root/craft && t=$(mktemp) && cat > $t && flock /root/craft.lock tar xzf $t -C /root/craft 2>/dev/null; e=$?; rm -f $t; exit $e"], stdin=tar.stdout, check=True)
    if tar.wait():
        raise SystemExit("could not pack the files")


def fetch(paths: list[str]) -> None:
    ssh, _, _ = _ssh()
    tar = sp.Popen([*ssh, f"cd /root/craft && tar czf - {' '.join(paths)}"], stdout=sp.PIPE)
    sp.run(["tar", "xzf", "-"], cwd=ROOT, stdin=tar.stdout, check=True)
    if tar.wait():
        raise SystemExit("could not fetch the files")


def ready() -> None:
    """Packages, code, body model, and the normal model's weights from Meta's own page (its licence was accepted by the owner on 29 December 2026)."""
    send(CODE)
    run("cd /root/craft && python -m pip install -q --break-system-packages 'transformers==5.27.1' opencv-python-headless scipy pillow accelerate scikit-image mediapipe ai-edge-litert trimesh embreex requests 'etils[epath]' absl-py jaxtyping typeguard tqdm 2>&1 | tail -2; "
        "python -c \"from huggingface_hub import snapshot_download; from thrum_pipeline.sculpt.joint.estimate import MODELS; snapshot_download('facebook/sapiens2-normal-1b', revision=MODELS['normal','1b'], allow_patterns=['*config.json','model*.safetensors*'])\" 2>&1 | tail -1; "
        "THRUM_OFFLINE=1 python -W ignore -c \"from thrum_pipeline.sculpt.joint.model import Skin; Skin(); import thrum_pipeline.sculpt.joint.marks, thrum_pipeline.sculpt.joint.closeup, thrum_pipeline.sculpt.joint.run; print('ready')\" 2>&1 | tail -3; nproc; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")


def page_files(*who: str) -> list[str]:
    """What the page of these people reads: its code, what the parts have published, and the bodies."""
    top = [str(f.relative_to(ROOT)) for f in (ROOT / "web").iterdir() if f.is_file() and f.suffix in (".js", ".css", ".html")]
    return ["package.json", "package-lock.json", *top, "web/lab", "web/public/lab", *(str(f.relative_to(ROOT)) for f in (ROOT / "web/public/actors").glob("*.json")), *(f"web/public/actors/{w}" for w in who)]


def page(*who: str) -> int:
    """All that the page and its tools need to be drawn there by the graphics card: Node, a browser and the files of these people. Ends with a picture, workspace/filmed/pod_page.jpg."""
    from importlib.metadata import version

    send(["thrum_pipeline", *page_files(*who)])
    if run(f"bash /root/craft/thrum_pipeline/sculpt/joint/pod_page.sh {version('playwright')} {shlex.quote(str(ROOT))}"):
        raise SystemExit("could not set the page up")
    proof = "workspace/filmed/pod_page.jpg"
    code = steady(f"cd /root/craft && bash thrum_pipeline/sculpt/joint/pod_draw.sh python thrum_pipeline/sculpt/joint/pod_look.py {shlex.quote(who[0] if who else 'ciara-v8')} {proof}")
    if not code:
        fetch([proof])
    return code


def do(command: str, *rest: str) -> int:
    lists, now = {"--with": [], "--get": []}, None
    for a in rest:
        if a in lists:
            now = a
        else:
            lists[now].append(a)
    send(["thrum_pipeline", "scripts", *lists["--with"]])
    # A rented machine shows all its processors (128) and lets us use a share of them (21). Libraries that start a thread for each they see then wait for each other
    # and take ten times as long, so they are told what is ours; half of it, because several jobs run at once.
    few = "n=$( (cat /sys/fs/cgroup/cpu.max || paste /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us) 2>/dev/null | awk '$1>0{print int($1/$2/2)}'); n=${n:-8}; [ $n -lt 1 ] && n=1; export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$n} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-$n} MKL_NUM_THREADS=${MKL_NUM_THREADS:-$n} NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-$n}"
    code = steady(f"cd /root/craft && export THRUM_OFFLINE=1 PYTHONPATH=. PYTHONUNBUFFERED=1 && {few} && {command}")
    if lists["--get"]:
        fetch(lists["--get"])
    return code


def down() -> None:
    p = _pod()
    _rp_request("DELETE", f"pods/{p['id']}")
    STATE.unlink()
    print(f"deleted {p['id']} ({p['gpu']}) after {(time.time() - p['started']) / 60:.0f} minutes, about ${(time.time() - p['started']) / 3600 * p['rate']:.2f}")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    sys.exit({"up": up, "ready": ready, "page": page, "do": do, "run": run, "push": push, "pull": pull, "down": down}[cmd](*args) or 0)
