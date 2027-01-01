"""Put MiniMax's video model on one rented machine: three named files, checked against their published sums, on the machine's own disk (never on the shared volume), so that they
disappear with it. The owner accepted the licence on 30 December 2026. `pods up --films` does this by itself.

    video_files <pod>
"""
import subprocess as sp
import sys
import time

from . import pods

REPO, REV = "Comfy-Org/MiniMax-H3", "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e"
FILES = {"diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors": (20970379616, "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"),
         "vae/minimax_h3_video_vae_fp16.safetensors": (5207808496, "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"),
         "vae/minimax_h3_audio_vae_fp32.safetensors": (605254808, "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48")}
REMOTE = '''
import hashlib, shutil, subprocess as sp, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
root = Path("/root/thrum_h3/ComfyUI/models")
files = %r
assert not str(root.resolve()).startswith("/workspace"), "that is the shared volume"
free = shutil.disk_usage(root).free
need = sum(s for p, (s, _) in files.items() if not (root / p).is_file())
print("free", free // 10**9, "GB, need", need // 10**9, "GB", flush=True)
if free < need + 6 * 10**9: sys.exit("NO ROOM")
def get(item):
    rel, (size, sha) = item
    to = root / rel
    if to.is_file() and to.stat().st_size == size: return rel
    tmp = to.with_suffix(".part")
    url = "https://huggingface.co/%s/resolve/%s/" + rel
    sp.run(["curl", "--fail", "--silent", "--show-error", "--location", "--proto", "=https", "--retry", "3", "--connect-timeout", "30", "--max-time", "2400", "-o", str(tmp), url], check=True)
    with tmp.open("rb") as f: got = hashlib.file_digest(f, "sha256").hexdigest()
    if tmp.stat().st_size != size or got != sha: raise SystemExit("WRONG SUM " + rel)
    tmp.replace(to)
    print("have", rel, flush=True)
    return rel
with ThreadPoolExecutor(3) as ex: list(ex.map(get, files.items()))
print("VIDEO_FILES_READY", flush=True)
''' % (FILES, REPO, REV)


def fetch(pod: str) -> None:
    for _ in range(150):  # while the machine is still being prepared: as soon as the picture program's folder is there
        try:
            sh, cp, who = pods.ssh(pod)
            if sp.run([*sh, "test -d /root/thrum_h3/ComfyUI/models && test -x /root/thrum_h3/env/bin/python"], capture_output=True, timeout=30).returncode == 0:
                break
        except (RuntimeError, sp.TimeoutExpired):
            pass
        time.sleep(6)
    else:
        raise SystemExit(f"{pod} has no picture program")
    here = pods.KEEP / "video_files_remote.py"
    here.write_text(REMOTE)
    sp.run([*cp, str(here), f"{who}:/root/thrum_h3/video_files.py"], check=True)
    sp.run([*sh, "cd /root/thrum_h3 && (test -s video.log || setsid -f env/bin/python -u video_files.py </dev/null >video.log 2>&1)"], check=True, timeout=60)
    t0, last = time.time(), ""
    while time.time() - t0 < 2700:
        try:
            out = sp.run([*sh, "cat /root/thrum_h3/video.log; ls -l /root/thrum_h3/ComfyUI/models/diffusion_models/*.part 2>/dev/null | awk '{print $5/1e9}'"], capture_output=True, text=True, timeout=30).stdout.strip()
        except sp.TimeoutExpired:
            continue
        if out != last:
            print(f"[{pod} {time.time() - t0:4.0f}s] " + " / ".join(out.splitlines()[-3:]), flush=True)
            last = out
        if "VIDEO_FILES_READY" in out:
            with pods.state() as p:
                p[pod]["video"] = True
            return
        if any(w in out for w in ("NO ROOM", "WRONG SUM", "Error", "curl:")):
            raise SystemExit(out[-600:])
        time.sleep(8)
    raise SystemExit("too slow")


if __name__ == "__main__":
    fetch(sys.argv[1])
