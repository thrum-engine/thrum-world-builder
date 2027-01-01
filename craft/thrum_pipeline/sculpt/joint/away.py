#!/usr/bin/env python3
"""Run a heavy command on the rented machine instead of on this Mac, and bring back what it made.

    python3 thrum_pipeline/sculpt/joint/away.py --with <paths> --get <paths> -- <command ...>

All paths are relative to craft/, the same here and there. The code (thrum_pipeline, scripts) is always sent as it is now, so only name the data the
command reads (`--with`: files or folders) and what it writes (`--get`). It runs in the pipeline's folder with THRUM_OFFLINE=1 and `python` for
`.venv/bin/python`. It takes no turn on this Mac. For Python builds, fits and bakes; there is no Blender there. `--missing` in place of `--with` sends a path only if it is not there yet, for big folders that do not change. Several can run at once. Ends with the command's own
exit code; 75 says that no machine is up, then use turn.py.

    python3 thrum_pipeline/sculpt/joint/away.py --page ciara-v8 --with <paths> --get <paths> -- node workspace/studies/…/shoot.mjs …

With `--page` the page of these people (as it lies in web/ now) is sent along and served there at the same address, http://127.0.0.1:5173, and the
graphics card of the machine draws it: pictures and films with the same scripts as here, without a turn. Your script and its helpers go into `--with`.
Skin, hair and cloth come out within 0.2 L of this Mac's (30 December); single hairs lie elsewhere, so compare pictures of one machine with each other.
The first run after a shader has changed builds it once for the card, a minute or more: a tool that gives up on that first run is started once more.
"""
import json, os, shlex, subprocess as sp, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if not sys.prefix.startswith(str(ROOT / ".venv")):  # the pipeline's own Python has what is needed
    os.execv(str(ROOT / ".venv/bin/python"), [str(ROOT / ".venv/bin/python"), *sys.argv])


def quiet(up: list[Path], page: bool = False) -> str:
    """Of several machines the one with the fewest jobs running, unless THRUM_POD names one. page: only one that can draw the page."""
    if os.environ.get("THRUM_POD") or len(up) < 2:
        return os.environ.get("THRUM_POD") or up[0].stem
    has = "test -d /root/Library/Caches/ms-playwright && " if page else ""
    ask = ("import sys, subprocess as sp; sys.path.insert(0, '.'); from thrum_pipeline.sculpt.joint import pod; ssh, _, _ = pod._ssh(); "
           "sys.exit(sp.run([*ssh, '" + has + "test -d /root/craft/thrum_pipeline && cd /root && mkdir -p jobs && n=0; for p in jobs/*.pid; do [ -e $p ] && [ ! -e ${p%.pid}.exit ] && kill -0 $(cat $p) 2>/dev/null && n=$((n+1)); done; echo $n'], timeout=20).returncode)")
    tries = {f.stem: sp.Popen([sys.executable, "-c", ask], env={**os.environ, "THRUM_POD": f.stem}, stdout=sp.PIPE, stderr=sp.DEVNULL, text=True) for f in up}
    jobs = {}
    for name, p in tries.items():
        try:
            out = p.communicate(timeout=25)[0].split()
            if p.returncode == 0:
                jobs[name] = int(out[-1])
        except (sp.TimeoutExpired, ValueError, IndexError):
            p.kill()
    return min(jobs, key=jobs.get) if jobs else up[0].stem


def main() -> int:
    up = sorted((ROOT / "workspace/joint").glob("pod*.json"))
    if not up:
        print("no machine is up: use turn.py")
        return 75
    args = sys.argv[1:]
    if "--" not in args:
        print(__doc__)
        return 2
    k = args.index("--")
    lists, now, command = {"--with": [], "--missing": [], "--get": [], "--page": []}, None, args[k + 1 :]
    for a in args[:k]:
        if a in lists:
            now = a
        else:
            lists[now].append(a)
    os.environ.pop("THRUM_OFFLINE", None)
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    os.environ["THRUM_POD"] = quiet(up, bool(lists["--page"]))
    from thrum_pipeline.sculpt.joint import pod

    try:
        ssh, _, _ = pod._ssh()
    except (RuntimeError, AttributeError):  # its time was up; the file that says there is one is still here
        print(f"the machine of workspace/joint/{os.environ['THRUM_POD']}.json is gone: use turn.py")
        return 75
    if lists["--missing"]:
        there = sp.run([*ssh, "cd /root/craft && for f in " + " ".join(map(shlex.quote, lists["--missing"])) + "; do [ -e $f ] && echo $f; done"], capture_output=True, text=True).stdout.split("\n")
        lists["--with"] += [f for f in lists["--missing"] if f not in there]
    if lists["--page"]:
        lists["--with"] += pod.page_files(*lists["--page"])
    words = ["python" if w.endswith(".venv/bin/python") else w for w in command]
    line = " ".join(map(shlex.quote, words)) if len(words) > 1 else words[0]
    if lists["--page"]:  # its own copy of the page, and a turn on the card
        line = f"bash thrum_pipeline/sculpt/joint/pod_draw.sh bash -c {shlex.quote(line)}"
    return pod.do(line, *(["--with", *lists["--with"]] if lists["--with"] else []), *(["--get", *lists["--get"]] if lists["--get"] else []))


if __name__ == "__main__":
    sys.exit(main())
