"""An incremental animation build alongside a working studio.

Copy only generator sources and the selected inputs into a private work
directory. The nested person process may write actor files there. Only
the verified, versioned showcase is installed back in the studio.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .mocap import library, receipt
from .performance_refs import selected

BUILD = Path("workspace/animation-build")
STUDIES = Path("workspace/studies")
LAB = Path("web/public/lab")


def portrait(root, member):
    """Use exactly the room and axes the mouth meter will read for this cast."""
    from .mouth_meter import Environment
    path = Path("web/public/actors")/member.actor/"targets.json"
    try:
        targets = json.loads(local(root, str(path)).read_text())
        shots = {k: v for k, v in targets.items() if k.endswith("_cast") and v.get("lamp")}
        if set(shots) != {member.subject+"_cast"}:
            raise ValueError("missing or ambiguous cast light")
        shot, = shots.values()
        Environment(shot["lamp"], [shot["camera"][axis] for axis in ("right", "up", "back")])
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"{member.actor} needs a calibrated face portrait in {path} ({error})") from error
    return path


def ingredients(root, members, performer):
    """No generated actors, previous solves, provider settings or raw body sheets."""
    for folder in ("thrum_pipeline", "scripts", "web/lab", "assets/contract"):
        for f in (root/folder).rglob("*"):
            if (not f.is_file() or f.is_symlink() or "__pycache__" in f.parts
                    or any(p.startswith(".") for p in f.relative_to(root).parts)):
                continue
            if f.suffix in {".py", ".cc", ".cpp", ".c", ".h", ".hpp", ".rs", ".sh", ".json", ".npz",
                            ".txt", ".csv", ".js", ".mjs", ".cjs", ".wasm", ".glsl", ".html", ".css"}:
                yield f.relative_to(root)
    for name in ("package.json", "web/flesh.js", "workspace/downloads/cmudict/cmudict.dict",
                 ".cache/face_landmarker.task", ".cache/joint_toes.npz"):
        if (root/name).is_file():
            yield Path(name)
    # The nail colours are sampled through the same calibrated lookup
    # table and pigment map as the dressed body during skeleton export.
    yield LAB/"skin/model.npz"
    for name in ("expressions/space", "living/shared"):
        for suffix in (".json", ".bin"):
            yield LAB/(name+suffix)
    bank = STUDIES/"motion"/performer
    films = library.calibrated(root/bank.parent, performer)
    if not films or any("track_sha256" not in row for row in films.values()):
        raise ValueError(f"{performer} needs a frozen multi-view motion library")
    yield bank/"takes.json"
    for row in films.values():
        for suffix in (".json", ".mp4", ".performance.npz"):
            yield bank/(row["film"]+suffix)
    for member in members:
        who = member.subject
        build = member.work/member.tag
        skin = LAB/"skin"/member.actor
        metadata = skin/"skin.json"
        yield metadata
        pigment = json.loads((root/metadata).read_text()).get("pigment")
        if pigment:
            if Path(pigment).name != pigment or pigment in {".", ".."}:
                raise ValueError(f"Expected a local pigment map for {member.actor}")
            yield skin/pigment
        for name in ("detail_rest.npy", "surface.npz", "actor/albedo.png"):
            yield build/name
        for name in ("basewear.txt", "snapshot.json"):
            if (root/member.work/name).is_file():
                yield member.work/name
        for name in ("nails.npz", "creases.npz", "form_rest.npy", "onto_cast.json",
                     "lids_short.json", "refined_rest.json", "actor/normal.png"):
            if (root/build/name).is_file():
                yield build/name
        photo = STUDIES/"pictures"/who
        for name in ("master/second/face.png", who+"_neutral.png", who+"_cast.png", who+"_eyes_closed.png"):
            if (root/photo/name).is_file():
                yield photo/name
        sheets = Path(member.sheets)
        if (root/sheets/"accepted.json").is_file():
            yield sheets/"accepted.json"
        for kind, run in selected(root/sheets).items():
            for name in (kind+".png", "order_"+kind+".json", kind+"_check.json"):
                yield run.relative_to(root)/name
        from .speech.capture import library as dialogue
        voice = dialogue(who, root/STUDIES/"speech").relative_to(root)
        if member.speech and not (root/voice/"takes.json").is_file():
            raise ValueError(f"{member.actor} needs its own accepted dialogue")
        if (root/voice/"takes.json").is_file():
            index = json.loads((root/voice/"takes.json").read_text())
            if index.get("master"):
                yield portrait(root, member)
                from .speech.capture import safe
                for panel in ("head.png", "profile.png"):
                    yield voice/"master"/safe(index["master"])/panel
            for pattern in ("*.json", "*.wav", "*.mp4", "observations/index.json", "observations/*.npz"):
                for f in (root/voice).glob(pattern):
                    yield f.relative_to(root)


def local(root: Path, name: str) -> Path:
    f = root/name
    if not name or Path(name).is_absolute() or ".." in Path(name).parts or f.resolve() != f:
        raise ValueError(f"Expected a local build file at {name}")
    return f


def mirror(root: Path, output: Path, paths):
    """Only retire our own previous input copies, never the solver's outputs."""
    index = local(output, ".inputs.json")
    old = set(json.loads(index.read_text())["paths"]) if index.is_file() else set()
    names = sorted({str(p) for p in paths})
    for name in names:
        source, target = local(root, name), local(output, name)
        stat = source.stat()
        if target.is_file() and (target.stat().st_size, target.stat().st_mtime_ns) == (stat.st_size, stat.st_mtime_ns):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            new = Path(tmp)/"source"
            shutil.copy2(source, new)
            after = source.stat()
            if stat.st_mtime_ns != after.st_mtime_ns or stat.st_ino != after.st_ino or stat.st_size != new.stat().st_size:
                raise ValueError(f"{name} changed during staging")
            new.replace(target)
    for name in old.difference(names):
        local(output, name).unlink(missing_ok=True)
    receipt.write(index, {"paths": names})


def run(root, members, spec, mode):
    root = root.resolve()
    out = local(root, str(BUILD))
    marker = out/".studio-animation"
    if out.exists() and not marker.is_file() and any(out.iterdir()):
        raise ValueError(f"{out} is already in use")
    out.mkdir(parents=True, exist_ok=True)
    with local(out, marker.name).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("A studio animation build is already running") from exc
        for name in (".venv", "node_modules", ".cache/gnm", ".cache/body83"):
            target = out/name
            if not (root/name).is_dir():
                continue
            source = (root/name).resolve()
            if not target.is_symlink():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(source, target_is_directory=True)
            if target.resolve() != source:
                raise ValueError(f"Unexpected animation dependency {target}")
        mirror(root, out, ingredients(root, members, spec["performer"]))
        book = out/"pool.json"
        receipt.write(book, spec)
        queue = Path(os.environ.get("THRUM_TURNS") or root/STUDIES/"tools/turns.json").resolve()
        env = {**os.environ, "PYTHONPATH": str(out), "THRUM_OFFLINE": "1", "THRUM_TURNS": str(queue)}
        print(f"Fitted rigs and progress in {out}", flush=True)
        cmd = [sys.executable, "-u", "-m", "thrum_pipeline.sculpt.joint.animation_pool",
               "--pool", str(book), "--"+mode, "--showcase", str(root)]
        if subprocess.run(cmd, cwd=out, env=env).returncode:
            raise ValueError("Could not verify this build. The previous showcase is unchanged.")
