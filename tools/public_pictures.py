#!/usr/bin/env python3
"""Keeps unclothed character pictures out of the public repositories.

Nobody can tell by machine whether a render is dressed: clay, normals and depth show a bare body too. So a push may only contain pictures, films and 3D files that somebody has approved by content, in `public-pictures.json`. Everything else stops it, in any commit of the push, also when a later commit deletes the file again.

    python3 tools/public_pictures.py approve <file> --shows "two dressed people at a table"
    python3 tools/public_pictures.py check            every file of HEAD
    python3 tools/public_pictures.py install          the push hook, in this repository and the others of the studio

Character masters, sheets, rolls, normals and depth are never approved. They belong in the private repository thrum-characters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
LIST = "public-pictures.json"
NONE = "0" * 40
KINDS = set(".png .jpg .jpeg .webp .gif .avif .heic .tif .tiff .bmp .psd .exr .hdr .ktx2 .dds .mp4 .webm .mov .mkv .glb .blend .fbx .obj .ply .stl .usdz .npy .npz .pdf .zip .tar .gz .tgz .7z .sqlite .db .bin .safetensors".split())
MAGIC = (b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"RIFF", b"BM\x00", b"II*\x00", b"MM\x00*", b"glTF", b"BLENDER", b"\x93NUMPY", b"PK\x03\x04", b"%PDF", b"SQLite format 3", b"8BPS", b"\x1aE\xdf\xa3", b"\x1f\x8b", b"\x76\x2f\x31\x01")
INSIDE = re.compile(rb"data:(?:image|video|model|application/octet-stream)[\w/.+-]*;base64,[A-Za-z0-9+/=\s]{400}")
POINTER = re.compile(rb"\Aversion https://git-lfs[^\n]*\noid sha256:([0-9a-f]{64})\nsize (\d+)")
# Two repositories change hundreds of game pictures at a time and have no characters of the studio. There, only a copy of a character file stops a push.
FREE = {"thrum": ("",), "thrum-assets": ("assets/",)}
PRIVATE = ("world-builder/craft/workspace/playground", "world-builder/craft/workspace/trials", "world-builder/craft/web/public/lab", "world-builder/craft/web/public/sculpt-inspector",
           "world-builder/craft/web/public/characters", "world-builder/craft/web/public/actors", "projects/characters")


def git(*args: str, data: bytes | None = None, repo: Path | None = None) -> bytes:
    return subprocess.run(["git", *(["-C", str(repo)] if repo else []), *args], input=data, capture_output=True, check=True).stdout


def approved(raw: bytes | None) -> set[str]:
    return {f["sha256"] for f in json.loads(raw)["files"].values()} if raw else set()


def at(rev: str) -> bytes | None:
    try:
        return git("show", f"{rev}:{LIST}")
    except subprocess.CalledProcessError:
        return None


def blobs(names: dict[str, str]):
    """(path, content) of each blob; `names` is blob id -> path."""
    with subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        for blob, path in names.items():
            p.stdin.write(blob.encode() + b"\n")
            p.stdin.flush()
            head = p.stdout.readline().split()
            if len(head) != 3:
                raise RuntimeError(f"git has no content for {path}")
            data = p.stdout.read(int(head[2]))
            p.stdout.read(1)
            if head[1] == b"blob":
                yield path, data
        p.stdin.close()


def studio() -> Path | None:
    """The studio around this checkout, where the private files lie."""
    return next((p for p in HERE.parents if (p / "world-builder").is_dir() and (p / "projects").is_dir()), None)


def private_sizes() -> dict[int, list[Path]]:
    out: dict[int, list[Path]] = {}
    root = studio()
    for name in PRIVATE if root else ():
        for folder, _, files in os.walk(root / name):
            for f in files:
                if Path(f).suffix.lower() in KINDS:
                    path = Path(folder) / f
                    try:
                        out.setdefault(path.stat().st_size, []).append(path)
                    except OSError:
                        pass
    return out


def wrong(names: dict[str, str], ok: set[str], repo: str) -> list[tuple[str, str]]:
    found, private = [], None
    for path, data in blobs(names):
        pointer = POINTER.match(data)
        kind = Path(path).suffix.lower() in KINDS or pointer or data.startswith(MAGIC) or data[4:8] == b"ftyp"
        if not kind and not INSIDE.search(data):
            continue
        sha, size = (pointer[1].decode(), int(pointer[2])) if pointer else (hashlib.sha256(data).hexdigest(), len(data))
        if sha in ok:
            continue
        if path.startswith(FREE.get(repo, ("\0",))):
            private = private_sizes() if private is None else private
            if not any(hashlib.sha256(p.read_bytes()).hexdigest() == sha for p in private.get(size, ())):
                continue
            found.append((path, "is a copy of a private character file"))
        else:
            found.append((path, "is not approved" if kind else "has a picture inside that is not approved"))
    return found


def listed(rows: bytes) -> dict[str, str]:
    return {a[0]: a[1] for a in (r.split(" ", 1) for r in rows.decode(errors="replace").splitlines()) if len(a) == 2 and a[1]}


def report(found: list[tuple[str, str]]) -> int:
    if not found:
        return 0
    print("\nStopped: this would put pictures or 3D files into a public repository that nobody has approved.\n", file=sys.stderr)
    for path, why in sorted(set(found))[:40]:
        print(f"  {path} {why}", file=sys.stderr)
    if len(set(found)) > 40:
        print(f"  and {len(set(found)) - 40} more", file=sys.stderr)
    print(f"""
Character masters, sheets, rolls, normals, depth and any unclothed figure, clay too, go to the private thrum-characters. Take them out of every commit, not only the last.
Something else, and you know what it shows:
  python3 {HERE} approve <file> --shows "<what it shows>"     and commit {LIST}
Never go around this with --no-verify.""", file=sys.stderr)
    return 1


def push(remote: str, url: str) -> int:
    repo = url.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1].rsplit(":", 1)[-1]
    found = []
    for line in sys.stdin.read().splitlines():
        _, new, _, old = line.split()
        if new == NONE:
            continue
        known = [f"^{old}"] if old != NONE and subprocess.run(["git", "cat-file", "-e", old], capture_output=True).returncode == 0 else []
        names = listed(git("rev-list", "--objects", new, *known, "--not", f"--remotes={remote}"))
        own = HERE.parents[1] / LIST if repo == "thrum-world-builder" else None
        ok = approved(at(new)) | approved(own.read_bytes() if own and own.is_file() else None)
        found += wrong(names, ok, repo)
    return report(found)


def check() -> int:
    url = git("remote", "get-url", "origin").decode().strip()
    rows = (r.split("\t", 1) for r in git("ls-tree", "-r", "-z", "HEAD").decode().split("\0") if r)
    names = {m.split()[2]: p for m, p in rows if m.split()[1] == "blob"}
    return report(wrong(names, approved(at("HEAD")), url.removesuffix(".git").rsplit("/", 1)[-1]))


def approve(files: list[str], shows: str) -> int:
    top = Path(git("rev-parse", "--show-toplevel").decode().strip())
    if len(shows.split()) < 3:
        print("Say in a few words what it shows.", file=sys.stderr)
        return 1
    path, private = top / LIST, private_sizes()
    kept = json.loads(path.read_text()) if path.is_file() else {"about": "Pictures and 3D files that may be public, by content. See tools/public_pictures.py in world-builder.", "files": {}}
    for f in map(Path, files):
        data = f.read_bytes()
        pointer = POINTER.match(data)
        sha = pointer[1].decode() if pointer else hashlib.sha256(data).hexdigest()
        if any(hashlib.sha256(p.read_bytes()).hexdigest() == sha for p in private.get(len(data), ())):
            print(f"{f} is a copy of a private character file and is not approved.", file=sys.stderr)
            return 1
        kept["files"][f.resolve().relative_to(top.resolve()).as_posix()] = {"sha256": sha, "shows": shows}
    kept["files"] = dict(sorted(kept["files"].items()))
    path.write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")
    return 0


HOOK = """#!/bin/sh
# No unapproved pictures in a public repository: world-builder/tools/public_pictures.py
refs=$(cat)
guard="{guard}"
[ -f "$guard" ] || {{ echo "pre-push: $guard is missing, so pictures cannot be checked. Nothing was pushed." >&2; exit 1; }}
[ -z "$refs" ] || printf '%s\\n' "$refs" | python3 "$guard" push "$@" || exit 1
[ -z "$refs" ] || ! command -v git-lfs >/dev/null 2>&1 || printf '%s\\n' "$refs" | git lfs pre-push "$@"
"""


def install() -> int:
    root = studio()
    here = HERE.parents[1]
    for repo in [here, *([root / n for n in ("engine", "assets", "projects/showcases")] if root else [])]:
        if not (repo / ".git").exists():
            continue
        hook = Path(git("rev-parse", "--path-format=absolute", "--git-path", "hooks/pre-push", repo=repo).decode().strip())
        text = hook.read_text() if hook.is_file() else ""
        if text and "public_pictures.py" not in text and "git lfs pre-push" not in text:
            print(f"{repo.name}: has a push hook of its own, left as it is: {hook}", file=sys.stderr)
            return 1
        hook.parent.mkdir(parents=True, exist_ok=True)
        hook.write_text(HOOK.format(guard=HERE))
        hook.chmod(0o755)
        print(f"{repo.name}: guarded")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    s.add_parser("check"), s.add_parser("install")
    a = s.add_parser("approve")
    a.add_argument("files", nargs="+")
    a.add_argument("--shows", required=True)
    a = s.add_parser("push")
    a.add_argument("remote"), a.add_argument("url")
    o = p.parse_args()
    sys.exit({"check": check, "install": install, "approve": lambda: approve(o.files, o.shows), "push": lambda: push(o.remote, o.url)}[o.do]())
