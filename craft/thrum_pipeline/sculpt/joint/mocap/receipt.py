"""Compare two verified animation builds without walking the build caches.

Run this module with two receipt.json paths. --transfer checks the shared
body performances across different joint layouts. Face, voice and wardrobe
belong to each actor independently.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile


def child(folder: Path, name: str) -> Path:
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Expected a local viewer filename, got {name!r}")
    return folder / name


def speech(web: Path, actor: str, captured: bool):
    folder = child(web/"public/lab/speech", actor if captured else actor.rsplit("-v", 1)[0])
    book = folder/"speech.json"
    yield book
    for take in json.loads(book.read_text())["takes"]:
        yield child(folder, take["file"])
        if face := take.get("face", {}).get("file"):
            yield child(folder, face)
    if captured:
        movies = child(web/".local-reference", actor)
        yield movies/"index.json"
        for main in json.loads((movies/"index.json").read_text()).values():
            for row in (main, *main.get("alternates", [])):
                yield child(movies, row["file"])


def collect(web: Path, verified: dict, *, voice: bool = False) -> dict:
    """Hash only this build's referenced products. Ignore optional additions."""
    actor = verified["actor"]
    public = web/"public"
    rig = child(public/"actors", actor)
    lab = public/"lab"
    files = [rig/f for f in ("actor.json", "character.glb", "flesh.bin", "flesh.json")]
    if (rig/"shaved.bin").is_file():
        files.append(rig/"shaved.bin")
    files.extend(lab/"softbody"/actor/f for f in ("flesh.bin", "flesh.json"))
    if verified.get("tissue"):
        files.append(lab/"playground"/f"tissue-{actor}.bin")
    motion = lab/"motion"/actor
    files.append(motion/"clips.json")
    files.extend(child(motion, row["file"]) for row in json.loads((motion/"clips.json").read_text()))
    if movies := verified.get("motion_movies"):
        folder = web/".local-reference"/actor/"motion"
        files.append(folder/"index.json")
        files.extend(child(folder, name) for name in movies.values())
    wear = lab/"clothing"/actor
    wardrobe = json.loads((wear/"wardrobe.json").read_text())
    sets = [item for item in wardrobe["sets"] if item["id"] in ("base", "sport")]
    if sorted(row["id"] for row in sets) != ["base", "sport"]:
        raise ValueError("Missing or repeated wardrobe entry")
    for item in sets:
        files.extend(child(wear, item["file"]+ext) for ext in (".bin", ".json"))
        if (svg := child(wear, item["file"]+".svg")).is_file():
            files.append(svg)
    if "expressions" in verified:
        face = lab/"expressions"/actor
        files.extend(face/f for f in ("face.bin", "face.json"))
        files.extend(child(face/"pictures", name+".jpg") for name in (*verified["expressions"], "Calm"))
        files.extend(lab/"living"/actor/f for f in ("own.json", "own.bin", "lines.webp", "moods.webp"))
        mouth = lab/"mouth"/actor
        files.extend(mouth/f for f in ("average.bin", "average.json", "fitted.bin", "fitted.json", "lips.png"))
        # The measured resting geometry and closure live in this file. Without
        # them the film displacements would be added to a different mouth.
        if json.loads((mouth/"fitted.json").read_text()).get("registration", {}).get("master"):
            files.append(mouth/"portrait.json")
    if "captures" in verified or voice:
        files.append(lab/"speech/lips.json")
        files.extend(speech(web, actor, "captures" in verified))
    digests = {}
    for path in sorted(set(files)):
        with path.open("rb") as stream:
            digests[path.relative_to(web).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(schema=1, verified=verified, wardrobe=sets, files=digests)


def write(path: Path, report: dict | list):
    """Keep the previous successful snapshot until the replacement is complete."""
    content = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        out.write(content)
    Path(out.name).replace(path)


def differences(a: dict, b: dict) -> list[str]:
    left, right = a["files"], b["files"]
    result = []
    for key in sorted(left.keys() | right.keys()):
        if left.get(key) != right.get(key):
            kind = "added" if key not in left else "removed" if key not in right else "changed"
            result.append(f"{kind} {key}")
    for key in ("verified", "wardrobe"):
        if a.get(key) != b.get(key):
            result.append(f"changed {key}")
    return result


def transfer(a: dict, b: dict) -> list[str]:
    """Only the receiving dimensions and fitted motion may differ."""
    if a["body"] == b["body"] or a["skeleton"] == b["skeleton"]:
        raise ValueError("These builds use the same body or rest joints. Test a different skeleton.")
    left, right = a["transfers"], b["transfers"]
    if not left or left.keys() != right.keys():
        raise ValueError("Different or absent measured body performances")
    for name in left:
        def fixed(report):
            return {k:v for k,v in report["transfers"][name].items() if k != "scale"}
        if (not left[name].get("track") or name not in a["tracks"] or name not in b["tracks"]
                or fixed(a) != fixed(b)):
            raise ValueError(f"Missing clip or changed recording, views or timing for {name}")
    return sorted(left)


def read(path: Path):
    row = json.loads(path.read_text())
    if row.get("schema") != 1 or not row.get("files") or not row["verified"].get("body"):
        raise ValueError(f"Not an animation receipt: {path}")
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    try:
        if args.first.samefile(args.second):
            raise ValueError("Supply two different build receipts")
        old, new = read(args.first), read(args.second)
        if args.transfer:
            same = transfer(old["verified"], new["verified"])
            print("Different rest joints. Matched recordings:", ", ".join(same))
        elif changes := differences(old, new):
            raise SystemExit("\n".join(changes))
        else:
            print(len(new["files"]), "viewer files, wardrobe and verification matched")
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(str(exc))
