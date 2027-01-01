"""Render or verify one offline bank and optionally install its mono cues."""

import argparse
import json
from pathlib import Path

from . import build, install, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", nargs="?", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Generated bank directory")
    parser.add_argument("--verify", action="store_true", help="Check a built bank without regenerating")
    parser.add_argument("--install", type=Path, help="Destination game assets/sounds directory")
    args = parser.parse_args()
    if args.verify == bool(args.recipe):
        parser.error("Provide a recipe or --verify")
    manifest = verify(args.out) if args.verify else build(json.loads(args.recipe.read_text()), args.out)
    if args.install:
        install(args.out, args.install)
    print(json.dumps({"id": manifest["id"], "cues": len(manifest["cues"]), "mixes": list(manifest["mixes"]),
                      "pcm_bytes": manifest["pcm_bytes"], "manifest": str(args.out / "manifest.json"),
                      "installed": bool(args.install)}))


if __name__ == "__main__":
    main()
