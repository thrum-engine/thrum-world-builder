"""Opt-in offline launcher. Bind only to loopback, without watching active files."""
import argparse
from pathlib import Path

from ..contract import ROOT
from . import launch


def main():
    parser = argparse.ArgumentParser(description="Run Reference Studio with world and kit briefs")
    parser.add_argument("--workspace", type=Path, default=ROOT / "workspace", help="Authoring root")
    parser.add_argument("--game", type=Path, help="Optional game root for explicit reference exports")
    parser.add_argument("--port", type=int, default=5210, help="Local port for this session")
    args = parser.parse_args()
    launch(args.workspace, args.game, args.port)


if __name__ == "__main__":
    main()
