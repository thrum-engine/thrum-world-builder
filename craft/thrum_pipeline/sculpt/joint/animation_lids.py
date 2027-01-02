"""Fit the studio's eyelid measurements to the newly exported skeleton.

The eye, lash, hair and portrait assets in the studio are read separately
by the viewer. Only the lid motion tables depend on the inverse bind of
this particular body.
"""
import argparse
import json
from pathlib import Path


def fit(workspace: Path, tag: str, actor: str, portrait: Path, shut: Path):
    from . import eyelids

    note = workspace/tag/"onto_cast.json"
    camera = None
    if note.is_file():
        source = json.loads(note.read_text())
        if source.get("picture") != portrait.stem:
            raise ValueError(f"{actor} does not match the studio's face alignment")
        camera = source["camera"]
    eyelids.build(workspace, tag, actor, portrait, shut=shut, camera=camera)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("tag")
    parser.add_argument("actor")
    parser.add_argument("portrait", type=Path)
    parser.add_argument("shut", type=Path)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    fit(**vars(args))


if __name__ == "__main__":
    main()
