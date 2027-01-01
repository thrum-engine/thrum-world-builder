"""Twenty-six people reading aloud, for the sound finder to learn from: Mini LibriSpeech (openslr.org/31, CC BY 4.0), read straight from its archive.

It teaches what an m or an s looks like in anybody's speech. No voice is made from it.
"""

from __future__ import annotations

import subprocess
import tarfile
from collections import defaultdict

import numpy as np

from ....contract import ROOT
from .align import Speech

ARCHIVE = ROOT / "workspace" / "downloads" / "mini_librispeech" / "dev-clean-2.tar.gz"
HZ = 16000


def readers(each: int = 12, shortest: float = 2.0, longest: float = 9.0) -> list[Speech]:
    """Up to `each` sentences of every reader, the short ones first."""
    if not ARCHIVE.exists():
        raise SystemExit(f"The sound finder learns from {ARCHIVE.name}, 120 MB, from https://www.openslr.org/31/. Put it into {ARCHIVE.parent}.")
    said, sound = {}, {}
    with tarfile.open(ARCHIVE) as tar:  # read in order, once
        for f in tar:
            name = f.name.rsplit("/", 1)[-1]
            if name.endswith(".trans.txt"):
                said |= dict(line.split(" ", 1) for line in tar.extractfile(f).read().decode().splitlines())
            elif name.endswith(".flac"):
                sound[name[:-5]] = tar.extractfile(f).read()
    size = {k: int.from_bytes(v[18:26], "big") & (1 << 36) - 1 for k, v in sound.items()}  # how many samples: in the head of every FLAC file
    by, out = defaultdict(list), []
    for k in sorted(sound, key=size.get):
        if shortest <= size[k] / HZ <= longest and len(by[k.split("-")[0]]) < each:
            by[k.split("-")[0]].append(k)
    for who, names in by.items():
        for k in names:
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(HZ), "pipe:1"], input=sound[k], capture_output=True, check=True).stdout
            try:
                out.append(Speech.of(np.frombuffer(raw, "<i2").astype(np.float32) / 32768, HZ, {"text": said[k].capitalize()}, f"reader {who}"))
            except KeyError:
                continue  # a name the dictionary does not know
    return out
