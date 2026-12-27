"""Reproducible, relocatable archive. Include only manifested files."""
import gzip
import json
from pathlib import Path
import sys
import tarfile
import tempfile

root, out = map(Path, sys.argv[1:3])
if sys.argv[3:] == ["web"]:
    manifest = json.loads((root / "product.json").read_text())
    assert manifest["format"] == "grove-web-v1"
    names = ["product.json", *manifest["files"]]
else:
    manifest = json.loads((root / "manifest.json").read_text())
    names = ["manifest.json", "install.mjs"] + [
        part + "/" + name for part in ("runtime", "game") for name in manifest[part]
    ]
with tempfile.TemporaryDirectory(dir=out.parent) as temp:
    temp_file = Path(temp, "out")
    with temp_file.open("wb") as stream, gzip.GzipFile(
        filename="", mode="wb", fileobj=stream, mtime=0, compresslevel=5
    ) as gz, tarfile.open(fileobj=gz, mode="w|", format=tarfile.PAX_FORMAT) as tar:
        for name in sorted(names):
            assert not Path(name).is_absolute() and ".." not in Path(name).parts
            src = root / name
            assert src.is_file() and not src.is_symlink() and src.resolve().is_relative_to(root.resolve())
            head = tarfile.TarInfo(root.name + "/" + name)
            head.size = src.stat().st_size
            head.mode = 0o644
            with src.open("rb") as f:
                tar.addfile(head, f)
    temp_file.replace(out)
