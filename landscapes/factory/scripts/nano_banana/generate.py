"""Generate one cached source PNG from a recipe. The default is an offline plan."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
if __package__:
    from . import client
else:
    import client


def digest(data):
    return hashlib.sha256(data).hexdigest()


def generate(recipe, cache, source=None, submit=False):
    data = source.read_bytes() if source else None
    if data is not None and not data.startswith(client.PNG):
        raise ValueError("Reference must be PNG.")
    spec = json.loads(recipe.read_text())
    if not isinstance(spec, dict) or set(spec) - {"prompt", "size", "transparent"}:
        raise ValueError("Unexpected recipe fields.")
    prompt = spec.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Provide a non-empty prompt.")
    size = spec.get("size", "1K")
    transparent = spec.get("transparent", False)
    if size not in ("1K", "2K", "4K", "8K") or type(transparent) is not bool:
        raise ValueError("Check image size and transparency.")
    job = dict(model=client.MODEL, revision=client.REVISION, prompt=prompt,
               size=size, transparent=transparent, aspect="1:1",
               source=digest(data) if source else None)
    encoded = json.dumps(job, sort_keys=True, indent=2).encode()
    folder = cache / digest(encoded)
    output, receipt = folder / "image.png", folder / "receipt.json"
    if receipt.exists():
        if ((folder / "request.json").read_bytes() != encoded or
                json.loads(receipt.read_text())["sha256"] != digest(output.read_bytes())):
            raise ValueError("Changed cache entry. Inspect it before proceeding.")
        return output
    if folder.exists():
        raise client.SetupError("Unresolved image job. Check provider activity before retrying.")
    if not submit:
        return f"Dry run, no upload or charge. {size} {client.MODEL} -> {output}"
    key = client.credential()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "request.json").write_bytes(encoded)
    raw, interaction = client.image(key, prompt, data, transparent=transparent, size=size)
    output.write_bytes(raw)
    receipt.write_text(json.dumps({"id":interaction, "sha256":digest(raw)}, indent=2))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--source", type=Path, help="PNG uploaded only with --submit on cache miss")
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parents[3] / "tmp/generations/nano-banana")
    parser.add_argument("--submit", action="store_true", help="Allow one paid call on cache miss")
    try:
        print(generate(**vars(parser.parse_args())))
    except (client.SetupError, ValueError, OSError) as exc:
        sys.exit(str(exc))
