"""Short JSON responses for both the Craft launcher and the agent bridge."""
import json
import sys

from .recipe import families
from .workflow import make


def command(o):
    try:
        if o.action == "recipes":
            result = families(o.family)
        elif o.action == "prepare":
            from .prepare import from_lock
            result = from_lock(o.root, o.identifier, o.family, o.reference, pin=o.pin, overrides=o.overrides)
        elif o.action == "release":
            from .release import prepare
            result = prepare(o.brief, o.directory, approval=o.approval, dest=o.dest,
                             size=o.size, samples=o.samples)
        else:
            result = make(o.brief, o.directory, stage=o.stage, mount=o.mount, size=o.size,
                          samples=o.samples, root=getattr(o, "root", None))
    except (OSError, ValueError, KeyError) as err:
        print(json.dumps(dict(passed=False, error=str(err)[:1700], calls=0)))
        raise SystemExit(2) from err
    print(json.dumps(result, indent=2, allow_nan=False))
    if result.get("passed") is False:
        raise SystemExit(2)


if __name__ == "__main__":
    # The world MCP only uses this entry point. Its input names a recipe below
    # the configured project. It can never supply an executable or a job path.
    import os
    from argparse import Namespace
    from pathlib import Path
    from ...reference_studio.store import below, segment

    os.environ["THRUM_OFFLINE"] = "1"
    params = json.load(sys.stdin)
    root = Path(params["game"]).resolve(strict=True)
    job = segment(params["id"])
    if params["stage"] == "prepare":
        command(Namespace(action="prepare", root=root, identifier=job, family=params["family"],
                          reference=params.get("reference"), pin=params.get("pin"), overrides=params.get("overrides")))
        raise SystemExit(0)
    command(Namespace(
        action="make", root=root,
        brief=below(root, "world", "concepts", job + ".json"),
        directory=below(root, "build", "grove", "studies", job),
        stage=params["stage"], size=params.get("size", 384), samples=params.get("samples", 10),
        mount=root if params["stage"] in ("review", "build", "verify") else None,
    ))
