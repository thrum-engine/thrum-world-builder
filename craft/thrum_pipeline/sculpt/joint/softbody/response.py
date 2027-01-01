"""Publish the fitted contact material, independently of the large joint bake.

    python -m thrum_pipeline.sculpt.joint.softbody.response ACTOR [ACTOR ...]
"""

from __future__ import annotations

import argparse
import gzip
import json
import tempfile
from pathlib import Path

import numpy as np

from . import rig
from .anatomy import KINDS, layers
from .cords import cords
from .core import CRAFT
from .material import Material, material
from .subject import Glb, Subject

HOME = CRAFT / "web/public/lab/playground"
ACTORS = CRAFT / "web/public/actors"
FORMAT = "thrum-tissue-1"


def columns(ch, lay, m: Material, routes: dict, lining: np.ndarray) -> dict[str, np.ndarray]:
    """One byte per property. Keep lengths as lengths until quantisation.
    The wider range of deep layers uses square-root coding at 0.13 m."""
    top = ch.top
    ids, w = top.hang
    src = top.source
    high = lambda x: (x[ids] * w).sum(1)[src]
    mm = lambda x: high(x) * 1000
    # Muscle indices are categorical. Choose both drivers at the most
    # influential corner of the cage. Keep their fractional coverage.
    driver = rig.muscles(lay, ch.sub.x)[ids[np.arange(len(ids)), w.argmax(1)][src]]
    data = dict(
        outer=mm(m.epidermis) / 0.6, dermis=mm(m.dermis) / 4,
        fat=np.sqrt(mm(m.fat) / 130), muscle=np.sqrt(mm(m.muscle) / 130),
        fascia=mm(m.fascia) / 130, organ=mm(m.visceral) / 28,
        bone=high(m.bone), tie=high(m.retinacula), nose=high(m.nasal),
        tendon=routes["cover"][src], route=(routes["route"][src] + 1) / 255,
        m0=driver[:, 0] / 255, w0=driver[:, 1], m1=driver[:, 2] / 255, w1=driver[:, 3],
        lining=lining.astype(float),
    )
    for k, v in data.items():
        if v.shape != src.shape or not np.isfinite(v).all() or v.min() < -1e-6 or v.max() > 1.00001:
            raise ValueError(f"{k} outside contact material format, {v.min()}..{v.max()}")
    return {key: np.rint(value * 255).astype(np.uint8) for key, value in data.items()}


def encode(head: dict, data: dict[str, np.ndarray]) -> bytes:
    a = json.dumps(head | dict(format=FORMAT, columns=list(data)), separators=(",", ":"), allow_nan=False).encode()
    return gzip.compress(a + b"\n" + b"".join(v.tobytes() for v in data.values()), compresslevel=6, mtime=0)


def publish(ch, lay, target: Path = HOME, *, routes=None, matter=None, glb=None) -> Path:
    from ..playground import publish_touch, pull_layout, touch_key

    sub = ch.sub
    uv, fallback = pull_layout()
    if target == HOME:
        publish_touch((uv, fallback))
    if glb is None:
        glb = ACTORS / sub.name / "character.glb"
    g = Glb(glb)
    attr = g.mesh("Body")["primitives"][0]["attributes"]
    if not np.array_equal(g.read(attr["TEXCOORD_0"]), uv):
        raise ValueError(f"{sub.name} does not have the expected body surface")
    r = routes if routes is not None else cords(ch, lay)
    m = matter if matter is not None else material(ch, lay, r)
    head = dict(source=sub.sha256, layout=touch_key(uv), vertices=len(uv), muscles=list(KINDS), routes=r["names"],
                center=m.support.center.tolist(), radii=m.support.radii.tolist())
    blob = encode(head, columns(ch, lay, m, r, fallback == 255))
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"tissue-{sub.name}.bin"
    if not path.is_file() or path.read_bytes() != blob:
        with tempfile.NamedTemporaryFile(dir=target, delete=False) as out:
            out.write(blob)
        temp = Path(out.name)
        try:
            temp.chmod(0o644)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


COLUMNS = tuple("outer dermis fat muscle fascia organ bone tie nose tendon route m0 w0 m1 w1 lining".split())


def verify(path: Path, source: str, uv: np.ndarray) -> int:
    """Reject stale, truncated, or misindexed material before the page opens it."""
    from ..playground import touch_key

    raw = gzip.decompress(path.read_bytes())
    header, data = raw.split(b"\n", 1)
    head = json.loads(header)
    n = len(uv)
    if (head.get("format") != FORMAT or head.get("source") != source or head.get("layout") != touch_key(uv)
            or head.get("vertices") != n or tuple(head.get("columns", ())) != COLUMNS or len(data) != len(COLUMNS) * n):
        raise ValueError(f"{path.name} does not match the dressed body")
    tables = dict(zip(COLUMNS, np.frombuffer(data, np.uint8).reshape(len(COLUMNS), n), strict=True))
    center = np.asarray(head["center"])
    radii = np.asarray(head["radii"])
    if (not n or center.shape != (3,) or radii.shape != (3,) or not np.isfinite(center).all()
            or not ((radii > 0) & (radii < 1)).all() or not tables["dermis"].all()
            or tables["route"].max() > len(head["routes"]) or tables["lining"].all()
            or max(tables["m0"].max(), tables["m1"].max()) >= 2 * len(head["muscles"])):
        raise ValueError(f"{path.name} has an invalid support or driver")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("actors", nargs="+")
    args = parser.parse_args()
    for actor in args.actors:
        path = ACTORS / actor / "character.glb"
        print(publish(*layers(Subject.load(path)), glb=path))


if __name__ == "__main__":
    main()
