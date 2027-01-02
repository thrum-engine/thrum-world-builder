"""Join the same master, registered films and fitted GLB for an actor.

The average bite supplies only the indexing of the external face. The
finished bite changes the lining and can change that index set, so solve
again on the final vertex table and store displacements in body order.
No master data is inferred from filenames, redraws or another character.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import mouth_registration as geom


def crop(view):
    x, y, w, h = view["crop"]
    width, height = view["original"]
    panel = np.asarray(view["panel"][-2:])
    if min(x, y) < 0 or min(w, h, *panel) <= 0 or x + w > width or y + h > height:
        raise ValueError("Invalid master panel crop")
    return (x, y, x + w, y + h), panel / [w, h]


def photograph(master, slate, lips):
    """Express the full resolution contact line and pigment in panel pixels."""
    view, side = slate["views"]
    if (
        Path(lips["portrait"]).resolve() != (master / "head.png").resolve()
        or Path(lips["picture"]).resolve() != (master / "head.png").resolve()
    ):
        raise ValueError("Measure the closed mouth and its texture on the verified master")
    _, s = crop(view)
    box, r = crop(side)
    with Image.open(master / "head.png") as face, Image.open(master / "profile.png") as profile:
        if face.size != tuple(view["original"]) or profile.size != tuple(side["original"]):
            raise ValueError("Master dimensions disagree with the recorded slate")
        later = np.asarray(profile.crop(box).convert("RGB"))
    a, b = (np.asarray(lips["line_ends"]) * view["original"] - view["crop"][:2]) * s
    high = np.asarray(lips["line"])
    want = np.linspace(a, b, len(high))
    extent = (b[0] - a[0]) * s[1] / s[0]
    want[:, 1] -= high * extent
    red = np.asarray(lips["red"]) * extent
    soft = np.asarray(lips["soft"]) * extent
    if (
        want.shape != (33, 2)
        or red.shape != (2, 33)
        or soft.shape != red.shape
        or not np.isfinite(np.r_[want.T, red, soft]).all()
        or extent <= 0
        or np.any(want < 0)
        or np.any(want >= view["panel"][-2:])
    ):
        raise ValueError("Invalid portrait line, pigment or panel coordinates")
    return dict(want=want, red=red, soft=soft, left=side["yaw"] > 0, side=later, profileScale=r,
                front_master=master / "head.png", full_contact=want / s + view["crop"][:2])


def surface(x, tri, a):
    """Read the exact rendered vertices, including splits at UV seams."""
    v = a["vertex"].reshape(-1).astype(int)
    if not len(v) or np.any(v < 0) or np.any(v >= len(x)) or len(np.unique(v)) != len(v):
        raise ValueError("Mouth region does not match the body")
    imap = np.full(len(x), -1)
    imap[v] = np.arange(len(v))
    f = imap[tri]
    f = f[np.all(f >= 0, axis=1)]
    pos = x[v] + a["shift"][:, :3].astype(float) * 1e3
    _, indices = np.unique(x[v], axis=0, return_inverse=True)
    edge = imap[a["lip_vertex"]]
    if edge.shape != (2, 33, 2) or np.any(edge < 0) or not len(f):
        raise ValueError("The lip rim must be entirely inside the working surface")
    return dict(
        pos=pos,
        skin=indices,
        faces=f,
        follow=a["follow"],
        inside=a["ink"][:, 0] > 0,
        vertex=v,
        edge=edge,
        share=a["lip_share"].reshape(2, -1, 1),
    )


def unpack(index, raw):
    fields = ("vertex", "lip_vertex", "lip_share", "follow", "shift", "ink")
    return {
        k: np.frombuffer(raw, a["type"], int(np.prod(a["shape"])), a["at"]).reshape(a["shape"])
        for k in fields
        for a in (index[k],)
    }


def recordings(actor, rest, library, page, cache, *, sources=None):
    """One calibrated camera pair per master, with all independent readings."""
    from .speech import binding, capture, master, observations, registration, replay

    manifest = json.loads((library / "takes.json").read_text())
    refs = replay.files(binding.family(actor), library, manifest)
    if "master" not in manifest:
        raise ValueError("Attach the two original portraits to the accepted recordings")
    pair = library / "master" / capture.safe(manifest["master"])
    book = json.loads((page / "speech.json").read_text())
    binding.check(book, actor, rest)
    by_source = {capture.key_for(m, s): (m, s) for m, s in refs.values()}
    rows = {}
    mounts = []
    for take in book["takes"]:
        face = take.get("face", {})
        meta = face.get("capture", {})
        key = meta.get("source")
        if not key:
            continue
        if key in rows:
            here = np.asarray(face["mouth"])
            first = np.asarray(rows[key])
            if here.shape != first.shape or not np.array_equal(here[:, 1:], first[:, 1:]):
                raise ValueError("Retimed voice changed recorded lip samples")
            continue
        if key not in by_source or not meta.get("registered"):
            raise ValueError("Unregistered reading or unknown master film")
        movie, camera = by_source[key]
        slate = json.loads(camera.read_text())
        master.verify(pair, slate)
        track = observations.root(cache, meta) / (capture.safe(face["film"]) + "_clean.npz")
        views = registration.calibrated(track, rest, meta["projection"])
        if len(views) != 2 or any(
            list(v.size[::-1]) != c["panel"][-2:] for v, c in zip(views, slate["views"], strict=True)
        ):
            raise ValueError("Camera dimensions do not match the master panels")
        rows[key] = face["mouth"]
        if sources is not None:
            from .speech import lip_capture
            panels = tuple(tuple(view["panel"]) for view in slate["views"])
            sources[key] = lip_capture.Source(
                movie, track, panels, meta["projection"], np.asarray(face["mouth"], float), rest
            )
        # The same two source images open every take. Prefer the least
        # reprojection error on rigid landmarks and make ties deterministic.
        score = sum(v.error**2 for v in views)
        if not np.isfinite(score):
            raise ValueError("Invalid camera registration")
        mounts.append((score, key, slate, np.stack([v.matrix for v in views])))
    if not mounts:
        raise ValueError("No master exposure for the fitted rig")
    _, key, slate, matrices = min(mounts, key=lambda x: x[:2])
    return pair, slate, matrices, list(rows.values()), key


@dataclass
class Master:
    actor: str
    position: np.ndarray
    triangles: np.ndarray
    picture: dict
    matrices: np.ndarray
    readings: list
    report: dict
    sources: dict | None = None

    @classmethod
    def load(cls, ch, library, lines):
        from ...contract import ROOT
        from .form import shown
        from .filmed import KEEP
        from .motion_check import Glb

        page = ROOT / "web/public/lab/speech" / ch.name
        sources = {}
        pair, slate, matrices, readings, key = recordings(
            ch.name, shown(ch.home), library, page, KEEP, sources=sources
        )
        photo = photograph(pair, slate, json.loads(lines.read_text()))
        body = Glb(ROOT / "web/public/actors" / ch.name / "character.glb")
        primitive = body.mesh("Body")["primitives"][0]
        x = body.read(primitive["attributes"]["POSITION"]).astype(float) * 1e3
        tri = body.read(primitive["indices"]).reshape(-1, 3)
        return cls(ch.name, x, tri, photo, matrices, readings, dict(master=pair.name, exposure=key), sources)

    def fit(self, raw, arrays, count):
        if len(self.position) != count:
            raise ValueError("Body changed since the dental fit")
        d = surface(self.position, self.triangles, unpack(arrays, raw)) | self.picture
        p, stats = geom.solve(d, self.matrices)
        return d, p, stats

    def seat(self, average, teeth, crowns, log=print):
        """One rigid translation before recomputing the lining and bite."""
        from .mouth_seating import seat

        data = json.loads(average.with_suffix(".json").read_text())
        if data["character"] != self.actor or data["teeth"] != "average":
            raise ValueError("Wrong actor or provisional dental table")
        d, p, _ = self.fit(average.with_suffix(".bin").read_bytes(), data["arrays"], data["vertices"])
        origin = geom.arc(d, p)[:, 16].mean(0)
        step = seat(crowns, origin, self.readings, log)
        self.report["bite_shift_mm"] = step.round(4).tolist()
        moved = crowns.copy()
        moved[:, :3] += step
        return teeth + step * 0.001, moved

    def finish(self, pack, about):
        """Rebind on the actual seated bite and derive the pigment falloff."""
        from .mouth_field import binding
        from .mouth_closure import measure

        count = about["vertices"]
        blob = b"".join(pack.parts)
        d, p, stats = self.fit(blob, pack.index, count)
        result = geom.shape(d, p, self.actor, count) | geom.border(d, self.matrices, p)
        ends = geom.arc(d, p).mean(0)[[0, -1]]
        result["contact"] = measure(d["front_master"], d["full_contact"], ends[1, 0] - ends[0, 0])
        row, weights = binding(d["vertex"], d["faces"], p * 0.001, d["follow"], ~d["inside"], ends * 0.001)
        pack.add("lip_anchor", row)
        pack.add("lip_field", weights)
        if self.sources:
            from ...contract import ROOT
            from .mouth_meter import Meter
            from .mouth_performance import bind
            meter = Meter.load(self.actor, ROOT, about, blob, pack.index)
            tables = {k: np.frombuffer(blob, a["type"], int(np.prod(a["shape"])), a["at"])
                      for k, a in pack.index.items()
                      if k in {"reach_upper", "reach_lower", "edge_upper", "edge_lower"}}
            bind(pack, about, d, p, self.sources, tables, meter=meter)
        about["registration"] = self.report | stats
        return result
