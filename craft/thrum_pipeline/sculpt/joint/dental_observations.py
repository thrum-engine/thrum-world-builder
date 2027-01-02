"""Prepare calibrated crown observations from a completed mouth fit.

The bared views are part of the fit. Other expressions get their own lens and
jaw pose with the tooth shape held fixed. All jaws are relative to the closed
bite. The local animation build uses only its selected sheet and speech archive.
The full picture workflow can also provide previously fitted smile films.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ...contract import ROOT
from .mocap.recording import writing
from .mouth import Arches, Dental, landmarks, spin
from .teeth import SEEN, Fit, Moves, View


def lower_to(centre: np.ndarray, bite: np.ndarray, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World transform from the closed lower arch to the photographed jaw."""
    def placed(step):
        if step.shape != (6,) or not np.isfinite(step).all():
            raise ValueError("A jaw pose needs three translations in mm and three turns in degrees")
        rotation = spin(np.deg2rad(step[3:]))
        return rotation, centre + step[:3] * 1e-3 - rotation @ centre

    r0, t0 = placed(bite)
    r1, t1 = placed(pose)
    r = r1 @ r0.T
    return r, t1 - r @ t0


def stills(fit: Fit, source, views):
    from .mouth_fit import picture

    used = {str(n): i for i, n in enumerate(source["names"])}
    for row in views:
        key = row["name"]
        shot = picture(fit, ROOT / row["picture"], row["together"])
        if key in used:
            i = used[key]
            view = View(source["R"][i], source["t"][i], float(source["f"][i]),
                        source["z"][i], source["low"][i])
            support = row["support"]
        else:
            view = fit.run([shot], plan=((None, 6),), teeth_sd=(1.5, 1.5), frozen=True, lens_sd=60.)[0]
            view = fit.run([shot], plan=((.8, 3), (.6, 2)), views=[fit.place_jaw(shot, view)],
                           frozen=True, lens_sd=60.)[0]
            support = fit.support([shot], [view])[1].get(shot.name, 9.)
        r, t = lower_to(fit.cl, fit.bite, view.low)
        obs = dict(name=key, picture=row["picture"], size=row["size"], corner=list(shot.corner),
                   R=view.R.tolist(), t=view.t.tolist(), f=float(view.f), low_R=r.tolist(), low_t=t.tolist(),
                   together=bool(row["together"]), used=row["used"], support=support)
        yield obs, fit.opening(shot, teeth=True)


def filmed(fit: Fit, manifest: Path):
    from PIL import Image
    from .mouth_film import shot

    folder = manifest.with_name("film")
    with np.load(folder / "moments.npz") as plan:
        points = {(str(a), int(b)): i for i, (a, b) in enumerate(zip(plan["film"], plan["frame"]))}
        for row in json.loads(manifest.read_text()):
            if row["support"] > 1.3 or "smile" not in row["film"]:
                continue
            i = points[row["film"], row["frame"]]
            path = folder / f"{row['film']}_{row['frame']:03d}_film.jpg"
            with Image.open(path) as image:
                s = shot(path.stem.removesuffix("_film"), np.asarray(image.convert("RGB")), float(plan["lens"][i]),
                         plan["points"][i], plan["unsure"][i], fit)
            c = row["camera"]
            r, t = lower_to(fit.cl, fit.bite, fit.arc(np.array([row["open"]]))[0])
            obs = dict(name=s.name, picture=str(path.relative_to(ROOT)), size=[896, 896], corner=list(s.corner),
                       R=np.asarray(c["R"]).reshape(3, 3).tolist(), t=c["t"], f=c["f"],
                       low_R=r.tolist(), low_t=t.tolist(), together=False, used=False,
                       support=row["support"], film=True, open=row["open"])
            # Preserve the aperture mask scale used by the original smile fits.
            yield obs, fit.opening(s) * 4


def prepare(actor: str, home: Path, out: Path, *, include_films: bool = False):
    from .model import Skin
    from .mouth_data import Character

    skin = Skin()
    dental = Dental(skin.adapter)
    arches = Arches(dental).allow_single(SEEN).allow_arch()
    ch = Character.load(skin, dental, actor, home)
    fit = Fit(skin, dental, arches, ch.v, Moves(skin.adapter, landmarks(skin.adapter)[1]))
    folder = ROOT / "workspace/studies/mouth/real" / actor
    with np.load(folder / "joint.npz") as source:
        for key in ("tau", "up", "bite", "H"):
            setattr(fit, key, source[key])
        mesh = dict(teeth=source["teeth"], quads=arches.quads, number=arches.number, lower=arches.lower,
                    enamel=arches.enamel, count=arches.count, coarse=arches.coarse, uv=arches.uv,
                    cl=fit.cl, cu=fit.cu, up=fit.up, bite=fit.bite, jaw_joint=fit.jaw.joint,
                    jaw_pivot=fit.jaw.pivot, x=ch.x.astype(np.float32), skin_quads=skin.quads)
        observations = list(stills(fit, source, json.loads((folder / "views.json").read_text())))
    films = ROOT / "workspace/studies/teeth/real" / actor / "films.json"
    if include_films and films.is_file():
        observations.extend(filmed(fit, films))

    rows, masks = [], {}
    for row, aperture in observations:
        key = row["name"]
        if key in masks or not np.isfinite(aperture).all():
            raise ValueError(f"Duplicate or invalid mouth observation {key}")
        masks[key] = np.minimum(aperture, 250).astype(np.uint8)
        rows.append(row)
        print(key, row["support"], flush=True)
    if not rows:
        raise ValueError(f"No dental observations for {actor}")
    payload = json.dumps(rows, allow_nan=False).encode()
    with writing(out / "base_mesh.npz") as f:
        np.savez_compressed(f, **mesh)
    with writing(out / "base_open.npz") as f:
        np.savez_compressed(f, **masks)
    with writing(out / "base.json") as f:
        f.write(payload)
    print(len(rows), "pictures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject", help="<actor>=<workspace>/<version>")
    parser.add_argument("destination", type=Path, help="Directory for base.json and the two NPZ files")
    parser.add_argument("--films", action="store_true", help="Include the original picture build's smile films")
    args = parser.parse_args()
    actor, home = args.subject.split("=", 1)
    prepare(actor, ROOT / "workspace/joint" / home, args.destination, include_films=args.films)


if __name__ == "__main__":
    main()
