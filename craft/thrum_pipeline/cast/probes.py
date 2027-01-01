"""Gait, sole, bill and wing measurements on the delivered runtime bytes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from ..verify.pose import Performance
from .motion import SIDES


def _stance(pose, points, side, stride):
    shoe = pose.carry(side + "Foot", points)
    # A planted patch must stop in world space even as the entity moves.
    t = pose.time / pose.time[-1]
    phase = (t + (.5 if side == "Right" else 0)) % 1.
    planted = phase <= .58 + 1e-6 if stride else np.ones(len(phase), bool)
    shoe[:, :, 2] += stride * phase[:, None]
    heights = shoe[:, :, 1].min(1)
    movement = np.ptp(shoe[planted], axis=0)
    return dict(
        contact_drift_mm=float(1000 * np.linalg.norm(movement, axis=1).max()),
        contact_height_mm=float(1000 * abs(heights[planted]).max()),
        floor_mm=float(1000 * heights.min()),
        clearance_mm=float(1000 * heights.max()),
    )


def _bill(actor, pose):
    tips = []
    for bone in ("Head", "Mandible"):
        points = actor.rigid[bone]
        tips.append(pose.carry(bone, points[points[:, 2] >= points[:, 2].max() - .001]))
    bill = np.concatenate(tips, axis=1)
    heights = bill[:, :, 1].min(1)
    return dict(strike_height_m=float(heights.min()),
                strike_seconds=float(pose.time[heights.argmin()]))


def _flight(actor, pose):
    points = []
    for joint in actor.rigid:
        if "Primary" in joint:
            points.append(pose.carry(joint, actor.rigid[joint]))
    span = np.concatenate(points, axis=1)
    return dict(
        wingspan_m=float(np.ptp(span[:, :, 0], axis=1).max()),
        stroke_m=float(np.ptp(span[:, :, 1], axis=0).max()),
        feet_trail_m=float(min((pose.pivots("Pelvis")[:, 2] - pose.pivots(side + "Foot")[:, 2]).min()
                               for side, _ in SIDES)),
    )


def measure(path, recipe):
    actor = Performance(path)
    human = recipe["builder"] == "worker"
    expected = {"Idle", "Walk", "Wave"} if human else {"Watch", "Fish", "Fly"}
    if set(actor.takes) != expected:
        raise ValueError("Actor clips disagree with its rig family")
    report = {}
    for name in actor.takes:
        pose = actor.sample(name)
        result = dict(seconds=float(pose.time[-1]), samples=len(pose.time),
                      peak_turn_degrees=pose.max_turn)
        if name == "Fly":
            result.update(_flight(actor, pose))
            size = recipe["scale"]
            if (result["wingspan_m"] < 1.65 * size or result["stroke_m"] < .95 * size
                    or result["feet_trail_m"] < .4 * size):
                raise ValueError(f"Flight stalled: {result}")
        else:
            stride = recipe["stride"] if name == "Walk" else 0.
            for side, _ in SIDES:
                points = actor.rigid[side + "Foot"]
                sole = points[points[:, 1] < .012]
                if not len(sole):
                    raise ValueError(f"No {side} sole")
                m = _stance(pose, sole, side, stride)
                if (m["contact_drift_mm"] >= 10 or m["contact_height_mm"] > 3 or m["floor_mm"] < -3
                        or (stride and m["clearance_mm"] < 45)):
                    raise ValueError(f"{name} {side} contact failure: {m}")
                result[side] = m
            if name == "Fish":
                result.update(_bill(actor, pose))
                if not 0 <= result["strike_height_m"] <= .1:
                    raise ValueError(f"Strike outside the shallows: {result}")
        report[name] = result
    return report


def figure_probe(thrum, model, stride):
    """Run the public SDK's own gait detector on an isolated one-actor project."""
    with TemporaryDirectory(prefix="cast-figure-") as work:
        root = Path(work)
        assets = root / "assets"
        assets.mkdir()
        (root / "Cargo.toml").write_text(
            '[package]\nname="cast-probe"\nversion="0.1.0"\nedition="2024"\n[workspace]\n'
        )
        shutil.copyfile(model, assets / model.name)
        sidecar = model.with_suffix(".figure.ron")
        if sidecar.exists():
            shutil.copyfile(sidecar, assets / sidecar.name)
        env = dict(os.environ, THRUM_OFFLINE="1", CARGO_NET_OFFLINE="true")
        env.setdefault("THRUM_HOME", str(root / "thrum-home"))
        job = subprocess.run([str(Path(thrum).resolve()), "figure", "--message-format", "json"],
                             cwd=root, env=env, check=True, stdout=subprocess.PIPE, timeout=90)
        report = json.loads(job.stdout)
        actor, = report["models"]
        walk, = [c for c in actor["clips"] if c["used_as"] == "gait"]
        if (not report["success"] or actor["missing"] or len(actor["legs"]) != 2 or
                walk["name"] != "Walk" or abs(walk["speed"] - stride) >= .01 or
                not 0 <= walk["slides"] < .01):
            raise ValueError(f"Public SDK gait did not pass: {report}")
        return report
