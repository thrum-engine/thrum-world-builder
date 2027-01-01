"""Does the page light a head the way light does? The same head under the same lamp, once by the page and once by a path tracer (Blender's Cycles), both in skin of one colour.

    python -m thrum_pipeline.sculpt.joint.light_truth <id> [--picture head_front] [--out folder]

`skin_meter.py` believes the page when it says how light a place is. Where that is wrong, the fault goes into her skin colour and shows under every other lamp. So whoever changes the page's light
(web/lab/skin/shader.js, web/lab/skin/maps.js) or finds a hollow, a rim or a fold with a tint that no skin has, looks here first.

Prints for every area how much lighter the page is, in percent of red, green and blue light, in its middle and from place to place, with the head as a whole taken as equal; and writes a picture: the path
tracer, the page, and how the page differs (grey is alike, white is a quarter lighter). Neither has relief, shine or marks in it, and both lose what the surface throws back where it is seen at a flat
angle. Needs the page, and about a minute. The last millimetres of an outline say nothing.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess as sp
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import close_ups as C

ROOT = Path(__file__).resolve().parents[3]
HIGH = 1100  # pixels from top to bottom
SPREAD = (1.0, 0.35, 0.2), 0.0025  # how far light wanders in it, against each other and in metres
LOW = 1.25  # metres: of the body only what is above this casts shade on a head


def traced(who: str, about: dict, colour: list[float], out: Path, samples: int = 192) -> None:
    """Light that leaves a head of skin of this colour toward the camera, linear, as `rgb` and `alpha`. Runs in a program of its own, for Blender keeps what it once has."""
    import bpy
    import mathutils

    from .detail import Fine
    from .form import shown

    ws, tag = json.loads((C.WEB / "lab/eyes" / who / "lids.json").read_text())["from"].rsplit("/", 1)
    b = C.body()
    fine = Fine(b.skin)
    x, T = np.load(shown(ROOT / "workspace/joint" / ws / tag)).astype(np.float64), fine.tris
    inside = np.asarray(fine.P @ (b.hidden & ~b.socket).astype(float)) > 0.5
    T = T[(x[T, 1].min(1) > LOW) & ~inside[T].all(1)]
    used = np.unique(T)
    T = np.searchsorted(used, T)
    turn = lambda q: np.stack([q[..., 0], -q[..., 2], q[..., 1]], -1)  # up is z there
    V = turn(x[used])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    mesh = bpy.data.meshes.new("head")
    mesh.vertices.add(len(V))
    mesh.vertices.foreach_set("co", V.astype(np.float32).ravel())
    mesh.loops.add(3 * len(T))
    mesh.loops.foreach_set("vertex_index", T.astype(np.int32).ravel())
    mesh.polygons.add(len(T))
    mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * len(T), 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(T), bool))
    mesh.update(calc_edges=True)
    mesh.validate()
    scene.collection.objects.link(bpy.data.objects.new("head", mesh))
    lids = x[np.flatnonzero(b.face["eyelid"])]
    for side in (-1, 1):  # an open socket would swallow light
        near = lids[lids[:, 0] * side > 0]
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.012, location=turn(np.array([near[:, 0].mean(), near[:, 1].mean(), near[:, 2].max() - 0.0165])))

    skin = bpy.data.materials.new("skin")
    skin.use_nodes = True
    nodes = skin.node_tree.nodes
    nodes.clear()
    # Followed step by step under the skin, light comes out up to half as bright again at a flat angle, on a plain ball as well. That is how skin without a surface would look, not how light falls.
    bsdf, end = nodes.new("ShaderNodeBsdfPrincipled"), nodes.new("ShaderNodeOutputMaterial")
    bsdf.subsurface_method = "BURLEY"
    for k, v in {"Base Color": (*colour, 1), "Specular IOR Level": 0, "Subsurface Weight": 1, "Subsurface Radius": SPREAD[0], "Subsurface Scale": SPREAD[1]}.items():
        bsdf.inputs[k].default_value = v
    skin.node_tree.links.new(bsdf.outputs[0], end.inputs["Surface"])
    for q in bpy.data.objects:
        if q.type == "MESH":
            q.data.materials.clear()
            q.data.materials.append(skin)

    # The lamp of the page: a dome of light all round, and one round lamp in it.
    cam, lamp = about["camera"], about["lamp"]
    gain, d = lamp.get("gain") or [1, 1], lamp["dome"]
    dome = np.frombuffer(base64.b64decode(d["half"]), np.float16).reshape(d["height"], d["width"], 3).astype(np.float32)
    W, H = 1024, 512
    P, Q = np.meshgrid(-((np.arange(W) + 0.5) / W - 0.5) * 2 * np.pi, ((np.arange(H) + 0.5) / H - 0.5) * np.pi)
    px, py, pz = np.cos(P) * np.cos(Q), np.sin(Q), -np.sin(P) * np.cos(Q)
    az, el = np.degrees(np.arctan2(px, pz)), np.degrees(np.arcsin(np.clip(py, -1, 1)))
    at = ((az + 180) / 360 * d["width"] + 1.5).astype(np.float32), np.clip((el + 90) / 180 * d["height"] - 0.5, 0, d["height"] - 1).astype(np.float32)
    sky = cv2.remap(np.concatenate([dome[:, -2:], dome, dome[:, :2]], 1), *at, cv2.INTER_LINEAR) * gain[1]
    im = bpy.data.images.new("dome", W, H, float_buffer=True, is_data=True)
    im.pixels.foreach_set(np.dstack([sky, np.ones((H, W))]).astype(np.float32).ravel())
    im.update()
    scene.world = bpy.data.worlds.new("dome")
    scene.world.use_nodes = True
    tree = scene.world.node_tree
    tex = tree.nodes.new("ShaderNodeTexEnvironment")
    tex.image = im
    tree.links.new(tex.outputs["Color"], tree.nodes["Background"].inputs["Color"])
    k = lamp["key"]
    a, e = np.radians(k["az"]), np.radians(k["el"])
    toward = mathutils.Vector(turn(np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])))
    sun = bpy.data.lights.new("key", "SUN")
    sun.energy, sun.color, sun.angle = k["E"] * gain[0], k["colour"], np.radians(min(0.7 * k["wide"] ** 2, 170))
    lit = bpy.data.objects.new("key", sun)
    lit.rotation_euler = toward.to_track_quat("Z", "Y").to_euler()
    scene.collection.objects.link(lit)

    lens = bpy.data.cameras.new("camera")
    eye = bpy.data.objects.new("camera", lens)
    scene.collection.objects.link(eye)
    scene.camera, M = eye, np.eye(4)
    M[:3, :3], M[:3, 3] = np.column_stack([turn(np.array(cam[n])) for n in ("right", "up", "back")]), turn(np.array(cam["position"]))
    eye.matrix_world = mathutils.Matrix(M.tolist())
    scene.render.resolution_y, scene.render.resolution_x = HIGH, round(HIGH * cam["aspect"])
    lens.sensor_fit, lens.angle_y, lens.clip_end = "VERTICAL", np.radians(cam["fov_y_deg"]), 100
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.max_bounces, scene.cycles.diffuse_bounces = samples, False, 8, 8
    if sys.platform == "darwin":
        how = bpy.context.preferences.addons["cycles"].preferences
        how.compute_device_type = "METAL"
        how.get_devices()
        for q in how.devices:
            q.use = q.type == "METAL"
        scene.cycles.device = "GPU"
    scene.render.image_settings.file_format, scene.render.image_settings.color_depth = "OPEN_EXR", "32"
    scene.view_settings.view_transform, scene.render.film_transparent = "Raw", True
    scene.render.filepath = str(out.with_suffix(".exr"))
    bpy.ops.render.render(write_still=True)
    got = bpy.data.images.load(scene.render.filepath)
    got.colorspace_settings.name = "Non-Color"
    v = np.empty(4 * got.size[0] * got.size[1], np.float32)
    got.pixels.foreach_get(v)
    v = v.reshape(got.size[1], got.size[0], 4)[::-1]
    np.savez(out, rgb=v[..., :3], alpha=v[..., 3])
    out.with_suffix(".exr").unlink()


def one_colour(who: str) -> tuple[str, list[float]]:
    """A skin of one colour without relief, beside hers: its name, and how much light it sends back, red, green and blue."""
    home, name = C.WEB / "lab/skin", f"{who}-one-colour"
    shutil.rmtree(home / name, ignore_errors=True)
    shutil.copytree(home / who, home / name)
    about = json.loads((home / name / "skin.json").read_text())
    body, face, relief = (np.asarray(Image.open(home / name / about[k])).copy() for k in ("pigment", "face", "face_relief"))
    s = face.shape[0]
    usual = np.median(face[s * 3 // 8 : s * 5 // 8, s * 3 // 8 : s * 5 // 8, :2].reshape(-1, 2), 0)
    body[...], face[...], relief[...] = (*usual, 128, 128)[: body.shape[-1]], (*usual, 0, 128), 128
    for v, k in ((body, "pigment"), (face, "face"), (relief, "face_relief")):
        Image.fromarray(v).save(home / name / about[k], "WEBP", lossless=True, exact=True)
    (left, top, side), at = about["face_window"], np.zeros((1, 1, 2), np.float32)
    at[...] = left + side / 2, top + side / 2
    return name, C.Maps(name).colour(at)[0, 0].astype(float).tolist()


def loses(facing: np.ndarray, rough: float = 0.55) -> np.ndarray:
    """What is left of light that comes out of skin at an angle, against straight out: the surface throws the rest back (Karis' fit of the usual table, as three.js has it)."""
    c = np.clip(facing, 0, 1)
    a = np.minimum((1 - rough) ** 2, np.exp2(-9.28 * c)) * (1 - rough) + 0.0425 - 0.0275 * rough
    back = 0.028 * (-1.04 * a + 1.04 - 0.572 * rough) + 1.04 * a - 0.04 + 0.022 * rough
    return (1 - back) / 0.972


def on_the_page(who: str, picture: str, about: dict, skin: str) -> tuple[np.ndarray, np.ndarray]:
    """Light of the page with that skin and without shine, and which skin every pixel shows."""
    page = C.Close(who, skin, "close_ups", HIGH, picture)
    try:
        page.draw(picture, about["lamp"], 0.8)
        page.page.evaluate("""()=>{const f=[...beside.features.list.values()].find(f=>f.topic==='skin'),u=f.uniforms??f.api?.uniforms??Object.values(f).find(v=>v?.uniforms?.skinDial)?.uniforms;
            if(!u?.skinDial)throw new Error('the skin has no dials any more: see light_truth.py');const d=u.skinDial.value;d.w=0;d.z=0;if(d.y!=null)d.y=0}""")
        _, ours = page.draw(picture, about["lamp"], 0.8)
        return C.undone(ours).astype(np.float32), page.where()
    finally:
        page.close()


def beside(page: np.ndarray, truth: np.ndarray, on: np.ndarray, label: np.ndarray, mm: float) -> tuple[dict, np.ndarray]:
    """How much lighter the page is, natural log of red, green and blue light, by area: in the middle of it, and from place to place; and where."""
    w = on.astype(np.float32)
    soft = lambda a: cv2.GaussianBlur(a * w[..., None], (0, 0), 0.6 / mm) / np.maximum(cv2.GaussianBlur(w, (0, 0), 0.6 / mm), 1e-3)[..., None]
    d = np.log(np.maximum(soft(page), 1e-3)) - np.log(np.maximum(soft(truth), 1e-3))
    d -= np.median(d[on], 0)
    out = {}
    for i, name in enumerate(C.AREAS, 1):
        m = on & (label == i)
        if m.sum() * mm * mm > 50:
            mid = np.median(d[m], 0)
            out[name] = (mid, np.sqrt(np.mean((d[m] - mid) ** 2, 0)))
    return out, np.where(on[..., None], d, 0)


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id")
    a.add_argument("--picture", default="head_front", help="a name in close_ups.json: its camera and its lamp are used")
    a.add_argument("--out", type=Path)
    a.add_argument("--trace", type=Path, help=argparse.SUPPRESS)
    a.add_argument("--colour", type=float, nargs=3, help=argparse.SUPPRESS)
    o = a.parse_args()
    about = json.loads((C.WEB / "actors" / o.id / "close_ups.json").read_text())[o.picture]
    if o.trace:
        traced(o.id, about, o.colour, o.trace)
        return 0
    out = o.out or ROOT / "workspace/studies/light_truth" / o.id
    out.mkdir(parents=True, exist_ok=True)
    file = out / f"{o.picture}.npz"
    name, colour = one_colour(o.id)
    try:
        trace = [sys.executable, "-W", "ignore", "-m", "thrum_pipeline.sculpt.joint.light_truth", o.id, "--picture", o.picture, "--trace", str(file), "--colour", *map(str, colour)]
        sp.run(trace, cwd=ROOT, check=True, stdout=sp.DEVNULL)
        page, at = on_the_page(o.id, o.picture, about, name)
    finally:
        shutil.rmtree(C.WEB / "lab/skin" / name, ignore_errors=True)
    z, size, b = np.load(file), page.shape[1::-1], C.body()
    truth, alpha = (cv2.resize(z[k], size, interpolation=cv2.INTER_AREA) for k in ("rgb", "alpha"))
    n = C.read(b.paint(b.n, 1024).astype(np.float32), np.nan_to_num(at))
    facing = np.nan_to_num(n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)) @ np.asarray(about["camera"]["back"], np.float32)
    hole = ~np.isfinite(at[..., 0])
    facing = cv2.inpaint((np.clip(facing, 0, 1) * 255).astype(np.uint8), hole.astype(np.uint8), 4, cv2.INPAINT_NS) / 255.0
    truth = truth * loses(facing)[..., None]
    known = cv2.morphologyEx((~hole).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    mm = 2e3 * about["camera"].get("metres_away", 12.0) * np.tan(np.radians(about["camera"]["fov_y_deg"]) / 2) / page.shape[0]
    on = cv2.erode((known & (alpha > 0.99)).astype(np.uint8), np.ones((2 * round(1.0 / mm) + 1,) * 2, np.uint8)) > 0
    label = np.nan_to_num(C.read(C.areas_on(), at, how=cv2.INTER_NEAREST), nan=0).astype(np.uint8)
    label = np.where(hole, cv2.dilate(label, np.ones((9, 9), np.uint8)), label)
    on &= label > 0  # neither straps nor what lies below the neck
    by, d = beside(page, truth, on, label, mm)
    for name, (mid, uneven) in by.items():
        print(f"  {name:14s} {' '.join(f'{100 * v:+5.1f}' for v in mid)} % in the middle, {' '.join(f'{100 * v:4.1f}' for v in uneven)} % from place to place")
    show = lambda v: np.where(on[..., None], np.clip(v / np.quantile(v[on], 0.99, 0), 0, 1) ** (1 / 2.2), 1)
    Image.fromarray((np.hstack([show(truth), show(page), np.where(on[..., None], np.clip(0.5 + 2 * d, 0, 1), 0)]) * 255).astype(np.uint8)).save(out / f"{o.picture}.jpg", quality=92)
    file.unlink()
    print(f"[light] {o.picture}: the page is {100 * float(np.sqrt(np.mean(d[on][:, 1] ** 2))):.1f}% off the path tracer from place to place; {out / (o.picture + '.jpg')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
