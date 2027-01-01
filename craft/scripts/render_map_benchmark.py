"""Render photographic bodies whose true normals and depth are known, to score image estimators against.

Run: /opt/homebrew/bin/blender --background --factory-startup --python scripts/render_map_benchmark.py -- <out dir> <body> [view ...]

The bodies come from MPFB (CC0), not GNM, so an estimator cannot be flattered by our own template.
"""

import math
import sys
from pathlib import Path

import addon_utils
import bpy
import numpy as np

BODIES = {
    "heavy": (dict(gender=0.0, age=0.62, muscle=0.35, weight=0.98, proportions=0.4, height=0.5, cupsize=0.75, firmness=0.3), (0.0, 0.2, 0.8), (0.20, 0.085, 0.045)),
    "lean": (dict(gender=1.0, age=0.5, muscle=0.95, weight=0.40, proportions=0.7, height=0.6, cupsize=0.5, firmness=0.5), (0.2, 0.8, 0.0), (0.62, 0.36, 0.25)),
    "elder": (dict(gender=0.0, age=0.9, muscle=0.4, weight=0.35, proportions=0.4, height=0.4, cupsize=0.4, firmness=0.2), (0.8, 0.2, 0.0), (0.48, 0.27, 0.17)),
}
VIEWS = {"front": (0, 0), "front_west": (45, 0), "front_east": (-45, 0), "west": (90, 0), "east": (-90, 0), "back_west": (135, 0),
         "back_east": (-135, 0), "back": (180, 0), "above": (0, 28), "below": (0, -22)}
W, H, SPAN = 1664, 2496, 1.38889


def human(macro, race):
    addon_utils.enable("bl_ext.user_default.mpfb", default_set=True)
    from bl_ext.user_default.mpfb.services import HumanService

    info = dict(macro, race=dict(zip(("asian", "caucasian", "african"), race)))
    ob = HumanService.create_human(mask_helpers=False, detailed_helpers=True, extra_vertex_groups=True, feet_on_ground=True, scale=0.1, macro_detail_dict=info)
    dg = bpy.context.evaluated_depsgraph_get()
    keep = {g.index for g in ob.vertex_groups if g.name in ("body", "helper-l-eye", "helper-r-eye")}
    eyes = {g.index for g in ob.vertex_groups if g.name in ("helper-l-eye", "helper-r-eye")}
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    in_ = np.array([any(g.group in keep for g in v.groups) for v in ob.data.vertices])
    eye = np.array([any(g.group in eyes for g in v.groups) for v in ob.data.vertices])
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    for f in bm.faces:
        f.material_index = int(all(eye[v.index] for v in f.verts))
        f.smooth = True
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not in_[v.index]], context="VERTS")
    out = bpy.data.meshes.new("Body")
    bm.to_mesh(out)
    new = bpy.data.objects.new("Body", out)
    bpy.context.scene.collection.objects.link(new)
    bpy.data.objects.remove(ob)
    sub = new.modifiers.new("Subdivision", "SUBSURF")
    sub.levels = sub.render_levels = 3
    z = np.array([v.co.z for v in out.vertices])
    print("BODY height", z.min(), z.max(), "verts", len(z))
    return new, float(z.min() + z.max()) / 2


def skin(name, colour, eye=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    N, L = t.nodes, t.links
    p = N["Principled BSDF"]
    if eye:
        p.inputs["Base Color"].default_value = (0.75, 0.72, 0.68, 1)
        p.inputs["Roughness"].default_value = 0.08
    else:
        pos = N.new("ShaderNodeTexCoord")
        big, small = N.new("ShaderNodeTexNoise"), N.new("ShaderNodeTexNoise")
        big.inputs["Scale"].default_value, small.inputs["Scale"].default_value = 9, 420
        big.inputs["Detail"].default_value = 6
        ramp = N.new("ShaderNodeMix")
        ramp.data_type = "RGBA"
        a = ramp.inputs[6], ramp.inputs[7]
        a[0].default_value = (*[c * 0.82 for c in colour], 1)
        a[1].default_value = (min(1, colour[0] * 1.15), colour[1] * 1.05, colour[2] * 1.0, 1)
        bump = N.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.25
        bump.inputs["Distance"].default_value = 0.0004
        for n in (big, small):
            L.new(pos.outputs["Object"], n.inputs["Vector"])
        L.new(big.outputs[0], ramp.inputs[0])
        L.new(ramp.outputs[2], p.inputs["Base Color"])
        L.new(small.outputs[0], bump.inputs["Height"])
        L.new(bump.outputs[0], p.inputs["Normal"])
        p.inputs["Roughness"].default_value = 0.48
        p.inputs["Subsurface Weight"].default_value = 0.6
        p.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.18)
        p.inputs["Subsurface Scale"].default_value = 0.006
    # Geometry normal and position, before any bump: this is the truth being scored.
    g = N.new("ShaderNodeNewGeometry")
    for k, o in (("TrueN", "Normal"), ("TrueP", "Position")):
        aov = N.new("ShaderNodeOutputAOV")
        aov.aov_name = k
        L.new(g.outputs[o], aov.inputs["Color"])
    return m


def main():
    out, body, *views = sys.argv[sys.argv.index("--") + 1 :]
    out = Path(out) / body
    (out / "views").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(exist_ok=True)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    macro, race, colour = BODIES[body]
    ob, mid = human(macro, race)
    ob.data.materials.append(skin("Skin", colour))
    ob.data.materials.append(skin("Eye", None, True))
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "METAL"
    sc.cycles.device = "GPU"
    sc.cycles.samples = 48
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
    sc.render.film_transparent = True
    vl = bpy.context.view_layer
    for k in ("TrueN", "TrueP"):
        vl.aovs.add().name = k
    sc.world = bpy.data.worlds.new("Studio")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.45
    rig = bpy.data.objects.new("Rig", None)
    sc.collection.objects.link(rig)
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    sc.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = SPAN * H / W
    sc.camera = cam
    for loc, size, power in (((-2.2, -3, 1.6), 2.0, 110), ((2.6, -2.6, 0.6), 2.4, 45), ((0.5, -2.0, 3.0), 1.5, 40)):
        l = bpy.data.objects.new("L", bpy.data.lights.new("L", "AREA"))
        l.data.size, l.data.energy, l.location, l.parent = size, power, loc, rig
        l.rotation_euler = (-__import__("mathutils").Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(l)
    ob.modifiers[0].levels = 2
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    ev.calc_loop_triangles()
    co, tri = np.zeros(len(ev.vertices) * 3), np.zeros(len(ev.loop_triangles) * 3, np.int32)
    ev.vertices.foreach_get("co", co)
    ev.loop_triangles.foreach_get("vertices", tri)
    np.savez_compressed(out / "truth" / "mesh.npz", v=co.reshape(-1, 3) - np.array([0, 0, mid]), tris=tri.reshape(-1, 3))
    import OpenImageIO as oiio

    s = sc.render.image_settings
    if hasattr(s, "media_type"):
        s.media_type = "MULTI_LAYER_IMAGE"
    s.file_format = "OPEN_EXR_MULTILAYER"
    s.color_depth = "32"
    for v in views or VIEWS:
        az, el = (math.radians(a) for a in VIEWS[v])
        # Orbit camera facing -Y at azimuth 0; positive azimuth shows the figure's left, as in our turnarounds.
        t = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
        cam.location = t * 4 + np.array([0, 0, mid])
        cam.rotation_euler = (math.pi / 2 - el, 0, az)
        rig.rotation_euler, rig.location = (0, 0, az), (0, 0, mid)
        exr = str(out / "truth" / f"{v}.exr")
        sc.render.filepath = exr
        bpy.ops.render.render(write_still=True)
        chan, img, part = {}, oiio.ImageInput.open(exr), 0
        while img.seek_subimage(part, 0):
            spec, px = img.spec(), img.read_image(part, 0, 0, img.spec().nchannels, "float")
            prefix = spec.getattribute("name") or ""
            for c, name in enumerate(spec.channelnames):
                chan[name if "." in name else f"{prefix}.{name}"] = px[..., c]
            part += 1
        img.close()

        def pick(tag, letters):
            for want in letters:
                got = [next((v for k, v in chan.items() if tag in k and k.split(".")[-1] == c), None) for c in want]
                if all(g is not None for g in got):
                    return np.stack(got, -1)
            raise KeyError(f"{tag} not in {sorted(chan)}")

        alpha = np.clip(pick("Combined", ["A"])[..., 0], 0, 1)
        rgb = pick("Combined", ["RGB"]) + (1 - alpha[..., None])
        rgb = np.clip(rgb, 0, 1)
        srgb = np.where(rgb < 0.0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 1e-6) ** (1 / 2.4) - 0.055)
        n, p = pick("TrueN", ["RGB", "XYZ"]), pick("TrueP", ["RGB", "XYZ"])
        r = np.array([math.cos(az), math.sin(az), 0])
        u = np.cross(t, r)
        good = (alpha > 0.999) & (abs(np.linalg.norm(n, axis=2) - 1) < 0.05)
        cam_n = n @ np.stack([r, u, t], 1)
        cam_n /= np.maximum(1e-6, np.linalg.norm(cam_n, axis=2, keepdims=True))
        # On a silhouette the interpolated normal can point away; those pixels are not evidence.
        good &= cam_n[..., 2] > 0.02
        depth = (p - np.array([0, 0, mid])) @ t  # metres toward the camera
        o = bpy.data.images.new("o", W, H)
        o.pixels.foreach_set(np.concatenate([srgb, np.ones((H, W, 1))], 2)[::-1].astype(np.float32).ravel())
        o.filepath_raw, o.file_format = str(out / "views" / f"{v}.png"), "PNG"
        o.save()
        np.savez_compressed(out / "truth" / f"{v}.npz", normal=cam_n.astype(np.float16), depth=np.where(good, depth, 0).astype(np.float32), mask=alpha > 0.5, good=good)
        Path(exr).unlink()
        ys, xs = np.nonzero(alpha > 0.5)
        print(f"RENDERED {body}/{v} box x {xs.min()}-{xs.max()} y {ys.min()}-{ys.max()} good {good.mean():.3f} meanN {cam_n[good].mean(0).round(3)} rgb {srgb[good].mean(0).round(2)}", flush=True)


main()
