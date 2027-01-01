"""Put a Fabrication assembly into an editable, packed Blender scene.

This bridge imports bpy only at construction. The public interchange remains
the same glTF assembly. Use an optional hook to add path-traced shader details.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np


def mark_collection_asset(collection, preview, *, description="", author="", tags=()):
    """Expose an existing local assembly in the Blender Asset Browser.

    Embed an explicit image so the result works in background builds. Leave
    the collection, its transforms and the user's library preferences alone.
    Tags and nonempty fields supplied here extend existing metadata.
    """
    import bpy

    if not collection.all_objects or collection.library or collection.is_embedded_data:
        raise ValueError("use a non-empty local collection below a scene root")
    path = Path(preview).resolve(strict=True)
    if not path.is_file():
        raise ValueError("the preview must be an image file")
    names = list(dict.fromkeys(tags))
    if any(not isinstance(tag, str) or not tag.strip() for tag in names):
        raise ValueError("use non-empty text for every tag")
    with bpy.context.temp_override(id=collection):
        result = bpy.ops.ed.lib_id_load_custom_preview(filepath=str(path))
    image = collection.preview
    if "FINISHED" not in result or not image or min(image.image_size) <= 0:
        raise ValueError(f"unable to load preview {path}")
    if collection.asset_data is None:
        collection.asset_mark()
    meta = collection.asset_data
    if description:
        meta.description = description
    if author:
        meta.author = author
    known = {tag.name for tag in meta.tags}
    for name in names:
        if name not in known:
            meta.tags.new(name)
    return meta


def evaluated_points(objects, depsgraph):
    """Vertices in Blender world coordinates after modifiers and pose evaluation.

    Pass the objects in the shot. Use one graph evaluation per pose. Join
    several clouds before framing if a turntable needs a fixed crop.
    """
    parts = []
    for original in objects:
        if original.type != "MESH" or original.hide_render:
            continue
        obj = original.evaluated_get(depsgraph)
        mesh = obj.data
        if not mesh.vertices:
            continue
        points = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", points)
        transform = np.asarray(obj.matrix_world)
        parts.append(points.reshape((-1, 3)) @ transform[:3, :3].T + transform[:3, 3])
    if not parts:
        raise ValueError("the subject needs at least one renderable mesh vertex")
    return np.vstack(parts)


def frame_subject(scene, camera, points, *, fill=(0.9, 0.9)):
    """Centre evaluated geometry in a perspective or orthographic camera.

    Set the camera's pose first and update the view layer. Only the focal
    length (or orthographic scale) and shift change. Fill is the maximum
    fraction of the final image in x and y, with square or nonsquare pixels.
    """
    data = camera.data
    if data.type not in ("PERSP", "ORTHO"):
        raise ValueError("a perspective or orthographic camera is required")
    fill = np.asarray(fill, dtype=float)
    if fill.shape != (2,) or not np.all((fill > 0) & (fill <= 1)):
        raise ValueError("supply two positive frame fractions no greater than one")
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
        raise ValueError("expected finite XYZ positions in world coordinates")
    inv = np.asarray(camera.matrix_world.normalized().inverted())
    local = p @ inv[:3, :3].T + inv[:3, 3]
    depth = -local[:, 2]
    if np.min(depth) <= data.clip_start or np.max(depth) >= data.clip_end:
        raise ValueError("move the subject between the camera's clip planes")
    # Use Blender's own projection window, including the sensor fit,
    # resolution and pixel aspect. Existing lens shift cancels in the span.
    corners = np.asarray(data.view_frame(scene=scene))
    ortho = data.type == "ORTHO"

    def plane(rows):
        return rows[:, :2] if ortho else rows[:, :2] / (-rows[:, 2:])

    projected = plane(local)
    frame = np.ptp(plane(corners), axis=0)
    width = np.ptp(projected, axis=0)
    if not np.any(width > 0) or not np.all(frame > 0):
        raise ValueError("degenerate projection")
    gain = 1.0 / np.max(width / (fill * frame))
    centre = 0.5 * (projected.max(axis=0) + projected.min(axis=0))
    sensor = {"HORIZONTAL": frame[0], "VERTICAL": frame[1], "AUTO": max(frame)}[
        data.sensor_fit
    ]
    shift = centre * gain / sensor
    field = "ortho_scale" if ortho else "lens"
    value = data.ortho_scale / gain if ortho else data.lens * gain
    limits = data.bl_rna.properties
    for name, v in ((field, value), ("shift_x", shift[0]), ("shift_y", shift[1])):
        if not limits[name].hard_min <= v <= limits[name].hard_max:
            raise ValueError(
                f"{name} outside the supported range, move the camera closer to the subject"
            )
    setattr(data, field, float(value))
    data.shift_x, data.shift_y = map(float, shift)


def _store(filename, data):
    """Populate or repair a content-addressed PNG, even from several renders.

    Blender memory maps these files. Do not truncate a file a concurrent
    process has open. Renaming a closed sibling publishes only whole images.
    """
    try:
        if filename.read_bytes() == data:
            return
    except FileNotFoundError:
        pass
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=filename.parent, delete=False) as out:
            tmp = Path(out.name)
            out.write(data)
        tmp.replace(filename)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def z_up(p):
    """Right handed Y up (game) to Z up (Blender)."""
    return np.asarray(p)[..., [0, 2, 1]] * (1.0, -1.0, 1.0)


def colour(rgb):
    values = np.asarray(rgb) / 255.0
    return tuple(
        np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)
    )


class Stage:
    def __init__(self, cache, *, finish=None):
        import bpy

        self.api = bpy
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.hook = finish
        self.maps = {}
        self.finishes = {}
        self.scene = bpy.context.scene
        self.active = self.scene.collection

    def collection(self, name):
        out = self.api.data.collections.new(name)
        self.scene.collection.children.link(out)
        self.active = out
        return out

    def image(self, data, raw=False):
        key = (hashlib.sha256(data).hexdigest(), raw)
        if key not in self.maps:
            filename = self.cache / (key[0] + ".png")
            _store(filename, data)
            im = self.api.data.images.load(str(filename), check_existing=False)
            im.name = "Map " + key[0][:12]
            if raw:
                im.colorspace_settings.name = "Non-Color"
            if min(im.size) < 1:
                raise ValueError(f"Blender could not decode texture {key[0]}")
            im.pack()
            if im.packed_file is None:
                raise ValueError(f"Blender could not pack texture {key[0]}")
            self.maps[key] = im
        return self.maps[key]

    def material(self, m):
        if m in self.finishes:
            return self.finishes[m]
        q = self.api.data.materials.new(m.name)
        self.finishes[m] = q
        q.use_nodes = True
        q.diffuse_color = (*colour(m.rgb), m.opacity)
        nodes = q.node_tree.nodes
        link = q.node_tree.links.new
        bs = nodes.get("Principled BSDF")
        bs.location = (130.0, 380.0)
        nodes.get("Material Output").location = (650.0, 360.0)
        ins = bs.inputs
        ins["Alpha"].default_value = m.opacity
        ins["Metallic"].default_value = m.metal
        ins["Roughness"].default_value = m.roughness
        ins["Base Color"].default_value = q.diffuse_color
        ins["Emission Color"].default_value = (*m.glow, 1.0)
        ins["Emission Strength"].default_value = float(any(m.glow))

        def node(kind, x, y):
            a = nodes.new("ShaderNode" + kind)
            a.location = (x, y)
            return a

        def map_for(data, y, raw):
            t = node("TexImage", -1280.0, y)
            t.image = self.image(data, raw)
            return t

        def tint(t, rgb, y, out):
            if tuple(rgb) == (1.0, 1.0, 1.0):
                link(t, out)
            else:
                mix = node("MixRGB", -908.0, y)
                mix.blend_type = "MULTIPLY"
                mix.inputs[0].default_value = 1.0
                mix.inputs[2].default_value = (*rgb, 1.0)
                link(t, mix.inputs[1])
                link(mix.outputs[0], out)

        if m.diffuse:
            c = map_for(m.diffuse, 480.0, False)
            tint(c.outputs[0], colour(m.rgb), 460.0, ins["Base Color"])
            if m.opacity < 1:
                strength = node("Math", -924.0, 204.0)
                strength.operation = "MULTIPLY"
                strength.inputs[1].default_value = m.opacity
                link(c.outputs["Alpha"], strength.inputs[0])
                link(strength.outputs[0], ins["Alpha"])
            if m.mask is not None:
                clip = node("Math", -924.0, 204.0)
                clip.operation = "GREATER_THAN"
                clip.inputs[1].default_value = m.mask
                link(c.outputs["Alpha"], clip.inputs[0])
                link(clip.outputs[0], ins["Alpha"])
        if m.normal:
            t = map_for(m.normal, -490.0, True)
            n = node("NormalMap", -603.0, -506.0)
            link(t.outputs[0], n.inputs["Color"])
            link(n.outputs[0], ins["Normal"])
        if m.orm:
            t = map_for(m.orm, 12.0, True)
            channels = node("SeparateColor", -923.0, -57.0)
            link(t.outputs[0], channels.inputs[0])
            for i, slot, scale in [
                (1, "Roughness", m.roughness),
                (2, "Metallic", m.metal),
            ]:
                mul = node("Math", -635.0, 18.0 - i * 179.0)
                mul.operation = "MULTIPLY"
                mul.inputs[1].default_value = scale
                link(channels.outputs[i], mul.inputs[0])
                link(mul.outputs[0], ins[slot])
        if m.emission:
            t = map_for(m.emission, -915.0, False)
            tint(t.outputs[0], m.glow, -915.0, ins["Emission Color"])
        if self.hook:
            self.hook(q, m, bs, node, link)
        return q

    def empty(self, name, at=(0, 0, 0), yaw=0.0, size=1.0):
        obj = self.api.data.objects.new(name, None)
        self.active.objects.link(obj)
        obj.empty_display_type = "PLAIN_AXES"
        obj.empty_display_size = 0.33
        obj.location = z_up(at)
        obj.rotation_euler[2] = yaw
        obj.scale = (size,) * 3
        return obj

    def place(self, a, name=None, *, parent=None, at=(0, 0, 0), yaw=0.0, size=1.0):
        """One editable mesh with authored split normals, material slots and UV seams."""
        mesh = self.api.data.meshes.new(name or a.name)
        points = []
        normals = []
        tex = []
        indices = []
        ids = []
        offset = 0
        for slot, (m, (p, n, uv, f)) in enumerate(a.batches()):
            mesh.materials.append(self.material(m))
            points.append(p)
            normals.append(n)
            tex.append(uv)
            indices.append(f + offset)
            ids.append(np.full(len(f), slot, np.int32))
            offset += len(p)
        if not points:
            raise ValueError("the editable assembly needs at least one triangle")
        xyz = z_up(np.concatenate(points)).astype(np.float32)
        normal = z_up(np.concatenate(normals)).astype(np.float32)
        faces = np.concatenate(indices).astype(np.int32)
        mesh.vertices.add(len(xyz))
        mesh.vertices.foreach_set("co", xyz.ravel())
        mesh.loops.add(faces.size)
        mesh.loops.foreach_set("vertex_index", faces.ravel())
        mesh.polygons.add(len(faces))
        mesh.polygons.foreach_set(
            "loop_start", np.arange(len(faces), dtype=np.int32) * 3
        )
        mesh.polygons.foreach_set("material_index", np.concatenate(ids))
        mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
        texel = np.concatenate(tex).astype(np.float32)
        texel[:, 1] = 1.0 - texel[:, 1]
        mesh.uv_layers.new(name="Finish").data.foreach_set(
            "uv", texel[faces.ravel()].ravel()
        )
        mesh.update(calc_edges=True)
        mesh.normals_split_custom_set_from_vertices(normal.tolist())
        mesh.update()
        obj = self.api.data.objects.new(name or a.name, mesh)
        self.active.objects.link(obj)
        obj.parent = parent
        obj.location = z_up(at)
        obj.rotation_euler[2] = yaw
        obj.scale = (size,) * 3
        return obj
