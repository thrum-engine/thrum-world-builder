"""Indexed glTF batches and an editable Blender master from the same semantic parts."""
import cv2
import numpy as np

from ....buildings.city.cell import Buffer
from .appearance import Book


def unit(v):
    lengths = np.linalg.norm(v, axis=1)
    if np.min(lengths) < 1e-11:
        raise ValueError("Degenerate surface. Check opening, pier and rail dimensions.")
    return v / lengths[:, None]


def sdk(v):
    return v[:, [0, 2, 1]] * [1, 1, -1]


def flatten(parts):
    """Preserve authoring loop order, splitting only UVs and hard edges."""
    corners, names, counts = [], [], []
    for _, part in parts:
        counts.extend(map(len, part.faces))
        corners.append(np.asarray(part.vertices)[np.concatenate(part.faces)])
        names.extend(part.materials)
    return np.concatenate(corners), np.asarray(names), np.asarray(counts)


def batch(lot, path, plan, texture_px, front=None, tone=None, sign=None):
    parts = [(k, p) for k, p in lot.parts.items() if p.faces]
    names = {m for _, part in parts for m in part.materials}
    atlas = Book([*names, "Plaster"], front, tone, sign, texture_px, plan)
    return pack(parts, path, plan, atlas)


def pack(parts, path, plan, atlas):
    """Use one geometry and tangent path for any architectural finish atlas."""
    v, names, counts = flatten(parts)
    first = np.cumsum(counts) - counts
    face = np.arange(len(counts)).repeat(counts)
    a, b = [v[first + j] - v[first] for j in (1, 2)]
    n = unit(np.cross(a, b))
    uv = atlas.uv(names, v, n, plan, first, face)
    da, db = [uv[first + j] - uv[first] for j in (1, 2)]
    sign = np.sign(da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0])
    tangent = unit(a * db[:, 1:] - b * da[:, 1:]) * sign[:, None]
    triangles = np.array([(start, start + k, start + k + 1)
                          for start, count in zip(first, counts) for k in range(1, count - 1)])
    attrs = dict(POSITION=sdk(v), NORMAL=sdk(n[face]), TANGENT=np.column_stack(
        (sdk(tangent)[face], sign[face])), TEXCOORD_0=uv)
    buf = Buffer()
    buf.doc["images"] = [dict(bufferView=buf.push(im), mimeType="image/jpeg" if i == 0 else "image/png")
                         for i, im in enumerate(atlas.images)]
    buf.doc["textures"] = [dict(source=i) for i in range(len(atlas.images))]
    buf.doc["materials"] = [dict(name="Finish", normalTexture=dict(index=1), pbrMetallicRoughness=dict(
        baseColorTexture=dict(index=0), metallicRoughnessTexture=dict(index=2)))]
    if len(atlas.images) == 4:
        buf.doc["materials"][0].update(emissiveTexture=dict(index=3), emissiveFactor=[1., 1., 1.])
    buf.mesh(path.stem, 0, attrs, triangles)
    report = buf.save(path)
    report["texture_px"] = atlas.size.tolist()
    report["bounds"] = [a(attrs["POSITION"], axis=0).round(5).tolist() for a in (np.min, np.max)]
    return report, (path.stem, parts, uv, atlas.images)


def distant_albedo(models, p, front, width):
    """Paint the resolved front-facing trim into the distant LOD, without any lighting.

    The painter starts from reconstructed masonry and samples the actual finish
    atlas at each small polygon's centroid. No reference shadows or sky are baked.
    """
    height = max(16, round(width * p["ridge"] / p["width"]))
    image = cv2.resize(front, (width, height), interpolation=cv2.INTER_CUBIC)
    layers = []
    for (_, parts, uv, images), door in models:
        v, names, count = flatten(parts)
        if door:
            x, _, z = door["at"]
            v += (x, -z, 0)
        first = np.cumsum(count) - count
        normal = np.cross(v[first + 1] - v[first], v[first + 2] - v[first])
        depth = -np.add.reduceat(v[:, 1], first) / count
        expose = (depth > p["depth"] / 2 - p["gallery"] - .223) & (normal[:, 1] < -1e-8)
        expose &= ~np.isin(names, ["Front", "Slope", "Street", "Yard", "West", "East", "Plaster"])
        xy = np.column_stack((v[:, 0] / p["width"] + .5, 1 - v[:, 2] / p["ridge"]))
        xy = np.rint(xy * (width, height)).astype("int32")
        atlas = cv2.imdecode(np.frombuffer(images[0], dtype="uint8"), cv2.IMREAD_COLOR)
        centre = np.add.reduceat(uv, first) / count[:, None] * atlas.shape[1::-1]
        for i in np.flatnonzero(expose):
            u, v0 = centre[i].astype("int32")
            panel = xy[first[i]:first[i] + count[i]]
            layers.append((depth[i], panel, atlas[v0, u, ::-1].tolist()))
    for _, polygon, colour in sorted(layers, key=lambda a: a[0]):
        cv2.fillConvexPoly(image, polygon, colour, cv2.LINE_AA)
    return image


def material(bpy, root, name, images):
    finish = bpy.data.materials.new(name)
    finish.use_nodes = True
    nodes = finish.node_tree.nodes
    link = finish.node_tree.links.new
    shader = nodes.get("Principled BSDF")
    for idx, (suffix, raw) in enumerate(zip(("colour.jpg", "normal.png", "finish.png", "emission.png"), images)):
        path = root / (name + "-" + suffix)
        path.write_bytes(raw)
        image = bpy.data.images.load(str(path.resolve()))
        if idx in (1, 2):
            image.colorspace_settings.name = "Non-Color"
        image.pack()
        node = nodes.new("ShaderNodeTexImage")
        node.image = image
        node.location = (-900, 260 - idx * 330)
        if idx == 0:
            link(node.outputs[0], shader.inputs["Base Color"])
        elif idx == 3:
            link(node.outputs[0], shader.inputs["Emission Color"])
            shader.inputs["Emission Strength"].default_value = 1.
        elif idx == 1:
            normal = nodes.new("ShaderNodeNormalMap")
            normal.location = (-530, -130)
            link(node.outputs[0], normal.inputs["Color"])
            link(normal.outputs[0], shader.inputs["Normal"])
        else:
            sep = nodes.new("ShaderNodeSeparateColor")
            sep.location = (-530, -380)
            link(node.outputs[0], sep.inputs[0])
            link(sep.outputs[1], shader.inputs["Roughness"])
            link(sep.outputs[2], shader.inputs["Metallic"])
    return finish


def master(out, models):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    root = out / "maps"
    root.mkdir()
    for (name, parts, uv, images), door in models:
        collection = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(collection)
        finish = material(bpy, root, name, images)
        hinge = None
        if door:
            hinge = bpy.data.objects.new(door["mark"] + ".Pivot", None)
            x, _, z = door["hinge"]
            hinge.location = (x, -z, 0)
            hinge.empty_display_type = "ARROWS"
            hinge.empty_display_size = .25
            collection.objects.link(hinge)
        offset = 0
        for key, part in parts:
            m = bpy.data.meshes.new(key)
            m.from_pydata(part.vertices, [], part.faces)
            m.materials.append(finish)
            coords = uv[offset:offset + len(m.loops)] * (1., -1.) + (0., 1.)
            m.uv_layers.new().data.foreach_set("uv", coords.astype("f").ravel())
            offset += len(m.loops)
            obj = bpy.data.objects.new(key, m)
            if hinge is not None:
                obj.parent = hinge
                obj.location.x = door["at"][0] - x
            collection.objects.link(obj)
    bpy.ops.wm.save_as_mainfile(filepath=str((out / "master.blend").resolve()), check_existing=False, compress=True)
