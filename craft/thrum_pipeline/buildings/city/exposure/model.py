"""Repaint selected static faces in place. Keep existing points, hardware and UVs elsewhere."""
from io import BytesIO

import numpy as np
from PIL import Image

from ....verify.glb_audit import parse_glb_chunks
from ..cell import Buffer, triangles
from ..package import stats
from .atlas import Atlas
from .panel import Strip, shells


def image_bytes(doc, blob, image):
    v = doc["bufferViews"][image["bufferView"]]
    i = v.get("byteOffset", 0)
    return blob[i:i + v["byteLength"]]


def retained(doc, blob, buf, slots):
    """Keep texture bytes shared across the source's remaining material batches."""
    out = buf.doc
    out.update(materials=[], images=[], textures=[])
    out["asset"] = doc["asset"].copy()
    if "samplers" in doc and slots:
        out["samplers"] = doc["samplers"]
    textures, images = {}, {}
    for slot in slots:
        mat = doc["materials"][slot]
        for group in (mat, mat["pbrMetallicRoughness"]):
            for key, link in group.items():
                if key.endswith("Texture"):
                    index = link["index"]
                    if index not in textures:
                        tex = doc["textures"][index].copy()
                        source = tex["source"]
                        if source not in images:
                            image = doc["images"][source]
                            view = buf.push(image_bytes(doc, blob, image))
                            images[source] = len(out["images"])
                            out["images"].append(dict(image, bufferView=view))
                        textures[index] = len(out["textures"])
                        out["textures"].append(dict(tex, source=images[source]))
                    link["index"] = textures[index]
        out["materials"].append(mat)


def pack(patches, atlas):
    vertices = np.concatenate([np.concatenate((p, n, uv), axis=2).reshape(-1, 8)
                               for p, n, uv in patches]).astype(np.float32)
    vertices, ix = np.unique(vertices, axis=0, return_inverse=True)
    p, n, uv = np.split(vertices, (3, 6), axis=1)
    # Vertical surfaces unwrap horizontally in the direction up × normal.
    # Top caps in the preserved atlas have a neutral normal texture.
    axis = np.tile([0., 1., 0.], (len(n), 1))
    axis[abs(n[:, 1]) > .997] = [0, 0, 1]
    tangent = np.cross(axis, n)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    t = np.column_stack((tangent, -np.ones(len(n))))
    if not np.isfinite(t).all() or np.any(uv < 0) or np.any(uv > atlas.size):
        raise ValueError("Invalid history frame or UV")
    return dict(POSITION=p, NORMAL=n, TEXCOORD_0=uv / atlas.size, TANGENT=t), ix.reshape(-1, 3)


def repaint(source, output, recipe, history, *, level=False):
    source_bytes = source.stat().st_size
    doc, blob = parse_glb_chunks(source)
    if ((len(doc["nodes"]) != 1 and not level) or any(k in doc for k in ("skins", "animations"))
            or set(doc.get("extensionsUsed", [])) - ({"KHR_lights_punctual"} if level else set())):
        raise ValueError("Select one unrigged static GLB")
    meshes = [n for n in doc["nodes"] if "mesh" in n]
    pieces = list(triangles(dict(doc, nodes=meshes), blob))
    original = stats(doc)
    strips = [Strip.read(row) for row in recipe["surfaces"]]
    if not strips or len({s.name for s in strips}) != len(strips):
        raise ValueError("Select uniquely named strips")
    compact = strips[0].tile is not None
    if any((s.tile is not None) != compact for s in strips):
        raise ValueError("Choose either a compact or a multi-material model")
    base = None
    if compact:
        if len(pieces) != 1 or len(doc["images"]) != 1:
            raise ValueError("Select a single-draw, single-map Craft model")
        with Image.open(BytesIO(image_bytes(doc, blob, doc["images"][0]))) as im:
            if im.size != (512, 512):
                raise ValueError("Expected the Craft compact atlas")
            base = np.asarray(im.convert("RGB"))
    atlas = Atlas(base, recipe["ppm"])
    used = [np.zeros(len(ix), dtype=bool) for _, _, _, ix in pieces]
    patches, facts = [], []
    records = []
    for j, strip in enumerate(strips):
        for i, (centre, column) in enumerate(history):
            panels = []
            for k, (_, m, attrs, faces) in enumerate(pieces):
                name = doc["materials"][m]["name"]
                select = strip.select(name, attrs, faces, centre)
                if np.any(select & used[k]):
                    raise ValueError("Overlapping surface selections")
                if np.any(select):
                    panels.append((attrs["POSITION"][faces[select]], attrs["NORMAL"][faces[select]]))
                    used[k] |= select
            found = sum(len(p) for p, _ in panels)
            if not found or found != strip.spec.get("triangles", found):
                raise ValueError(f"{strip.name} at {centre} selected {found} facets. Check the source profile.")
            p, normal = [np.concatenate(a) for a in zip(*panels)]
            ys = p[:, :, 1].astype(float)
            if not np.allclose([ys.min(), ys.max()], [strip.bottom, strip.top], atol=.0001):
                raise ValueError(f"{strip.name} does not span the specified heights")
            # Compress the buried part below the last complete ring. The bed
            # may cut a face, so never snap an intermediate vertex to the bed.
            bottom = ys[ys <= column.bed_m - .007].max(initial=strip.bottom)
            if bottom >= strip.top - .01:
                bottom = strip.bottom
            seed = recipe["seed"] + j * 157
            sampling = strip.sampling(column, round(bottom, 5))
            cuts, metric = sampling
            if strip.spec.get("focus"):
                p, normal = strip.rings(p, centre, cuts)
                ys = p[:, :, 1]
            origin, size, _, colony = atlas.add(strip, column, sampling, seed)
            phase = i * .25 if not strip.round and strip.size[0] == strip.size[1] and "rub" not in strip.spec else 0
            turn = strip.unwrap(p, centre, phase)
            v = 1 - np.interp(ys, cuts, metric) / metric[-1]
            uv = np.stack((turn, v), axis=2) * size + origin + .5
            patches.append((p, normal, uv))
            if colony:
                records.append((strip, centre, phase, colony, seed + i))
            facts.append(dict(at=centre, surface=strip.name, triangles=found, shells=len(colony),
                              depth_m=[float(q) for q in (strip.bottom, strip.top)],
                              ring_m=round(float(cuts[0]), 5), fitted=len(p),
                              ppm_y=np.round(size[1] / metric[-1] * np.diff(metric) / np.diff(cuts)).tolist()))
    atlas.finish()
    for strip, centre, phase, colony, seed in records:
        patches.append(shells(strip, centre, phase, atlas.cells, colony, seed))
    saved = []
    removed = 0
    for k, (name, slot, attrs, faces) in enumerate(pieces):
        rest = faces[~used[k]]
        if not len(rest):
            continue
        if doc["materials"][slot]["name"] in recipe.get("old_marks", []):
            # Reject a broad deletion when a material is also used away from
            # the selected supports. Only thin surface markings can retire.
            xz = attrs["POSITION"][rest][:, :, (0, 2)]
            covered = np.zeros(len(rest), dtype=bool)
            for centre, _ in history:
                d = np.abs(xz - centre) - np.array(strips[0].size) * .5
                y = attrs["POSITION"][rest][:, :, 1]
                covered |= ((d.max(2) >= -.0001) & (d.max(2) < .006)
                            & (y >= strips[0].bottom) & (y <= strips[0].top)).all(1)
            if compact or not covered.all():
                raise ValueError("Refusing to remove unrelated surfaces")
            removed += len(rest)
        elif compact:
            uv = attrs["TEXCOORD_0"][rest] * 512
            if uv[:, :, 1].max() >= 128:
                raise ValueError("Compact stock must fit in the reserved top row")
            patches.append((attrs["POSITION"][rest], attrs["NORMAL"][rest], uv))
        else:
            ids, ix = np.unique(rest, return_inverse=True)
            saved.append((name, slot, {k: a[ids] for k, a in attrs.items()}, ix.reshape(-1, 3)))
    buf = Buffer()
    slots = list(dict.fromkeys(slot for _, slot, _, _ in saved))
    retained(doc, blob, buf, slots)
    atlas.install(buf)
    roots = {piece[0] for piece, hit in zip(pieces, used, strict=True) if hit.any()}
    if len(roots) != 1:
        raise ValueError("Select one logical support group at a time")
    saved.append((roots.pop(), None, *pack(patches, atlas)))
    slots.append(None)
    for name, material, attributes, ix in saved:
        buf.mesh(name, slots.index(material), attributes, ix)
    # Keep logical mesh identities, cameras, door anchors and lights.
    out = buf.doc
    groups = {}
    for m in out["meshes"]:
        groups.setdefault(m["name"], []).extend(m["primitives"])
    out["meshes"] = [dict(name=k, primitives=v) for k, v in groups.items()]
    names = list(groups)
    out["nodes"] = [dict(name=n["name"], mesh=names.index(n["name"])) if "mesh" in n else n
                    for n in doc["nodes"]]
    out["scenes"] = doc["scenes"]
    for key in ("extensions", "extensionsUsed", "cameras"):
        if key in doc:
            out[key] = doc[key]
    result = buf.save(output)
    expected = original["triangles"] - removed + sum(
        15 * f["shells"] + f["fitted"] - f["triangles"] for f in facts)
    if expected != result["triangles"]:
        raise ValueError("Unexpected topology change")
    return dict(**result, surfaces=facts, retired_triangles=removed, atlas=atlas.size.tolist(),
                strips=len(atlas.jobs), extra_bytes=result["bytes"] - source_bytes,
                extra_triangles=expected - original["triangles"])
