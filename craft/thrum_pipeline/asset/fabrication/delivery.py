"""Write a standard glTF binary, reusing byte-identical textures in the same asset."""

import json
import struct
from pathlib import Path

from ...receipts import atomic_write_bytes
from .tangents import frames


def deliver(part, path, *, rig=None):
    data = bytearray()
    mesh = {"name": part.name, "primitives": []}
    doc = {
        "asset": {"version": "2.0", "generator": "Thrum Craft"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": part.name}],
        "meshes": [mesh],
        "materials": [],
        "accessors": [],
        "bufferViews": [],
    }
    textures = {}
    triangles = 0

    def append(blob):
        offset = len(data)
        data.extend(blob)
        data.extend(bytes(-len(data) % 4))
        doc["bufferViews"].append(
            {"buffer": 0, "byteLength": len(blob), "byteOffset": offset}
        )
        return len(doc["bufferViews"]) - 1

    def array(a, kind, component=5126):
        a = a.astype({5126: "<f4", 5125: "<u4", 5123: "<u2"}[component], copy=False)
        view = append(a.tobytes())
        doc["bufferViews"][view]["target"] = 34963 if kind == "SCALAR" else 34962
        doc["accessors"].append(
            {
                "bufferView": view,
                "componentType": component,
                "count": len(a),
                "type": kind,
                "min": a.min(0).tolist(),
                "max": a.max(0).tolist(),
            }
        )
        return len(doc["accessors"]) - 1

    def texture(blob):
        if blob not in textures:
            kind = "image/png" if blob.startswith(b"\x89PNG") else "image/jpeg"
            textures[blob] = len(textures)
            doc.setdefault("images", []).append(
                {"bufferView": append(blob), "mimeType": kind}
            )
            doc.setdefault("textures", []).append({"source": textures[blob]})
        return {"index": textures[blob]}

    # A reusable mesh appears once in storage, once per instance in the budget.
    resources = [part] if rig is None else rig.meshes
    if rig is not None:
        doc["meshes"] = []
    for resource in resources:
        if rig is not None:
            mesh = {"name": resource.name, "primitives": []}
            doc["meshes"].append(mesh)
        for finish, (p, n, uv, f) in resource.batches():
            attrs = {"POSITION": array(p, "VEC3"), "NORMAL": array(n, "VEC3")}
            if finish.diffuse or finish.normal or finish.orm or finish.emission:
                attrs["TEXCOORD_0"] = array(uv, "VEC2")
            if finish.normal:
                attrs["TANGENT"] = array(frames(p, n, uv, f), "VEC4")
            # glTF reserves the maximum component value for primitive restart.
            # Decide per primitive so a large floor cannot widen the rig's wheels.
            component = 5123 if f.max() < 65535 else 5125
            mesh["primitives"].append(
                {
                    "attributes": attrs,
                    "material": len(doc["materials"]),
                    "indices": array(f.reshape(-1, 1), "SCALAR", component),
                }
            )
            doc["materials"].append(finish.gltf(texture))
            triangles += len(f)
        if not mesh["primitives"]:
            raise ValueError(f"{resource.name} has no triangles")
    if rig is not None:

        def animation_buffer(values):
            kind = {1: "SCALAR", 3: "VEC3", 4: "VEC4"}[values.shape[1]]
            index = array(values, kind)
            # Vertex/index buffer targets are forbidden on animation keys.
            del doc["bufferViews"][doc["accessors"][index]["bufferView"]]["target"]
            return index

        rig.write(doc, animation_buffer)
        sizes = [
            sum(
                doc["accessors"][p["indices"]]["count"] // 3 for p in mesh["primitives"]
            )
            for mesh in doc["meshes"]
        ]
        triangles = sum(sizes[n["mesh"]] for n in doc["nodes"] if "mesh" in n)
    if not triangles:
        raise ValueError(f"{part.name} has no triangles")
    doc["buffers"] = [{"byteLength": len(data)}]
    header = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    content = (
        struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(data))
        + struct.pack("<I4s", len(header), b"JSON")
        + header
        + struct.pack("<I4s", len(data), b"BIN\0")
        + data
    )
    digest = atomic_write_bytes(Path(path), content)
    return {
        "name": part.name,
        "triangles": triangles,
        "bytes": len(content),
        "sha256": digest,
    }
