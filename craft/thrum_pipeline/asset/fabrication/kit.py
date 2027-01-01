"""Use a static LOD from a published Grove kit as an Assembly part.

This reader handles the Studio kit contract (external buffers and maps,
triangle lists, identity transforms). It is deliberately not a glTF importer.
Wind attributes and per-instance tint belong to the live vegetation system.
"""

import json
from pathlib import Path

import numpy as np

from .assembly import Assembly
from .materials import Finish


def kit_part(directory, variant=0, lod=1, *, coverage=None):
    """Load one static, textured Grove mesh. Optional coverage sets the leaf cutoff."""
    folder = Path(directory).resolve()
    name = folder.name

    def local(uri):
        path = (folder / uri).resolve()
        if not path.is_relative_to(folder):
            raise ValueError("kit references must remain inside the kit")
        return path.read_bytes()

    doc = json.loads(local(name + ".gltf"))
    for i, mesh in enumerate(doc["meshes"]):
        extra = mesh.get("extras", {})
        if extra.get("variant") == variant and extra.get("lod") == lod:
            break
    else:
        raise ValueError(f"{name} has no variant {variant} at LOD {lod}")
    node = next(n for n in doc["nodes"] if n.get("mesh") == i)
    if (
        "matrix" in node
        or node.get("translation", [0] * 3) != [0] * 3
        or node.get("scale", [1] * 3) != [1] * 3
        or node.get("rotation", [0, 0, 0, 1]) != [0, 0, 0, 1]
    ):
        raise ValueError("expected an identity transform on the kit mesh")
    buffers = [local(b["uri"]) for b in doc["buffers"]]

    def data(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        dtype = np.dtype(
            {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        )
        width = {"SCALAR": 1, "VEC3": 3, "VEC2": 2}[a["type"]]
        stride = view.get("byteStride", dtype.itemsize * width)
        offset = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        values = np.ndarray(
            (a["count"], width),
            dtype,
            buffers[view["buffer"]],
            offset,
            strides=(stride, dtype.itemsize),
        )
        if a.get("normalized"):
            values = values.astype(np.float32) / np.iinfo(dtype).max
        return values

    def texture(spec):
        if not spec:
            return None
        image = doc["textures"][spec["index"]]["source"]
        return local(doc["images"][image]["uri"])

    def material(m):
        pbr = m["pbrMetallicRoughness"]
        cutoff = None
        if m.get("alphaMode") == "MASK":
            cutoff = coverage if coverage is not None else m.get("alphaCutoff", 0.5)
        return Finish(
            m["name"],
            roughness=pbr.get("roughnessFactor", 1.0),
            metal=pbr.get("metallicFactor", 0.0),
            diffuse=texture(pbr.get("baseColorTexture")),
            normal=texture(m.get("normalTexture")),
            orm=texture(pbr.get("metallicRoughnessTexture")),
            mask=cutoff,
            two_sided=m.get("doubleSided", False),
        )

    part = Assembly(mesh["name"])
    for primitive in mesh["primitives"]:
        if primitive.get("mode", 4) != 4:
            raise ValueError("expected triangles")
        a = primitive["attributes"]
        part.mesh(
            material(doc["materials"][primitive["material"]]),
            data(a["POSITION"]),
            data(a["NORMAL"]),
            data(a["TEXCOORD_0"]),
            data(primitive["indices"]).reshape(-1, 3),
        )
    return part
