"""Single-draw base colour atlases for repeated street furniture and sealed buildings."""

from io import BytesIO

import numpy as np
from PIL import Image

from ..buildings.city.cell import Buffer, triangles
from ..verify.glb_audit import parse_glb_chunks


def swatch(doc, blob, slot, edge):
    pbr = doc["materials"][slot]["pbrMetallicRoughness"]
    tint = np.array(pbr.get("baseColorFactor", [1] * 4)[:3])
    source = pbr.get("baseColorTexture")
    if source:
        idx = doc["textures"][source["index"]]["source"]
        view = doc["bufferViews"][doc["images"][idx]["bufferView"]]
        start = view.get("byteOffset", 0)
        with Image.open(BytesIO(blob[start:start + view["byteLength"]])) as image:
            pixels = np.array(image.convert("RGB").resize((edge, edge), Image.Resampling.LANCZOS))
        linear = np.power((pixels / 255.0 + 0.055) / 1.055, 2.4)
    else:
        linear = np.ones((edge, edge, 3))
    srgb = 1.055 * np.power(linear * tint, 1 / 2.4) - 0.055
    return (srgb * 255).round().clip(0, 255).astype("uint8")


def compact(source, output, *, name="Street", pbr=False):
    """Pack opaque surfaces. Optionally keep the original metallic and roughness factors."""
    doc, blob = parse_glb_chunks(source)
    count = len(doc["materials"])
    grid = 4 if count <= 16 else 8
    stride, gutter = 512 // grid, 4
    if count > grid * grid:
        raise ValueError("Too many streetscape slots")
    edge = stride - gutter * 2
    atlas = np.zeros((512, 512, 3), dtype="uint8")
    light = np.zeros_like(atlas)
    # Linear channels are uniform per slot. Reserve at least one texel of
    # gutter at each edge without a second full-resolution colour map.
    finish = np.zeros((grid * 32, grid * 32, 3), dtype="uint8") if pbr else None
    for slot in range(count):
        x, y = stride * (slot % grid), stride * (slot // grid)
        mat = doc["materials"][slot]
        if mat.get("alphaMode", "OPAQUE") != "OPAQUE" or "emissiveTexture" in mat:
            raise ValueError("This atlas requires opaque materials with constant emission")
        rgb = swatch(doc, blob, slot, edge)
        atlas[y:y + stride, x:x + stride] = np.pad(rgb, ((gutter, gutter), (gutter, gutter), (0, 0)), mode="edge")
        if pbr:
            profile = mat["pbrMetallicRoughness"]
            if "metallicRoughnessTexture" in profile:
                raise ValueError("This atlas requires constant finish factors")
            u, v = 32 * (slot % grid), 32 * (slot // grid)
            finish[v:v + 32, u:u + 32] = [255, round(255 * profile.get("roughnessFactor", 1)),
                                         round(255 * profile.get("metallicFactor", 1))]
        if "emissiveFactor" in mat:
            glow = np.array(mat["emissiveFactor"])
            srgb = 1.055 * np.power(glow, 1 / 2.4) - 0.055
            light[y:y + stride, x:x + stride] = (srgb * 255).round().clip(0, 255)
    image = BytesIO()
    Image.fromarray(atlas).save(image, format="PNG", optimize=True)
    b = Buffer()
    b.doc["images"] = [dict(bufferView=b.push(image.getvalue()), mimeType="image/png")]
    b.doc["textures"] = [dict(source=0)]
    b.doc["materials"] = [dict(name=name, pbrMetallicRoughness=dict(
        baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=0.81))]
    if np.any(light):
        image = BytesIO()
        Image.fromarray(light).save(image, format="PNG", optimize=True)
        b.doc["images"].append(dict(bufferView=b.push(image.getvalue()), mimeType="image/png"))
        b.doc["textures"].append(dict(source=1))
        b.doc["materials"][0].update(emissiveFactor=[1, 1, 1], emissiveTexture=dict(index=1))
    if pbr:
        image = BytesIO()
        Image.fromarray(finish).save(image, format="PNG", optimize=True)
        index = len(b.doc["images"])
        b.doc["images"].append(dict(bufferView=b.push(image.getvalue()), mimeType="image/png"))
        b.doc["textures"].append(dict(source=index))
        b.doc["materials"][0]["pbrMetallicRoughness"].update(
            metallicFactor=1, roughnessFactor=1, metallicRoughnessTexture=dict(index=index))
    data = {"POSITION": [], "NORMAL": [], "TEXCOORD_0": []}
    vertices = 0
    indices = []
    for _, slot, attrs, faces in triangles(doc, blob):
        indices.append(faces + vertices)
        vertices += len(attrs["POSITION"])
        uv = attrs.get("TEXCOORD_0")
        if uv is None:
            uv = np.full((len(attrs["POSITION"]), 2), 0.5)
        if not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1:
            raise ValueError("Fit UVs to the unit square before compacting")
        offset = np.array([slot % grid, slot // grid]) * stride
        attrs["TEXCOORD_0"] = ((uv * (edge - 1) + offset + gutter + 0.5) / 512).astype("f")
        for key in data:
            data[key].append(attrs[key])
    b.mesh(name, 0, {k: np.concatenate(v) for k, v in data.items()}, np.concatenate(indices))
    return b.save(output)
