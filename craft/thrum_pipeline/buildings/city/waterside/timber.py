"""Bind a measured finish to individual timber cuts, before bevel and triangulation."""
from collections import defaultdict

import numpy as np

from .finish import SOURCES, cut_uv
from .grain import Grain
from .timber_book import Book, compact_stock


def components(part):
    """Separate touching but independently cut boards by vertex ownership."""
    parent = list(range(len(part.vertices)))

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for face in part.faces:
        root = find(face[0])
        for i in face[1:]:
            parent[find(i)] = root
    groups = defaultdict(list)
    for i, face in enumerate(part.faces):
        groups[find(face[0])].append(i)
    for indices in groups.values():
        yield indices, np.unique(np.concatenate([part.faces[i] for i in indices]))


def leaf_book(source, plan):
    book = Book(source, plan, 1024)
    strips = {m: [book.cut((1.139, .094), 653, m)] for m in ("Iron", "Brass")}
    return book, strips


def porch_book(source, plan):
    book = Book(source, plan, 1280)
    # Sawn profiles share stock across the whole lot. Shorter pieces use
    # a different offset and direction, preserving physical texel density.
    longest = max(plan.width, plan.depth)
    stock = {kind: [book.cut((longest, .184), 198, kind, nails=True) for _ in range(3)]
             for kind in ("Cedar", "Fir", "Plank")}
    stock[plan.paint] = [book.cut((1.55, .141), 548, plan.paint) for _ in range(3)]
    stock["Cream"] = [book.cut((2.44, .156), 434, "Cream") for _ in range(3)]
    stock["Pitch"] = [book.cut((1.57, .146), 430, "Pitch") for _ in range(2)]
    stock["Lettering"] = [book.cut((2.86, .425), 429, plan.paint, shelter=.39)]
    for kind in ("Iron", "Brass"):
        stock[kind] = [book.cut((1.316, .107), 441, kind)]
    return book, stock


def door_strip(book, low, high, kind):
    """Wear at the lock rail, stile and lower kick rail, anchored to the hardware."""
    along, cross = sorted((0, 2), key=lambda i: low[i] - high[i])
    size = ((high - low)[along], (high - low)[cross])
    grips = []
    for x, z, radius in ((.554, 1.058, .144), (.463, 1.105, .093), (-.049, .156, .126)):
        point = np.array([x, 0, z]) - low
        grips.append((point[along], point[cross], radius))
    return book.cut(size, 428, kind, contact=grips, shelter=.059)


def charts(part, name, book, pool, seed):
    label = name.split(".")[-1]
    rng = np.random.default_rng(seed % 2**32)
    points = np.asarray(part.vertices)
    for faces, vertices in components(part):
        kind = part.materials[faces[0]]
        if kind not in pool and label != "Entry":
            continue
        low, high = [fn(points[vertices], axis=0) for fn in (np.min, np.max)]
        size = high - low
        if label == "Siding" and size[2] > .24:
            continue  # inner lining, not a lap board
        if label == "Entry" and kind == book.plan.paint:
            strip = door_strip(book, low, high, kind)
            start, reverse = 0., False
        else:
            if label == "Nameboard" and kind == book.plan.paint:
                kind = "Lettering"
            if kind not in pool:
                continue
            strip = rng.choice(pool[kind])
            start = rng.uniform(0, max(0, 1 - max(size) / strip.length_m))
            reverse = bool(rng.integers(2))
        yield faces, low, size, strip, start, reverse


def project(obj, part, book, assignments, mat):
    """Map all sides before authoring bevels so each bevel inherits its own edges."""
    cut_uv(obj)
    mesh = obj.data
    layer = mesh.uv_layers.active
    uv = np.empty((len(mesh.loops), 2), dtype="f")
    layer.uv.foreach_get("vector", uv.ravel())
    points = np.asarray(part.vertices)
    slot = len(mesh.materials)
    mesh.materials.append(mat)
    for faces, low, size, strip, start, reverse in assignments:
        for i in faces:
            poly = mesh.polygons[i]
            poly.material_index = slot
            axis = int(np.argmax(np.abs(poly.normal)))
            along, cross = sorted((j for j in range(3) if j != axis), key=lambda j: -size[j])
            p = points[list(part.faces[i])] - low
            u = p[:, along] / max(strip.length_m, size[along]) + start
            if reverse:
                u = 1 - u
            v = p[:, cross] / max(.0001, size[cross])
            region = slice(poly.loop_start, poly.loop_start + poly.loop_total)
            uv[region, 0] = (strip.left + .5 + u * (strip.width - 1)) / book.width
            uv[region, 1] = 1 - (strip.top + .5 + v * (strip.height - 1)) / book.height
    layer.uv.foreach_set("vector", uv.ravel())
    mesh["preserve_uv"] = True


def bind(s, folder, approved):
    """Only stock already checked by the waterside release gate can enter a building."""
    import bpy
    source = Grain.read(SOURCES / "drift.png", width_m=1.48)
    if source.digest != approved.get("drift"):
        raise ValueError("Timber reference changed since approval")
    p = s.plan
    report = {"sample": source.measures(), "scale": "assumed width of diffuse stock swatch",
              "atlases": {}, "stock": compact_stock(folder)}
    exterior = {"Siding", "Jambs", "Sashes", "Shutters", "Lights", "Nameboard", "Louver"}
    for kind, factory, roles in (("CutDoor", leaf_book, {"Entry"}), ("CutStock", porch_book, exterior)):
        book, pool = factory(source, p)
        cuts = {}
        for j, (name, part) in enumerate(s.parts.items()):
            if name.split(".")[-1] in roles and part.faces:
                cuts[name] = list(charts(part, name, book, pool, p.seed + j * 773))
        mat = book.bind(folder, kind)
        for name, assignments in cuts.items():
            project(bpy.data.objects[name], s.parts[name], book, assignments, mat)
        report["atlases"][kind] = dict(cuts=sum(map(len, cuts.values())), strips=len(book.rows),
            size_px=[book.width, book.height], age_years=book.age, shelter=book.shelter)
    return report


def runtime_uv(obj):
    if not obj.data.get("preserve_uv"):
        cut_uv(obj)
        return
    # Blender interpolates bevel UVs in parallel. Collapse sub-ULP variation
    # before glTF deduplication to keep independently built kits identical.
    # On a 2K atlas the largest rounding shift is 1/32 of one texel.
    mesh = obj.data
    layer = mesh.uv_layers.active
    uv = np.empty(len(mesh.loops) * 2, dtype="f")
    layer.uv.foreach_get("vector", uv)
    uv = np.rint(uv * 32768) / 32768
    layer.uv.foreach_set("vector", uv)
