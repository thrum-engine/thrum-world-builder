"""One-off Blender sculpt for static, overlapping branches. No renderer or UI."""
import bpy
import bmesh
import collections
import json
import math
import sys
import time
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def sets(a, width=3):
    return [a[i:i + width] for i in range(0, len(a), width)]


def remove_fragments(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    components = []
    rest = set(bm.verts)
    while rest:
        seed = rest.pop()
        seen = {seed}
        todo = [seed]
        while todo:
            v = todo.pop()
            for edge in v.link_edges:
                w = edge.other_vert(v)
                if w not in seen:
                    todo.append(w)
                    seen.add(w)
                    rest.remove(w)
        components.append(seen)
    main = max(components, key=len)
    chips = [v for v in bm.verts if v not in main]
    if chips:
        bmesh.ops.delete(bm, geom=chips, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    if bm.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    assert all(e.is_contiguous for e in bm.edges), "non-manifold remesh"
    bm.to_mesh(mesh)
    bm.free()
    return len(chips)


def apply(obj, kind, **settings):
    bpy.context.view_layer.objects.active = obj
    modifier = obj.modifiers.new(name="sculpt", type=kind)
    for k, v in settings.items():
        setattr(modifier, k, v)
    assert 'FINISHED' in bpy.ops.object.modifier_apply(modifier=modifier.name)


def sculpt(spec):
    """Blender volumes require closed, consistently oriented shells."""
    vertices, triangles, texture, surfaces = [], [], [], []
    for j, part in enumerate(spec['parts']):
        offset = len(vertices)
        vertices.extend(Vector(p) for p in sets(part['p']))
        texture.extend(Vector(uv) for uv in sets(part['uv'], 2))
        for tri in sets(part['i']):
            triangles.append(tuple(i + offset for i in tri))
            surfaces.append(j)
    tree = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
    data = bpy.data.meshes.new("input")
    data.from_pydata(vertices, [], triangles)
    bm = bmesh.new()
    bm.from_mesh(data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.000001)
    assert all(e.is_contiguous for e in bm.edges), "source has an open seam"
    bm.to_mesh(data)
    bm.free()
    data.update()
    obj = bpy.data.objects.new("union", data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    step = spec['millimetres'] * .001
    data.remesh_voxel_size = step
    data.remesh_voxel_adaptivity = 0.0
    data.use_remesh_preserve_volume = True
    assert 'FINISHED' in bpy.ops.object.voxel_remesh()
    chips = remove_fragments(obj.data)
    apply(obj, 'SMOOTH', factor=.81, iterations=10)
    apply(obj, 'TRIANGULATE')
    dense = obj.data
    high = BVHTree.FromPolygons([v.co for v in dense.vertices], [f.vertices[:] for f in dense.polygons], all_triangles=True)
    project = make_uv(tree, vertices, triangles, texture, surfaces)
    outputs = []
    # Each simplification starts from the same closed, smoothed union.
    for target in spec['budgets']:
        obj.data = dense.copy()
        apply(obj, 'DECIMATE', ratio=min(1., target / len(dense.polygons)), use_collapse_triangulate=True)
        lod = obj.data
        remove_fragments(lod)
        lod.update()
        assert all(len(f.vertices) == 3 for f in lod.polygons)
        layer = transfer(lod, project, high, step)
        outputs.append(layer)
        print("Tier", target, len(lod.vertices), len(lod.polygons), "repair", layer['repair'], flush=True)
    return dict(levels=outputs, discarded=chips, highFaces=len(dense.polygons),
                version=bpy.app.version_string, build=bpy.app.build_hash.decode())


def make_uv(tree, vertices, triangles, texture, surfaces):
    # Interpolate source UVs on the nearest point of the input surface.
    def project(p):
        point, normal, face, _ = tree.find_nearest(p)
        i, j, k = triangles[face]
        ab = vertices[j] - vertices[i]
        ac = vertices[k] - vertices[i]
        ap = point - vertices[i]
        area = ab.cross(ac)
        den = max(area.length_squared, 1.e-30)
        b = area.dot(ap.cross(ac)) / den
        c = area.dot(ab.cross(ap)) / den
        st = texture[i] * (1.-b-c) + texture[j] * b + texture[k] * c
        return st, surfaces[face]
    return project


def ambient(point, normal, tree, step):
    # Only the small concavities belong in the asset. Scene lighting and
    # terrain contact remain independent of where the piece is used.
    n = normal.normalized()
    t = n.orthogonal().normalized()
    b = n.cross(t)
    shadow = 0.
    samples = 24
    for i in range(samples):
        z = math.sqrt((i+.5) / samples)
        r, a = math.sqrt(1.-z*z), 2.39996323 * i
        d = n*z + t*(r*math.cos(a)) + b*(r*math.sin(a))
        _, _, _, distance = tree.ray_cast(point + n*step*.8, d, .167)
        if distance is not None:
            shadow += (1. - distance/.167)**1.65
    return round(255 * max(.18, 1.-1.03*shadow/samples))


def transfer(mesh, project, high, step):
    verts, coords, faces = [], [], []
    repair = 0
    for v in mesh.vertices:
        p = v.co
        n = v.normal.normalized()
        if n.length_squared < .99:
            n = Vector((0,1,0))
        verts.append([*[round(x, 7) for x in p], *[round(x, 6) for x in n], ambient(p, n, high, step)])
        coords.append(project(p))
    for f in mesh.polygons:
        i, j, k = f.vertices
        pa, pb, pc = [v.co for v in (mesh.vertices[i], mesh.vertices[j], mesh.vertices[k])]
        sides = (pb-pa, pc-pa)
        a, b, c = [coords[idx] for idx in (i, j, k)]
        st, material = project(f.center)
        # Keep whole tiles continuous across the radial and grain repeats.
        uv = [Vector([x-round(x-y) for x,y in zip(v[0],st)]) for v in (a,b,c)]
        du = uv[1] - uv[0]
        dv = uv[2] - uv[0]
        det = abs(du.x*dv.y-du.y*dv.x)
        rate = det / max(1.e-13, f.area * 2)
        if rate < .33 or rate > 42 or not (a[1] == b[1] == c[1] == material):
            # At the fused junction a new patch has no old texture chart.
            # Continue the grain around the bend in a local tangent frame.
            n = f.normal
            t = n.cross(Vector((1,0,0)))
            if t.length < .13:
                t = n.orthogonal()
            t.normalize()
            b = t.cross(n)
            uv = [st + Vector((t.dot(p-f.center),-b.dot(p-f.center))) / .49 for p in (pa,pb,pc)]
            repair += 1
        faces.append([i,j,k,material,*[round(x,7) for v in uv for x in v]])
    return dict(vertices=verts, faces=faces, repair=repair)


if __name__ == '__main__':
    source, dest = map(Path, sys.argv[sys.argv.index('--')+1:])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    started = time.monotonic()
    out = sculpt(json.loads(source.read_text()))
    print("Sculpt", out['version'], out['highFaces'], "faces", round(time.monotonic()-started,2), "seconds")
    dest.write_text(json.dumps(out, separators=(',',':'), allow_nan=False))

