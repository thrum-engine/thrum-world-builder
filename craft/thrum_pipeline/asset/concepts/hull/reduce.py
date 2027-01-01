"""Preserve manifold edges through reduction before introducing UV seams."""
from __future__ import annotations

import numpy as np

from .volume import closed, signed_volume


def collapse(points, faces, target):
    # This modifier checks the link condition at the edge it wants to
    # collapse. A fast draw-only simplifier produced duplicate hidden faces
    # at silhouettes where thin wires curl back over larger solids.
    import bpy
    if len(faces) <= target:
        return points, faces
    mesh = bpy.data.meshes.new("Solid")
    obj = bpy.data.objects.new("Level", mesh)
    try:
        mesh.from_pydata(points.tolist(), [], faces.tolist())
        mesh.update()
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        mod = obj.modifiers.new(name="Solid", type="DECIMATE")
        mod.ratio = target/len(faces)
        mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
        mesh.calc_loop_triangles()
        xyz = np.empty(len(mesh.vertices)*3, dtype="f")
        indices = np.empty(len(mesh.loop_triangles)*3, dtype=np.int32)
        mesh.vertices.foreach_get("co", xyz)
        mesh.loop_triangles.foreach_get("vertices", indices)
        return xyz.reshape(-1,3), indices.reshape(-1,3)
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def tiers(points, faces, budget):
    original = signed_volume(points, faces)
    last = len(faces) + 1
    euler = len(points) - len(faces)//2
    for level, ratio in enumerate((1, .28, .072)):
        target = 2*int(min(len(faces),budget)*ratio/2)
        xyz, tris = collapse(points, faces, target)
        xyz = xyz.copy()
        xyz[:,1] -= xyz[:,1].min()
        if not 4 <= len(tris) < last:
            raise ValueError(f"No cheaper closed mesh for level {level}. Check thin features and the triangle budget.")
        if len(tris) > budget or not closed(xyz,tris) or len(xyz) - len(tris)//2 != euler:
            raise ValueError(f"Topology or budget changed at level {level}. Increase the triangle budget.")
        volume = signed_volume(xyz,tris)
        if volume <= 0 or abs(volume/original-1) > (.025,.07,.17)[level]:
            raise ValueError(f"Level {level} lost too much volume. Increase the triangle budget.")
        last = len(tris)
        yield xyz,tris,dict(triangles=last,volume_m3=volume,volume_change=round(volume/original-1,6))
