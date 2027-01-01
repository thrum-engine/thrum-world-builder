"""Make a single draw per LOD plus a packed editable Blender scene."""
from __future__ import annotations

import json
import numpy as np
from PIL import Image

from ....buildings.city.cell import Buffer
from ....receipts import atomic_write_json
from ..geometry.finish import bytes_rgb, material
from .mesh import rings, turn
from .paint import wrap


def master(filename, glb, fit, route, segments):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    bpy.ops.import_scene.gltf(filepath=str(glb), import_pack_images=True)
    obj, = [o for o in scene.objects if o.type == "MESH"]
    obj.name = "Finish · edit geometry and baked UVs"
    obj.data.name = "Turned solid"
    # Retain a true generative section as a second, independently editable
    # object. The surface swatches remain editable in the packed game mesh.
    mesh = bpy.data.meshes.new("Metric section")
    mesh.from_pydata([(r,0,h) for h,r,_ in route], [(i,i+1) for i in range(len(route)-1)], [])
    shape = bpy.data.objects.new("Section · enable to edit the lathe", mesh)
    scene.collection.objects.link(shape)
    rotate = shape.modifiers.new(name="Full turn", type="SCREW")
    rotate.axis = "Z"
    rotate.steps = rotate.render_steps = segments
    rotate.use_merge_vertices = True
    rotate.merge_threshold = .00001
    rotate.use_normal_calculate = True
    shape.hide_render = True
    shape.hide_set(True)
    bpy.data.texts.new("Measurements.json").write(json.dumps(fit, indent=2))
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(filename), compress=True)


def manufacture(task, fit, out):
    kit = out/"kit"
    kit.mkdir()
    maps, light = wrap(task, fit)
    atomic_write_json(out/"lighting.json", light)
    for name, image in zip(("base", "surface", "finish"), maps):
        Image.fromarray(bytes_rgb(image)).save(out/(name + ".png"))
    models, costs = [], []
    seg = task.options.get("segments",80)
    for i, label in enumerate(("near","street","distant")):
        route, details = rings(fit, i)
        count = max(8, round(seg/(2**i)/4)*4)
        geom, faces = turn(route, count)
        output = Buffer()
        output.doc["asset"]["generator"] = "Thrum Craft"
        pixels = max(128, maps[0].shape[0] >> i)
        material(output, fit["material"].title(), maps, (pixels*2, pixels))
        output.mesh("TurnedSolid", 0, geom, faces)
        name = f"{task.id}-{label}.glb"
        output.save(kit/name)
        models.append(name)
        costs.append(dict(model=name, triangles=len(faces), sectors=count, **details))
        if i == 0:
            master(out/"master.blend", kit/name, fit, route, count)
    radius = costs[0]["seating_radius_m"]
    member = dict(model=models[0], lods=models[1:], pivot="ground", surface=fit["material"],
                  footprint_m=[radius*2]*2, triangles=costs[0]["triangles"],
                  bearings_m=[[radius*x,0,radius*z] for x,z in [(0,1),(0,-1),(1,0),(-1,0)]],
                  sockets={"mouth":[0, fit["height_m"], 0]})
    scene = dict(members={"body": member}, levels=costs, hollow=fit["hollow"])
    atomic_write_json(kit/"scene.json", scene)
    return dict(entry=models[0], members=scene["members"])
