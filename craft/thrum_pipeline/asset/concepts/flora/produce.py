"""Bridge the common concept contract to Grove and an editable Blender master."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

from ..api import Task
from ..recipe import FACTORY

DRIVER = FACTORY/"scripts/grove/species/ref-plant/index.mjs"


def assemble(fit: dict, root: Path, kit: Path):
    kit.mkdir()
    built = subprocess.run(
        ["node", str(DRIVER)], cwd=FACTORY, text=True, capture_output=True,
        input=json.dumps({"fit": fit, "root": str(root.resolve()), "kit": str(kit.resolve())}),
    )
    if built.returncode:
        raise ValueError("Grove could not grow this plant. " + built.stderr[-1400:])
    return json.loads(built.stdout)


def master(path: Path, fit: dict, members: dict):
    # One selectable collection per seed. The wood, leaves and petioles
    # are separate meshes. A linked selection edits an individual organ.
    import bpy
    import numpy as np

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    recipe = bpy.data.texts.new("Growth record.json")
    recipe.write(json.dumps(fit, ensure_ascii=False, indent=2))
    offset = 0.0
    for name, member in members.items():
        coll = bpy.data.collections.new("Specimen " + name)
        scene.collection.children.link(coll)
        bpy.ops.object.select_all(action="DESELECT")
        bpy.ops.import_scene.gltf(filepath=str(path.parent/"kit"/member["model"]), import_pack_images=True)
        imported = [o for o in bpy.context.selected_objects if o.type == "MESH"]
        if len(imported) != 1:
            raise ValueError("Expected one plant per GLB.")
        plant = imported[0]
        bpy.context.view_layer.objects.active = plant
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.separate(type="MATERIAL")
        bpy.ops.object.mode_set(mode="OBJECT")
        for obj in bpy.context.selected_objects:
            if obj.type != "MESH":
                continue
            for src in list(obj.users_collection):
                src.objects.unlink(obj)
            coll.objects.link(obj)
            mesh = obj.data
            organ = mesh.materials[mesh.polygons[0].material_index].name.split(".")[0]
            obj.name = name + " · " + organ
            obj.location.x += offset
            weights = mesh.attributes.get("_WIND")
            if weights is None or weights.domain != "POINT":
                raise ValueError("The reimport lost the Grove wind field.")
            values = np.empty((len(mesh.vertices), 4), dtype=np.float32)
            weights.data.foreach_get("color", values.ravel())
            for channel, field in enumerate(("Stem bend", "Branch bend", "Flutter", "Phase")):
                group = obj.vertex_groups.new(name=field)
                encoded = np.rint(values[:, channel]*255)
                for weight in np.unique(encoded):
                    if weight:
                        group.add(np.flatnonzero(encoded == weight).tolist(), float(weight)/255, "REPLACE")
        offset += 2.23*member["radius_m"]
    for texture in bpy.data.images:
        if texture.users and not texture.packed_file:
            texture.pack()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True, check_existing=False, copy=True)


def produce(task: Task, fit: dict, out: Path) -> dict:
    if task.fit_dir is None:
        raise ValueError("The flora build needs the completed fit directory.")
    record = assemble(fit, task.fit_dir, out/"kit")
    master((out/"master.blend").resolve(), fit, record["members"])
    (out/"plant-study.json").write_text(json.dumps(record["evidence"], indent=2)+"\n")
    record["review"] = [
        "Inspect each outer blade under opposing light, plus branch collars and wind response.",
        "Check the actual member footprint and crown base before assigning it to a planting band.",
    ]
    for name, study in record["evidence"]["studies"].items():
        if chosen := study.get("adapted"):
            record["review"].append(
                f"Check {name}'s fold and silhouette. Retained {chosen['leaves']} leaves and reduced "
                f"blade subdivisions from {chosen['before']} to {chosen['after']} total triangles.")
    return record
