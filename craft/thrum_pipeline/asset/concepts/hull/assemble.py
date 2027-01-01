"""Keep a high resolution editable solid and three compact, single draw meshes."""
from __future__ import annotations

import json
import numpy as np
from PIL import Image

from ....buildings.city.cell import Buffer
from ....receipts import atomic_write_json
from ..geometry.finish import bytes_rgb, material
from .paint import PAD, bake
from .reduce import tiers
from .views import CHARTS, axes, project
from .volume import compare


def geometry(points, faces, fit, plates):
    import trimesh
    shape = trimesh.Trimesh(points, faces, process=False)
    normals = np.float32(shape.vertex_normals)
    basis = np.stack([axes(view) for view in CHARTS])
    chart = (shape.face_normals @ basis[:,2].T).argmax(axis=1)
    # A vertex may share its normal while sampling several atlas islands.
    keys, remap = np.unique((chart[:,None]*len(points) + faces).ravel(),return_inverse=True)
    views, ids = np.divmod(keys,len(points))
    xyz, n = points[ids], normals[ids]
    uv = np.empty((len(xyz),2),dtype="f")
    size = fit["size_m"]
    unseen = hidden = 0.
    centres = shape.triangles_center
    for i,view in enumerate(CHARTS):
        mask = views == i
        xy = project(xyz[mask],size,view)
        uv[mask] = ((xy*(1-2*PAD)+PAD) + [i%3,i//3]) / [3,2]
        plate = plates[view]
        pick = chart == i
        area = shape.area_faces[pick]
        if plate.source is None:
            unseen += float(area.sum())
            continue
        v = centres[pick]
        xy = project(v,size,view)
        x,y = np.clip(np.int32((xy*(1-2*PAD)+PAD)*len(plate.depth)),0,len(plate.depth)-1).T
        distance = plate.depth[y,x] - (v-[0,size[1]/2,0]) @ basis[i,2]
        hidden += float(area[distance>fit["pitch_m"]*2.8].sum())
    tangent = basis[views,0].copy()
    tangent -= n*(n*tangent).sum(axis=1)[:,None]
    length = np.linalg.norm(tangent, axis=1)
    degenerate = length<1e-5
    tangent[degenerate] = np.cross(n[degenerate],basis[views[degenerate],1])
    tangent /= np.maximum(1e-8,np.linalg.norm(tangent,axis=1,keepdims=True))
    t = np.column_stack((tangent,-np.ones(len(n),dtype="f")))
    if np.min(np.linalg.norm(n,axis=1)) < .999:
        raise ValueError("A thin feature produced undefined vertex normals. Check the silhouettes.")
    metrics = dict(inferred_area=round(unseen/shape.area,5),occluded_area=round(hidden/shape.area,5))
    return dict(POSITION=xyz,NORMAL=n,TEXCOORD_0=uv,TANGENT=t), remap.reshape(-1,3), metrics


def master(output, file, points, faces, fit):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    bpy.ops.import_scene.gltf(filepath=str(file), import_pack_images=True)
    obj, = [o for o in sc.objects if o.type == "MESH"]
    obj.name = "Paint · reloaded near model"
    mesh = bpy.data.meshes.new("Surface before reduction")
    mesh.from_pydata((points[:,[0,2,1]]*[1,-1,1]).tolist(),[],faces.tolist())
    mesh.update()
    shape = bpy.data.objects.new("Sculpt · retained solid",mesh)
    sc.collection.objects.link(shape)
    shape.hide_render = True
    shape.hide_set(True)
    bpy.data.texts.new("Measurements.json").write(json.dumps(fit,indent=2))
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(output/"master.blend"),compress=True)


def manufacture(task, fit, out):
    kit = out/"kit"
    kit.mkdir()
    folder = task.fit_dir
    masks = {view: np.asarray(Image.open(folder/(view+".png")))>0 for view in fit["observations"]}
    with np.load(folder/"surface.npz",allow_pickle=False) as data:
        points,faces = data["points"],data["faces"]
    atlas, plates = bake(task,fit,masks)
    for name,map_data in zip(("base","surface","finish"),atlas):
        Image.fromarray(bytes_rgb(map_data)).save(out/(name+".png"))
    reports, models = [], []
    finish = task.options.get("material","paint")
    for level,(v,t,stats) in enumerate(tiers(points,faces,task.options.get("triangles",15000))):
        attrs,indices,coverage = geometry(v,t,fit,plates)
        scores = compare(v,t,masks,fit["size_m"])
        limit = task.options.get("min_overlap",.90) - (0,.026,.067)[level]
        if min(scores.values()) < limit:
            raise ValueError(f"Level {level} failed silhouette checks {scores}. Check the mesh budget and thin features.")
        buffer = Buffer()
        buffer.doc["asset"]["generator"] = "Thrum Craft"
        pixels = max(128,len(plates["front"].depth) >> level)
        material(buffer, finish.title(), atlas, (pixels*3,pixels*2))
        buffer.mesh("RegisteredSolid",0,attrs,indices)
        filename = f"{task.id}-lod{level}.glb"
        buffer.save(kit/filename)
        reports.append(dict(model=filename,overlap=scores,**stats,**coverage))
        models.append(filename)
        if level == 0:
            master(out,kit/filename,points,faces,fit)
            bounds = [v.min(axis=0),v.max(axis=0)]
            corners = v[v[:,1]<min(9e-5,fit["pitch_m"]*.05)]
            support = [corners[np.argmax(corners @ d)].tolist() for d in
                       [[1,0,1],[1,0,-1],[-1,0,-1],[-1,0,1]]]
            bearings = [p for i,p in enumerate(support) if p not in support[:i]]
    member = dict(model=models[0],lods=models[1:],pivot="ground",surface=finish,bearings_m=bearings,
                  footprint_m=(bounds[1]-bounds[0])[[0,2]].tolist())
    scene = dict(members={"body":member},levels=reports)
    atomic_write_json(kit/"scene.json",scene)
    near = reports[0]
    return dict(entry=models[0],members=scene["members"],review=[
        f"Photo coverage estimate by area. Inferred {near['inferred_area']:.1%}, obscured {near['occluded_area']:.1%}.",
        "Run settle on the destination surface before using the prop as a support."])
