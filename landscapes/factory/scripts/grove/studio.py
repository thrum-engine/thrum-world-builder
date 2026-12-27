"""Inspect the actual interchange files in an independent DCC. No saved preferences."""
from pathlib import Path
import bpy
import sys
import argparse
from mathutils import Vector
from math import radians

ap = argparse.ArgumentParser()
ap.add_argument('source', type=Path)
ap.add_argument('output', type=Path)
ap.add_argument('--size', type=int, default=960)
ap.add_argument('--samples', type=int, default=16)
ap.add_argument('--tilt', type=float, default=.38)
ap.add_argument('--turn', type=float, default=20)
ap.add_argument('--zoom', type=float, default=1)
ap.add_argument('--focus', type=float, default=.46)
ap.add_argument('--cpu', action='store_true')
args=ap.parse_args(sys.argv[sys.argv.index('--')+1:])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(args.source.resolve()))
scene=bpy.context.scene
objects=[o for o in scene.objects if o.type=='MESH']
assert objects
corners=[o.matrix_world @ Vector(v) for o in objects for v in o.bound_box]
lo=Vector([min(p[k] for p in corners) for k in range(3)])
hi=Vector([max(p[k] for p in corners) for k in range(3)])
size=max(hi-lo)
assert size>0
print('Grove reimport',args.source.name,'meshes',len(objects),'bounds',lo,hi,'triangles',sum(len(o.data.loop_triangles) for o in objects))
scene.render.engine='CYCLES'
if not args.cpu:
    prefs=bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type='METAL'
    prefs.refresh_devices()
    for device in prefs.devices:
        device.use=device.type=='METAL'
    assert any(d.use for d in prefs.devices)
    scene.cycles.device='GPU'
    print('Grove devices',[(d.type,d.name) for d in prefs.devices if d.use])
scene.cycles.samples=args.samples
scene.cycles.max_bounces=4
scene.cycles.transparent_max_bounces=32
scene.cycles.use_denoising=abs(args.tilt)>=.22
scene.world=bpy.data.worlds.new("Sky")
scene.world.color=(.68,.78,.9)
scene.view_settings.view_transform='AgX'
scene.view_settings.look='AgX - Medium High Contrast'
scene.render.resolution_x=args.size
scene.render.resolution_y=args.size
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.film_transparent=False
scene.render.filepath=str(args.output.resolve())
target=lo.lerp(hi,.5)
target.z=lo.z+(hi.z-lo.z)*args.focus
from math import sin,cos
a=radians(args.turn)
direction=Vector((sin(a),-cos(a),args.tilt)).normalized()
bpy.ops.object.camera_add(location=target+direction*size*3.1)
cam=bpy.context.object
cam.data.type='ORTHO'
cam.data.ortho_scale=size*1.16/args.zoom
cam.data.clip_start=size*.001
cam.data.clip_end=size*20
cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
scene.camera=cam
for orientation,power,tint,soft in [((-.76,-.8,1.1),54,(1,.83,.62),.65),((.5,.9,.52),68,(1,.91,.72),.52),((.79,-.56,.42),16,(.58,.72,1),.98)]:
    bpy.ops.object.light_add(type='AREA',location=target+Vector(orientation)*size*1.6)
    light=bpy.context.object
    light.data.energy=power*size**2
    light.data.color=tint
    light.data.size=soft*size
    light.rotation_euler=(target-light.location).to_track_quat('-Z','Y').to_euler()
# Negative angles are inspection views. A real plinth blocks the camera
# entirely. Face a matte backdrop towards it and bounce light up underneath.
if args.tilt<0:
    bpy.ops.object.light_add(type='AREA',location=target+Vector((-.38,-.72,-1))*size*1.6)
    bounce=bpy.context.object
    bounce.data.energy=31*size**2
    bounce.data.size=1.2*size
    bounce.rotation_euler=(target-bounce.location).to_track_quat('-Z','Y').to_euler()
    bpy.ops.mesh.primitive_plane_add(size=8*size,location=target-direction*size*2.1)
    bpy.context.object.rotation_euler=direction.to_track_quat('Z','Y').to_euler()
else:
    bpy.ops.mesh.primitive_plane_add(size=(7 if args.tilt<.22 else 200)*size,location=(target.x,target.y,lo.z-.00015*size))
surface=bpy.data.materials.new('Backing')
surface.use_nodes=True
bsdf=surface.node_tree.nodes.get('Principled BSDF')
bsdf.inputs['Base Color'].default_value=(.102,.117,.123,1)
bsdf.inputs['Roughness'].default_value=.94
bpy.context.object.data.materials.append(surface)
bpy.ops.render.render(write_still=True)
# Reject blank output even if the importer and path tracer succeeded.
from array import array
image=bpy.data.images.load(str(args.output.resolve()),check_existing=False)
pixels=array('f',[0])*(image.size[0]*image.size[1]*image.channels)
image.pixels.foreach_get(pixels)
if max(max(pixels[c::image.channels]) for c in range(3))<.003:
    raise RuntimeError('No lit pixels in the inspection view')
