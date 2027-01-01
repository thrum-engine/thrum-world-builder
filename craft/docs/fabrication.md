# Fabricate a static or articulated asset

Use `thrum_pipeline.asset.fabrication` to build repeatable hardware, track sections, rock or static groups
of vegetation. Keep the recipe in the game and build it with the Craft Python environment. The result is a GLB
with embedded maps, ready for the engine cooker. Work in metres with Y up. A vehicle faces negative Z.

```python
from pathlib import Path
from thrum_pipeline.asset.fabrication import Assembly, Finish, relief, scatter
from thrum_pipeline.asset.fabrication.turbine import Metals, nozzle, manifold

case = Finish("Anodised", (71, 94, 122), roughness=.41, metal=.79,
              normal=relief(scatter(256, 21), .18))
bright = Finish("Steel", (192, 190, 188), .25, .92)
shield = Finish("Ceramic", (73, 72, 71), .71)
feed = Finish("Copper", (169, 91, 54), .35, .9)
coil = Finish("Filament", glow=(.95, .19, .02))
metals = Metals(case, bright, shield, feed, coil)
motor = Assembly("Test stand")
motor.join(nozzle(metals, leaves=14, detail=1))
motor.join(manifold(metals, ports=6))
motor.bar(bright, (0, -2, 0), (0, -1, 0), .25)
print(motor.save(Path("motor.glb")))
```

The save receipt includes the triangle count, byte length and SHA-256. Rebuilding the same recipe
in the same environment gives identical bytes. Each distinct finish becomes one indexed primitive.
Byte-identical image maps are embedded once per file. Each primitive uses 16-bit indices until a referenced
index reaches 65,535, then 32-bit indices. This preserves the [glTF primitive restart reservation](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#meshes).
 Use smaller spatial groups where the game can
hide whole sections beyond a bend or a doorway.

## Shape and placement

- Use `plate`, `box`, `bar`, `ball` or `hose` for repeated parts. `revolve` takes ordered pairs of axial
  distance and radius. A partial arc makes a guard. A full turn produces a closed circumference.
  Use separate profiles on each side of a sharp crease.
- `grid` takes rows of world-space points, UVs and optional normals. Front faces point along
  increasing columns crossed with increasing rows. Set `flip=True` to reverse them. For openings, `cells` accepts a boolean array
  with one fewer row and column than the grid. A true entry keeps that face. For explicit triangle
  lists use `mesh`. Split vertices on UV seams and across a change in tangent handedness.
- `join(part, center, basis)` places a part. The three rows give its X, Y and Z axes and can include scale.
  A reflection reverses winding. `sweep.basis(tangent)` aims a part along a nonvertical path.
- `sweep.ribbon` drapes a strip over two edges sampled at increasing stations. Texture distance follows
  the station values. Increasing sample density on bends leaves the texture scale unchanged.
- `forms.chamfer` cuts the twelve edges and eight corners of a box with 44 triangles.
- `forms.fillet` rounds the edges and corners of a box while keeping its outside dimensions.
  `forms.loft` joins elliptical or boxy sections described by Z, half width, bottom and top.
  Increase `power` from two to six for a flatter roof and tighter shoulders.
- `forms.tufts` plants seeded, tapered ribbons on a set of roots. Give each blade a direction,
  a width and optionally a bend, measured in metres. Use two-sided material for grass and
  fabric pile. Supply surface normals to shade a patch of fur as a continuous mass.
- `path.Path3(points, closed=True)` fits a loop through xyz landmarks. Leave the first
  point out of the end. Use `curve.stations` for landmark distances and `curve.length` for
  the total distance. `curve.at(metres)` and `curve.direction(metres)` also take arrays.
  Open paths clip at their ends. Use `curve.frame(s)` for the orientation of a prop and
  `curve.offset(s, right, up)` for a position. Both require a nonvertical tangent.
- `geology.joints` makes a seeded weathered outcrop. Supply its foot, horizontal radii and height.

## Surfaces and kits

Finish RGB values are sRGB bytes. Metalness, roughness, emission factors and alpha cutoffs are in
the unit interval. The image fields accept RGB or RGBA arrays in byte range or encoded PNG or JPEG.
Use the ORM channels in occlusion, roughness, metalness order. Normal maps get a four-component tangent
with handedness for interchange. Thrum computes the corresponding basis from UV gradients at runtime.
Keep a record of source and licence for each texture.

`kit.kit_part(path, variant=0, lod=1)` reads one published Grove variant and LOD with external buffers,
local texture files and an identity mesh transform. A static copy retains its masks and two-sided leaves.
Wind and instance attributes require the live vegetation system. To trim leaf cards over a path, use
`part.without(inside, where=lambda material: material.mask is not None)`. The callback receives an N by 3
array and returns one boolean per vertex. A triangle touching a flagged vertex is removed along with
orphaned vertices. Test the final clearances separately. A face can span an obstacle between its corners.

## Measure and compare a reference

Use the approved orthographic pictures and a local model. `gauge.align_mesh(vertices,
front=(1,0,0), length=3.0)` turns a model that faces +X to −Z, centres it over
the ground and scales it uniformly to three metres. Preserve the source and its units.
Create a `gauge.Gauge(vertices, faces)` for the aligned triangle mesh. Pass two
broadcastable arrays to `g.face(axis, u, v, positive=True)`. The first hit comes
back as a signed world coordinate or NaN on a miss. Axis order is X(y,z), Y(z,x)
or Z(x,y). For an approximately symmetrical vehicle, `g.symmetrical_width(y, z)`
estimates the half width. Build new sections, openings and joints from those measurements.

Check the rebuild in the same frame and at the same sample spacing.
`gauge.silhouette_scores(a, b)` reports intersection over union of the filled
samples, plus median and 90th percentile depth differences over the overlap.
Review both side profiles if the subject is asymmetric. A high score can still hide
missing parts or a poor interior.

For clearance, `clearance.Clearance(vertices, faces).distances(origins, direction, reach)`
casts parallel rays and returns distances in metres or infinity. Sample the swept
envelope of moving parts, including steered wheels at maximum spring extension and
compression. The probes only measure surface hits. Rays starting and ending inside
a solid can miss the boundary. Both tools use Blender's BVH through Craft's bpy wheel.

### Optional Studio source

`THRUM_OFFLINE=1 node pipeline/studio_prop.mjs /path/to/prop` checks the local
`studio.json` receipt, original view hashes and `source.glb` bytes. A cache miss fails
offline. To create a **paid** source, verify the views and account permission first.
Put matched PNGs in `reference/` with `front.png` and at least one of `left.png`,
`right.png` or `back.png`. Use a separate directory for each subject. Only an explicit
`--live` invocation outside offline mode opens the connected Studio adapter.
Keep the receipt with the inputs. If an admission is uncertain, resolve the original
task before doing anything else. The helper does not save upload grants or signed URLs.

Some source files have compressed mesh buffers. Use
`node pipeline/glb_expand.mjs source.glb decoded.glb` to produce an uncompressed
working copy of an embedded EXT_meshopt_compression GLB. Keep provider material
in the project's private source folder and check its rights before redistribution.

## Move parts and lights

One Rig root has index zero. Each child has its own local pivot, transform and
unique name. Use the same Assembly object for repeated wheels, links or doors
to share their mesh. Times are strictly increasing seconds. Rotations use
unit quaternions in x, y, z, w order. The default interpolation is LINEAR.
Use STEP for switches.

```python
from pathlib import Path
from thrum_pipeline.asset.fabrication import Assembly, Finish
from thrum_pipeline.asset.fabrication.rig import Rig

lens = Assembly("Lens")
lens.box(Finish("Amber", (255, 157, 41)), (0, 0, 0), (.1, .1, .03))
rig = Rig("Beacon")
pivot = rig.node("Mount", translation=[0, .6, 0])
face = rig.node("Indicator", lens, parent=pivot)
bulb = rig.node("Bulb", parent=pivot, translation=[0, 0, -.025])
rig.light(bulb, color=[1, .4, .08], intensity=0, distance=2)
rig.channel("Flash", pivot, "translation", [0, 1], [[0, .6, 0], [0, .8, 0]])
rig.channel("Flash", bulb, "intensity", [0, .5, 1], [0, 12, 0])
rig.channel("Flash", face, "emission", [0, .5, 1], [[0,0,0], [1,.41,.1], [0,0,0]])
rig.save(Path("beacon.glb"))
```

[KHR_lights_punctual](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_lights_punctual/README.md)
uses linear RGB and candela for these lights. The optional `cone=(inner, outer)`
sets spot half angles in radians with the beam pointing along local −Z.
[KHR_animation_pointer](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_animation_pointer/README.md)
targets intensity and emissiveFactor. Give an animated lens its own unshared
single-material mesh. Check for light playback in the target application.
Players that ignore these optional extensions can still play the transform tracks.

For an editable scene in Blender, make a `blender.Stage(cache_directory)`, add
pivots with `stage.empty` and place parts with `stage.place(part, parent=pivot)`.
The stage converts the coordinates, maps material channels, caches texture files
atomically and packs them. Author mechanism constraints in Blender or sample
a solver into the Rig. Use `swatches.batch_swatches(part)` on an export copy
to combine compatible constant finishes into a small material atlas.
`Finish("Glass", opacity=.18)` produces alpha blending in the GLB.
Use a separate transparent surface in games with an opaque mesh pass.

For a local preview, import `PropPreview` from `web/lab/prop-preview.js`.
Create it with a canvas and optionally a `shell` mesh predicate. Load the GLB
ArrayBuffer with `await preview.load(bytes)`, then call `preview.activate(true)`.
Use `seek(seconds)` to check a frame or `setPlaying(true)` to play the first clip.
The preview evaluates the two optional lighting paths at the same absolute time as
the transforms. Use `display({wireframe:true})` to check density or
`display({hideBody:true})` to inspect the mechanism. Call `section('x', 0.3)` to
remove the first 30% of the model along X, measured against the bounds at
import. The cut stays still while parts move. Use `'-x'` to cut from the
other side, or choose either direction of Y or Z. Call `section()` to restore
the original material sides and shadows. Only the preview changes. The saved
mesh and the studio floor are untouched. Call `dispose()` on removal.

## Frame a moving subject

Select the parts that belong in the shot and pose the rig first. The camera can sit anywhere. A perspective fit changes its lens and shift while an orthographic fit changes its scale and shift. The camera, lights, parts and animation stay put.

```python
import bpy
import numpy as np
from thrum_pipeline.asset.fabrication.blender import evaluated_points, frame_subject

scene = bpy.context.scene
parts = [root, *root.children_recursive]
clouds = []
for time in (1, 25, 49, 73, 97):
    scene.frame_set(time)
    graph = bpy.context.evaluated_depsgraph_get()
    clouds.append(evaluated_points(parts, graph))
scene.frame_set(1)
frame_subject(scene, scene.camera, np.vstack(clouds), fill=(0.89, 0.81))
```

Here `root` is the assembly's Blender object. A single cloud fits a still. Stack the critical poses to keep framing constant for the entire clip. Sample every frame when a moving extremity might escape the crop. Each cloud uses the mesh data after evaluation in the supplied graph. Include the root explicitly when it is itself a mesh. Hidden render meshes are skipped. Realise procedural instances first. Use a fixed camera without keyed or driven lens and shift values. Fit before saving or rendering. Leave every selected point between the near and far clip planes. The fill limits are fractions of the uncropped image width and height, including the scene's pixel aspect.

## Put an assembly in the Blender Asset Browser

Keep stage lights, floors and cameras outside the collection. Put the parent at the origin, pack the textures and include all objects targeted by the rig. The preview is embedded in the saved file. No preferences or library directories change.

```python
from thrum_pipeline.asset.fabrication.blender import mark_collection_asset

mark_collection_asset(assembly_collection, "portrait.png", description="Hinged cabinet",
                      author="Workshop", tags=("Furniture", "Moving parts"))
```

Append just that collection in a factory scene and exercise its controls before shipping. The helper adds metadata and a preview. It leaves the dependency graph and original transforms intact.

## Verify

Run from the Craft directory.

```sh
export THRUM_OFFLINE=1
.venv/bin/python -m unittest tests/{test_fabrication,test_forms,test_path3,test_clearance,test_fabrication_rig}.py -v
node --test tests/{prop-lights,prop-section,studio-prop}.test.mjs
```

Check the GLB with the Khronos glTF Validator and cook it with `thrum check --cook`. Inspect the final
game from both sides in moving light. Look at silhouette, texel scale, reflections, material seams and
the nearest surface the camera can reach.
