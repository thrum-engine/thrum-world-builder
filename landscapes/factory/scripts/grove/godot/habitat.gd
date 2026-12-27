extends Node3D
## Instantiable habitat at world origin. Camera, light, river, input and game
## state belong to the receiving game. It can drive travel() itself or let the
## active camera drive it. All data below the scene is game-local.

@export var follow_camera := true
@export var enable_collisions := true
@export var wind_speed := 1.0

var root: String
var site: Dictionary
var definition: Array
var worker: RefCounted
var work:=Thread.new()
var pending: Dictionary
var colliders: Array
var updates:=0
var longest_job:=0
var last_request:=Vector3(1e6,1e6,1e6)
var max_lag:=0.
var resident: Dictionary
var chunks: Dictionary
var panels: Dictionary
var tiles: Dictionary
var meshes: Dictionary
var batches: Dictionary
var textures: Dictionary
var surfaces: Dictionary
var coarse: ShaderMaterial
var survey: PackedFloat32Array
var connections: Dictionary
var local_heights: Texture2DArray
var sample_width: int
var ring: int
var active := Vector2i(-20000,-20000)
var walked := Vector3(1e6,1e6,1e6)
var data_radius := 2
var sim_time := 0.0
var peak := 0
var evictions := 0
var admissions := 0
var support_peak := 0
var immediate_trips := 0
var demand_trips := 0
var streamed_bytes := 0
var sampled_bytes := 0
var live_bytes := 0
var peak_bytes := 0
var queued_peak := 0
var submitted := 0
var full := 0
var automatic_time := true
var water_level: float
var water_pixels := PackedByteArray()
var water_texture: ImageTexture
var datum: float
var geometry: Dictionary
var origin: Vector2
var limit: Vector2
var page_size: int
var count_x: int
var count_z: int
var decks: Array = []

func _ready():
    root = get_script().resource_path.get_base_dir()
    site = JSON.parse_string(_bytes("site").get_string_from_utf8())
    assert(site.schema == 1)
    definition = site.definitions
    var g = site.layout
    origin = Vector2(g.origin[0],g.origin[1])
    limit = origin + Vector2(site.world.grid.width, site.world.grid.length)
    page_size = int(g.size)
    count_x = int(g.columns)
    count_z = int(g.rows)
    water_level = site.world.river.fall
    datum = site.world.river.get("datum",0.)
    for path in site.atlas:
        textures[path] = _texture(path)
    if not definition.is_empty() and definition[-1].has("datum"): _sockets()
    _library()
    if site.has("infrastructure"): _works()
    for p in site.get("embeds",[]):
        if p.has("body"): panels[p.body]=p
        if p.has("runs"): _deck(p)
        var prop:=MeshInstance3D.new()
        prop.name=p.id
        prop.mesh=meshes[p.asset]
        var m: Array=p.axes
        prop.basis=Basis(Vector3(m[0][0],m[0][1],m[0][2]),
            Vector3(m[1][0],m[1][1],m[1][2]),Vector3(m[2][0],m[2][1],m[2][2]))
        prop.position=Vector3(p.at[0],p.at[1],p.at[2])
        add_child(prop)
        for source in p.get("lights",[]):
            if source.intensity<=0: continue
            # Already in site space. Parenting to a nonuniform span would
            # transform the position twice and stretch the light volume.
            var lamp:=OmniLight3D.new()
            lamp.position=Vector3(source.position[0],source.position[1],source.position[2])
            lamp.light_color=Color(source.color[0],source.color[1],source.color[2]).linear_to_srgb()
            lamp.omni_range=source.range
            lamp.omni_attenuation=2.
            if ProjectSettings.get_setting("rendering/lights_and_shadows/use_physical_light_units",false):
                lamp.light_intensity_lumens=4.*PI*source.intensity
            else:
                lamp.light_energy=source.intensity
            add_child(lamp)
    _land()
    worker=load(root.path_join("stream.gd")).new()
    worker.configure(root,site.layout,definition,{"cells":site.stream.cells,"bytes":_bytes("horizon")})

func _exit_tree():
    if work.is_started(): work.wait_to_finish()

func _bytes(id: String) -> PackedByteArray:
    var filename := root.path_join(id+".grove")
    var data := FileAccess.get_file_as_bytes(filename)
    assert(not data.is_empty(), "Missing game file " + filename)
    return data

# Optional for games with their own river. The atlas is linear data.
# An object sampling the current and a surface shader share its coordinates.
func _river_data() -> PackedByteArray:
    if water_pixels.is_empty() and site.has("riverField"):
        water_pixels=_bytes("river")
    return water_pixels

func river_map() -> ImageTexture:
    if not site.has("riverField"): return null
    if not water_texture:
        var dims: Array=site.riverField.size
        var field:=Image.create_from_data(int(dims[0]),int(dims[1]),false,Image.FORMAT_RGBA8,_river_data())
        water_texture=ImageTexture.create_from_image(field)
    return water_texture

func current_at(position_xz: Vector2) -> Vector2:
    if not site.has("riverField"): return Vector2.ZERO
    var m=site.riverField
    var uv: Vector2=(position_xz-Vector2(m.origin[0],m.origin[1]))/float(m.step)
    var w:=int(m.size[0])
    var h:=int(m.size[1])
    if uv.x<0. or uv.y<0. or uv.x>w-1 or uv.y>h-1: return Vector2.ZERO
    var lo:=Vector2i(clampf(floorf(uv.x),0,w-2),clampf(floorf(uv.y),0,h-2))
    var f:=uv-Vector2(lo)
    var bytes:=_river_data()
    var v:=Vector2.ZERO
    for j in 2:
        for i in 2:
            var offset:=((lo.x+i)+(lo.y+j)*w)*4
            var weight: float=(f.x if i else 1.-f.x)*(f.y if j else 1.-f.y)
            v+=Vector2(bytes[offset]-128,bytes[offset+1]-128)*weight
    return v*float(m.speed)/127.

func _texture(id: String) -> ImageTexture:
    if site.get("format","rgba8")=="bc7":
        var entry=site.bulk[id]
        var blocks:=_bytes(id)
        assert(blocks.size()==int(entry.bytes),"Invalid BC7 texture "+id)
        var fmt:=Image.FORMAT_RGTC_RG if entry.codec=="BC5" else Image.FORMAT_BPTC_RGBA
        var compressed:=Image.create_from_data(entry.width,entry.height,true,fmt,blocks)
        return ImageTexture.create_from_image(compressed)
    var pixels := Image.new()
    var err = pixels.load_png_from_buffer(_bytes(id)) if id.ends_with(".png") else pixels.load_jpg_from_buffer(_bytes(id))
    assert(err == OK, "Bad texture "+id)
    if id.ends_with(".cutout.png"):
        pixels.convert(Image.FORMAT_RGBA8)
        var raw := pixels.get_data()
        raw.append_array(_bytes(id+".mips"))
        pixels = Image.create_from_data(pixels.get_width(),pixels.get_height(),true,Image.FORMAT_RGBA8,raw)
    else:
        pixels.generate_mipmaps(id.contains(".normal."))
    return ImageTexture.create_from_image(pixels)

func _slice(data: PackedByteArray, span: Array) -> PackedByteArray:
    return data.slice(int(span[0]), int(span[0]+span[1]))

func _v3(b: PackedByteArray) -> PackedVector3Array:
    var f := b.to_float32_array()
    var a := PackedVector3Array()
    a.resize(f.size()/3)
    for i in a.size():
        a[i]=Vector3(f[3*i],f[3*i+1],f[3*i+2])
    return a

func _sockets():
    # Cover all resident pages including one vertex of shared apron.
    ring=2*data_radius+1
    sample_width=roundi(page_size/site.ground.step)+3
    var layers: Array[Image]=[]
    var blank:=Image.create(sample_width,sample_width,false,Image.FORMAT_RF)
    for i in ring*ring: layers.append(blank)
    local_heights=Texture2DArray.new()
    var err:=local_heights.create_from_images(layers)
    assert(err==OK,"Root height cache")

func _contact(id: String) -> ShaderMaterial:
    if connections.has(id): return connections[id]
    var tile:=ShaderMaterial.new()
    tile.shader=load(root.path_join("roots.gdshader"))
    for texture in ["pigment","details","packed_map"]:
        tile.set_shader_parameter(texture,surfaces[id].get_shader_parameter(texture))
    tile.set_shader_parameter("patch",local_heights)
    tile.set_shader_parameter("origin",origin)
    tile.set_shader_parameter("extent",limit-origin)
    tile.set_shader_parameter("span",float(page_size))
    tile.set_shader_parameter("quality",1./site.ground.step)
    tile.set_shader_parameter("ring",ring)
    if id=="straw":
        tile.set_shader_parameter("loose",true)
    elif id!="stipe":
        tile.set_shader_parameter("walk_profile",Vector2(site.game.player.radius,site.game.player.stepHeight))
    connections[id]=tile
    return tile

func _works():
    # Keep a continuous coarse carriageway for play and physics. The smaller
    # trim blocks have no collision and disappear at distance.
    for block in site.infrastructure:
        var mesh: ArrayMesh=meshes[block.id]
        var node:=MeshInstance3D.new()
        node.name=block.id
        node.mesh=mesh
        if block.detail:
            node.visibility_range_end=float(block.cutoff)
            node.visibility_range_end_margin=12.
            node.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
        add_child(node)
        if not enable_collisions or block.detail: continue
        var faces:=PackedVector3Array()
        for i in mesh.get_surface_count():
            var desc=site.models[block.id][i]
            if not site.materials[desc.material].get("solid",false): continue
            var data=mesh.surface_get_arrays(i)
            var v: PackedVector3Array=data[Mesh.ARRAY_VERTEX]
            for index in data[Mesh.ARRAY_INDEX]: faces.append(v[index])
        if faces.size()<3: continue
        var shape:=ConcavePolygonShape3D.new()
        shape.backface_collision=true
        shape.set_faces(faces)
        var body:=StaticBody3D.new()
        var area:=CollisionShape3D.new()
        area.shape=shape
        body.add_child(area)
        node.add_child(body)

func _library():
    var land_shader = load(root.path_join("flora.gdshader"))
    for id in site.materials:
        var d = site.materials[id]
        var mat := ShaderMaterial.new()
        if d.has("prop"):
            mat.shader=load(root.path_join("prop.gdshader"))
            mat.set_shader_parameter("tint",Vector3(d.tint[0],d.tint[1],d.tint[2]))
            mat.set_shader_parameter("rough",d.rough)
            mat.set_shader_parameter("metal",d.metal)
            mat.set_shader_parameter("pigment",textures[d.base])
            if d.has("orm"):
                mat.set_shader_parameter("finish_map",textures[d.orm])
            if d.has("emissive"):
                mat.set_shader_parameter("emission_map",textures[d.emissive])
            if d.has("emission"):
                mat.set_shader_parameter("radiance",Vector3(d.emission[0],d.emission[1],d.emission[2]))
            if d.has("normal"):
                mat.set_shader_parameter("grain",textures[d.normal])
                mat.set_shader_parameter("strength",d.strength)
            surfaces[id]=mat
            continue
        if d.has("civil"):
            mat.shader=load(root.path_join("structure.gdshader"))
            mat.set_shader_parameter("rough",d.rough)
            mat.set_shader_parameter("metal",d.get("metal",0.))
            mat.set_shader_parameter("mode",["deck","shell","alloy","windows","basalt","pearl","saffron","ice","chute","foam"].find(id))
            if d.has("light"): mat.set_shader_parameter("lamp",Vector3(d.light[0],d.light[1],d.light[2]))
            if id=="basalt":
                mat.set_shader_parameter("rock",textures["gneiss.jpg"])
                mat.set_shader_parameter("grain",textures["gneiss.normal.jpg"])
            surfaces[id]=mat
            continue
        mat.shader = land_shader
        if d.has("base"):
            mat.set_shader_parameter("pigment",textures[d.base])
        if d.has("normal"):
            mat.set_shader_parameter("details",textures[d.normal])
            mat.set_shader_parameter("packed_map",textures[d.orm])
            mat.set_shader_parameter("mapped",true)
        mat.set_shader_parameter("mask",d.get("mask",false))
        mat.set_shader_parameter("fall",water_level)
        mat.set_shader_parameter("rough",d.rough)
        mat.set_shader_parameter("needles",id=="fir")
        mat.set_shader_parameter("conifer",id=="vista" and site.canopy=="fir")
        mat.set_shader_parameter("proxy",id in ["vista","willowfall","maplefall","sward","underleaf"])
        mat.set_shader_parameter("leaf",.52 if id in ["blade","fir","fern","petal","sorrel","salal","willow","maple","cane","culm","willowfall","maplefall","sward","underleaf","verge","wax","lamella"] else .0)
        mat.set_shader_parameter("bend",.043 if id in ["blade","fern","petal","sorrel","salal","willow","maple","cane","culm","willowfall","maplefall","sward","underleaf","verge","wax"] else .148)
        mat.set_shader_parameter("gills",id=="lamella")
        if id in ["riverstone","stone"]:
            mat.set_shader_parameter("stone",true)
            mat.set_shader_parameter("mineral",textures["gneiss.jpg"])
            mat.set_shader_parameter("mineral_n",textures["gneiss.normal.jpg"])
            if not site.world.river.get("enabled",true): mat.set_shader_parameter("river",false)
        mat.set_shader_parameter("light_emission",.82 if id=="lumen" else .23 if id=="lamella" else .0)
        surfaces[id] = mat
    var bytes := _bytes("library")
    for id in site.models:
        var model := ArrayMesh.new()
        model.resource_name = id
        for primitive in site.models[id]:
            var arrays := []
            arrays.resize(Mesh.ARRAY_MAX)
            arrays[Mesh.ARRAY_VERTEX] = _v3(_slice(bytes,primitive.p))
            arrays[Mesh.ARRAY_NORMAL] = _v3(_slice(bytes,primitive.n))
            arrays[Mesh.ARRAY_INDEX] = _slice(bytes,primitive.idx).to_int32_array()
            arrays[Mesh.ARRAY_CUSTOM0] = _slice(bytes,primitive.motion)
            if primitive.t != null:
                arrays[Mesh.ARRAY_TANGENT] = _slice(bytes,primitive.t).to_float32_array()
            var f := _slice(bytes,primitive.uv).to_float32_array()
            var c := _slice(bytes,primitive.c)
            var uv := PackedVector2Array()
            var colors := PackedColorArray()
            uv.resize(f.size()/2)
            colors.resize(uv.size())
            for i in uv.size():
                uv[i] = Vector2(f[i*2],f[i*2+1])
                colors[i] = Color8(c[i*4],c[i*4+1],c[i*4+2],c[i*4+3])
            arrays[Mesh.ARRAY_COLOR] = colors
            arrays[Mesh.ARRAY_TEX_UV] = uv
            model.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays, [], {}, Mesh.ARRAY_CUSTOM_RGBA8_UNORM << Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT)
            var mat: ShaderMaterial=_contact(primitive.material) if id.begins_with("rootset-") or primitive.material=="straw" else surfaces[primitive.material]
            model.surface_set_material(model.get_surface_count()-1,mat)
        meshes[id]=model
    for d in definition:
        for i in d.levels.size():
            var id = d.levels[i]
            var node := MultiMeshInstance3D.new()
            var mm := MultiMesh.new()
            mm.mesh = meshes[id]
            mm.transform_format = MultiMesh.TRANSFORM_3D
            mm.use_custom_data = true
            node.multimesh = mm
            node.name = id.replace("/","_")
            if d.has("datum"): node.extra_cull_margin=4.
            if i>=3 or (not d.canopy and i>=2 and not d.asset.begins_with("column")):
                node.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
            add_child(node)
            batches[id]={"node":node,"mm":mm,"tier":i}

# Optional planar reflection for a host with a river. Share the horizon
# and ground. A smaller tier casts the reflection of large nearby forms
# using the same instance transforms, wind and visitor as the main pass.
func configure_reflections(primary: int, reflected: int):
    for d in definition:
        var wood: bool=d.canopy or d.asset.begins_with("column") or d.asset.begins_with("stump") or d.asset.begins_with("windthrow")
        for i in d.levels.size():
            var batch: Dictionary=batches[d.levels[i]]
            if wood and i==d.levels.size()-1: continue
            batch.node.layers=primary
            if not wood and not (i==0 and d.asset.begins_with("rock")): continue
            var echo:=MultiMeshInstance3D.new()
            echo.layers=reflected
            echo.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
            var low:=MultiMesh.new()
            low.mesh=meshes[d.levels[mini(i+2,d.levels.size()-1)]]
            low.transform_format=MultiMesh.TRANSFORM_3D
            low.use_custom_data=true
            echo.multimesh=low
            add_child(echo)
            batch.echo=echo

func _grid(w: int, h: int, resolution: int) -> ArrayMesh:
    var code := Vector3i(w,h,resolution)
    if geometry.has(code): return geometry[code].mesh
    var wide := w*resolution+1
    var rows := h*resolution+1
    var verts := PackedVector3Array()
    var uv := PackedVector2Array()
    var idx := PackedInt32Array()
    verts.resize(wide*rows)
    uv.resize(wide*rows)
    for j in rows:
        for i in wide:
            var k := j*wide+i
            uv[k]=Vector2(i,j)/resolution
            verts[k]=Vector3(uv[k].x,0.0,uv[k].y)
            if i==0 or j==0: continue
            idx.push_back(k-wide-1)
            idx.push_back(k)
            idx.push_back(k-1)
            idx.push_back(k-wide-1)
            idx.push_back(k-wide)
            idx.push_back(k)
    var arrays := []
    arrays.resize(Mesh.ARRAY_MAX)
    arrays[Mesh.ARRAY_INDEX]=idx
    arrays[Mesh.ARRAY_VERTEX]=verts
    arrays[Mesh.ARRAY_TEX_UV]=uv
    var out := ArrayMesh.new()
    out.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,arrays)
    geometry[code]={"mesh":out,"verts":verts,"index":idx}
    return out

func _land():
    coarse=ShaderMaterial.new()
    coarse.shader=load(root.path_join("terrain.gdshader"))
    var data := _bytes("survey")
    survey=data.to_float32_array()
    var image := Image.create_from_data(int(site.ground.nx),int(site.ground.nz),false,Image.FORMAT_RGBAF,data)
    coarse.set_shader_parameter("survey",ImageTexture.create_from_image(image))
    coarse.set_shader_parameter("survey_start",origin)
    var climate:=Image.create_from_data(int(site.ground.nx),int(site.ground.nz),false,Image.FORMAT_RGBA8,_bytes("climate"))
    coarse.set_shader_parameter("climate",ImageTexture.create_from_image(climate))
    coarse.set_shader_parameter("fall",water_level)
    coarse.set_shader_parameter("datum",datum)
    coarse.set_shader_parameter("alien",1.0 if site.canopy=="parasol" else 0.0)
    for key in ["duff","moss","gneiss","gravel"]:
        coarse.set_shader_parameter(key,textures[key+".jpg"])
        coarse.set_shader_parameter(key+"_n",textures[key+".normal.jpg"])
    if textures.has("needles.jpg"):
        coarse.set_shader_parameter("has_needles",true)
        coarse.set_shader_parameter("needles",textures["needles.jpg"])
        coarse.set_shader_parameter("needles_n",textures["needles.normal.jpg"])
    for id in site.layout.index:
        var tile = site.layout.index[id]
        var obj := MeshInstance3D.new()
        var bounds = site.bounds[id]
        obj.mesh = _grid(tile.w,tile.h,1)
        obj.material_override = coarse
        obj.custom_aabb = AABB(Vector3(-.2,bounds[0],-.2),Vector3(tile.w+.4,bounds[1]-bounds[0],tile.h+.4))
        obj.position = Vector3(tile.x,0.,tile.z)
        obj.name = "Ground_"+id
        tiles[id]=obj
        add_child(obj)

func _key(cell: Vector2i) -> String:
    return str(cell.x)+"-"+str(cell.y)

func _cell(p: Vector2) -> Vector2i:
    var k := (p-origin)/page_size
    return Vector2i(clampi(floori(k.x),0,count_x-1),clampi(floori(k.y),0,count_z-1))

func _region(cell: Vector2i, radius: int) -> Array:
    var ids := []
    for i in range(maxi(0,cell.x-radius),mini(count_x,cell.x+radius+1)):
        for j in range(maxi(0,cell.y-radius),mini(count_z,cell.y+radius+1)):
            ids.append(_key(Vector2i(i,j)))
    return ids

func _admit(id: String, meta: Dictionary):
    var heights: PackedByteArray = meta.heights.to_byte_array()
    var layers: PackedByteArray = meta.layers
    var local := coarse.duplicate() as ShaderMaterial
    var r := roundi(1.0/meta.step)
    local.set_shader_parameter("local_patch",true)
    local.set_shader_parameter("resolution",float(r))
    var top:=Image.create_from_data(meta.nx,meta.nz,false,Image.FORMAT_RF,heights)
    local.set_shader_parameter("relief",ImageTexture.create_from_image(top))
    if local_heights:
        var cell:=_cell(Vector2(meta.x,meta.z)+Vector2(.5,.5))
        if meta.nx!=sample_width or meta.nz!=sample_width: top.crop(sample_width,sample_width)
        local_heights.update_layer(top,cell.x%ring+ring*(cell.y%ring))
    local.set_shader_parameter("deposits",ImageTexture.create_from_image(Image.create_from_data(meta.nx,meta.nz,false,Image.FORMAT_RGBA8,layers)))
    tiles[id].mesh=_grid(meta.w,meta.h,r)
    tiles[id].material_override=local
    resident[id]=meta
    admissions+=1
    streamed_bytes+=int(site.layout.index[id].bytes)
    sampled_bytes+=int(site.layout.index[id].raw)
    live_bytes+=int(site.layout.index[id].raw)
    peak_bytes=maxi(peak_bytes,live_bytes)

func _evict(id: String):
    var tile=site.layout.index[id]
    tiles[id].mesh=_grid(tile.w,tile.h,1)
    tiles[id].material_override=coarse
    resident.erase(id)
    live_bytes-=int(tile.raw)
    evictions+=1

func _sample(q: Vector2, values: PackedFloat32Array, width: int, rows: int, stride: int) -> float:
    var x := clampi(floori(q.x),0,width-2)
    var z := clampi(floori(q.y),0,rows-2)
    var u := clampf(q.x-x,0,1)
    var v := clampf(q.y-z,0,1)
    var i := (x+z*width)*stride
    return values[i]*(1.-maxf(u,v))+values[i+(width+1)*stride]*minf(u,v)+values[i+(stride if u>v else width*stride)]*absf(u-v)

func _deck(p: Dictionary):
    decks.append_array(p.runs)
    if not enable_collisions: return
    var body:=StaticBody3D.new()
    body.name="Deck_"+p.id
    var board:=0
    for r in p.runs:
        var count:=int(r.count)
        var axis:=Vector2(r.u,r.v)
        var side:=Vector2(-r.v,r.u)
        for i in count:
            var y:=float(r.level+i*r.rise)
            var vertices:=PackedVector3Array()
            for t in [float(i)/count,float(i+1)/count]:
                for s in [-r.half,r.half]:
                    var d:=float(t*r.length+lerpf(r.enter,r.leave,t)*s)
                    var v:=Vector2(r.x,r.z)+axis*d+side*float(s)
                    vertices.append(Vector3(v.x,y,v.y))
                    vertices.append(Vector3(v.x,y-p.thickness,v.y))
            var shape:=ConvexPolygonShape3D.new()
            shape.points=vertices
            shape.margin=.001
            var tread:=CollisionShape3D.new()
            tread.shape=shape
            tread.set_meta("placement",p.id)
            tread.set_meta("tread",board)
            body.add_child(tread)
            board+=1
    for pile in p.piles:
        var f: Dictionary=pile.foot
        var box:=BoxShape3D.new()
        box.size=Vector3(f.half*2,pile.top-pile.base,f.width*2)
        var leg:=CollisionShape3D.new()
        leg.shape=box
        leg.position=Vector3(f.x,(pile.base+pile.top)*.5,f.z)
        leg.basis=Basis(Vector3(f.u,0.,f.v),Vector3.UP,Vector3(-f.v,0.,f.u))
        leg.set_meta("placement",p.id)
        body.add_child(leg)
    add_child(body)

# Terrain stays addressable for root contacts, water and collision bases.
# Actors and cameras use the actual top of each tread on a crossing.
func deck_height(x: float, z: float) -> float:
    for r in decks:
        var dx:=x-float(r.x)
        var dz:=z-float(r.z)
        var side:=float(dz*r.u-dx*r.v)
        if absf(side)>r.half+.00001: continue
        var a:=float(dx*r.u+dz*r.v-r.enter*side)
        var span:=float(r.length+(r.leave-r.enter)*side)
        if a>=-.00001 and a<=span+.00001:
            return r.level+r.rise*clampi(floori(a*r.count/span),0,int(r.count)-1)
    return -INF

func standing_height(x: float, z: float) -> float:
    var top:=deck_height(x,z)
    return top if is_finite(top) else height_at(x,z)

# Optional helper for the sample capsule. Resolve a riser with an upward
# sweep, normal horizontal collision and floor snap. At a sharp edge the
# contact normal points at the centre of the capsule's round foot. Its
# angle depends on the step and radius, even on a level walking surface.
func move_across_decks(actor: CharacterBody3D, dt: float) -> bool:
    if not enable_collisions or decks.is_empty() or not actor.is_on_floor() or actor.velocity.y>0.:
        return actor.move_and_slide()
    var motion:=Vector3(actor.velocity.x,0.,actor.velocity.z)*dt
    if motion.length_squared()<.0000001: return actor.move_and_slide()
    var player: Dictionary=site.game.player
    var radius:=float(player.radius)
    var edge:=motion.normalized()*radius
    var to:=actor.global_position+motion
    var front:=to+edge
    var back:=to-edge
    var ahead:=deck_height(front.x,front.z)
    var behind:=deck_height(back.x,back.z)
    if not is_finite(ahead) and not is_finite(behind): return actor.move_and_slide()
    var current:=standing_height(to.x,to.z)
    var rise:=ahead-actor.global_position.y
    if rise>.001 and rise<=player.stepHeight+.001:
        var lift:=Vector3.UP*(rise+.002)
        if not actor.test_move(actor.global_transform,lift): actor.global_position+=lift
    var limit:=actor.floor_max_angle
    for level in [ahead,behind]:
        var delta:=absf(level-current)
        if delta>.001 and delta<=player.stepHeight+.001:
            var contact:=acos(clampf(1.-delta/radius,.06,1.))+.03
            actor.floor_max_angle=maxf(actor.floor_max_angle,contact)
    var collided:=actor.move_and_slide()
    actor.floor_max_angle=limit
    return collided

func height_at(x: float, z: float) -> float:
    var q := Vector2(x,z)
    var tile=resident.get(_key(_cell(q)))
    if tile==null:
        return _sample(q-origin,survey,site.ground.nx,site.ground.nz,4)
    var local=Vector2(tile.origin[0],tile.origin[1])
    return _sample((q-local)/tile.step,tile.heights,tile.nx,tile.nz,1)

# Collision is independent of mesh detail. Concave ground uses exactly the
# 00–11 diagonal sampled by the walker. Keep the adjacent cells for movers.
func _physics(id: String):
    var tile: Dictionary = resident[id]
    var body := StaticBody3D.new()
    body.name = "Support_"+id
    body.position = Vector3(tile.x,0.,tile.z)
    var r := roundi(1.0/tile.step)
    var ground := HeightMapShape3D.new()
    var stride := int(tile.nx)
    var width := stride-2
    var rows := int(tile.nz)-2
    ground.map_width=rows
    ground.map_depth=width
    var values:=PackedFloat32Array()
    var heights: PackedFloat32Array=tile.heights
    values.resize(width*rows)
    for j in rows:
        var k: int=(j+1)*stride+1
        for i in width: values[i*rows+rows-1-j]=heights[k+i]*r
    ground.map_data=values
    var proxy := CollisionShape3D.new()
    proxy.shape=ground
    proxy.position=Vector3(tile.w*.5,0.,tile.h*.5)
    proxy.basis=Basis(Vector3.FORWARD,Vector3.UP,Vector3.RIGHT).scaled(Vector3.ONE/r)
    body.add_child(proxy)
    for s in tile.solids:
        var a := Vector3(s.x,height_at(s.x,s.z),s.z)
        var shape := CollisionShape3D.new()
        if s.asset=="wall" or s.asset=="rail" or s.asset=="panel":
            var end:=Vector3(s.endX,a.y,s.endZ)
            var other:=height_at(s.endX,s.endZ)
            if s.get("deck",false):
                a.y=standing_height(a.x,a.z)
                end.y=a.y
                other=standing_height(end.x,end.z)
            var wall:=BoxShape3D.new()
            var low:=minf(a.y,other)-.05
            var high:=maxf(a.y,other)+float(site.game.player.eyeHeight)+.35
            var length:=a.distance_to(end)
            if s.asset=="panel":
                var span: Dictionary=panels[s.id]
                low=span.at[1]
                high=span.top
                for cap in span.caps:
                    var post:=CylinderShape3D.new()
                    post.radius=s.radius
                    post.height=cap.top-cap.at[1]
                    var joint:=CollisionShape3D.new()
                    joint.shape=post
                    joint.position=Vector3(cap.at[0],cap.at[1]+post.height*.5,cap.at[2])-body.position
                    joint.set_meta("placement",cap.id)
                    body.add_child(joint)
            else:
                length+=2.*s.radius
            wall.size=Vector3(length,high-low,2.*s.radius)
            shape.shape=wall
            shape.position=(a+end)*.5+Vector3.UP*((low+high)*.5-a.y)-body.position
            shape.rotation.y=-atan2(end.z-a.z,end.x-a.x)
        elif s.has("endX"):
            var b:=Vector3(s.endX,height_at(s.endX,s.endZ),s.endZ)
            var capsule := CapsuleShape3D.new()
            capsule.radius=s.radius
            capsule.height=(b-a).length()+s.radius*2.0
            shape.shape=capsule
            shape.position=(a+b)*.5+Vector3.UP*s.radius*.7-body.position
            shape.quaternion=Quaternion(Vector3.UP,(b-a).normalized())
        else:
            var cylinder:=CylinderShape3D.new()
            cylinder.radius=s.radius
            cylinder.height=maxf(s.radius*2.25,1.0) if s.asset.begins_with("rock") or s.asset.begins_with("stump") else 4.0
            shape.shape=cylinder
            shape.position=a+Vector3.UP*(cylinder.height*.5-.16)-body.position
        shape.set_meta("placement",s.id)
        body.add_child(shape)
    add_child(body)
    chunks[id]=body
    support_peak=maxi(support_peak,chunks.size())

# A mesh upload or a collider can be expensive in isolation. At normal
# walking speeds the outer ring has metres of slack. Spread changes over
# frames. A teleport uses the synchronous route before resuming the game.
func _drain(all: bool):
    while not pending.is_empty():
        var id=pending.keys()[0]
        _admit(id, pending[id])
        pending.erase(id)
        peak=maxi(peak,resident.size())
        if not all: return
    while not colliders.is_empty():
        _physics(colliders.pop_front())
        if not all: return

func _publish(result: Dictionary, all: bool):
    for id in chunks.keys():
        if id in result.support: continue
        remove_child(chunks[id])
        chunks[id].queue_free()
        chunks.erase(id)
    for id in resident.keys():
        if not result.pages.has(id): _evict(id)
    pending.clear()
    colliders.clear()
    for id in result.pages:
        if not resident.has(id): pending[id]=result.pages[id]
    for id in result.support:
        if not chunks.has(id): colliders.append(id)
    queued_peak=maxi(queued_peak,pending.size())
    if all: _drain(true)
    for id in batches:
        var b: Dictionary=batches[id]
        var mm: MultiMesh=b.mm
        var live: bool=result.draws.has(id)
        if b.node.visible!=live: b.node.visible=live
        if b.has("echo"): b.echo.visible=live
        if not live: continue
        var values: PackedFloat32Array=result.draws[id]
        var count: int=values.size()/16
        if mm.instance_count<count: mm.instance_count=nearest_po2(count)
        values.resize(mm.instance_count*16)
        mm.buffer=values
        mm.visible_instance_count=count
        if b.has("echo"):
            var echo: MultiMesh=b.echo.multimesh
            if echo.instance_count!=mm.instance_count: echo.instance_count=mm.instance_count
            echo.buffer=values
            echo.visible_instance_count=count
    submitted=result.submitted
    full=result.full
    active=result.cell
    walked=result.eye
    longest_job=maxi(longest_job,result.time)
    updates+=1

func travel(pos: Vector3, force=false):
    var cell:=_cell(Vector2(pos.x,pos.z))
    var immediate: bool=force or pos.distance_squared_to(last_request)>16.0 or (enable_collisions and not chunks.has(_key(cell)))
    if immediate:
        immediate_trips+=1
        if not force: demand_trips+=1
    if work.is_started():
        if immediate: work.wait_to_finish()
        elif not work.is_alive(): _publish(work.wait_to_finish(),false)
    if not immediate:
        _drain(false)
        max_lag=maxf(max_lag,pos.distance_to(walked))
        if work.is_started() or (cell==active and pos.distance_squared_to(last_request)<.20): return
    last_request=pos
    var pages:=_region(cell,data_radius)
    var support:=_region(cell,1) if enable_collisions else []
    if immediate: _publish(worker.sample(pos,cell,pages,support),true)
    else:
        var err=work.start(worker.sample.bind(pos,cell,pages,support))
        if err!=OK: _publish(worker.sample(pos,cell,pages,support),false)

# A game can supply a capsule independently of the camera. Set radius
# to zero to switch contact off. Shadows and reflections use the same bend.
func set_visitor(eye: Vector3, height: float, radius: float):
    var visitor:=Vector4(eye.x,eye.y,eye.z,radius)
    for mat in surfaces.values():
        mat.set_shader_parameter("visitor",visitor)
        mat.set_shader_parameter("height_limit",height)

func set_clock(seconds: float):
    sim_time=seconds
    for mat in surfaces.values():
        mat.set_shader_parameter("phase_time",seconds)
        mat.set_shader_parameter("wind",wind_speed)

func set_weather(wetness: float,snow: float):
    var materials=surfaces.values()+connections.values()+[coarse]
    for id in resident: materials.append(tiles[id].material_override)
    for mat in materials:
        mat.set_shader_parameter("wetness",clampf(wetness,0.,1.))
        mat.set_shader_parameter("snow",clampf(snow,0.,1.))

func _process(delta):
    if automatic_time: set_clock(sim_time+delta)
    if follow_camera:
        var camera:=get_viewport().get_camera_3d()
        if camera: travel(camera.global_position)


