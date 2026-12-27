extends RefCounted
# Thread-private cache. No Node or rendering resources enter the worker.
# Each snapshot contains immutable terrain/shape data and fresh draw buffers.
var root: String
var layout: Dictionary
var profiles: Array
var horizon: Dictionary
var collars: Array
var resident: Dictionary
var submitted := 0
var full := 0

func configure(directory: String, data: Dictionary, definitions: Array, distance_set: Dictionary):
    root=directory
    layout=data
    horizon=distance_set
    for d in definitions:
        var levels=[]
        for key in d.levels: levels.append({"name":key})
        var profile={"levels":levels,"ranges":d.ranges,"asset":d.asset,"wood":d.canopy,"radius":d.get("radius",0.)}
        profiles.append(profile)
        if d.has("datum"):
            profile.datum=d.datum
            collars.append(profile)

func _bytes(id: String) -> PackedByteArray:
    var filename := root.path_join(id+".grove")
    var data := FileAccess.get_file_as_bytes(filename)
    assert(not data.is_empty(), "Missing game file " + filename)
    return data

func _admit(id: String):
    var row = layout.index[id]
    var b := _bytes(id).decompress(int(row.raw),FileAccess.COMPRESSION_GZIP)
    assert(b.size()==int(row.raw) and b.decode_u32(0)==0x32565247,"Invalid habitat page")
    var size := b.decode_u32(4)
    var raw_size := b.decode_u32(8)
    var h_size := b.decode_u32(12)*4
    var start := 16+((size+3)/4)*4
    var meta = JSON.parse_string(b.slice(16,16+size).get_string_from_utf8())
    assert(meta.key==id and start+raw_size+2*h_size==b.size())
    meta.bytes=b.slice(start,start+raw_size)
    var heights := b.slice(start+raw_size,start+raw_size+h_size)
    meta.heights=heights.to_float32_array()
    var layers := b.slice(start+raw_size+h_size)

    # Attribute arrays stay allocated until the main thread evicts the page.
    resident[id]={"bytes":meta.bytes,"cells":meta.cells,"data":{
        "heights":meta.heights,"layers":layers,"solids":meta.solids,
        "w":meta.w,"h":meta.h,"x":meta.x,"z":meta.z,"origin":meta.origin,
        "nx":meta.nx,"nz":meta.nz,"step":meta.step}}

func _decode(tile: Dictionary, group: Dictionary):
    var b: PackedByteArray = tile.bytes
    var items := []
    for i in range(int(group.start),int(group.start+group.count)):
        var k:=i*40
        var p:=Vector3(b.decode_float(k),b.decode_float(k+4),b.decode_float(k+8))
        var ang:=Vector3(b.decode_s16(k+22)/16384.,b.decode_float(k+12),b.decode_s16(k+24)/16384.)
        var size:=Vector3(b.decode_u16(k+16),b.decode_u16(k+18),b.decode_u16(k+20))/4096.
        var info=profiles[b.decode_u16(k+28)]
        if info.asset=="litter-5":
            ang.x=0.
            ang.z=0.
        var mat:=Basis.from_euler(ang,EULER_ORDER_ZXY)*Basis.from_scale(size)
        var scale_factor:=b[k+27]/128.0
        var tone:=b[k+26]/128.0
        if info.asset.begins_with("tuft"):
            tone*=.42 if info.asset.ends_with("-1") else .71
        var buffer:=PackedFloat32Array([
            mat.x.x,mat.y.x,mat.z.x,p.x,
            mat.x.y,mat.y.y,mat.z.y,p.y,
            mat.x.z,mat.y.z,mat.z.z,p.z,
            tone,0.,0.,1.])
        var collar=null
        if info.wood and not collars.is_empty():
            var radius: float=info.radius*size.x
            if radius>=(.081 if info.asset.begins_with("parasol") else .123):
                var sockets=collars[b.decode_u32(k+32)%collars.size()]
                var scale_xy: float=radius/sockets.datum
                var c:=cos(ang.y)*scale_xy
                var s:=sin(ang.y)*scale_xy
                collar=[sockets,PackedFloat32Array([c,0.,s,p.x,0.,scale_xy,0.,p.y,-s,0.,c,p.z,tone,radius*1.16,0.,1.])]
        items.push_back([p, info, 1.0/scale_factor, buffer, collar])
    group.items=items

func _batch(tile: Dictionary, eye: Vector3):
    for group in tile.cells:
        var dx: float=eye.x-group.x
        var dz: float=eye.z-group.z
        var distance_sq:=dx*dx+dz*dz
        var radius: float=group.limit+group.margin
        if distance_sq>radius*radius: continue
        if not group.has("items"): _decode(tile,group)
        for row in group.items:
            var p: Vector3=row[0]
            var info: Dictionary=row[1]
            var d:=eye-p
            d.y=maxf(0.,absf(d.y)-2.7)
            var metres: float=d.length()*row[2]
            var level:=0
            var ranges: Array=info.ranges
            while level<ranges.size() and metres>=ranges[level]:
                level+=1
            if level>=ranges.size(): continue
            if row[4]!=null and d.length_squared()<400.:
                var socket: Dictionary=row[4][0]
                var near:=0 if d.length_squared()<56.25 else 1
                socket.levels[near].values.append_array(row[4][1])
            info.levels[level].values.append_array(row[3])
            submitted+=1
            if level==0: full+=1


func sample(eye: Vector3, cell: Vector2i, pages: Array, support: Array):
    var begin:=Time.get_ticks_usec()
    for id in resident.keys():
        if not id in pages: resident.erase(id)
    var data: Dictionary={}
    for id in pages:
        if not resident.has(id): _admit(id)
        data[id]=resident[id].data
    submitted=0
    full=0
    for profile in profiles:
        for tier in profile.levels: tier.values=PackedFloat32Array()
    _batch(horizon,eye)
    for id in pages: _batch(resident[id],eye)
    var draws: Dictionary={}
    for profile in profiles:
        for tier in profile.levels:
            if tier.values.size()>0: draws[tier.name]=tier.values
    return {"eye":eye,"cell":cell,"pages":data,"support":support,"draws":draws,
        "submitted":submitted,"full":full,"time":Time.get_ticks_usec()-begin}

