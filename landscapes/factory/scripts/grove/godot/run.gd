extends Node3D
# A separate game exercises the delivered scene. This file is never needed
# by a game that owns its own camera, atmosphere, character and weather.
@onready var habitat = $Habitat
var camera := Camera3D.new()
var clock := 0.
var actor := CharacterBody3D.new()
var player: Dictionary
var sky: ShaderMaterial
var mist: ShaderMaterial
var plumes: Array[ShaderMaterial]
var water: ShaderMaterial
var mirror: Camera3D
var out := ""
var args := OS.get_cmdline_user_args()
var probing := false
var yaw := 0.0
var pitch := 0.0
var weather := 0
var pilot

func _ready():
    player=habitat.site.game.player
    habitat.follow_camera=false
    habitat.automatic_time=false
    var collision := CollisionShape3D.new()
    var capsule := CapsuleShape3D.new()
    capsule.radius=player.radius
    capsule.height=player.eyeHeight+.12
    collision.position.y=capsule.height*.5
    collision.shape=capsule
    actor.add_child(collision)
    actor.floor_snap_length=player.stepHeight+.06
    actor.floor_max_angle=deg_to_rad(49.)
    add_child(actor)
    add_child(camera)
    camera.current=true
    camera.fov=58
    camera.near=.034
    camera.far=1280
    if habitat.site.has("hinterland"):
        var grid: Dictionary=habitat.site.world.grid
        camera.far=maxf(camera.far,Vector2(grid.width+1050,grid.length+1050).length()+float(habitat.site.hinterland.height))
    var ride:=args.has("--drive") or args.has("--lap") or args.has("--race")
    probing=args.has("--drive") or args.has("--lap") or args.has("--revisit") or args.has("--test") or args.has("--capture") or args.has("--movie") or args.has("--measure")
    if DisplayServer.get_name()!="headless":
        _lighting()
        _horizon()
        if habitat.site.world.river.get("enabled",true): _river()
    if ride:
        var circuit: Dictionary=JSON.parse_string(habitat._bytes("course").get_string_from_utf8())
        pilot=load("res://pilot.gd").new(circuit)
        camera.fov=65.
        actor.collision_layer=0
        if mirror: mirror.fov=camera.fov
        if not probing: pilot.restart(false)
        _cockpit(true)
        if probing:
            out=args[args.size()-1]
            DirAccess.make_dir_recursive_absolute(out)
            call_deferred("_lap")
        return
    mark(habitat.site.views[0])
    if probing:
        if args.has("--capture") or args.has("--measure"):
            RenderingServer.viewport_set_measure_render_time(get_viewport().get_viewport_rid(),true)
            if mirror: RenderingServer.viewport_set_measure_render_time(mirror.get_viewport().get_viewport_rid(),true)
        out=args[args.size()-1]
        DirAccess.make_dir_recursive_absolute(out)
        call_deferred("_revisit" if args.has("--revisit") else "_film" if args.has("--movie") else "_measure" if args.has("--measure") else "_test")
    else:
        Input.mouse_mode=Input.MOUSE_MODE_CAPTURED
    print("GROVE READY ",habitat.site.descriptor.id," ",habitat.meshes.size()," meshes, ",habitat.submitted," instances in range, ",habitat.resident.size()," resident cells")

# Resolve an isolated camera at the same transform and clock. This is a
# diagnostic still. Streaming history belongs to the actual replay.
func _revisit():
    var q=JSON.parse_string(FileAccess.get_file_as_string(out.path_join("views.json")))
    var captures=[]
    for s in q.views:
        var a=s.pose
        var position3=Vector3(a[0],a[1],a[2])
        habitat.travel(position3,true)
        actor.position=Vector3(a[0],habitat.standing_height(a[0],a[2]),a[2])
        actor.velocity=Vector3.ZERO
        yaw=a[3]
        pitch=a[4]
        camera.fov=s.get("fov",q.get("fov",58.))
        if mirror: mirror.fov=camera.fov
        _look(a[1]-actor.position.y)
        _time(a[5])
        for i in range(13): await RenderingServer.frame_post_draw
        var name="%05d.png"%captures.size()
        if get_viewport().get_texture().get_image().save_png(out.path_join(name))!=OK:
            push_error("Could not save "+name)
            get_tree().quit(1)
            return
        if mirror and q.mirror:
            if mirror.get_viewport().get_texture().get_image().save_png(out.path_join("mirror-"+name))!=OK:
                push_error("Could not save mirror "+name)
                get_tree().quit(1)
                return
        captures.append({"file":name,"frame":s.frame,"pose":a,"fov":camera.fov})
    var report={"world":habitat.site.descriptor.id,"descriptor":habitat.site.descriptor,
        "renderer":"Godot "+Engine.get_version_info().string,"mode":RenderingServer.get_current_rendering_driver_name(),
        "source":q.source,"captures":captures}
    var file:=FileAccess.open(out.path_join("revisit.json"),FileAccess.WRITE)
    file.store_string(JSON.stringify(report))
    file.close()
    print("GROVE_REVISIT ",captures.size())
    get_tree().quit()

func _horizon():
    var b:=FileAccess.get_file_as_bytes("res://distance.grove")
    var end:=b.decode_u32(0)+4
    var arr: Array=[]
    arr.resize(Mesh.ARRAY_MAX)
    arr[Mesh.ARRAY_VERTEX]=habitat._v3(b.slice(4,end))
    arr[Mesh.ARRAY_INDEX]=b.slice(end).to_int32_array()
    var mesh:=ArrayMesh.new()
    mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,arr)
    var scenery:=MeshInstance3D.new()
    var material:=habitat.coarse.duplicate() as ShaderMaterial
    material.set_shader_parameter("beyond",true)
    if habitat.site.has("hinterland"):
        material.set_shader_parameter("snowline",float(habitat.site.hinterland.get("snowline",100000.)))
    scenery.mesh=mesh
    scenery.material_override=material
    scenery.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
    add_child(scenery)

func _lighting():
    var config=habitat.site.sky
    var ash: bool=habitat.site.canopy=="parasol"
    var az:=deg_to_rad(config.azimuth)
    var alt:=deg_to_rad(config.altitude)
    var axis:=Vector3(sin(az)*cos(alt),sin(alt),-cos(az)*cos(alt))
    var env:= Environment.new()
    env.background_mode=Environment.BG_SKY
    env.sky=Sky.new()
    env.sky.process_mode=Sky.PROCESS_MODE_REALTIME
    env.sky.radiance_size=Sky.RADIANCE_SIZE_256
    sky=ShaderMaterial.new()
    sky.shader=load("res://sky.gdshader")
    sky.set_shader_parameter("upper",Vector3(config.upper[0],config.upper[1],config.upper[2]))
    sky.set_shader_parameter("horizon",Vector3(config.horizon[0],config.horizon[1],config.horizon[2]))
    sky.set_shader_parameter("sun_axis",axis)
    sky.set_shader_parameter("alien",1. if ash else 0.)
    env.sky.sky_material=sky
    env.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
    env.ambient_light_color=Color("#b7cfee" if ash else "#aecadc")
    env.ambient_light_energy=.92 if ash else .75
    env.ambient_light_sky_contribution=.32
    env.tonemap_mode=Environment.TONE_MAPPER_ACES
    env.tonemap_exposure=.834 if ash else .793
    env.fog_enabled=true
    env.fog_light_color=Color("#91abb9" if ash else "#728da1")
    env.fog_light_energy=.31 if ash else .243
    env.fog_density=.00341 if ash else .00213
    env.fog_sky_affect=.046
    env.fog_sun_scatter=.008 if ash else .002
    env.fog_height=1.2
    env.fog_height_density=.047 if ash else .023
    env.volumetric_fog_enabled=true
    env.volumetric_fog_length=117 if ash else 97
    env.volumetric_fog_density=.00109 if ash else .00089
    env.volumetric_fog_sky_affect=.18
    env.volumetric_fog_ambient_inject=.3
    env.volumetric_fog_albedo=Color("#bcceda" if ash else "#ffcfb9")
    env.volumetric_fog_anisotropy=.208 if ash else .38
    env.ssao_enabled=true
    env.ssao_radius=1.16
    env.ssao_intensity=1.63
    env.ssr_enabled=false
    var settings:= WorldEnvironment.new()
    settings.environment=env
    add_child(settings)
    var sun:=DirectionalLight3D.new()
    sun.light_color=Color("#fddeb2" if ash else "#ff9d59")
    sun.light_energy=3.67
    sun.light_volumetric_fog_energy=.563 if ash else 1.21
    sun.shadow_enabled=true
    sun.directional_shadow_max_distance=93 if ash else 88
    sun.directional_shadow_blend_splits=true
    sun.shadow_normal_bias=.62
    add_child(sun)
    sun.look_at(-axis,Vector3.UP)
    camera.current=true
    if not habitat.site.world.river.get("enabled",true): return
    var volume:=FogVolume.new()
    volume.shape=RenderingServer.FOG_VOLUME_SHAPE_BOX
    volume.size=Vector3(habitat.site.world.grid.width,32.,habitat.site.world.grid.length)
    volume.position=Vector3(habitat.origin.x+volume.size.x*.5,4.,habitat.origin.y+volume.size.z*.5)
    mist=ShaderMaterial.new()
    mist.shader=load("res://mist.gdshader")
    mist.set_shader_parameter("survey",habitat.coarse.get_shader_parameter("survey"))
    mist.set_shader_parameter("survey_start",habitat.origin)
    mist.set_shader_parameter("fall",habitat.water_level)
    mist.set_shader_parameter("alien",1. if ash else 0.)
    mist.set_shader_parameter("strength",habitat.site.sky.get("valleyFog",1.))
    volume.material=mist
    add_child(volume)
    for jet in habitat.site.get("cascades",[]):
        var nozzle:=FogVolume.new()
        var spray:=ShaderMaterial.new()
        spray.shader=load("res://spray.gdshader")
        var impact:=Vector3(jet.impact[0],jet.impact[1],jet.impact[2])
        var drop: float=jet.lip[1]-impact.y
        var span: float=jet.span
        nozzle.size=Vector3(span*1.52,drop+8.,36.)
        nozzle.position=impact+Vector3.UP*(drop*.5+1.)
        nozzle.rotation.y=atan2(-jet.axis[0],-jet.axis[1])
        nozzle.shape=RenderingServer.FOG_VOLUME_SHAPE_BOX
        spray.set_shader_parameter("impact",impact)
        spray.set_shader_parameter("axis",Vector2(jet.axis[0],jet.axis[1]))
        spray.set_shader_parameter("span",span)
        spray.set_shader_parameter("drop",drop)
        nozzle.material=spray
        add_child(nozzle)
        plumes.append(spray)

func _river():
    var plane:= PlaneMesh.new()
    plane.size=Vector2(habitat.site.world.grid.width,habitat.site.world.grid.length)
    var mesh:=MeshInstance3D.new()
    mesh.position=Vector3(habitat.origin.x+plane.size.x*.5,0.,habitat.origin.y+plane.size.y*.5)
    mesh.mesh=plane
    mesh.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
    mesh.extra_cull_margin=6.
    water=ShaderMaterial.new()
    water.shader=load("res://river.gdshader")
    water.set_shader_parameter("fall",habitat.water_level)
    if habitat.site.has("riverField"):
        var field=habitat.site.riverField
        water.set_shader_parameter("drainage",habitat.river_map())
        water.set_shader_parameter("channel",Vector4(field.origin[0],field.origin[1],field.step,field.speed))
    water.set_shader_parameter("alien",1. if habitat.site.canopy=="parasol" else 0.)
    mesh.layers=2
    var buffer:=SubViewport.new()
    buffer.world_3d=get_world_3d()
    buffer.render_target_update_mode=SubViewport.UPDATE_ALWAYS
    buffer.size=Vector2i(get_viewport().get_visible_rect().size*.54)
    add_child(buffer)
    mirror=Camera3D.new()
    mirror.fov=camera.fov
    mirror.near=camera.near
    mirror.far=camera.far
    camera.set_cull_mask_value(20,false)
    habitat.configure_reflections(4,1<<19)
    mirror.cull_mask=1 | (1 << 19)
    mirror.environment=get_world_3d().environment.duplicate()
    mirror.environment.ssao_enabled=false
    buffer.add_child(mirror)
    mirror.current=true
    water.set_shader_parameter("reflections",buffer.get_texture())
    var config=habitat.site.sky
    var az:=deg_to_rad(config.azimuth)
    var alt:=deg_to_rad(config.altitude)
    water.set_shader_parameter("sun_axis",Vector3(sin(az)*cos(alt),sin(alt),-cos(az)*cos(alt)))
    mesh.material_override=water
    add_child(mesh)

func mark(view):
    habitat.travel(Vector3(view.x,0.,view.z),true)
    actor.position=Vector3(view.x,habitat.standing_height(view.x,view.z)+.007,view.z)
    yaw=deg_to_rad(-view.yaw)
    pitch=deg_to_rad(view.pitch)
    _look(view.height)
    habitat.travel(camera.position,true)

func _look(h):
    camera.position=actor.position+Vector3.UP*h
    habitat.set_visitor(actor.position+Vector3.UP*player.eyeHeight,player.eyeHeight,player.radius)
    camera.rotation=Vector3(pitch,yaw,0.)
    if mirror:
        var n:=Vector3(0.,1.,habitat.water_level).normalized()
        mirror.position=camera.position.bounce(n)
        mirror.basis=Basis(camera.basis.x.bounce(n),-camera.basis.y.bounce(n),camera.basis.z.bounce(n))

func _time(t):
    clock=t
    habitat.set_clock(clock)
    if sky: sky.set_shader_parameter("phase_time",clock)
    if water: water.set_shader_parameter("phase_time",clock)
    if mist: mist.set_shader_parameter("phase_time",clock)
    for spray in plumes: spray.set_shader_parameter("phase_time",clock)

func _input(e):
    if probing: return
    if pilot:
        if e is InputEventKey and e.pressed and not e.echo:
            if e.keycode==KEY_R:
                pilot.restart(false)
                _cockpit(true)
            if e.keycode==KEY_ESCAPE: get_tree().quit()
        return
    if e is InputEventMouseMotion and Input.mouse_mode==Input.MOUSE_MODE_CAPTURED:
        yaw-=e.relative.x*.0028
        pitch=clampf(pitch-e.relative.y*.0028,-1.47,1.47)
    if e is InputEventMouseButton and e.pressed:
        Input.mouse_mode=Input.MOUSE_MODE_CAPTURED
    if e is InputEventKey and e.pressed and not e.echo:
        if e.keycode==KEY_ESCAPE: Input.mouse_mode=Input.MOUSE_MODE_VISIBLE
        if e.keycode==KEY_R:
            weather=(weather+1)%3
            habitat.set_weather(1. if weather==1 else 0.,.9 if weather==2 else 0.)
        if e.keycode>=KEY_1 and e.keycode<=KEY_9 and e.keycode-KEY_1<habitat.site.views.size():
            mark(habitat.site.views[e.keycode-KEY_1])

func _physics_process(dt):
    if probing: return
    _time(clock+dt)
    if pilot:
        pilot.advance(dt,false)
        _cockpit(false)
        return
    var input:=Vector3(int(Input.is_physical_key_pressed(KEY_D))-int(Input.is_physical_key_pressed(KEY_A)),0,
        int(Input.is_physical_key_pressed(KEY_S))-int(Input.is_physical_key_pressed(KEY_W)))
    var drift: Vector3=input.normalized().rotated(Vector3.UP,yaw)*(player.sprintMps if Input.is_key_pressed(KEY_SHIFT) else player.walkMps)
    _move(drift,dt)
    _look(player.eyeHeight)
    habitat.travel(actor.position)

func _cockpit(force: bool):
    var look: Dictionary=pilot.pose()
    yaw=look.yaw
    pitch=look.pitch
    camera.position=look.eye
    camera.rotation=Vector3(pitch,yaw,look.bank)
    if mirror:
        var n:=Vector3(0.,1.,habitat.water_level).normalized()
        mirror.position=camera.position.bounce(n)
        mirror.basis=Basis(camera.basis.x.bounce(n),-camera.basis.y.bounce(n),camera.basis.z.bounce(n))
    habitat.set_visitor(camera.position,1.9,pilot.car.width*.5)
    habitat.travel(camera.position,force)

func _lap():
    var filming:=args.has("--lap")
    raw_capture=filming and args.has("--raw-frames")
    var dt:=1./Engine.physics_ticks_per_second
    var trace: Array=[]
    var ticks:=0
    var start: Array=_counters()
    var begin:=Time.get_ticks_usec()
    var flights: Array=[]
    var previous: String=""
    for j in range(13): await get_tree().physics_frame
    while pilot.distance_m<pilot.route.length:
        await get_tree().physics_frame
        _time(6.+pilot.elapsed)
        _cockpit(false)
        pilot.check(get_world_3d().direct_space_state,actor.get_rid())
        if pilot.jump and previous!="flight": flights.append([pilot.station,pilot.speed])
        previous=pilot.frame.phase
        if filming and ticks%2==0:
            await RenderingServer.frame_post_draw
            _film_frame(trace.size(),trace)
            trace[-1].append(pilot.lean)
            trace[-1].append(pilot.station)
        pilot.advance(dt,true)
        ticks+=1
    var failures: Array=[]
    if not pilot.fail.is_empty(): failures.append(pilot.fail)
    if flights.size()!=pilot.route.drops.size(): failures.append("Unvisited jump")
    var counts: Array=_counters()
    for i in counts.size(): counts[i]-=start[i]
    var report={"world":habitat.site.descriptor.id,"descriptor":habitat.site.descriptor,"driver":"assisted hover","clockSeconds":pilot.elapsed,
        "maxMps":pilot.fastest,"contacts":pilot.contacts,"flightSeconds":pilot.airborne,"stages":pilot.trace,
        "flights":flights,"visits":ticks,"courseLength":pilot.route.length,"travelM":pilot.distance_m,
        "admissions":counts[0],"evictions":counts[1],"demand":counts[3],"peakPages":habitat.peak,"peakLag":habitat.max_lag,
        "renderer":"Godot "+Engine.get_version_info().string,"mode":RenderingServer.get_current_rendering_driver_name()+" lap" if filming else "headless drive",
        "fpsSimulation":Engine.physics_ticks_per_second,"runtimeUs":Time.get_ticks_usec()-begin,"failures":failures}
    if filming:
        report.merge({"fps":30,"frames":trace.size(),"continuous":true,"fov":camera.fov,
            "imageStorage":"raw" if raw_capture else "png","pose":trace})
    var file:=FileAccess.open(out.path_join("motion.json" if filming else "drive.json"),FileAccess.WRITE)
    file.store_string(JSON.stringify(report))
    file.close()
    print("GROVE LAP ",ticks," ticks, ",pilot.distance_m," m, ",pilot.contacts," contacts ",failures)
    get_tree().quit(0 if failures.is_empty() else 1)

# At a sharp change in grade the front of the round foot can meet a
# small lip as a wall. Only step up a low terrain contact with walkable
# footing under the next centre. Keep decks and obstacles on their own
# collision paths, including the upwards and forwards sweeps.
func _ground_step(motion: Vector3):
    if not actor.is_on_floor() or not actor.is_on_wall() or motion.length_squared()<.0000001: return
    var here:=actor.global_position
    var to:=here+motion
    var front:=to+motion.normalized()*float(player.radius)
    if is_finite(habitat.deck_height(here.x,here.z)): return
    if is_finite(habitat.deck_height(to.x,to.z)) or is_finite(habitat.deck_height(front.x,front.z)): return
    var rise: float=habitat.height_at(front.x,front.z)-here.y
    if rise<=.001 or rise>player.stepHeight: return
    if not _walkable_ground(to): return
    for i in actor.get_slide_collision_count():
        var hit:=actor.get_slide_collision(i)
        # A single slide can contain both the floor and the lip.
        for j in hit.get_collision_count():
            var normal:=hit.get_normal(j)
            if normal.y<=.01 or normal.y>=cos(actor.floor_max_angle) or normal.dot(motion)>=0.: continue
            if not is_instance_valid(hit.get_collider(j)): continue
            var shape=hit.get_collider_shape(j)
            if not shape is CollisionShape3D or not shape.shape is HeightMapShape3D: continue
            var lip:=hit.get_position(j).y-here.y
            if lip<=0. or lip>player.stepHeight: continue
            var up:=Vector3.UP*minf(player.stepHeight,maxf(rise,lip)+.002)
            var lifted:=actor.global_transform.translated(up)
            if not actor.test_move(actor.global_transform,up) and not actor.test_move(lifted,motion):
                actor.move_and_collide(up)
            return

# Match the foot probes used by the route planner.
func _walkable_ground(to: Vector3) -> bool:
    var reach:=minf(.126,player.radius*.46)
    var slope:=Vector2(habitat.height_at(to.x+reach,to.z)-habitat.height_at(to.x-reach,to.z),
        habitat.height_at(to.x,to.z+reach)-habitat.height_at(to.x,to.z-reach))/(2.*reach)
    return slope.length()<=player.get("maxGrade",1.)

# At the downhill side, a single steep triangle under the rim can
# block Godot's floor snap before it reaches the floor. Try the same
# sweep with the angle of that contact, only on the height map.
func _ground_snap():
    var here:=actor.global_position
    var collision:=KinematicCollision3D.new()
    if not actor.test_move(actor.global_transform,Vector3.DOWN*actor.floor_snap_length,collision): return
    if -collision.get_travel().y>player.stepHeight: return
    for i in collision.get_collision_count():
        var shape=collision.get_collider_shape(i)
        if not shape is CollisionShape3D or not shape.shape is HeightMapShape3D: return
    var normal:=collision.get_normal()
    var limit:=actor.floor_max_angle
    var angle:=normal.angle_to(Vector3.UP)
    if angle>deg_to_rad(60.) or player.radius*(1.-normal.y)>player.stepHeight: return
    if not _walkable_ground(here) or is_finite(habitat.deck_height(here.x,here.z)): return
    actor.floor_max_angle=maxf(limit,angle+.002)
    actor.apply_floor_snap()
    actor.floor_max_angle=limit

func _move(drift: Vector3,dt: float):
    if not actor.is_on_floor(): actor.velocity.y=maxf(-18.,actor.velocity.y-13.*dt)
    else: actor.velocity.y=-.55
    var want:=actor.position+drift*dt
    if want.x<habitat.origin.x+1. or want.z<habitat.origin.y+1. or want.x>habitat.limit.x-1. or want.z>habitat.limit.y-1. or habitat.standing_height(want.x,want.z)+want.z*habitat.water_level-habitat.datum< -player.wadingDepth:
        drift=Vector3.ZERO
    actor.velocity.x=drift.x
    actor.velocity.z=drift.z
    var grounded:=actor.is_on_floor()
    _ground_step(drift*dt)
    habitat.move_across_decks(actor,dt)
    if grounded and not actor.is_on_floor(): _ground_snap()

# This follows a route discovered *after* placement. No game-specific path
# or special collision override is needed.
func _summary(values: Array):
    if values.is_empty(): return null
    values.sort()
    return [values[values.size()/2],values[floori(values.size()*.95)],values[-1]]

func _test():
    if args.has("--test") and FileAccess.file_exists(out.path_join("visit.json")):
        await _check_visit()
        return
    var captured: Array=[]
    var id=habitat.site.descriptor.id
    var failures: Array=[]
    _time(8.27)
    var samples=[]
    var height_error=0.
    var river_checks:=0
    if habitat.site.has("riverField"):
        for probe in habitat.site.riverField.get("checks",[]):
            var sample: Vector2=habitat.current_at(Vector2(probe.location[0],probe.location[1]))
            var expected:=Vector2(probe.velocity[0],probe.velocity[1])
            if not sample.is_equal_approx(expected): failures.append("Current registration "+str(probe.location))
            river_checks+=1
    for view in habitat.site.views:
        mark(view)
        await get_tree().physics_frame
        await get_tree().physics_frame
        var here:=actor.position
        var query:=PhysicsRayQueryParameters3D.create(here+Vector3.UP*.15,here-Vector3.UP*.35)
        var contact:=get_world_3d().direct_space_state.intersect_ray(query)
        if contact.is_empty():
            failures.append("No collision under "+view.name)
        else:
            var delta=absf(contact.position.y-(actor.position.y-.007))
            height_error=maxf(delta,height_error)
            if delta>.003: failures.append("Contact error in "+view.name+" "+str(delta))
        for j in range(32):
            var x=here.x+.037+j*.011
            var z=here.z-.079+.16*sin(j*1.6)
            var p=Vector3(x,habitat.standing_height(x,z),z)
            var ray=PhysicsRayQueryParameters3D.create(p+Vector3.UP*.13,p-Vector3.UP*.13)
            var hit=get_world_3d().direct_space_state.intersect_ray(ray)
            if hit.is_empty():
                failures.append("Gap at "+view.name+" "+str(j))
            else: height_error=maxf(absf(hit.position.y-p.y),height_error)
        samples.append([view.name,habitat.resident.size(),habitat.chunks.size(),habitat.submitted,habitat.full])
        if args.has("--capture"):
            for i in range(15): await RenderingServer.frame_post_draw
            var image=get_viewport().get_texture().get_image()
            if args.has("--mirror") and view.name=="Opening": mirror.get_viewport().get_texture().get_image().save_png(out.path_join("mirror.png"))
            var path=id+"-"+view.name+".png"
            if image.save_png(out.path_join(path))!=OK: failures.append("Image "+path)
            captured.append(path)
    if args.has("--stills"):
        get_tree().quit(0)
        return
    if height_error>.001: failures.append("Visible terrain and physics mismatch")
    if habitat.site.roam==null:
        push_error("Could not find a clear path for the walking test")
        get_tree().quit(1)
        return
    var path: Array=habitat.site.roam.points
    var start:=Vector3(path[0][0],0.,path[0][1])
    habitat.travel(start,true)
    actor.position=Vector3(start.x,habitat.standing_height(start.x,start.z)+.007,start.z)
    actor.velocity=Vector3.ZERO
    var leg:=1
    var floors:=0
    var furthest:=0.
    var ticks:=0
    var commits: Array=[]
    var dt:=1./Engine.physics_ticks_per_second
    var times: Array=[]
    var gpu: Array=[]
    var gpu_water: Array=[]
    var submit: Array=[]
    var primitives: Array=[]
    var calls: Array=[]
    var display:=get_viewport().get_viewport_rid()
    var prev=Time.get_ticks_usec()
    for i in range(430):
        await get_tree().physics_frame
        var stamp=Time.get_ticks_usec()
        if i>5:
            times.append(stamp-prev)
            if args.has("--capture"):
                gpu.append(roundi(1000.*RenderingServer.viewport_get_measured_render_time_gpu(display)))
                if mirror: gpu_water.append(roundi(1000.*RenderingServer.viewport_get_measured_render_time_gpu(mirror.get_viewport().get_viewport_rid())))
                submit.append(roundi(1000.*RenderingServer.viewport_get_measured_render_time_cpu(display)))
                primitives.append(RenderingServer.viewport_get_render_info(display,RenderingServer.VIEWPORT_RENDER_INFO_TYPE_VISIBLE,RenderingServer.VIEWPORT_RENDER_INFO_PRIMITIVES_IN_FRAME))
                calls.append(RenderingServer.viewport_get_render_info(display,RenderingServer.VIEWPORT_RENDER_INFO_TYPE_VISIBLE,RenderingServer.VIEWPORT_RENDER_INFO_DRAW_CALLS_IN_FRAME))
        prev=stamp
        var destination:=Vector3(path[leg][0],actor.position.y,path[leg][1])
        var diff=destination-actor.position
        if diff.length()<.10 and leg<path.size()-1:
            leg+=1
            destination=Vector3(path[leg][0],actor.position.y,path[leg][1])
            diff=destination-actor.position
        yaw=atan2(-diff.x,-diff.z)
        pitch=-.08
        _move(diff.normalized()*minf(player.sprintMps,diff.length()/dt),dt)
        _look(player.eyeHeight)
        _time(clock+dt)
        if actor.is_on_floor(): floors+=1
        var t=Time.get_ticks_usec()
        habitat.travel(actor.position)
        commits.append(Time.get_ticks_usec()-t)
        furthest=maxf(furthest,Vector2(actor.position.x-start.x,actor.position.z-start.z).length())
        ticks+=1
        if furthest>21.: break
    if furthest<20. or float(floors)/ticks<.90: failures.append("Walk stalled or above surface at point "+str(leg))
    if args.has("--capture"):
        for i in range(8): await RenderingServer.frame_post_draw
        var target=id+"-Roam.png"
        if get_viewport().get_texture().get_image().save_png(out.path_join(target))!=OK: failures.append("Roam capture")
        captured.append(target)
    var far=Vector3(path[-1][0],0.,path[-1][1])
    habitat.travel(far,true)
    mark(habitat.site.views[0])
    if habitat.peak>25 or habitat.evictions==0: failures.append("Unexpected residency")
    commits.sort()
    times.sort()
    var report={"world":id,"version":Engine.get_version_info().string,"game":habitat.site.game.name,"display":DisplayServer.get_name(),"approach":samples,"heightError":height_error,"walkMetres":furthest,"ticks":ticks,"contactTicks":floors,"leg":leg,"frameUs":[times[times.size()/2],times[floori(times.size()*.95)],times[-1]],"travelUs":[commits[commits.size()/2],commits[floori(commits.size()*.95)],commits[-1]],"peakPages":habitat.peak,"lodUpdates":habitat.updates,"workerMaxUs":habitat.longest_job,"lag":habitat.max_lag,"exited":habitat.evictions,"captures":captured,"failures":failures}
    report.riverProbes=river_checks
    if args.has("--capture"):
        report.viewport={"size":[int(get_viewport().size.x),int(get_viewport().size.y)],"mainGpuUs":_summary(gpu),"reflectionGpuUs":_summary(gpu_water),"mainRenderCpuUs":_summary(submit),"primitives":_summary(primitives),"draws":_summary(calls)}
    var file:=FileAccess.open(out.path_join(id+"-test.json"),FileAccess.WRITE)
    file.store_string(JSON.stringify(report,"  "))
    file.close()
    print("GROVE_PASS " if failures.is_empty() else "GROVE_FAIL ", JSON.stringify(report))
    get_tree().quit(0 if failures.is_empty() else 1)

# The camera aims ahead of the same physical character used in play. The
# route is a playback input, independent of placement. Offline image readback
# affects timing, so this path intentionally produces no performance claims.
func _visit() -> Dictionary:
    var file:=out.path_join("visit.json")
    if FileAccess.file_exists(file):
        return JSON.parse_string(FileAccess.get_file_as_string(file))
    return {}

var checkpoints: Array=[]
var reached:=0

# Test the actual foot at the assigned knot. Tight corners may require one
# extra step. Consecutive stops at one knot can share the same arrival.
func _start_visit(tour: Dictionary):
    for stop in tour.get("checkpoints",[]):
        checkpoints.append({"target":stop.target,"tolerance":stop.tolerance,"knot":int(stop.knot),"arrival":null})
    if not _confirm_stops(0,0):
        push_error("Opening misses a required stop")
        get_tree().quit(1)

func _confirm_stops(leg: int,tick: int) -> bool:
    while reached<checkpoints.size():
        var stop: Dictionary=checkpoints[reached]
        if stop.knot>leg: break
        var dx: float=actor.position.x-float(stop.target[0])
        var dz: float=actor.position.z-float(stop.target[1])
        var offset:=sqrt(dx*dx+dz*dz)
        if offset>stop.tolerance+.0001: return false
        stop.arrival={"tick":tick,"at":[actor.position.x,actor.position.z],"offset":offset}
        reached+=1
    return true

# Exercise a game-directed route with the same collision, deck traversal,
# wading checks and streamed pages as play. The regular test still samples
# all the landmarks and discovers its own route.
func _check_visit():
    var tour:=_visit()
    var path: Array=tour.points
    var dt:=1./Engine.physics_ticks_per_second
    var speed: float=player.walkMps if tour.walk else player.sprintMps
    var start:=Vector3(path[0][0],0.,path[0][1])
    habitat.travel(start,true)
    actor.position=Vector3(start.x,habitat.standing_height(start.x,start.z)+.007,start.z)
    actor.velocity=Vector3.ZERO
    for i in range(8):
        await get_tree().physics_frame
        _move(Vector3.ZERO,dt)
    _start_visit(tour)
    var steps: Array=[]
    var record: bool=tour.get("map",false)
    if record: steps.append([actor.position.x,actor.position.y,actor.position.z])
    var leg:=1
    var floors:=0
    var metres:=0.
    var ticks:=0
    var arrived:=false
    var failures: Array=[]
    while true:
        var delta:=Vector3(path[leg][0],actor.position.y,path[leg][1])-actor.position
        if delta.length()<.046 and _confirm_stops(leg,ticks):
            if leg==path.size()-1:
                arrived=true
                break
            leg+=1
            continue
        if ticks>=120*Engine.physics_ticks_per_second: break
        await get_tree().physics_frame
        var prev:=actor.position
        _move(delta.normalized()*minf(speed,delta.length()/dt),dt)
        _look(player.eyeHeight)
        habitat.travel(actor.position)
        ticks+=1
        if actor.is_on_floor(): floors+=1
        metres+=prev.distance_to(actor.position)
        if record: steps.append([actor.position.x,actor.position.y,actor.position.z])
    if not arrived or reached!=checkpoints.size(): failures.append("Visit stalled at knot "+str(leg))
    if floors<ticks*.94 or not actor.is_on_floor(): failures.append("Lost contact")
    if habitat.peak>25: failures.append("Unexpected residency")
    var id=habitat.site.descriptor.id
    var report={"world":id,"version":Engine.get_version_info().string,"descriptor":habitat.site.descriptor,
        "ticks":ticks,"contactTicks":floors,"speed":speed,"travelM":metres,"peakPages":habitat.peak,
        "grounded":actor.is_on_floor(),"foot":[actor.position.x,actor.position.y,actor.position.z],
        "leg":leg,"knots":path.size(),"checkpoints":checkpoints,"failures":failures}
    var file:=FileAccess.open(out.path_join(id+"-test.json"),FileAccess.WRITE)
    file.store_string(JSON.stringify(report,"  ",false,true))
    file.close()
    if record:
        var path_file:=FileAccess.open(out.path_join("steps.json"),FileAccess.WRITE)
        path_file.store_string(JSON.stringify(steps,"",false,true))
        path_file.close()
    print("GROVE VISIT ",id," ",reached,"/",checkpoints.size()," stops, ",metres," metres, ",ticks," ticks, leg ",leg," at ",actor.position," failures ",failures)
    get_tree().quit(0 if failures.is_empty() else 1)

var raw_capture:=false
var readback_us:=0
var storage_us:=0

func _film():
    raw_capture=args.has("--raw-frames")
    var trace=[]
    var id=habitat.site.descriptor.id
    var tour=_visit()
    var path: Array=tour.get("points",(habitat.site.roam if habitat.site.roam!=null else {}).get("points",[]))
    var looks: Array=tour.get("looks",[])
    var dt=1./Engine.physics_ticks_per_second
    var start:=Vector3(path[0][0],0.,path[0][1])
    var opening=tour.get("opening",{})
    var frames:=0
    var leg:=1
    var distance:=0.
    var distance_3d:=0.
    var floors:=0
    var eye: float=player.eyeHeight
    var duration:=int(tour.get("seconds",24))*60
    var hold:=mini(duration/3,240)
    var steps:=0
    var arrived:=-1
    var stalled:=0
    var last_moving:=0
    var direction=atan2(start.x-path[6][0],start.z-path[6][1])
    var base_yaw=deg_to_rad(-opening.yaw) if opening.has("yaw") else direction+.26*float(habitat.site.roam.get("side",1) if habitat.site.roam!=null else 1)
    var base_pitch=deg_to_rad(opening.get("pitch",0.))
    camera.fov=float(opening.get("fov",58))
    if mirror: mirror.fov=camera.fov
    habitat.travel(start,true)
    actor.position=Vector3(start.x,habitat.standing_height(start.x,start.z)+.007,start.z)
    actor.velocity=Vector3.ZERO
    yaw=base_yaw
    pitch=base_pitch
    _look(eye)
    _time(5.)
    for i in range(24):
        await get_tree().physics_frame
        _move(Vector3.ZERO,dt)
        _look(eye)
    _start_visit(tour)
    var current_height:=actor.position.y
    var turn_in:=0.
    for i in range(duration):
        await get_tree().physics_frame
        var f=smoothstep(.0,1.,minf(1.,i/float(hold)))
        var stroll=i-hold
        var previous=actor.position
        var destination:=Vector3(path[leg][0],actor.position.y,path[leg][1])
        var diff=destination-actor.position
        if diff.length()<.046 and leg<path.size()-1 and _confirm_stops(leg,i):
            leg+=1
            destination=Vector3(path[leg][0],actor.position.y,path[leg][1])
            diff=destination-actor.position
        var j=mini(path.size()-1,leg+6)
        var ahead=Vector3(path[j][0],.0,path[j][1])-actor.position
        var aim=atan2(-ahead.x,-ahead.z)+.155*sin(stroll*.0079+.86)
        if stroll<0:
            yaw=base_yaw+.124*sin(f*PI)
            pitch=base_pitch-.028*sin(f*PI)
            _move(Vector3.ZERO,dt)
        else:
            # Keep the next stretch of walk visible over crests. The gaze
            # follows the grade ahead instead of bobbing with every footfall.
            turn_in=smoothstep(.0,1.,stroll/109.)
            var reach:=Vector2(ahead.x,ahead.z).length()
            var rise:=float(habitat.standing_height(path[j][0],path[j][1]))-current_height
            var uphill:=clampf(atan2(rise,maxf(1.7,reach)),-.25,.68)
            var focus: float=-.106+.052*sin(.0081*stroll)-.054*sin(.0124*stroll+.31)+.87*uphill
            if reach<.24: aim=yaw
            if not looks.is_empty():
                var along: float=float(path[leg][2])-diff.length()
                for target in looks:
                    var towards: Array=target.towards
                    var look:=Vector3(towards[0],towards[1],towards[2])-actor.position-Vector3.UP*eye
                    var horizontal:=Vector2(look.x,look.z).length()
                    var weight:=float(target.strength)*(1.-smoothstep(.0,target.radius,absf(along-target.at)))
                    var offset:=angle_difference(aim,atan2(-look.x,-look.z))
                    weight*=smoothstep(.6,1.8,horizontal)*(1.-smoothstep(1.69,2.77,absf(offset)))
                    aim+=offset*weight
                    focus=lerpf(focus,atan2(look.y,horizontal),weight)
            yaw+=clampf(angle_difference(yaw,aim)*.036,-.0118,.0118)*minf(1.,stroll/34.)
            pitch+=clampf((lerpf(base_pitch,clampf(focus,-.67,.87),turn_in)-pitch)*.051,-.0083,.0083)
            var walk=player.walkMps*smoothstep(.0,1.,stroll/44.)
            var move=diff.normalized()*minf(walk,diff.length()/dt)
            if leg==path.size()-1 and diff.length()<.046 and _confirm_stops(leg,i):
                move=Vector3.ZERO
                if arrived<0: arrived=i
            _move(move,dt)
            steps+=1
            var lateral=Vector2(actor.position.x-previous.x,actor.position.z-previous.z).length()
            if lateral>.0001 or stroll<20 or arrived>=0:
                last_moving=i
            else:
                stalled=maxi(stalled,i-last_moving)
            distance_3d+=previous.distance_to(actor.position)
            distance=maxf(distance,Vector2(actor.position.x-start.x,actor.position.z-start.z).length())
            if actor.is_on_floor(): floors+=1
        current_height=lerpf(current_height,actor.position.y,.24)
        _look(eye+current_height-actor.position.y)
        _time(5.+i*dt)
        habitat.travel(actor.position)
        if i%2==0:
            await RenderingServer.frame_post_draw
            _film_frame(frames,trace)
            frames+=1
    var report={"world":id,"fps":30,"renderer":"Godot "+Engine.get_version_info().string,"mode":RenderingServer.get_current_rendering_driver_name(),
        "fpsSimulation":Engine.physics_ticks_per_second,"frames":frames,"walkFrames":frames-ceili(hold*.5),"continuous":true,
        "imageStorage":"raw" if raw_capture else "png","imageReadbackUs":readback_us,"imageStorageUs":storage_us,
        "arrivalTick":arrived,"maxStalledTicks":stalled,"pathSamples":path.size(),"destinationIndex":leg,"checkpoints":checkpoints,
        "floorTicks":floors,"walkTicks":steps,"speed":player.walkMps,"fov":camera.fov,"maxHorizontalM":distance,"travelM":distance_3d,
        "descriptor":habitat.site.descriptor,"pose":trace}
    var file:=FileAccess.open(out.path_join("motion.json"),FileAccess.WRITE)
    file.store_string(JSON.stringify(report,"",false,true))
    file.close()
    print("GROVE_REPLAY ",id," ",frames," frames, displacement ",distance,", travel ",distance_3d)
    get_tree().quit(0 if distance_3d>1. and floors>=steps*.94 else 1)

func _film_frame(index: int,trace: Array):
    var before=Time.get_ticks_usec()
    var image=get_viewport().get_texture().get_image()
    var fetched=Time.get_ticks_usec()
    var name=out.path_join("%05d"%index)
    var ok:=false
    if raw_capture:
        # Keep CPU compression out of the replay process. The CLI
        # transcodes to lossless PNG after the engine has exited.
        if image.get_format()!=Image.FORMAT_RGB8 and image.get_format()!=Image.FORMAT_RGBA8:
            image.convert(Image.FORMAT_RGBA8)
        var file=FileAccess.open(name+".pixels",FileAccess.WRITE)
        if file:
            file.store_buffer(image.get_data())
            ok=file.get_error()==OK
            file.close()
    else:
        ok=image.save_png(name+".png")==OK
    if not ok:
        push_error("Could not save frame "+name)
        get_tree().quit(1)
    readback_us+=fetched-before
    storage_us+=Time.get_ticks_usec()-fetched
    var p:=camera.position
    trace.append([p.x,p.y,p.z,yaw,pitch,clock,habitat.resident.size(),habitat.submitted])


# Real-time end-to-end frame intervals and in-flight counters. No image
# readbacks, disk writes, fixed FPS or teleport costs inside this measurement.
var sample_start:=0
var frame_start:=0
var samples: Array=[]
var memory_samples: Array=[]
func _memory():
    return [OS.get_static_memory_usage(),OS.get_static_memory_peak_usage(),
        RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_VIDEO_MEM_USED),
        RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TEXTURE_MEM_USED),
        RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_BUFFER_MEM_USED)]

func _post():
    var now:=Time.get_ticks_usec()
    if frame_start!=0:
        var display:=get_viewport().get_viewport_rid()
        var reflected:=0
        if mirror: reflected=roundi(1000.*RenderingServer.viewport_get_measured_render_time_gpu(mirror.get_viewport().get_viewport_rid()))
        samples.append([now-sample_start,now-frame_start,
            roundi(1000.*RenderingServer.viewport_get_measured_render_time_gpu(display)),reflected,
            roundi(1000.*RenderingServer.viewport_get_measured_render_time_cpu(display)),
            RenderingServer.viewport_get_render_info(display,RenderingServer.VIEWPORT_RENDER_INFO_TYPE_VISIBLE,RenderingServer.VIEWPORT_RENDER_INFO_PRIMITIVES_IN_FRAME),
            RenderingServer.viewport_get_render_info(display,RenderingServer.VIEWPORT_RENDER_INFO_TYPE_VISIBLE,RenderingServer.VIEWPORT_RENDER_INFO_DRAW_CALLS_IN_FRAME),
            habitat.resident.size(),habitat.chunks.size(),habitat.submitted,habitat.full,habitat.pending.size(),
            habitat.updates,roundi(actor.position.distance_to(habitat.walked)*1000.),
            roundi(actor.position.x*1000.),roundi(actor.position.y*1000.),roundi(actor.position.z*1000.)])
        if samples.size()%30==0: memory_samples.append(_memory())
    frame_start=now

func _counters():
    return [habitat.admissions,habitat.evictions,habitat.immediate_trips,habitat.demand_trips,
        habitat.streamed_bytes,habitat.sampled_bytes,habitat.updates]

func _measure():
    assert(DisplayServer.get_name()!="headless")
    var failures=[]
    var id=habitat.site.descriptor.id
    var tour:=_visit()
    var path: Array=tour.get("points",(habitat.site.roam if habitat.site.roam!=null else {}).get("points",[]))
    var dt:=1./Engine.physics_ticks_per_second
    for j in range(40): await RenderingServer.frame_post_draw
    var warm=[]
    var start:=Vector3(path[0][0],0.,path[0][1])
    var then=Time.get_ticks_usec()
    habitat.travel(start,true)
    warm.append(Time.get_ticks_usec()-then)
    actor.position=Vector3(start.x,habitat.standing_height(start.x,start.z)+.007,start.z)
    actor.velocity=Vector3.ZERO
    yaw=atan2(start.x-path[6][0],start.z-path[6][1])
    pitch=-.11
    _look(player.eyeHeight)
    _time(8.)
    for j in range(65): await RenderingServer.frame_post_draw
    for j in range(8):
        await get_tree().physics_frame
        _move(Vector3.ZERO,dt)
    _start_visit(tour)
    var leg:=1
    var metres:=0.
    var ticks:=0
    var contact:=0
    var travel_us: Array=[]
    var visitors:=0
    var first=_counters()
    var longest_wait:=0
    var delayed:=0
    habitat.longest_job=0
    habitat.max_lag=0.
    memory_samples.append(_memory())
    RenderingServer.frame_post_draw.connect(_post)
    sample_start=Time.get_ticks_usec()
    for i in range(ceili((path[-1][2]/player.sprintMps*1.65+3.)/dt)):
        await get_tree().physics_frame
        var target:=Vector3(path[leg][0],actor.position.y,path[leg][1])
        var diff=target-actor.position
        if diff.length()<.09 and _confirm_stops(leg,ticks):
            if leg==path.size()-1: break
            leg+=1
            target=Vector3(path[leg][0],actor.position.y,path[leg][1])
            diff=target-actor.position
        var j=mini(path.size()-1,leg+6)
        var aim=atan2(actor.position.x-path[j][0],actor.position.z-path[j][1])
        yaw=lerp_angle(yaw,aim,.072)
        pitch=-.11+.045*sin(i*.0087)
        var prev=actor.position
        _move(diff.normalized()*minf(player.sprintMps,diff.length()/dt),dt)
        _look(player.eyeHeight)
        _time(clock+dt)
        ticks+=1
        if actor.is_on_floor(): contact+=1
        var t=Time.get_ticks_usec()
        habitat.travel(actor.position)
        travel_us.append(Time.get_ticks_usec()-t)
        metres+=prev.distance_to(actor.position)
        if habitat.pending.size()>0: delayed+=1
        if not habitat.chunks.has(habitat._key(habitat._cell(Vector2(actor.position.x,actor.position.z)))): visitors+=1
    RenderingServer.frame_post_draw.disconnect(_post)
    var duration=Time.get_ticks_usec()-sample_start
    var delta=_counters()
    for i in range(first.size()): delta[i]-=first[i]
    var blocks=[0,0,0,0,0]
    memory_samples.append(_memory())
    for row in memory_samples:
        for i in range(row.size()): blocks[i]=maxi(blocks[i],row[i])
    var stats={}
    var columns=["elapsedUs","frameUs","mainGpuUs","reflectionGpuUs","mainRenderCpuUs","primitives","draws","pages","colliders","submitted","full","queued","updates","lagMm","xMm","yMm","zMm"]
    for i in range(1,14):
        var values=[]
        for row in samples: values.append(row[i])
        stats[columns[i]]=_summary(values)
    var counts={}
    var keys=["admissions","evictions","synchronous","onDemand","compressedPageBytes","decodedPageBytes","updates"]
    for i in range(keys.size()): counts[keys[i]]=delta[i]
    if visitors!=0: failures.append("No collision in player cell")
    if float(contact)/maxi(1,ticks)<.90: failures.append("Lost contact")
    if metres<path[-1][2]*.94 or leg<path.size()-1 or reached!=checkpoints.size(): failures.append("Route stalled at "+str(leg))
    if samples.size()<60 or stats.pages[-1]>25 or stats.colliders[-1]>9: failures.append("Incomplete counters or unbounded streaming")
    if delta[1]<1: failures.append("No streaming boundary crossed")
    var result={"world":id,"descriptor":habitat.site.descriptor,"game":habitat.site.game.name,"version":Engine.get_version_info().string,
        "renderer":RenderingServer.get_current_rendering_method(),"driver":RenderingServer.get_current_rendering_driver_name(),
        "device":RenderingServer.get_video_adapter_name(),"os":OS.get_name(),"viewport":[get_viewport().size.x,get_viewport().size.y],
        "character":player,"simHz":Engine.physics_ticks_per_second,"elapsedUs":duration,"ticks":ticks,"contactTicks":contact,
        "metres":metres,"finalLeg":leg,"routePoints":path.size(),"frames":samples.size(),"walk":stats,"travelUs":_summary(travel_us),
        "workerMaxUs":habitat.longest_job,"lagM":habitat.max_lag,"colliderMissTicks":visitors,"pendingTicks":delayed,"stream":counts,
        "spawnUs":warm[0],"peakDecodedPayloadBytes":habitat.peak_bytes,
        "memoryBytes":{"static":blocks[0],"staticPeak":blocks[1],"renderTotal":blocks[2],"textures":blocks[3],"buffers":blocks[4]},
        "checkpoints":checkpoints,"failures":failures,"columns":columns,"rows":samples}
    var file:=FileAccess.open(out.path_join(id+"-measure.json"),FileAccess.WRITE)
    file.store_string(JSON.stringify(result,"",false,true))
    file.close()
    print("GROVE_MEASURE ",id," ",metres," metres, frames ",samples.size(),", usec ",stats.frameUs,", stream ",counts,", fail ",failures)
    get_tree().quit(0 if failures.is_empty() else 1)
