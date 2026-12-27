# Read the actual engine mesh bounds, transforms and collision shapes after
# travelling to each part of the layout-study fixture. Keep this independent
# from the planner so that a mistake in the export cannot validate itself.
extends SceneTree

var habitat
var space: PhysicsDirectSpaceState3D
var failures := []

func _initialize():
    call_deferred("_test")

func _test():
    var world_id=OS.get_cmdline_user_args()[0]
    var packed=load("res://grove/"+world_id+"/habitat.tscn")
    habitat=packed.instantiate()
    habitat.follow_camera=false
    root.add_child(habitat)
    space=habitat.get_world_3d().direct_space_state
    var report={"world":world_id}
    var physical=ProjectSettings.get_setting("rendering/lights_and_shadows/use_physical_light_units",false)
    var lights=[]
    for child in habitat.get_children():
        if child is OmniLight3D:
            var p=child.global_position
            var c=child.light_color.srgb_to_linear()
            var measured={"position":[p.x,p.y,p.z],"range":child.omni_range,
                "energy":child.light_energy,"color":[c.r,c.g,c.b],"attenuation":child.omni_attenuation}
            if physical: measured.lumens=child.light_intensity_lumens
            lights.append(measured)
    if not lights.is_empty(): report.lights=lights
    if "lamps" in OS.get_cmdline_user_args():
        report.physical=physical
        print("GROVE FOOTING ",JSON.stringify(report))
        quit()
        return
    report.door=await _door()
    report.rails=await _rails()
    report.panels=await _panels()
    if habitat.has_node("crossing"): report.walkway=await _walkway()
    report.failures=failures
    print("GROVE FOOTING ",JSON.stringify(report))
    quit(0 if failures.is_empty() else 1)

func _travel(to: Vector3):
    habitat.travel(to+Vector3.UP*1.65,true)
    await physics_frame
    await physics_frame

func _cast(a: Vector3,b: Vector3) -> Dictionary:
    return space.intersect_ray(PhysicsRayQueryParameters3D.create(a,b))

func _door():
    var prop: MeshInstance3D=habitat.get_node("refuge")
    if prop.mesh.get_surface_count()!=12:
        failures.append("material slots")
    var t=prop.global_transform
    var centre: Vector3=t.origin
    await _travel(centre)
    var hits=0
    var misses=0
    for u in [-1.4,-.92,-.6,0.,.6,.92,1.4]:
        for y in [.16,1.08,1.65]:
            var a: Vector3=t*Vector3(u,y,-4.)
            var b: Vector3=t*Vector3(u,y,0.)
            var hit=_cast(a,b)
            var clear=absf(u)<.8
            if (hit.is_empty())!=clear:
                failures.append([u,y])
            if hit.is_empty():
                misses+=1
            else:
                hits+=1
    var measured=habitat.height_at(centre.x,centre.z)
    if absf(measured-centre.y-.01)>.001: failures.append("height")
    return {"hits":hits,"clear":misses}

func _rails():
    var hits=0
    var seats=0
    var misses=0
    var joins=0
    var worst=0.
    for line in ["high-rail","river-rail"]:
        var posts=[]
        while habitat.has_node(line+"--post-"+str(posts.size())):
            posts.append(habitat.get_node(line+"--post-"+str(posts.size())).global_position)
        var span=0
        for i in range(1,posts.size()):
            var a: Vector3=posts[i-1]
            var b: Vector3=posts[i]
            var midpoint=(a+b)*.5
            await _travel(midpoint)
            var ga=habitat.height_at(a.x,a.z)
            var gb=habitat.height_at(b.x,b.z)
            if ga-a.y<.009 or gb-b.y<.009: failures.append(["base",line,i])
            seats+=2
            a.y=ga
            b.y=gb
            var n=Vector3.UP.cross(b-a).normalized()
            var d=Vector2(a.x-b.x,a.z-b.z).length()
            # This study spaces posts at most 2.35 m apart. The narrowest
            # gate measures 2.3 m clear plus the two 16 cm end radii.
            var gap=d>2.42
            for y in [.18,1.08,1.62]:
                var v=(a+b)*.5+Vector3.UP*y
                var hit=_cast(v-n*.72,v+n*.72)
                if hit.is_empty()!=gap:
                    failures.append([line,i,y,gap])
                if hit.is_empty(): misses+=1
                else: hits+=1
            if gap: continue
            for tier in [0,1]:
                var prop=habitat.get_node(line+"--rail-"+str(span)+"-"+str(tier))
                var t=prop.global_transform
                var box=prop.mesh.get_aabb()
                var middle=box.get_center()
                var h=[.53,1.005][tier]
                var ea=(t*Vector3(box.position.x,middle.y,middle.z)).distance_to(a+Vector3.UP*h)
                var eb=(t*Vector3(box.end.x,middle.y,middle.z)).distance_to(b+Vector3.UP*h)
                worst=maxf(worst,maxf(ea,eb))
                if maxf(ea,eb)>.001: failures.append(["joint",line,i,tier])
                joins+=2
            span+=1
    return {"hits":hits,"clear":misses,"joins":joins,"bases":seats,"maxError":worst}

func _panels():
    var hits=0
    var seats=0
    var joins=0
    var worst=0.
    var span=0
    while habitat.has_node("buttress--panel-"+str(span)):
        var section=habitat.get_node("buttress--panel-"+str(span))
        var area=section.mesh.get_aabb()
        var t=section.global_transform
        var mid=t*area.get_center()
        await _travel(mid)
        var top=(t*area.end).y
        for i in [0,1]:
            var pier=habitat.get_node("buttress--post-"+str(span+i))
            var p=pier.global_position
            var end=t*Vector3(area.end.x if i else area.position.x,area.end.y,area.get_center().z)
            var error=Vector2(p.x-end.x,p.z-end.z).length()
            worst=maxf(worst,error)
            var cap=(pier.global_transform*pier.mesh.get_aabb().end).y
            if error>.001 or cap<top+.079: failures.append(["pier",span,i,error,cap,top])
            joins+=1
        for u in range(1,8):
            var x=lerpf(area.position.x,area.end.x,float(u)/8.)
            for v in [area.position.z,area.get_center().z,area.end.z]:
                var q=t*Vector3(x,area.position.y,v)
                if habitat.height_at(q.x,q.z)-q.y<.009: failures.append(["base",span,u,v])
                seats+=1
        var n=t.basis.z.normalized()
        # Leave room for the study's 405 mm radius pier on short returns.
        var inset=clampf(.43/(t.basis.x.length()*area.size.x),.31,.48)
        for u in [inset,.5,1.-inset]:
            var src=t*Vector3(lerpf(area.position.x,area.end.x,u),area.end.y-.15,area.get_center().z)
            for signum in [-1,1]:
                var hit=_cast(src+n*.58*signum,src)
                if hit.is_empty():
                    failures.append(["gap",span,u])
                    continue
                var collider=hit.collider
                var shape=collider.shape_owner_get_owner(collider.shape_find_owner(hit.shape))
                var name=shape.get_meta("placement","ground")
                if name=="panel/buttress/"+str(span):hits+=1
                else: failures.append(["wrong",span,u,name])
        span+=1
    return {"hits":hits,"joins":joins,"bases":seats,"maxError":worst}

func _walkway():
    var def: Dictionary
    for f in habitat.site.world.features:
        if f.id=="crossing": def=f
    var points: Array
    for p in habitat.site.world.paths:
        if p.id==def.path: points=p.points
    var hits:=0
    var boards:=0
    var worst:=0.
    # Derive the stations from the game's original control points. A
    # vertical ray has to find the corresponding physical tread by ID.
    for i in range(1,points.size()):
        var a:=Vector2(points[i-1][0],points[i-1][1])
        var b:=Vector2(points[i][0],points[i][1])
        var count:=ceili(a.distance_to(b)/float(def.tread))
        var axis:=(b-a).normalized()
        var mid:=(a+b)*.5
        await _travel(Vector3(mid.x,1.,mid.y))
        for j in count:
            var y:=lerpf(def.levels[i-1],def.levels[i],float(j)/maxi(1,count-1))
            for side in [-.25,0.,.25]:
                var q:=a.lerp(b,(j+.5)/count)+Vector2(-axis.y,axis.x)*float(side)
                var pos:=Vector3(q.x,y,q.y)
                var ray=_cast(pos+Vector3.UP*.38,pos-Vector3.UP*.2)
                if ray.is_empty():
                    failures.append(["missing tread",boards])
                    continue
                var shape=ray.collider.shape_owner_get_owner(ray.collider.shape_find_owner(ray.shape))
                var error:=absf(ray.position.y-y)
                worst=maxf(worst,error)
                if shape.get_meta("tread",-1)!=boards or error>.001 or absf(habitat.standing_height(q.x,q.y)-y)>.001:
                    failures.append(["wrong tread",boards,side,error])
                hits+=1
            boards+=1
    # Use the same capsule and physical contacts as the sample host. A
    # ray can pass while a character gets stuck on the side of a riser.
    var player: Dictionary=habitat.site.game.player
    var actor:=CharacterBody3D.new()
    var collision:=CollisionShape3D.new()
    var capsule:=CapsuleShape3D.new()
    capsule.radius=player.radius
    capsule.height=player.eyeHeight+.12
    collision.position.y=capsule.height*.5
    collision.shape=capsule
    actor.add_child(collision)
    actor.floor_snap_length=player.stepHeight+.06
    actor.floor_max_angle=deg_to_rad(49.)
    root.add_child(actor)
    var course: Array[Vector2]=[]
    for p in points: course.append(Vector2(p[0],p[1]))
    course.push_front(course[0]+Vector2.LEFT*.9)
    course.push_back(course[-1]+Vector2.RIGHT*.9)
    await _travel(Vector3(course[0].x,1.,course[0].y))
    actor.position=Vector3(course[0].x,habitat.standing_height(course[0].x,course[0].y)+.007,course[0].y)
    var ticks:=0
    var grounded:=0
    var journeys:=0
    var dt:=1./Engine.physics_ticks_per_second
    for direction in [1,-1]:
        var leg:=1
        for n in 600:
            await physics_frame
            var offset:=course[leg]-Vector2(actor.position.x,actor.position.z)
            if offset.length()<.05:
                leg+=1
                if leg==course.size(): break
                offset=course[leg]-Vector2(actor.position.x,actor.position.z)
            var drift:=Vector3(offset.x,0.,offset.y).normalized()*float(player.walkMps)
            if n<12: drift=Vector3.ZERO
            var target:=actor.position+drift*dt
            if habitat.standing_height(target.x,target.z)+target.z*habitat.water_level-habitat.datum< -player.wadingDepth:
                failures.append(["wet",leg,target])
                break
            actor.velocity=Vector3(drift.x,-.55 if actor.is_on_floor() else actor.velocity.y-13.*dt,drift.z)
            habitat.move_across_decks(actor,dt)
            if n>=12:
                ticks+=1
                if actor.is_on_floor(): grounded+=1
        if leg!=course.size():
            failures.append(["stalled",direction,leg,actor.position])
            break
        journeys+=1
        course.reverse()
    actor.queue_free()
    if grounded<ticks*.99: failures.append(["footing",grounded,ticks])
    return {"boards":boards,"hits":hits,"journeys":journeys,"maxError":worst,"grounded":grounded,"ticks":ticks}
