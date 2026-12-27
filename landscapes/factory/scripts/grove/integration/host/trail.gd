# Cross the camp and all bends in both directions. Use the same dimensions,
# gravity, collision and page streaming as the receiving game's walking host.
extends SceneTree

var habitat
var actor := CharacterBody3D.new()
var failures := []

func _initialize():
    call_deferred("_test")

func _test():
    var args=OS.get_cmdline_user_args()
    var layout=JSON.parse_string(FileAccess.get_file_as_string(args[0]))
    var packed=load("res://grove/"+layout.id+"/habitat.tscn")
    habitat=packed.instantiate()
    habitat.follow_camera=false
    root.add_child(habitat)
    var player: Dictionary=habitat.site.game.player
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

    var spur: Array=layout.paths.filter(func(p): return p.id=="camp-spur")[0].points
    var path: Array=layout.paths.filter(func(p): return p.id!="camp-spur")[0].points
    var pad: Dictionary=layout.features.filter(func(f): return f.id=="camp")[0]
    var center:=Vector2(pad.center[0],pad.center[1])
    var course: Array[Vector2]=[]
    for p in path:
        course.append(Vector2(p[0],p[1]))
        if p==spur[0]:
            for i in range(1,spur.size()): course.append(Vector2(spur[i][0],spur[i][1]))
            for i in range(spur.size()-2,-1,-1): course.append(Vector2(spur[i][0],spur[i][1]))

    var start:=course[0]
    actor.position=Vector3(start.x,habitat.standing_height(start.x,start.y)+.007,start.y)
    habitat.travel(actor.position,true)
    var ticks:=0
    var grounded:=0
    var distance:=0.
    var journeys:=0
    var visits: Array=[]
    var dt:=1./Engine.physics_ticks_per_second
    for direction in [1,-1]:
        var leg:=1
        for n in 7000:
            await physics_frame
            var from:=Vector2(actor.position.x,actor.position.z)
            if from.distance_to(course[leg])<.05:
                if course[leg]==center: visits.append(_survey(center,pad,from))
                leg+=1
                if leg==course.size(): break
            var offset:=course[leg]-from
            var drift:=offset.normalized()*minf(player.walkMps,offset.length()/dt)
            if n<12: drift=Vector2.ZERO
            var want:=from+drift*dt
            var dry: bool=not habitat.site.world.river.get("enabled",true)
            if not dry and habitat.standing_height(want.x,want.y)+want.y*habitat.water_level-habitat.datum<0:
                failures.append(["wet",leg,want])
                break
            actor.velocity=Vector3(drift.x,-.55 if actor.is_on_floor() else maxf(-18.,actor.velocity.y-13.*dt),drift.y)
            habitat.move_across_decks(actor,dt)
            habitat.travel(actor.position)
            distance+=from.distance_to(Vector2(actor.position.x,actor.position.z))
            if n>=12:
                ticks+=1
                if actor.is_on_floor(): grounded+=1
        if leg!=course.size():
            failures.append(["stalled",direction,leg,actor.position])
            break
        journeys+=1
        course.reverse()
    if grounded<ticks*.99: failures.append(["footing",grounded,ticks])
    if visits.size()!=2: failures.append(["camp",visits.size()])
    var report={"world":layout.id,"journeys":journeys,"camp":visits,"metres":distance,
        "grounded":grounded,"ticks":ticks,"peakPages":habitat.peak,"exited":habitat.evictions,"failures":failures}
    print("GROVE TRAIL ",JSON.stringify(report))
    quit(0 if failures.is_empty() else 1)

func _survey(center: Vector2,pad: Dictionary,here: Vector2):
    # Compare physical contact to the rendered surface, then measure how
    # closely both meet the level at the middle of the rotated footprint.
    var space: PhysicsDirectSpaceState3D=habitat.get_world_3d().direct_space_state
    var level: float=habitat.standing_height(center.x,center.y)
    var hits:=0
    var max_error:=0.
    var max_rise:=0.
    for i in range(-4,5):
        for j in range(-4,5):
            var local:=Vector2(i*pad.size[0],j*pad.size[1])/8.
            var p:=center+local.rotated(deg_to_rad(pad.yaw))
            var y: float=habitat.standing_height(p.x,p.y)
            var q:=Vector3(p.x,y,p.y)
            var ray=PhysicsRayQueryParameters3D.create(q+Vector3.UP*.3,q-Vector3.UP*.3)
            ray.exclude=[actor.get_rid()]
            var hit=space.intersect_ray(ray)
            if hit.is_empty():
                failures.append(["missing pad",i,j])
                continue
            hits+=1
            max_error=maxf(max_error,absf(hit.position.y-y))
            max_rise=maxf(max_rise,absf(hit.position.y-level))
    if max_error>.001: failures.append(["contact",max_error])
    if max_rise>.001: failures.append(["pad rise",max_rise])
    return {"rays":hits,"contactError":max_error,"rise":max_rise,"offset":here.distance_to(center)}
