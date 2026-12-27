extends RefCounted
## A lane-assisted hover controller for the design test. The developer's
## vehicle is authoritative. Both a player and the lap test use this motor.
var route: Dictionary
var car: Dictionary
var station := 0.
var start := 0.
var distance_m := 0.
var speed := 0.
var side := 0.
var side_speed := 0.
var lean := 0.
var jump := false
var jumps := 0
var contacts := 0
var elapsed := 0.
var airborne := 0.
var fastest := 0.
var previous := ""
var fail := ""
var frame: Dictionary
var trace: Array
var hitbox := PhysicsShapeQueryParameters3D.new()

func _init(course: Dictionary):
    route=course
    car=route.vehicle
    var shape:=BoxShape3D.new()
    shape.size=Vector3(car.width,.96,car.get("length",3.9))
    hitbox.shape=shape
    var first: float=route.drops[0].station if route.drops.size()>0 else 0.
    start=fposmod(first-minf(.24*route.length,286.),route.length)
    restart(true)

func restart(rolling: bool):
    station=start
    distance_m=0.
    frame=sample(station)
    speed=frame.limit if rolling else 0.
    side=0.
    side_speed=0.
    elapsed=0.
    lean=0.
    fail=""
    jump=false
    previous=""
    jumps=0
    contacts=0
    airborne=0.
    fastest=0.
    trace=[]

func sample(s: float) -> Dictionary:
    s=fposmod(s,route.length)
    var rows: Array=route.rows
    var lo:=0
    var hi:=rows.size()-1
    while lo+1<hi:
        var m: int=(lo+hi)>>1
        if rows[m].s<=s: lo=m
        else: hi=m
    var a: Dictionary=rows[lo]
    var b: Dictionary=rows[hi]
    var w:=clampf((s-a.s)/(b.s-a.s),0.,1.)
    var h:=lerpf(a.y,b.y,w)
    var grade:=lerpf(a.grade,b.grade,w)
    var locked:=false
    if a.run=="falls":
        for drop in route.drops:
            if drop.from!=a.id: continue
            var d: float=s-drop.station
            locked=d>=drop.start and d<drop.rest
            var t: float=(d-drop.offset)/drop.speed
            if a.phase=="flight":
                var vy: float=car.gravityMps2*(drop.apexM-drop.offset)/drop.speed
                h=drop.v0+t*(vy-.5*car.gravityMps2*t)
                grade=(vy-car.gravityMps2*t)/drop.speed
            if a.phase=="catch":
                var remaining: float=(drop.rest-d)/drop.speed
                h=drop.landingY+.5*car.recoveryMps2*remaining*remaining
                grade=-car.recoveryMps2*remaining/drop.speed
    var pos:=Vector3(lerpf(a.x,b.x,w),h+car.get("clearance",1.55),lerpf(a.z,b.z,w))
    var axis:=Vector3(lerpf(a.tx,b.tx,w),0.,lerpf(a.tz,b.tz,w)).normalized()
    var cap:=sqrt(lerpf(a.speed*a.speed,b.speed*b.speed,w))
    return {"limit":cap,"phase":a.phase,"id":a.id,"locked":locked,"at":pos,"axis":axis,
        "right":axis.cross(Vector3.UP),"curve":a.curve,"grade":grade}

func advance(dt: float,automatic: bool):
    var steer:=0.
    var throttle:=1.
    if automatic:
        # Exercise the inside and outside of the bend, including on landing.
        steer=.37*sin(distance_m*.048)+.18*sin(distance_m*.083)
    else:
        steer=float(Input.is_physical_key_pressed(KEY_D))-float(Input.is_physical_key_pressed(KEY_A))
        throttle=float(Input.is_physical_key_pressed(KEY_W))-float(Input.is_physical_key_pressed(KEY_S))
    var margin: float=(route.width-car.width)*.5-.55
    var old_speed:=speed
    if frame.locked:
        # Approach rails hand over to the launch assist. Match the launch
        # speed before leaving the deck. There is no acceleration in flight.
        speed=frame.limit
    else:
        var goal: float=frame.limit if throttle>0. else 0.
        var amount: float=car.accelMps2 if throttle>0. else car.brakeMps2 if throttle<0. else .22*car.brakeMps2
        speed=minf(frame.limit,move_toward(speed,goal,dt*amount))
    if not jump:
        var desired: float=steer*margin
        side_speed=move_toward(side_speed,clampf((desired-side)*2.3,-4.7,4.7),dt*car.lateralMps2*.63)
    side=clampf(side+side_speed*dt,-margin,margin)
    if absf(side)>=margin-.0001: side_speed=0.
    var progress:=.5*(speed+old_speed)*dt/maxf(.75,1.-frame.curve*side)
    distance_m+=progress
    station=fposmod(station+progress,route.length)
    fastest=maxf(fastest,speed)
    elapsed+=dt
    frame=sample(station)
    jump=frame.phase=="flight"
    if jump: airborne+=dt
    if previous!=frame.phase:
        if jump: jumps+=1
        trace.append([elapsed,frame.id,frame.phase,station,speed])
        previous=frame.phase
    var bend: float=frame.curve*speed*speed
    lean=lerpf(lean,clampf(-.0078*bend-.018*side_speed,-.24,.24),1.-exp(-dt*5.))

func position_at() -> Vector3:
    return frame.at+frame.right*side

func pose() -> Dictionary:
    var origin:=position_at()
    var look:=sample(station+clampf(speed*.59,8.,24.))
    var aim: Vector3=look.at+look.right*side-origin
    var direction:=atan2(-aim.x,-aim.z)
    var pitch:=atan2(aim.y,Vector2(aim.x,aim.z).length())-.035
    return {"eye":origin+Vector3.UP*.38,"yaw":direction,"pitch":pitch,"bank":lean}

func check(space: PhysicsDirectSpaceState3D,exclude: RID):
    var front: Vector3=(frame.axis+Vector3.UP*frame.grade).normalized()
    hitbox.transform=Transform3D(Basis.looking_at(front),position_at())
    hitbox.exclude=[exclude]
    var collisions:=space.intersect_shape(hitbox,1)
    if collisions.is_empty(): return
    contacts+=1
    if fail.is_empty():
        fail="Contact at %.2f m on %s at %s with %s" % [station,frame.id,position_at(),collisions[0].collider.get_path()]

