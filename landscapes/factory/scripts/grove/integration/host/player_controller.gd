extends Node3D
# A tiny pre-existing game with an optional world slot, a director's marker
# and a character of its own. Loading content must not change its identity.
@onready var player: CharacterBody3D=$Ranger
@onready var camera: Camera3D=$Ranger/OwnCamera
@export var world_slot="res://grove/river-bend/habitat.tscn"
const RADIUS=.27
const WALK=1.65
const RUN=4.7
const STEP=.23
const WADE=.36
var level
var ticks:=0
var contacts:=0
var initial:Vector3
var probe:=OS.get_cmdline_user_args().has("--verify-host")
var anchor:=Vector2(23.,18.)

func _ready():
    if not ResourceLoader.exists(world_slot):
        print("EMPTY_SLOT ",get_tree().current_scene.name," ",$SurveyPin.position)
        if probe: get_tree().quit()
        return
    level=load(world_slot).instantiate()
    level.follow_camera=false
    add_child(level)
    var capsule:=CapsuleShape3D.new()
    capsule.radius=RADIUS
    capsule.height=camera.position.y+.12
    var collision:=CollisionShape3D.new()
    collision.shape=capsule
    collision.position.y=capsule.height*.5
    player.floor_snap_length=STEP+.06
    player.add_child(collision)
    level.travel(Vector3(anchor.x,0.,anchor.y),true)
    initial=Vector3(anchor.x,level.height_at(anchor.x,anchor.y)+.015,anchor.y)
    player.position=initial
    camera.rotation_degrees=Vector3(-11.,-36.,0.)

func _physics_process(dt):
    if not level: return
    var drift=Input.get_vector("ui_left","ui_right","ui_up","ui_down")
    if probe: drift=Vector2(0.,-.92)
    var speed=RUN if Input.is_key_pressed(KEY_SHIFT) else WALK
    var v=Vector3(drift.x,0.,drift.y)*speed
    player.velocity.x=v.x
    player.velocity.z=v.z
    player.velocity.y=-.55 if player.is_on_floor() else player.velocity.y-13.*dt
    player.move_and_slide()
    ticks+=1
    if player.is_on_floor(): contacts+=1
    level.travel(player.position)
    level.set_visitor(camera.global_position,camera.position.y,RADIUS)
    if probe and ticks==120:
        var data={"scene":get_tree().current_scene.name,"controller":player.name,"camera":get_viewport().get_camera_3d().name,
            "marker":[$SurveyPin.position.x,$SurveyPin.position.y,$SurveyPin.position.z],
            "descriptor":level.site.descriptor,"contacts":contacts,"ticks":ticks,"metres":player.position.distance_to(initial),
            "pages":level.resident.size(),"collisionPages":level.chunks.size(),"height":camera.position.y}
        var ok=data.metres>1.5 and data.contacts>110 and data.pages>0 and data.pages<=25 and data.camera=="OwnCamera" and absf(level.site.game.player.radius-RADIUS)<.001
        print("HOST_PROOF ",JSON.stringify(data))
        get_tree().quit(0 if ok else 1)
