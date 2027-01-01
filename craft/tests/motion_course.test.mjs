import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {standingFrame} from '../web/lab/presence/stance.js'
import {Sampler} from '../web/lab/motion/blend.js'
import {openingStep,remainingFoot,replants,placeTake,seatOnFloor} from '../web/lab/motion/course.js'
import {board} from '../web/lab/softbody/play.js'

const V=(...xyz)=>new T.Vector3(...xyz)
const Q=()=>new T.Quaternion()
const near=(a,b)=>assert.ok(a.distanceTo(b)<1e-6,a.toArray()+' vs '+b.toArray())
const points=(x,z)=>standingFrame(T,[{x:x+.01,z:z+.12,yaw:-74},{x:x-.01,z:z-.12,yaw:-98}])
const contact=(part,start,end)=>({part,start,end})
test('only independent changes of support transfer the floor between actions',()=>{
  const row={fps:10,samples:21,contacts:[contact('LeftHeel',0,.6),contact('LeftBall',1.1,2),contact('RightBall',0,1.3),contact('RightHeel',1.8,2)]}
  assert.equal(replants(row),true)
  for(const extra of [{contacts:[]},{loop:true},{ball:{}},{pace:true},{seat:{}},{hidden:true},{speed:1}])
    assert.equal(replants({...row,...extra}),false)
  for(const contacts of [
    [contact('LeftHeel',0,.7),contact('RightHeel',0,.7),contact('LeftBall',1.2,2),contact('RightBall',1.2,2)],
    [contact('LeftHeel',0,.7),contact('LeftBall',.4,2),contact('RightBall',.5,2)],
    [contact('LeftHeel',0,.7),contact('RightBall',.7,2)],
  ])assert.equal(replants({...row,contacts}),false)
})

function sample(){
  const row={fps:1,bones:['Toe','Hips'],loop:true,pace:true,samples:2,ground:[0,-2],ball:{centre:[[.2,.3,.4],[.3,.5,.5]]}}
  const buf=new ArrayBuffer(72),raw=new Int16Array(buf,0,16)
  raw.set([0,0,0,32767,0,0,0,32767,0,0,0,32767,0,-23170,0,-23170])
  const p=new Float32Array(buf,32,6)
  p.set([0,.95,-.1,.1,.97,.2])
  new Float32Array(buf,56,4).set([0,-1,.4,-2])
  const s=new Sampler(row,buf)
  const t=[0,1,2],clip=new T.AnimationClip('clip',2,[
    new T.VectorKeyframeTrack('Hips.position',t,[...p,...p.slice(0,3)]),
    new T.QuaternionKeyframeTrack('Hips.quaternion',t,[0,0,0,1,0,Math.SQRT1_2,0,Math.SQRT1_2,0,0,0,1])
  ])
  return {row,sampler:s,clip}
}

test('mixer, direct sampler, belt and sphere use the same floor even on replay',()=>{
  const take=sample(),s=take.sampler,source=sample(),other=source.sampler
  const rotation=source.clip.tracks[1].createInterpolant()
  const root=new T.Bone()
  root.name='Hips'
  const mixer=new T.AnimationMixer(root),action=mixer.clipAction(take.clip)
  const a=points(.5,-.35),b=points(-.7,.1)
  b.spin.setFromAxisAngle(V(0,1,0),2.7)
  const first=take.row
  for(const floor of [a,b,a,null,a]){
    placeTake(T,take,floor)
    const rotate=v=>floor?v.applyQuaternion(floor.spin):v
    const point=v=>floor?rotate(v).add(floor.origin):v
    action.reset().play()
    for(const t of [0,.25,.5,.75,1,1.5,1.99999]){
      mixer.setTime(t)
      const want=point(other.hips(t,V()))
      near(s.hips(t,V()),want)
      near(root.position,want)
      const f=rotate(V(0,0,1).applyQuaternion(other.bone('Hips',t,Q())))
      near(V(0,0,1).applyQuaternion(s.bone('Hips',t,Q())),f)
      // The direct sampler uses normalized lerp, the mixer uses slerp.
      near(V(0,0,1).applyQuaternion(root.quaternion),rotate(V(0,0,1).applyQuaternion(Q().fromArray(rotation.evaluate(t)))))
      const [x,z]=s.drift(t,[]),[u,v]=other.drift(t,[])
      near(V(x,0,z),rotate(V(u,0,v)))
    }
    const [x,z]=take.row.ground
    near(V(x,0,z),rotate(V(0,0,-2)))
    near(V(...take.row.ball.centre[0]),point(V(.2,.3,.4)))
    assert.equal(s.bone('Toe',0,Q()).w,1)
  }
  assert.deepEqual(first.ball.centre[0],[.2,.3,.4])
})

test('the stool top and physical board follow the new plane',()=>{
  const seat={x:.06,front:-.1,wide:.38,deep:.3,high:.48}
  const frame=points(-.1,.06)
  const placed=seatOnFloor(seat,frame),values=board(placed)
  near(V(...values.slice(0,3)),V(.06,.48-.018,-.25).applyQuaternion(frame.spin).add(frame.origin))
  near(V(0,0,1).applyQuaternion(Q().fromArray(values,8)),V(0,0,1).applyQuaternion(frame.spin))
  assert.equal(seatOnFloor(seat,null),seat)
  assert.equal(seatOnFloor(null,frame),null)
})


test('a take cut on the first step holds the footprint until its motion clock starts',()=>{
  const moving={fps:60,samples:120,contacts:[
    contact('RightHeel',0,.55),contact('LeftHeel',.22,.93),
    contact('RightBall',.84,2),contact('LeftHeel',1.25,2)
  ]}
  const hold=openingStep(moving,0)
  assert.deepEqual(hold,[.22,0])
  assert.equal(openingStep(moving,.41),null)
  assert.equal(openingStep({...moving,loop:true},0),null)
  assert.equal(openingStep({...moving,contacts:[contact('LeftBall',0,.25),...moving.contacts]},0),null)
  const late={...moving,contacts:[...moving.contacts.slice(1)]}
  assert.equal(openingStep(late,0),null)
  assert.equal(remainingFoot(0,.22),1)
  assert.ok(Math.abs(remainingFoot(.11,.22)-.5)<1e-8)
  assert.equal(remainingFoot(.22,.22),0)
  assert.equal(remainingFoot(.223,.22),0)
})

