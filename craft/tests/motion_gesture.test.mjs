import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {Ball,centreAt} from '../web/lab/motion/ball.js'
import {departure,Soles,releaseStance,transfer} from '../web/lab/motion/blend.js'
import {chapters} from '../web/lab/showcase/chapters.js'

const v=(...x)=>new T.Vector3(...x)
const close=(a,b,tol=1e-8)=>assert.ok(a.distanceTo(b)<tol,a.toArray()+' vs '+b.toArray())
const track={radius:.1,centre:[[0,.1,.4],[0,.3,.4],[0,.5,.4]],grip:[[0,1],[0,1],[1,1]],colour:0xb32118}
test('returning to idle keeps a planted toe in place while the heel comes down',()=>{
  const bones=[],bone=(name,x,y,z)=>{
    const b=new T.Bone()
    b.name=name;b.position.set(x,y,z);bones.push(b)
    return b
  }
  const hips=bone('Hips',.03,.96,-.04)
  for(const [s,k] of [['Left',1],['Right',-1]]){
    bone(s+'UpLeg',.09*k,0,0)
    bone(s+'Leg',0,-.43,0)
    bone(s+'Foot',0,-.4,0).rotation.set(.42,k*.35,0,'YXZ')
    bone(s+'ToeBase',.016*k,-.05,.14)
  }
  const soles=new Soles(T,{bones},{low:(_,y)=>y})
  const support=soles.note()
  assert.equal(support.hips,hips.position.x)
  soles.legs.forEach((L,i)=>{
    const {x,z,yaw}=support.feet[i],at=soles.ball(L,L.q,v()).add(L.x)
    const resting=L.toe.position.clone().applyAxisAngle(v(0,1,0),yaw*Math.PI/180)
    close(v(x+resting.x,0,z+resting.z),v(at.x,0,at.z))
    assert.ok(Math.abs(z-L.x.z)>.01)
  })
})
test('a braking step keeps support until the belt has stopped',()=>{
  const moving={pace:true},gesture={ground:[0,0]}
  for(const left of [.4,.22,1/60,0])assert.equal(releaseStance(moving,left),false)
  assert.equal(releaseStance(gesture,.46),false)
  assert.equal(releaseStance(gesture,.3),true)
})
test('a take must finish its last landing before passing on a stance',()=>{
  const contacts=[{part:'LeftBall',start:1.75,end:2.01},{part:'RightHeel',start:0,end:2.01}]
  const act={contacts,fps:60,samples:121}
  assert.equal(releaseStance(act,.3),false)
  assert.equal(releaseStance(act,.25),false)
  assert.equal(releaseStance(act,.20),true)
  contacts[1].end=1.89
  assert.equal(releaseStance(act,.18),false)
  assert.equal(releaseStance(act,0),false)
})
test('a settling step changes support continuously and releases it on landing',()=>{
  for(const T of [.34,.52,.65]){
    assert.equal(transfer(-.25,T),0)
    assert.equal(transfer(0,T),1)
    assert.equal(transfer(T/2,T),1)
    assert.equal(transfer(T,T),0)
    assert.equal(transfer(T+.1,T),0)
    for(const t of [-.16,0,T-.16,T]){
      const derivative=(transfer(t+1e-5,T)-transfer(t-1e-5,T))/2e-5
      assert.ok(Math.abs(derivative)<1e-5)
    }
  }
})
function setup(){
  const scene=new T.Scene(),hips=new T.Bone()
  hips.name='Hips'
  hips.position.set(.03,1,0)
  scene.add(hips)
  const hands=['Left','Right'].map((side,i)=>{
    const bone=new T.Bone()
    bone.name=side+'Hand'
    bone.position.set(i?-.25:.25,-.2,.3)
    hips.add(bone)
    return bone
  })
  const solver={sides:hands.map(hand=>({hand})),offsets:[],carry(h){this.offsets.push([h.hand,h.off.clone()])}}
  const centre=hips.position.clone(),q=new T.Quaternion()
  const sampler={hips:(t,p)=>p.copy(centre),bone:(name,t,out)=>out.copy(q)}
  const clip={row:{fps:60,ball:track},action:{time:1/60},sampler}
  const ball=new Ball(T,scene,{bones:[hips,...hands]})
  return {scene,hips,hands,solver,clip,ball}
}
test('interpolate fractional samples and hold the last frame',()=>{
  close(centreAt(track,-1,v()),v(0,.1,.4))
  close(centreAt(track,.5,v()),v(0,.2,.4))
  close(centreAt(track,99,v()),v(0,.5,.4))
})
test('translation and rotation from breathing carry the ball without changing the filmed grip',()=>{
  const {scene,hips,ball,clip,solver}=setup()
  const rest=hips.position.clone()
  hips.rotation.z=.1;hips.position.y+=.008
  ball.step(.5,clip)
  ball.carry(solver)
  close(ball.mesh.position,v(0,.3,.4).sub(rest).applyQuaternion(hips.quaternion).add(hips.position))
  assert.equal(solver.offsets.length,0)
  assert.equal(ball.mesh.material.color.getHex(),track.colour)
  assert.equal(ball.mesh.scale.x,track.radius)
  ball.step(.1,null);assert.ok(ball.mesh.material.opacity>0&&ball.mesh.material.opacity<1)
  ball.step(.3,null);assert.equal(ball.mesh.visible,false)
  ball.end();assert.deepEqual(scene.children,[hips])
})
test('respect measured hand clearance before and after the fully held grip',()=>{
  for(const [clearance,dy] of [[.0000,.010],[.001,.009],[.025,.0025],[null,.0025]]){
    const {hips,ball,clip,solver}=setup()
    clip.row.ball={...track,grip:[[0,.25],[0,.5],[1,1]]}
    if(clearance!==null)clip.row.ball.clearance=[[.3,clearance],[.3,0],[.2,0]]
    hips.position.y-=.01;clip.action.time=0
    ball.step(.5,clip);ball.carry(solver)
    close(ball.mesh.position,v(0,.1,.4))
    assert.equal(solver.offsets.length,1)
    close(solver.offsets[0][1],v(0,dy,0))
    ball.end()
  }
})
test('the floor takes its weight until the lift',()=>{
  const {hips,ball,clip,solver,hands}=setup()
  hips.position.y-=.01;clip.action.time=0
  ball.step(.5,clip);ball.carry(solver)
  close(ball.mesh.position,v(0,.1,.4))
  assert.equal(solver.offsets.length,1)
  assert.equal(solver.offsets[0][0],hands[1])
  close(solver.offsets[0][1],v(0,.01,0))
})
test('opposite shoulder shifts are shared without moving the ball off centre',()=>{
  const {ball,clip,solver,hands}=setup()
  clip.action.time=2/60
  hands[0].rotation.z=.01;hands[1].rotation.z=-.01
  ball.step(.5,clip);ball.carry(solver)
  assert.equal(solver.offsets.length,2)
  close(solver.offsets[0][1].clone().add(solver.offsets[1][1]),v())
})
test('a change of motion keeps both components of incoming velocity and lets go at the end',()=>{
  const span=.6
  const p=t=>{
    const {seconds,weight}=departure(t,span)
    return v(0,1+t,0).lerp(v(seconds,0,0),weight)
  }
  const h=1e-5
  close(p(0),v())
  close(p(h).sub(p(0)).divideScalar(h),v(1,0,0),1e-6)
  close(p(span),v(0,1+span,0))
  close(p(span).sub(p(span-h)).divideScalar(h),v(0,1,0),1e-6)
})
test('movement lists only clips available on the current actor',()=>{
  const p={stage:{clips:['Walk','Idle']},move(id){this.stage.clip=id}}
  const move=chapters(p).find(c=>c.id==='move')
  assert.deepEqual(move.options(p).map(o=>o.id).sort(),['Idle','Walk'])
  p.stage.clips.push('Turn','PickUp','Wave')
  const options=move.options(p)
  for(const id of ['Wave','Turn','PickUp']){
    const option=options.find(o=>o.id===id)
    assert.ok(option)
    option.go(p)
    assert.equal(p.stage.clip,id)
    assert.ok(option.on(p))
  }
  const rest=options.find(o=>o.id==='Idle')
  p.stage.motion={clip:'PickUp'}
  rest.go(p);assert.ok(rest.say(p).includes('ball'))
  p.stage.motion.clip='Idle';assert.equal(rest.say(p),'')
})
