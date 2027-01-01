import {fingerClearance} from './fingers.js'
import {inReach} from './gaze.js'
// Puts it all together into one pose: hips and legs, spine, arms and hands, head and eyes, breath; and lays it over whatever a clip does.

import {Arms} from './arms.js'
import {swell} from './breath.js'
import {marks} from './marks.js'
import {Rig,SIDES,clamp} from './rig.js'
import {Skull} from './skull.js'
import {Stance,centre} from './stance.js'

const RAD=Math.PI/180,SPINE=['Hips','Spine','Spine1','Spine2'],SHARE=[0,.36,.70,1] // of the way from pelvis to chest
const LIMB={Arm:'Shoulder',ForeArm:'Arm',Hand:'ForeArm',Leg:'UpLeg',Foot:'Leg',ToeBase:'Foot'}
const parentOf=n=>({Spine:'Hips',Spine1:'Spine',Spine2:'Spine1',Neck:'Spine2',Head:'Neck'})[n]??(/Shoulder$/.test(n)?'Spine2':/UpLeg$/.test(n)?'Hips':(m=>m&&m[1]+LIMB[m[2]])(n.match(/^(Left|Right)(Arm|ForeArm|Hand|Leg|Foot|ToeBase)$/)))
const LIMBS=SIDES.flatMap(S=>['Shoulder','Arm','ForeArm','Hand','UpLeg','Leg','Foot','ToeBase'].map(n=>S+n))
const FINGER=/Hand(Thumb|Index|Middle|Ring|Pinky)[123]$/

export class Body{
  constructor(T,{bones,pivots,surface},random,habit,{feet=.08,room=.3}={}){
    const rig=this.rig=new Rig(T,bones,pivots),names=this.names=bones.map(b=>b.name),V=()=>new T.Vector3(),Q=()=>new T.Quaternion()
    this.T=T;this.bones=rig.bones;this.surface=surface
    this.marks=marks(rig,surface,names)
    this.separate=fingerClearance(rig,surface)
    this.skull=new Skull(T)
    this.stance=new Stance(rig,random,{feet,habit});this.arms=new Arms(rig,random,{marks:this.marks,habit,room})
    this.w=Object.fromEntries(['Hips','Spine','Spine1','Spine2','Neck','Head',...LIMBS].map(n=>[n,{q:Q(),p:V(),at:rig.at[n],up:n==='Hips'?null:parentOf(n)}]))
    this.offset=Object.fromEntries(Object.entries(this.w).filter(([,w])=>w.up).map(([n,w])=>[n,rig.at[n].clone().sub(rig.at[w.up])]))
    this.eye=rig.at.EyeLeft.clone().add(rig.at.EyeRight).multiplyScalar(.5).sub(rig.at.Head)
    this.local=Object.fromEntries([...Object.keys(this.w),...names.filter(n=>FINGER.test(n))].map(n=>[n,Q()]))
    this.applied=Object.fromEntries(names.filter(n=>FINGER.test(n)).map(n=>[n,this.bones[n].quaternion]))
    this.skins=new Map();this.level=0;this.mass=null;this.hips=V()
    this.eyeAt=V().copy(this.eye).add(rig.at.Head);this.headTurn=Q();this.turned=Q();this.eyes=[0,0]
    this.ctx={shoulder:[V(),V()],base:Q(),facing:Q(),drive:[V(),V()],breath:{lift:0},still:0,skin:(v,p,n)=>this.skin(v,p,n),
      rest:p=>p.sub(this.w.Spine1.p).applyQuaternion(this.t.o.copy(this.w.Spine1.q).invert()).add(this.w.Spine1.at), // from the pose back to the resting body
      posed:p=>p.sub(this.w.Spine1.at).applyQuaternion(this.w.Spine1.q).add(this.w.Spine1.p)} // and there again
    this.last=[V(),V()];this.speed=[V(),V()]
    this.t={a:V(),b:V(),c:V(),p:V(),q:Q(),r:Q(),s:Q(),m:Q(),n:Q(),o:Q(),E:new T.Euler(),up:new T.Vector3(0,1,0)}
    this.P=Object.fromEntries(Object.entries(this.w).map(([n,x])=>[n,x.p]))
  }

  // Where a point of trunk or thigh is in the pose being made, breath included.
  skin(v,point,normal){
    let e=this.skins.get(v)
    if(!e){
      const {position:P,normal:N,skinIndex:J,skinWeight:W}=this.surface,{T,marks:M,w}=this,on=[],h=M.height(P[3*v+1]),out=[0,0,0]
      for(let k=0;k<4;k++){const m=W[4*v+k];if(m<.02)continue;let n=this.names[J[4*v+k]].replace(/Twist\d$/,'');if(!w[n])n='Hips';on.push([w[n],m])}
      const sum=on.reduce((s,o)=>s+o[1],0);swell(P[3*v],h,P[3*v+2],M.profile(h),out)
      e={on:on.map(([b,m])=>[b,m/sum]),lead:on.reduce((a,b)=>b[1]>a[1]?b:a)[0],rest:new T.Vector3(P[3*v],P[3*v+1],P[3*v+2]),normal:new T.Vector3(N[3*v],N[3*v+1],N[3*v+2]),swell:new T.Vector3(...out)}
      this.skins.set(v,e)
    }
    const a=(this.k1??=new this.T.Vector3()),r=(this.k2??=new this.T.Vector3()).copy(e.rest).addScaledVector(e.swell,this.level);point.set(0,0,0)
    for(const [b,m] of e.on)point.addScaledVector(a.copy(r).sub(b.at).applyQuaternion(b.q).add(b.p),m)
    if(normal)normal.copy(e.normal).applyQuaternion(e.lead.q)
    return point
  }
  place(n){const w=this.w[n],u=this.w[w.up];w.p.copy(this.offset[n]).applyQuaternion(u.q).add(u.p);return w}

  // o: {still, breath: level, chest: {yaw, pitch, roll}, head: {side, up, roll}, shrug, chin}. dt 0 repeats the same moment.
  pose(dt,o){
    const {stance,arms,w,t,ctx,rig,local}=this,{E,q,r,s}=t,level=this.level=o.breath
    // ---- pelvis, legs, spine
    const S=stance.step(dt,{mass:this.mass,still:o.still,recorded:o.recorded,lock:o.lock,chest:o.chest,breath:level})
    w.Hips.p.copy(S.hips);w.Hips.q.copy(S.turn)
    for(let i=1;i<4;i++)this.place(SPINE[i]).q.copy(S.turn).slerp(S.chest,SHARE[i])
    SIDES.forEach((side,i)=>{
      const L=S.legs[i],R=rig.legs[i].rest
      this.place(side+'UpLeg').q.copy(L.thigh).multiply(R.thigh);this.place(side+'Leg').q.copy(L.shin).multiply(R.shin);this.place(side+'Foot').q.copy(L.foot);this.place(side+'ToeBase').q.copy(L.foot).multiply(L.toe)
    })
    // Place the spine before the shoulders so arm dynamics see the
    // actual motion of the collar, including a recorded head movement.
    const chest=w.Spine2.q,yaw=Q=>2*Math.atan2(Q.y,Q.w)
    const h=o.head
    this.headTurn.setFromEuler(E.set(-h.up*RAD,h.side*RAD,-h.roll*RAD,'YXZ'));E.order='XYZ'
    const held=Math.max(o.recorded?.mix??0,o.lock??0)
    q.identity().slerp(r.setFromAxisAngle(t.up,-yaw(chest)).multiply(chest),.16*(1-held))
    w.Head.q.copy(this.headTurn).multiply(q)
    this.place('Neck').q.copy(chest).slerp(w.Head.q,.42).multiply(q.setFromAxisAngle(rig.X,(1.3*stance.set.slouch.x+(o.chin??0))*RAD))
    this.place('Head')
    this.skull.follow(this,o.skull,o.lock,o.heading,o.recorded?.mix)
    this.eyeAt.copy(this.eye).applyQuaternion(w.Head.q).add(w.Head.p)
    // ---- what the arms hang on
    ctx.facing.setFromAxisAngle(t.up,yaw(S.turn));ctx.base.setFromAxisAngle(t.up,yaw(chest)).slerp(chest,.35)
    ctx.still=o.still;ctx.shifting=Math.abs(stance.w.goal-stance.w.x)>.12;ctx.breath.lift=.95*level+(o.shrug??0)
    SIDES.forEach((side,i)=>{
      const n=i?-1:1,a=arms.arm[i].now,R=o.recorded
      const lift=R?(1-R.mix)*(a?.[7]??0)+R.mix*Math.asin(clamp(R.y/Math.max(1e-4,Math.abs(this.offset[side+'Arm'].x)),-1,1))/RAD:(a?.[7]??0)
      const fore=(a?.[8]??0)*(1-(R?.mix??0))
      this.place(side+'Shoulder').q.copy(chest).multiply(q.setFromEuler(E.set(0,-n*fore*RAD,n*lift*RAD)))
      const at=ctx.shoulder[i].copy(this.place(side+'Arm').p),v=t.a.copy(at).sub(this.last[i])
      this.last[i].copy(at)
      if(dt>0&&this.moving){v.divideScalar(dt);t.b.copy(v).sub(this.speed[i]).multiplyScalar(1-Math.exp(-dt/.05));this.speed[i].add(t.b);ctx.drive[i].lerp(t.b.divideScalar(dt),1-Math.exp(-dt/.04))}
    })
    if(dt>0)this.moving=true
    // ---- arms and hands
    arms.step(dt,ctx)
    SIDES.forEach((side,i)=>{
      const a=arms.arm[i],R=rig.arms[i].rest
      w[side+'Arm'].q.copy(a.turns.upper).multiply(R.upper);this.place(side+'ForeArm').q.copy(a.turns.fore).multiply(R.fore);this.place(side+'Hand').q.copy(a.turns.hand).multiply(R.hand)
      rig.fingers(i,a.now,(n,x)=>{local[n].copy(x)})
      this.separate(i,local)
    })
    // ---- where her weight is, for the next moment
    this.mass=centre(this.P,this.mass??t.c.clone())
    // ---- turns against the bone above
    for(const n in w){const x=w[n];x.up?local[n].copy(s.copy(w[x.up].q).invert()).multiply(x.q):local[n].copy(x.q)}
    this.hips.copy(w.Hips.p).sub(rig.at.Hips)
    return this
  }

  // Takes over from a clip where it is now: feet, hips and arms start from there. The head was hers all the time, as far as the clip and a filmed face let her have it.
  adopt(actor,gaze,support){
    const {T,bones,stance,arms,rig,t}=this,P=n=>bones[n].getWorldPosition(new T.Vector3()),Q=n=>bones[n].getWorldQuaternion(new T.Quaternion()),deg=57.2958
    actor.updateMatrixWorld(true)
    if(support)stance.adopt(support.feet,{x:support.hips,z:support.hipsZ??P('Hips').z})
    else stance.adopt(SIDES.map(S=>{const p=P(S+'Foot'),f=t.a.set(0,0,1).applyQuaternion(Q(S+'Foot'));return {x:p.x,z:p.z,yaw:Math.atan2(f.x,f.z)*deg}}),P('Hips'))
    const chest=Q('Spine2'),yaw=2*Math.atan2(chest.y,chest.w),base=new T.Quaternion().setFromAxisAngle(t.up,yaw).slerp(chest,.35)
    SIDES.forEach((S,i)=>{
      const a=arms.arm[i],A=rig.arms[i],shoulder=P(S+'Arm'),elbow=P(S+'ForeArm'),hand=Q(S+'Hand').multiply(A.rest.hand.clone().invert()),g=a.f.x
      rig.reach(i,shoulder,P(S+'Hand'),hand,elbow.sub(shoulder),base,g,true);g[7]=g[8]=0
      a.f.fresh=false;a.f.was.set(g);a.turn.set(rig.upper(i,g,a.aimed));a.f.v.fill(0);a.f.off.fill(0);a.f.rush.fill(0);a.do='free';a.free.set(g)
    })
    this.mass=null;this.moving=false
    this.pose(0,{still:0,breath:this.level,chest:{yaw:0,pitch:0,roll:0},head:{side:(gaze.heading??0)/RAD+gaze.head[0].x,up:gaze.head[1].x,roll:0}})
    arms.go('hang',this.ctx,{T:1.3})
  }

  // The pose before a transition is remembered by the motion blender.
  // Clear contacts on the final mixture, without feeding a correction
  // back into either recorded take or the procedural targets.
  settleFingers(){
    for(let i=0;i<2;i++)this.separate(i,this.applied)
  }

  overlay(own){
    if(own<=0)return
    const {bones,local}=this
    for(const n in local){
      if(n==='Head'||n==='Neck')continue
      if(own>=1)bones[n].quaternion.copy(local[n])
      else bones[n].quaternion.slerp(local[n],own)
    }
  }

  // own: how much of the body is hers, 0 to 1; the rest is the clip's. head: how far a clip lets her turn her head. Then the eyes, for what is left of the way.
  write(own,head,gaze,o){
    const {bones,local,w,t,rig,offset}=this,{q,r,s,E,p}=t,rest=1-own,neck=bones.Neck.quaternion,skull=bones.Head.quaternion
    this.overlay(own)
    if(own>0)bones.Hips.position.lerp(t.a.copy(rig.at.Hips).add(this.hips),own)
    if(rest>1e-4){
      // Over a clip only the breath, and as much of the head as it allows.
      const v=o.breath*rest
      bones.Spine1.quaternion.multiply(q.setFromAxisAngle(rig.X,-.25*v*RAD));bones.Spine2.quaternion.multiply(q.setFromAxisAngle(rig.X,-.35*v*RAD));neck.multiply(q.setFromAxisAngle(rig.X,.5*v*RAD))
      SIDES.forEach((S,i)=>bones[S+'Shoulder'].quaternion.multiply(q.setFromEuler(E.set(0,0,(i?-1:1)*(.95*v+(o.shrug??0)*rest)*RAD))))
      const chest=r.copy(bones.Hips.quaternion);p.copy(bones.Hips.position)
      for(const n of ['Spine','Spine1','Spine2']){p.add(t.a.copy(offset[n]).applyQuaternion(chest));chest.multiply(bones[n].quaternion)}
      const mid=t.m.copy(chest).multiply(neck),at=t.n.copy(mid).multiply(skull)
      const k=own+rest*head*inReach(at.angleTo(w.Head.q))
      at.slerp(w.Head.q,k)
      // When the stance has fully taken over, the neck must meet the
      // procedural pose as well as the head. Otherwise the skull jumps
      // in space on the frame we stop sampling a recorded clip.
      mid.slerp(t.o.copy(chest).slerp(at,.45).slerp(w.Neck.q,own),k)
      neck.copy(q.copy(chest).invert().multiply(mid));skull.copy(q.copy(mid).invert().multiply(at))
      p.add(t.a.copy(offset.Neck).applyQuaternion(chest)).add(t.a.copy(offset.Head).applyQuaternion(mid))
      this.eyeAt.copy(this.eye).applyQuaternion(at).add(p);this.turned.copy(at)
    }else{neck.copy(local.Neck);skull.copy(local.Head);this.turned.copy(w.Head.q)}
    this.eyes=gaze.eyes(t.a,q.copy(this.turned).invert())
    const film=o.filmEyes
    if(film?.[2]>0){
      const weight=Math.max(0,1-film[2])
      for(let d=0;d<2;d++)this.eyes[d]=this.eyes[d]*weight+film[d]/Math.max(1,film[2])
    }
    for(const S of SIDES)bones['Eye'+S].quaternion.setFromEuler(E.set(-this.eyes[1]*RAD,this.eyes[0]*RAD,0,'YXZ'));E.order='XYZ'
  }
}
