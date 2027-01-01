// What the body still has of its last movement when a new clip begins: for every bone a turn and a swing that die away smoothly on top of the new clip.
import {openingStep,remainingFoot} from './course.js'

// After David Bollo, "Inertialization", GDC 2018: a fifth-degree curve from the old place and speed to nothing, never past it.

// A standing clip can yield as it finishes. In a braking step both soles can
// already be down while the ground is still moving. Let the clip reach its
// last frame before the standing solver records the feet in stage space.
export function releaseStance(row,remaining){
  if(row.pace||remaining>=.45)return false
  if(!row.contacts?.length)return true
  const stop=(row.samples-1)/row.fps
  // Only yield a foot after its last landing. A take can end during
  // a pivot, in which case both feet are acquired from the final pose.
  return ['Left','Right'].every(side=>row.contacts.some(c=>
    c.part.startsWith(side)&&c.end>=stop&&c.start+1/row.fps<=stop-remaining))
}

// A take performed on two stationary feet can start on the footprints
// she already owns. Preserve the stance across the whole gesture.
export function standingGesture(row){
  if(row.pace||row.speed||row.seat||row.ball||!row.contacts?.length)return false
  const stop=(row.samples-1)/row.fps
  return ['Left','Right'].every(side=>['Heel','Ball'].every(patch=>
    row.contacts.some(c=>c.part===side+patch&&c.start===0&&c.end>=stop)))
}

// A clip's numbers as they came from the file.
export class Sampler{
  constructor(row,data){
    const n=row.samples,m=this.m=row.bones.length,q=new Int16Array(data,0,4*n*m)
    this.row=row;this.n=n;this.at=new Map(row.bones.map((b,i)=>[b,i]))
    this.turn=new Float32Array(4*n*m)
    for(let o=0;o<q.length;o+=4){const s=1/Math.hypot(q[o],q[o+1],q[o+2],q[o+3]);for(let k=0;k<4;k++)this.turn[o+k]=q[o+k]*s}
    this.place=new Float32Array(data.slice(8*n*m,8*n*m+12*n))
    this.speeds=row.pace?new Float32Array(data.slice(8*n*m+12*n,8*n*m+20*n)):null // x and z a sample, metres a second of the ground
  }
  // Sample numbers around a time, and how far between them.
  near(t){const {n,row}=this,f=Math.max(0,t*row.fps),i=Math.floor(f);return row.loop?[i%n,(i+1)%n,f-i]:[Math.min(i,n-1),Math.min(i+1,n-1),i>=n-1?0:f-i]}
  bone(name,t,out){ // quaternion of one bone, or null where the clip leaves it alone
    const b=this.at.get(name);if(b==null)return null
    const [i,j,u]=this.near(t),T=this.turn,p=4*(i*this.m+b),q=4*(j*this.m+b),s=T[p]*T[q]+T[p+1]*T[q+1]+T[p+2]*T[q+2]+T[p+3]*T[q+3]<0?-1:1
    return out.set(T[p]*(1-u)+s*T[q]*u,T[p+1]*(1-u)+s*T[q+1]*u,T[p+2]*(1-u)+s*T[q+2]*u,T[p+3]*(1-u)+s*T[q+3]*u).normalize()
  }
  hips(t,out){const [i,j,u]=this.near(t),P=this.place;return out.set(P[3*i]*(1-u)+P[3*j]*u,P[3*i+1]*(1-u)+P[3*j+1]*u,P[3*i+2]*(1-u)+P[3*j+2]*u)}
  drift(t,out){const [i,j,u]=this.near(t),S=this.speeds;out[0]=S[2*i]*(1-u)+S[2*j]*u;out[1]=S[2*i+1]*(1-u)+S[2*j+1]*u;return out} // how fast the ground goes past
}

// One number that is `x` now, moves at `v` a second and is to be nothing after `T` seconds.
function curve(x,v,T){
  if(x<0){const c=curve(-x,-v,T);return t=>-c(t)}
  if(x<1e-6)return ()=>0
  v=Math.min(0,v) // what still moves away turns round at once
  if(v<0)T=Math.min(T,-5*x/v)
  const T2=T*T,a=Math.max(0,(-8*v*T-20*x)/T2),A=-(a*T2+6*v*T+12*x)/(2*T2*T2*T),B=(3*a*T2+16*v*T+30*x)/(2*T2*T2),C=-(3*a*T2+12*v*T+20*x)/(2*T2*T)
  return t=>t>=T?0:((((A*t+B)*t+C)*t+a/2)*t+v)*t+x
}

const JERK=60/35 // a curve over T seconds jerks with 60/T³ of its way: with 35 m/s³ at the head at most, which is less than people do when they nod

// Blend out the previous velocity in every direction. If both feet are
// planted, projecting it on the new offset alone makes a visible stop
// whenever the next gesture is sideways. These are the value and slope
// bases of a quintic Hermite curve with zero acceleration at both ends.
export function departure(t,T){
  const u=Math.max(0,Math.min(1,t/T)),f=1+3*u,g=f+6*u*u
  return {weight:(1-u)**3*g,seconds:T*u*f/g}
}
export class Leftover{
  constructor(T,bones){
    const Q=()=>new T.Quaternion(),V=()=>new T.Vector3()
    this.bones=bones.filter(b=>!b.userData.twist).map(b=>({b,now:b.quaternion.clone(),was:b.quaternion.clone(),axis:V(),f:null,arm:/Arm|Hand/.test(b.name),trunk:/^(Hips|Spine|Neck|Head)/.test(b.name)}))
    this.hips=bones.find(b=>b.name==='Hips');this.place={now:this.hips.position.clone(),was:this.hips.position.clone(),shown:this.hips.position.clone(),before:this.hips.position.clone(),f:[null,null,null]}
    this.t=9;this.long=.35;this.wait=0;this.pending=null;this.dt=1/60;this.started=false
    this.tmp={p:Q(),q:Q(),r:Q(),a:V(),c:V(),w:V()}
  }
  drop(){this.t=9;this.wait=0;this.pending=null}
  get gone(){const u=Math.min(1,Math.max(0,this.t/this.long));return u*u*u*(10+u*(6*u-15))}
  // clock: the mixer's time when the clip was changed. If that happens within a frame, the bones get their new places only in the next one. `then` is
  // called once what was shown at the new clip's moment `at` is known.
  catch(sampler,at,row,clock,then){if(this.started)this.pending={sampler,at,long:row.blend??.35,clock,then}}
  // One more picture of the old movement, going on as it went.
  coast(dt){
    const {tmp}=this,u=dt/this.dt,P=this.place
    for(const o of this.bones){const a=this.angle(tmp.p.copy(o.now).multiply(tmp.q.copy(o.was).invert()),tmp.w);o.b.quaternion.setFromAxisAngle(tmp.w,a*u).multiply(o.now)}
    this.hips.position.copy(P.now).addScaledVector(tmp.a.copy(P.now).sub(P.was),u)
  }
  // The turn between two poses as an axis and an angle, the short way round.
  angle(q,axis){if(q.w<0)q.set(-q.x,-q.y,-q.z,-q.w);const s=Math.hypot(q.x,q.y,q.z);if(s<1e-7){axis.set(1,0,0);return 0}axis.set(q.x/s,q.y/s,q.z/s);return 2*Math.atan2(s,q.w)}
  // After everybody has set the bones for this frame: put what is left of the old movement on top, let `then` set the feet, and remember what was shown. `then` is told
  // whether this frame only goes on as before, and says by how much it has lowered her to the floor: that is done anew in every frame and is no part of the movement.
  step(dt,then,clock){
    const {tmp}=this,waits=this.pending&&this.pending.clock===clock
    if(waits){this.t=9;this.coast(dt)}
    else if(this.pending&&dt>0){
      const {sampler,at,then:first}=this.pending,P=this.place,h=this.hips.position,aim=dt/this.dt
      let {long}=this.pending
      const {mid:aside,lifts=0,opening=false}=first?.(dt)??{} // the feet may keep their old place in the new clip, and then the hips stand over them from its first moment
      // Who stands on both feet and has her weight elsewhere takes her time to bring it over, and lifts a foot only when it has gone off it: until then the new clip waits.
      const far=Math.hypot(...['x','z'].map(k=>P.now[k]+(P.now[k]-P.was[k])*aim-h[k]-(aside?.[k]??0)))
      if(lifts>0||opening)long=Math.max(long,Math.min(.95,6.5*far))
      // How far the head has to go says how long all of it takes, unless she is on her way: a head that jerks is the first thing anybody sees.
      let bends=sampler.row.speed||sampler.row.pace?-far/.4:0
      if(!bends)for(const o of this.bones)if(o.trunk)bends+=Math.abs(this.angle(tmp.p.copy(o.now).multiply(tmp.q.copy(o.b.quaternion).invert()),tmp.w))
      long=Math.max(long,Math.min(.95,Math.cbrt(JERK*(far+.4*bends))))
      this.wait=(lifts>0||opening)&&!sampler.row.line?Math.max(0,.85*long-lifts):0 // a spoken line runs on the clock of its voice
      this.pending=null;this.t=-dt;this.long=long
      this.planted=!sampler.row.speed&&!sampler.row.pace&&!sampler.row.line
      if(this.planted){
        this.from=P.now.clone().addScaledVector(tmp.a.copy(P.now).sub(P.was),aim)
        if(aside)this.from.sub(aside)
        this.velocity=tmp.a.clone().divideScalar(this.dt)
      }
      const runs=this.wait>0?0:1 // whether the new clip moves by itself already
      for(const o of this.bones){
        // how it was moving, and how far the old pose, as it would be by now, is from what the bones have been told since: not by the clip alone, presence.js has been here
        const speed=this.angle(tmp.p.copy(o.now).multiply(tmp.q.copy(o.was).invert()),tmp.w)/this.dt
        const x=this.angle(tmp.r.setFromAxisAngle(tmp.w,speed*dt).multiply(o.now).multiply(tmp.q.copy(o.b.quaternion).invert()),o.axis)
        // how fast the new clip moves by itself
        let v=speed*tmp.w.dot(o.axis)
        if(sampler.bone(o.b.name,at,tmp.p)&&sampler.bone(o.b.name,at+1/60,tmp.q))v-=runs*this.angle(tmp.q.multiply(tmp.p.invert()),tmp.a)*60*tmp.a.dot(o.axis)
        // An arm that has far to go takes its time: folded hands do not fly apart in a third of a second.
        const T=o.arm?Math.max(long,Math.min(.9,x/2.2)):long
        if(T>this.long)this.long=T
        if(this.planted){
          o.old=tmp.r.setFromAxisAngle(tmp.w,speed*dt).multiply(o.now).clone()
          o.along=tmp.w.clone()
          o.speed=speed
          o.period=T
        }
        o.f=x>.0005?curve(x,v,T):null
      }
      sampler.hips(at,tmp.a);sampler.hips(at+1/60,tmp.c)
      for(const [i,k] of ['x','y','z'].entries()){
        const speed=(P.now[k]-P.was[k])/this.dt,x=P.now[k]+speed*dt-h[k]-(aside?.[k]??0),v=speed-runs*(tmp.c[k]-tmp.a[k])*60
        P.f[i]=curve(x,v,long)
      }
    }
    this.t+=dt
    if(this.t<this.long&&this.planted){
      for(const o of this.bones)if(this.t<o.period){
        const {weight,seconds}=departure(this.t,o.period)
        o.b.quaternion.slerp(tmp.q.setFromAxisAngle(o.along,seconds*o.speed).multiply(o.old),weight)
      }
      const {weight,seconds}=departure(this.t,this.long)
      this.hips.position.lerp(tmp.a.copy(this.from).addScaledVector(this.velocity,seconds),weight)
    }else if(this.t<this.long){
      for(const o of this.bones)if(o.f){const a=o.f(this.t);if(a)o.b.quaternion.premultiply(tmp.q.setFromAxisAngle(o.axis,a))}
      const h=this.hips.position,P=this.place
      h.set(h.x+P.f[0](this.t),h.y+P.f[1](this.t),h.z+P.f[2](this.t))
    }
    const lowered=then?.(waits)??0
    if(dt>0){
      for(const o of this.bones){o.was.copy(o.now);o.now.copy(o.b.quaternion)}
      const P=this.place,h=this.hips.position
      P.before.copy(P.shown);P.shown.copy(h);P.was.copy(P.now);P.now.copy(h);P.now.y+=lowered
      this.dt=dt;this.started=true
    }
  }
}

// Feet that stand keep standing. When a clip begins while somebody stands a little wider or more turned than the clip does, a planted foot stays where it is
// until the clip lifts it, and finds its proper place in the air. The knee gives way as it must. If the clip will not lift it for a while, somebody who
// stands does what people do: a small step in place, one foot after the other, with the weight on the one that stays. Whatever becomes of a foot's place and turn,
// its lowest skin is as high as the clip has it: on the floor when the clip has it on the floor.
// Slide the balance target towards the loaded leg before the other
// foot leaves. Unload as the swing foot comes down. A target that jumps
// to the other foot produces an abrupt acceleration even on a spring.
const LEAD=.16 // seconds of weight transfer before a settling step
export function transfer(t,duration){
  const u=Math.min(1,Math.max(0,Math.min((t+LEAD)/LEAD,(duration-t)/LEAD)))
  return u*u*u*(10+u*(6*u-15))
}

const FOLLOWS=.75 // a knee points where its foot points, by so much of the way
const DEEP=-.0021 // no sole goes further into the floor than it gives way, whatever a clip says
export class Soles{
  constructor(T,skeleton,tread){
    const bone=n=>skeleton.bones.find(b=>b.name===n),V=()=>new T.Vector3(),Q=()=>new T.Quaternion()
    this.hips=bone('Hips');this.tread=tread
    this.legs=['Left','Right'].map(s=>({s,b:['UpLeg','Leg','Foot'].map(n=>bone(s+n)),toe:bone(s+'ToeBase'),low:null,age:0,far:0,off:V(),spin:Q(),fade:0,on:false,T:.25,up:0,x:V(),q:Q()}))
    this.shift=null;this.still=0;this.sway=V();this.swaying=V();this.stay=false;this.mid=V();this.drop=0;this.down=0
    this.tmp={p:V(),k:V(),a:V(),h:V(),u:V(),w:V(),n:V(),t:V(),c:V(),q:Q(),r:Q(),f:Q(),g:Q(),i:Q()}
  }
  // Where the ankle is and how the foot is turned, from the turns of hips, thigh, shin and foot.
  ankle(L,place,turn,x,q){
    const {tmp}=this,[th,sh,fo]=L.b
    q.copy(turn('Hips'));x.copy(place).add(tmp.p.copy(th.position).applyQuaternion(q))
    q.multiply(turn(th.name));x.add(tmp.p.copy(sh.position).applyQuaternion(q))
    q.multiply(turn(sh.name));x.add(tmp.p.copy(fo.position).applyQuaternion(q))
    q.multiply(turn(fo.name))
  }
  // A new clip begins: how far each foot, as it was last shown, is from where the clip has it. `stay`: this is a small thing she does where she stands, so
  // the feet keep their own places to its end, and hips go with them.
  begin(left,sampler,at,stay,dt,adopting=false){
    const {tmp}=this,was=new Map(left.bones.map(o=>[o.b.name,o.now])),before=new Map(left.bones.map(o=>[o.b.name,o.was])),h=tmp.h.clone(),stood=[false,false]
    for(const [i,L] of this.legs.entries()){
      const x=tmp.a.clone(),q=tmp.f.clone(),y=x.clone(),r=q.clone(),store=q.clone(),toe=L.toe.name
      // The lowest skin goes over into the new clip's like everything else, with the speed it has.
      this.ankle(L,left.place.before,n=>before.get(n),x,q);const l0=this.tread.low(i,x.y,q,before.get(toe)),c1=this.clip(L,i,sampler,at+1/60),c0=this.clip(L,i,sampler,at),c=this.clip(L,i,sampler,at+dt) // the new clip has gone on by this frame already
      this.ankle(L,left.place.shown,n=>was.get(n),x,q);const l1=this.tread.low(i,x.y,q,was.get(toe)),speed=(l1-l0)/left.dt
      stood[i]=l1<.008&&Math.abs(speed)<.08
      // It is done before this foot lands the next time, or it would land in the air.
      const down=(sampler.row.contacts??[]).filter(c=>c.part.startsWith(L.s)),stands=down.some(c=>at>=c.start&&at<c.end),lands=stands?9:Math.min(9,...down.map(c=>c.start-at).filter(s=>s>0))
      L.low=curve(l1+speed*dt-c,speed-(c1-c0)*60,Math.max(.1,Math.min(left.long,lands-.03)));L.age=-dt
      this.ankle(L,sampler.hips(at,h),n=>sampler.bone(n,at,store)??was.get(n),y,r)
      L.off.copy(x).add(this.ball(L,q,tmp.c)).sub(y).sub(this.ball(L,r,tmp.c));L.spin.copy(q).multiply(r.invert());if(L.spin.w<0)L.spin.set(-L.spin.x,-L.spin.y,-L.spin.z,-L.spin.w)
      // More than a hand's breadth is no foot that stands, it is another pose.
      L.on=L.off.length()<.16;L.fade=L.on?1:0;L.air=0;L.up=0
    }
    // During the handoff the stance solver has already adopted these
    // footprints. Taking a second settling step would move a planted foot.
    this.adopting=adopting
    this.shift=null;this.still=0;this.stay=(stay||(!adopting&&standingGesture(sampler.row)))&&this.legs.every(L=>L.on)
    this.mid.set(0,0,0);if(this.stay)for(const L of this.legs)this.mid.addScaledVector(L.off,.5);this.mid.y=0
    // How long both feet, which stood until now, stay on the floor in the new clip.
    const end=sampler.row.samples/60,on=(L,i)=>L.on&&stood[i]?Math.max(0,...(sampler.row.contacts??[]).filter(c=>c.part.startsWith(L.s)&&at>=c.start-.02&&at<c.end).map(c=>c.end>=end-.05?9:c.end-at)):0
    const first=stood.every(Boolean)&&this.legs.every(L=>L.on)?openingStep(sampler.row,at):null
    this.legs.forEach((L,i)=>{L.first=first?.[i]??0})
    return {mid:this.mid,lifts:Math.min(...this.legs.map(on)),opening:!!first}
  }
  // From the ankle to the ball of the foot. That is where a foot stands to the last: it goes on standing there while the heel comes up, whichever way it is turned.
  ball(L,q,out){return out.copy(L.toe.position).applyQuaternion(q)}
  // How high the clip has the lowest skin of a foot. Leaves where it has the ankle and how the foot is turned, and how long the leg is there.
  clip(L,i,sampler,t){
    const {tmp}=this,store=tmp.g,turn=n=>sampler.bone(n,t,store)??(n==='Hips'?this.hips:L.b.find(b=>b.name===n)).quaternion
    this.ankle(L,sampler.hips(t,tmp.h),turn,L.x,L.q)
    L.far=tmp.p.copy(L.b[0].position).applyQuaternion(turn('Hips')).add(tmp.h).distanceTo(L.x)
    return Math.max(DEEP,this.tread.low(i,L.x.y,L.q,sampler.bone(L.toe.name,t,store)??L.toe.quaternion))
  }
  // The same for the bones as they are now.
  shown(L,i){
    this.ankle(L,this.hips.position,n=>(n==='Hips'?this.hips:L.b.find(b=>b.name===n)).quaternion,L.x,L.q)
    return this.tread.low(i,L.x.y,L.q,L.toe.quaternion)
  }
  // The small step. `lasts`: seconds until the clip itself lifts each foot.
  adjust(dt,lasts,own){
    const {tmp}=this
    if(!this.shift&&!this.stay&&!this.adopting){
      const far=L=>L.off.length()+.12*2*Math.acos(Math.min(1,L.spin.w)),due=this.legs.filter((L,i)=>L.fade===1&&!L.air&&lasts[i]>1.2&&far(L)>.012).sort((a,b)=>far(b)-far(a))[0]
      this.still=due?this.still+dt:0
      if(due&&this.still>.1&&own>.5)this.shift={L:due,t:-LEAD,T:.34+1.2*far(due),high:.014+.22*far(due)}
    }
    const s=this.shift,want=tmp.w.set(0,0,0)
    if(s){
      s.t+=dt
      const u=Math.min(1,Math.max(0,s.t/s.T)),{L}=s
      L.fade=u<1?1-u*u*u*(10+u*(6*u-15)):0;L.up=s.high*Math.sin(Math.PI*u)**2
      if(u<1){const stays=this.legs[this.legs[0]===L?1:0];want.copy(stays.x).sub(this.hips.position).setY(0).multiplyScalar(.3*transfer(s.t,s.T))}
      if(u>=1){this.shift=null;this.still=0}
    }
    // The hips follow like something heavy on a soft spring.
    const w=9,a=tmp.n.copy(want).sub(this.sway).multiplyScalar(w*w).addScaledVector(this.swaying,-2*w)
    this.swaying.addScaledVector(a,dt);this.sway.addScaledVector(this.swaying,dt)
    if(!s&&this.sway.lengthSq()<1e-9&&this.swaying.lengthSq()<1e-8){this.sway.set(0,0,0);this.swaying.set(0,0,0)}
  }
  // planted: [left, right] as the clip has it now. own: how much of the body is this clip's to set right. firm: the same for the legs, whose feet do not move while the body goes over to somebody else.
  // gone: how much of the old movement has died away; as long as it is there, the knees still point where they did.
  step(dt,sampler,t,planted,own,lasts=[0,0],firm=own,gone=1){
    const {tmp}=this
    this.adjust(Math.min(dt,.05),lasts,own)
    const moved=(this.sway.lengthSq()>0||this.stay)&&own>0
    if(moved)this.hips.position.addScaledVector(this.sway,own).addScaledVector(this.mid,this.stay?own:0)
    this.legs.forEach((L,i)=>{
      if(L.fade&&L!==this.shift?.L){
        if(L.first)L.fade=remainingFoot(t,L.first)
        else if(!planted[i]){L.air+=dt;L.fade=L.air>=L.T?0:1-(s=>s*s*(3-2*s))(L.air/L.T)}
        else if(L.air)L.fade=L.fade<.02?0:L.fade // it came down before the rest was gone: that little stays
      }
      if(!L.fade&&!moved&&firm<=own||firm<=0)return
      const low=this.clip(L,i,sampler,t)+this.rest(L)
      L.x.add(this.ball(L,L.q,tmp.c)).addScaledVector(L.off,L.fade)
      L.q.premultiply(tmp.i.identity().slerp(L.spin,L.fade));const aside=2*Math.atan2(tmp.i.y,tmp.i.w) // how much further to the left this foot points than the clip has it
      L.x.sub(this.ball(L,L.q,tmp.c))
      L.x.y+=low-this.tread.low(i,L.x.y,L.q,L.toe.quaternion)+(L===this.shift?.L?L.up:0)
      this.reach(L,L.x,L.q,firm,FOLLOWS*gone*aside)
    })
  }
  rest(L){return L.low&&L.age<9?L.low(Math.max(0,L.age)):0}
  // One more picture of the old movement (Leftover.coast): the soles, too, go on as they went. Remembers how high they were.
  coast(u){
    this.hips.position.y-=this.down
    this.legs.forEach((L,i)=>{if(L.is!=null){const h=this.shown(L,i)-L.is-(L.is-L.was)*u;L.x.y-=h;this.reach(L,L.x,L.q,1)}})
    return this.down
  }
  // The mixer will write a fresh, unpinned pose before the next update.
  // Remember where each foot actually stood after solving the legs.
  note(){
    const support=this.support??={feet:[{},{}]}
    support.hips=this.hips.position.x;support.hipsZ=this.hips.position.z
    this.legs.forEach((L,i)=>{
      const h=this.shown(L,i);L.was=L.is??h;L.is=h
      const f=this.tmp.c.set(0,0,1).applyQuaternion(L.q)
      const yaw=Math.atan2(f.x,f.z),c=Math.cos(yaw),s=Math.sin(yaw),toe=L.toe.position
      // Lower a raised heel around the ball of the foot without sliding it.
      const ball=this.ball(L,L.q,this.tmp.c).add(L.x),at=support.feet[i]
      at.x=ball.x-c*toe.x-s*toe.z
      at.z=ball.z+s*toe.x-c*toe.z
      at.yaw=yaw*180/Math.PI
    })
    return support
  }
  // Last of all every foot's lowest skin goes where it belongs: where the clip has it, with what is left of the old movement, and on the floor for somebody who stands
  // without a clip (presence.js; `own`: how much of the body stands so, `share`: how much of her weight each foot has). Where a leg is too short for that, because its
  // foot has kept its old place, the hips come down, as they do in everybody who stands a little wider. Says by how much she has come down.
  ground(dt,own,share,press,sampler,t,planted,busy){
    const s=own*own*(3-2*own),{legs,hips}=this
    for(const L of legs)L.age+=dt
    if(!s&&!busy&&!legs.some(L=>L.fade)&&this.drop<2e-5){
      this.drop=0
      if(sampler)legs.forEach((L,i)=>{if(this.clip(L,i,sampler,t)<=DEEP){const h=this.shown(L,i)-DEEP;L.x.y-=h;this.reach(L,L.x,L.q,1)}})
      return this.down=0
    }
    const want=legs.map((L,i)=>sampler?(1-s)*Math.max(DEEP,this.clip(L,i,sampler,t)+this.rest(L)+(L===this.shift?.L?L.up:0))-s*press:-press),clip=sampler?1-s:0
    let down=0
    if(s){
      const h=legs.map((L,i)=>this.shown(L,i)-want[i]),least=Math.min(...h),w=h.map((v,i)=>(share[i]+.05)/(1+((v-least)/.01)**4))
      down=s*(w[0]*h[0]+w[1]*h[1])/(w[0]+w[1]);hips.position.y-=down
    }
    const {p,t:goal}=this.tmp,fit=()=>{
      let most=0
      legs.forEach((L,i)=>{
        const h=this.shown(L,i)-want[i],k=clip+s/(1+(Math.max(0,h)/.008)**4),[th,sh,fo]=L.b // a foot that presence.js lifts stays in the air
        L.x.y-=h*k
        // how much too high the hips are for a leg that is no straighter than the clip has it
        const long=sh.position.length()+fo.position.length(),l=Math.min(.9995*long,Math.max(.9975*long,sampler?L.far:0))
        goal.copy(L.x).sub(p.copy(th.position).applyQuaternion(hips.quaternion).add(hips.position))
        most=Math.max(most,(clip*planted[i]+s*Math.min(1,share[i]/.3))*(-goal.y-Math.sqrt(Math.max(0,l*l-goal.x*goal.x-goal.z*goal.z))))
        if(Math.abs(h*k)>2e-5)this.reach(L,L.x,L.q,1)
      })
      return most
    }
    this.drop+=(Math.min(.05,fit())-this.drop)*(1-Math.exp(-dt/.04))
    if(this.drop>2e-5){hips.position.y-=this.drop;fit()}
    return this.down=down+this.drop
  }
  // Turns thigh and shin so that the ankle comes to `x` and the foot to `q`, by as little as possible. `aside`: how far the knee is to point further left than before.
  reach(L,x,q,own,aside=0){
    const {tmp}=this,[th,sh,fo]=L.b,H=tmp.r.copy(this.hips.quaternion),h=tmp.p.copy(th.position).applyQuaternion(H).add(this.hips.position)
    const G=H.clone().multiply(th.quaternion),k=tmp.k.copy(sh.position).applyQuaternion(G).add(h),S=G.clone().multiply(sh.quaternion),a=tmp.a.copy(fo.position).applyQuaternion(S).add(k)
    const l1=sh.position.length(),l2=fo.position.length(),goal=tmp.t.copy(x).sub(h),d=Math.min(goal.length(),(l1+l2)*.9995)
    // The knee first, about its own axis and only the way knees go: a leg that is all but straight does not say by itself which way that is. Then the whole leg.
    const n=tmp.n.set(1,0,0).applyQuaternion(G),t=tmp.u.copy(k).sub(h).normalize(),s=tmp.w.copy(a).sub(k).normalize()
    const is=Math.atan2(tmp.c.crossVectors(t,s).dot(n),t.dot(s)),to=Math.PI-Math.acos(Math.min(1,Math.max(-1,(l1*l1+l2*l2-d*d)/(2*l1*l2))))
    const bend=tmp.f.setFromAxisAngle(n,to-is)
    const a2=tmp.w.copy(a).sub(k).applyQuaternion(bend).add(k).sub(h).normalize(),swing=tmp.i.setFromUnitVectors(a2,goal.normalize())
    if(aside)swing.premultiply(tmp.f.setFromAxisAngle(goal,-aside)) // about the line from hip to ankle, which goes down
    const G2=swing.clone().multiply(G),S2=swing.clone().multiply(tmp.g.setFromAxisAngle(n,to-is)).multiply(S)
    const put=(b,q)=>{if(own<1)b.quaternion.slerp(q,own);else b.quaternion.copy(q)}
    const lt=H.clone().invert().multiply(G2),ls=G2.clone().invert().multiply(S2)
    put(th,lt);put(sh,ls)
    put(fo,S2.invert().multiply(q))
  }
}
