// How she stands: mostly on one leg, the other knee loose, hips and shoulders tilting against each other, feet staying where they are.
// Balance is not painted on. The hips go where the centre of the body's mass comes to lie over the feet, whatever the arms and head are doing.
//
// Sources: shares of body mass, Winter 2009. People standing as they like shift to the other leg every 3 minutes or so and fidget about once a minute
// (Duarte and Zatsiorsky 1999, half an hour alone); in company more often, which is by eye. Sway: a few millimetres, slower than one a second.

import {clamp,ease,mix} from './rig.js'
import {Stroke,Unrest,bell,wait} from './motion.js'

const RAD=Math.PI/180

// Carry the standing solver's frame with the last pair of footprints.
// Local X runs across her, local Z points forward, even after a turn.
// A circular mean keeps +179 and -179 degrees on the same side.
export function standingFrame(T,feet){
  const [a,b]=feet,alpha=a.yaw*RAD,beta=b.yaw*RAD
  const x=Math.sin(alpha)+Math.sin(beta),z=Math.cos(alpha)+Math.cos(beta)
  const yaw=Math.hypot(x,z)>1e-5?Math.atan2(x,z):Math.atan2(b.z-a.z,a.x-b.x)
  const spin=new T.Quaternion().setFromAxisAngle(new T.Vector3(0,1,0),yaw)
  const inv=spin.clone().invert(),origin=new T.Vector3((a.x+b.x)/2,0,(a.z+b.z)/2)
  const local=(p,v=new T.Vector3())=>v.set(p.x,p.y??0,p.z).sub(origin).applyQuaternion(inv)
  const stance=feet.map(f=>{
    const v=local(f),r=f.yaw*RAD-yaw
    return {x:v.x,z:v.z,yaw:Math.atan2(Math.sin(r),Math.cos(r))/RAD}
  })
  return {spin,origin,local,stance}
}

export class Stance{
  constructor(rig,random,{feet=.08,habit=random}={}){
    const {T,legs}=rig,V=()=>new T.Vector3(),Q=()=>new T.Quaternion()
    Object.assign(this,{rig,random,time:0})
    const size=this.size=legs[0].long/.79 // against the first body this was written for
    // Feet as far apart as this body needs to clear its own thighs, and about under the hip joints.
    this.half=Math.max(Math.abs(legs[0].hip.x)*1.02,feet*1.22)
    this.own={side:habit()<.5?1:-1,tilt:4.6+1.6*habit(),open:3+6*habit(),slack:.8+.5*habit(),round:.6+.9*habit()}
    this.w=new Stroke(0);this.drop=0 // -1 all on the right leg, 1 all on the left
    this.set={twist:new Stroke(),tuck:new Stroke(),lean:new Stroke(),side:new Stroke(),sag:new Stroke(),bend:new Stroke(1.6),open:[new Stroke(this.own.open),new Stroke(this.own.open)],slouch:new Stroke(this.own.round)}
    this.feet=legs.map((L,i)=>({x:L.s*this.half,z:L.ankle.z+(i?-.006:.008)*size,yaw:L.s*(1+3*habit()),heel:new Stroke(),turn:new Stroke(),from:null,to:null,t:1,T:.5,high:0}))
    this.sway={x:new Unrest(random,.07,.55),z:new Unrest(random,.05,.5),fine:new Unrest(random,.8,1.9),turn:new Unrest(random,.05,.3)}
    this.fix={x:0,z:0};this.high=null
    this.out={hips:V(),turn:Q(),chest:Q(),legs:legs.map(()=>({thigh:Q(),shin:Q(),foot:Q(),toe:Q()})),knee:[0,0],load:0}
    this.tmp={a:V(),b:V(),c:V(),front:V(),hip:V(),q:Q(),r:Q(),E:new T.Euler()}
    this.next={shift:2+4*random(),fidget:4+5*random()}
    this.calm=0
  }

  // Stands the way somebody else left her: feet as they are ({x, z, yaw in degrees}), hips where they are. Her own way of standing comes step by step.
  adopt(world,hips){
    const frame=this.frame=standingFrame(this.rig.T,world)
    const feet=frame.stance,hipsX=frame.local(hips).x
    feet.forEach((f,i)=>{const own=this.feet[i];Object.assign(own,{x:f.x,z:f.z,yaw:f.yaw,to:null});own.heel.set(0);own.turn.set(0)})
    const mid=(feet[0].x+feet[1].x)/2,reach=Math.max(.02,(feet[0].x-feet[1].x)/2)
    this.w.set(clamp((hipsX-mid)/(.6*reach),-1,1));this.drop=this.w.x;this.fix.x=this.fix.z=0;this.later=null
    this.next.shift=this.time+.9+1.1*this.random();this.next.fidget=this.time+5
  }
  // Over to one leg. It takes a second or two; the freed foot follows once it is free.
  shift(to,{T=1.15+.55*this.random(),step=this.random()<.62}={}){
    const {random,w,set,own,time}=this,far=Math.abs(to-w.x),free=to>0?1:0
    w.go(to,T*Math.max(.55,Math.sqrt(far/1.7)))
    set.twist.go(bell(random)*2.2,T*1.3);set.tuck.go(bell(random)*1.1,T*1.4);set.side.go(bell(random)*1.1,T*1.2);set.lean.go(bell(random)*.7,T*1.5)
    set.slouch.go(clamp(own.round+.5*bell(random),0,2.4),T*1.5)
    set.sag.go(clamp(.7+1.0*bell(random),-.3,2.4)*own.slack,T*1.3);set.bend.go(1.2+1.6*random(),T)
    set.open[free].go(own.open+5*bell(random),T*1.25);set.open[1-free].go(own.open*.6+1.5*bell(random),T*1.2)
    if(step&&Math.abs(to)>.4)this.later={at:time+.58*T,foot:free}
    else if(this.feet[free].heel.goal>2)this.feet[free].heel.go(0,.6)
    if(this.feet[1-free].heel.goal)this.feet[1-free].heel.go(0,.4*T) // whoever is to carry her stands on the whole foot
  }
  // Puts one foot somewhere else, a hand's breadth away.
  place(i,{out=-.008+.034*this.random(),ahead=-.012+.055*this.random(),yaw=6+9*this.random(),T=.40+.16*this.random()}={}){
    const f=this.feet[i],L=this.rig.legs[i],{size}=this
    if(f.ball&&f.turn.x){ // it had turned on its ball: from now on it simply stands that way
      f.yaw+=f.turn.x;f.turn.set(0);const t=this.tmp.c.copy(L.toe).applyAxisAngle(this.rig.up,f.yaw*RAD);f.x=f.ball.x-t.x;f.z=f.ball.z-t.z
    }
    f.heel.go(0,T);f.from=[f.x,f.z,f.yaw];f.to=[L.s*(this.half+out*size),L.ankle.z+ahead*size,L.s*yaw];f.t=0;f.T=T;f.high=(.010+.012*this.random())*size
  }
  // Something small: a knee, a heel, a turn on the ball of the foot, a settling of the shoulders.
  fidget(){
    const {random,set,own}=this,free=this.w.goal>0?1:0,f=this.feet[free],u=random()
    if(u<.26)set.sag.go(clamp((-.4+3.4*random())*own.slack,-.4,3),.55+.5*random())
    else if(u<.48)f.heel.go(f.heel.goal>3?0:6+13*random(),.35+.3*random())
    else if(u<.66)f.turn.go(f.turn.goal?0:bell(random)*7,.4+.3*random())
    else if(u<.82){set.twist.go(bell(random)*3,.8+.5*random());set.side.go(bell(random)*1.3,.9+.5*random())}
    else set.slouch.go(clamp(own.round+.8*bell(random),0,2.8),.9+.6*random())
  }

  // still: 0..1, how frozen she is. busy: 0..1, how little she should move for her own sake (while listening closely, for one).
  // mark: 0..1, how much she has to stay on her mark, as an actor does in a close-up: then she eases the leg she stands on, but does not change it.
  live(dt,{still=0,busy=0,mark=0}={}){
    const t=this.time+=dt,{next,random}=this
    const slow=1-.85*still
    next.shift+=dt*(1-slow*(1-.35*busy));next.fidget+=dt*(1-slow*(1-.6*busy))
    if(t>next.shift){
      const now=this.w.goal,to=mark>.5?Math.sign(now||this.own.side)*(.25+.45*random()):Math.abs(now)<.3?this.own.side*(random()<.75?1:-1):random()<.84?-Math.sign(now):0
      this.shift(to*(.78+.2*random()),mark>.5?{step:false}:{})
      next.shift=t+(to?wait(random,19,.42,8,44):wait(random,6,.3,3,10));next.fidget=Math.max(next.fidget,t+4)
    }
    if(t>next.fidget){this.fidget();next.fidget=t+wait(random,8.5,.5,3,24)}
    if(this.later&&t>this.later.at){this.place(this.later.foot);this.later=null}
  }

  // Foot i with its heel up by so much (radians), the ball of the foot staying where it is.
  foot(i,heel){
    const {rig,out,tmp,size}=this,f=this.feet[i],L=rig.legs[i]
    out.legs[i].foot.setFromEuler(tmp.E.set(heel,(f.yaw+f.turn.x)*RAD,0,'YXZ'));tmp.E.order='XYZ'
    f.ankle=(f.ankle??tmp.a.clone()).copy(L.toe).applyQuaternion(out.legs[i].foot).negate().add(f.ball);f.ankle.y+=f.lift
    out.legs[i].toe.setFromAxisAngle(rig.X,-heel*(f.lift>.004*size?.5:1))
  }

  // mass: where the centre of mass was in the last frame, and `push`: how far others want the hips (metres). turns: chest in degrees {yaw, pitch, roll}.
  step(dt,{mass=null,still=0,recorded=null,lock=0,chest={yaw:0,pitch:0,roll:0},breath=0}={}){
    const {rig,set,feet,out,tmp,sway,size,own,time:t}=this,{T}=rig,{E,q,r}=tmp,calm=1-.8*still
    if(mass&&this.frame)mass=this.frame.local(mass,this.localMass??=new T.Vector3())
    // The idle support transfer and its balance controller share a clock.
    // In a filmed close-up the skull has a measured trajectory. Allowing
    // either idle controller to continue would lean the spine against it.
    // Finish a step already in the air so the support foot can change.
    const free=feet.some(f=>f.to)?1:1-clamp(Math.max(lock,recorded?.mix??0))
    const elapsed=dt*free
    this.w.step(elapsed)
    for(const k in set)Array.isArray(set[k])?set[k].forEach(s=>s.step(elapsed)):set[k].step(elapsed)
    this.drop+=(this.w.x-this.drop)*(dt?1-Math.exp(-elapsed/.16):free) // the hip sinks a moment after the weight has gone
    const w=this.w.x,d=this.drop,on=Math.abs(w)
    // ---- feet
    feet.forEach((f,i)=>{
      f.heel.step(elapsed);f.turn.step(elapsed);f.lift=0;f.roll=0
      if(f.to){
        f.t+=dt;const s=clamp(f.t/f.T),e=s*s*s*(10-15*s+6*s*s)
        ;[f.x,f.z,f.yaw]=f.from.map((v,k)=>mix(v,f.to[k],e))
        // On a leg that is all but straight, a millimetre at the heel is a hand's breadth at the knee: the heel has to come up very gently at first.
        f.lift=f.high*Math.sin(Math.PI*clamp((s-.10)/.84))**2;f.roll=17*ease(0,.42,s)**2*(1-ease(.36,.95,s))
        if(s>=1)f.to=null
      }
      // The ball of the foot stays put and the heel rises around it.
      ;(f.ball??=tmp.a.clone()).copy(rig.legs[i].toe).applyAxisAngle(rig.up??=new T.Vector3(0,1,0),f.yaw*RAD).add(tmp.b.set(f.x,rig.legs[i].ankle.y,f.z))
      this.foot(i,(f.heel.x+f.roll)*RAD)
      f.mid=[mix(f.ankle.x,f.ball.x,.36),mix(f.ankle.z,f.ball.z,.36)] // where it carries
    })
    // ---- hips and chest
    const tilt=own.tilt*d+set.sag.x*clamp(d*1.4,-1,1),sx=sway.x.at(t)*.0021*size*(1+.5*on)*calm+sway.fine.at(t)*.00022*size,sz=sway.z.at(t)*.0034*size*calm
    out.turn.setFromEuler(E.set((-.7*set.slouch.x+set.tuck.x)*RAD,(3.6*d+.55*set.twist.x)*RAD,tilt*RAD,'YXZ'))
    out.chest.setFromEuler(E.set((.9*set.slouch.x+set.lean.x+chest.pitch-.55*breath)*RAD,(-1.6*d-.5*set.twist.x+chest.yaw+.35*sway.turn.at(t)*calm)*RAD,(-.52*tilt+set.side.x+chest.roll)*RAD,'YXZ'))
    E.order='XYZ'
    // ---- where the mass should be. Standing still, how much each foot carries is how near to it the mass is: 77% on one leg is a little over half way out.
    const mid=(feet[0].mid[0]+feet[1].mid[0])/2,reach=(feet[0].mid[0]-feet[1].mid[0])/2,zs=feet.map(f=>f.mid[1]),load=clamp(.5+.31*w,0,1),goalX=mid+(2*load-1)*reach+sx,goalZ=mix(zs[1],zs[0],load)+sz
    if(mass&&free){const k=dt?1-Math.exp(-elapsed/.22):free;this.fix.x=clamp(this.fix.x+clamp(goalX-mass.x,-.05,.05)*k,-.05,.05);this.fix.z=clamp(this.fix.z+clamp(goalZ-mass.z,-.05,.05)*k,-.09,.09)}
    let x=mid+(2*load-1)*reach+.55*sx+this.fix.x,z=(zs[0]+zs[1])/2-.03+.55*sz+this.fix.z
    // A close shot supplies the movement of the shoulder line, not
    // a new foot placement. Work in the actor's current support frame.
    if(recorded){
      if(this.origin?.source!==recorded.source)
        this.origin={source:recorded.source,x,z,chest:out.chest.clone(),turn:out.turn.clone()}
      const o=this.origin,m=recorded.mix
      x=mix(x,o.x+recorded.x,m)
      z=mix(z,o.z+recorded.z,m)
      out.turn.slerp(o.turn,m)
      q.setFromEuler(E.set(0,recorded.yaw,recorded.roll,'YXZ')).multiply(o.chest)
      out.chest.slerp(q,m)
      E.order='XYZ'
    }else this.origin=null
    // ---- As high as the leg that carries her allows, which is all but straight. The other one lifts its heel when it gets too short, so it holds her down only a little.
    const hips=out.hips,cap=[],most=[]
    const soon=clamp(.5+.31*this.w.ahead(.24*free),0,1) // the leg that is about to carry her gets its heel down first
    rig.legs.forEach((L,i)=>{
      const f=feet[i],share=i?1-load:load,due=Math.max(share,i?1-soon:soon),air=f.to?ease(0,.35,f.t/f.T)*(1-ease(.6,1,f.t/f.T)):0
      f.hip=(f.hip??tmp.a.clone()).copy(L.hip).applyQuaternion(out.turn);f.hip.x+=x;f.hip.z+=z
      f.long=L.long*Math.cos(mix(1,Math.max(1,set.bend.x),ease(.4,.7,share))*RAD/2)
      f.air=f.to?1-ease(.7,1,f.t/f.T):0
      cap.push(f.ankle.y+Math.sqrt(Math.max(.01,f.long**2-(f.hip.x-f.ankle.x)**2-(f.hip.z-f.ankle.z)**2))-f.hip.y+size*(.034*(1-ease(.26,.5,due))+.03*air))
      most.push(cap[i]+size*(.0006+.04*(1-ease(.28,.52,share))))
    })
    // The lower of the two, without a corner where they meet, and reached with some inertia: a pelvis does not jump when a foot comes down.
    const low=Math.min(...cap),want=low-Math.log(Math.exp(-(cap[0]-low)*200/size)+Math.exp(-(cap[1]-low)*200/size))*size/200
    if(this.high===null||!dt){this.high=want;this.rise=0}
    else{const h=Math.min(dt,.05),k=13;this.rise+=h*(k*k*(want-this.high)-2*k*this.rise);this.high+=h*this.rise}
    const high=Math.min(this.high,...most)
    hips.set(x,high,z)
    rig.legs.forEach((L,i)=>{
      const f=feet[i],o=out.legs[i],yaw=(.75*(f.yaw+f.turn.x)+L.s*set.open[i].x*mix(1,.4,i?1-load:load))*RAD
      f.hip.y+=high;tmp.front.set(Math.sin(yaw),0,Math.cos(yaw))
      // How far the leg has to reach. Near its full length a knee straightens faster and faster, so the last millimetres are taken from the heel, except on the leg that carries.
      let more=0,up=0;const far=f.hip.distanceTo(f.ankle),soft=.0024*size*(1-ease(.42,.62,i?1-load:load)),to=Math.min(f.long,soft>1e-5&&f.long-far<12*soft?f.long-soft*Math.log1p(Math.exp((f.long-far)/soft)):far)
      for(let k=0;k<4;k++){const lack=f.hip.distanceTo(f.ankle)-to;if(lack<1e-4)break;up+=1.02*lack*f.air;more+=(1-f.air)*lack/Math.max(.05,Math.hypot(L.toe.x,L.toe.z));this.foot(i,Math.min(.6,(f.heel.x+f.roll)*RAD+more));f.ankle.y+=up}
      f.up=more/RAD
      out.knee[i]=rig.leg(i,f.hip,f.ankle,tmp.front,o)
    })
    if(this.frame){
      const {spin,origin}=this.frame
      hips.applyQuaternion(spin).add(origin)
      out.turn.premultiply(spin);out.chest.premultiply(spin)
      for(const leg of out.legs){
        leg.thigh.premultiply(spin);leg.shin.premultiply(spin);leg.foot.premultiply(spin)
      }
    }
    out.load=load
    return out
  }
}

// The centre of mass from where the joints are. P: name -> Vector3 in the character's space.
export function centre(P,out){
  out.set(0,0,0)
  const add=(a,b,t,m)=>{out.x+=m*(a.x+(b.x-a.x)*t);out.y+=m*(a.y+(b.y-a.y)*t);out.z+=m*(a.z+(b.z-a.z)*t)}
  add(P.Neck,P.Head,1.45,.081);add(P.Hips,P.Neck,.52,.497)
  for(const S of ['Left','Right']){add(P[S+'Arm'],P[S+'ForeArm'],.436,.028);add(P[S+'ForeArm'],P[S+'Hand'],.68,.022);add(P[S+'UpLeg'],P[S+'Leg'],.433,.1);add(P[S+'Leg'],P[S+'Foot'],.433,.0465);add(P[S+'Foot'],P[S+'ToeBase'],.5,.0145)}
  return out
}
