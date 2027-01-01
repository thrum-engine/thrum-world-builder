// Movements that ask something of a body: turn, bend an arm, bend a leg, squat, hop, breathe.
// Written once in anatomical terms and solved on each skeleton, so they suit any height and build. No three.js, so tests can use them.

import {curled} from '../skin/hands.js'

export const vec={
  add:(a,b)=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]],sub:(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]],mul:(a,k)=>[a[0]*k,a[1]*k,a[2]*k],
  dot:(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],cross:(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],len:a=>Math.hypot(a[0],a[1],a[2]),
  unit:a=>{const l=Math.hypot(a[0],a[1],a[2])||1;return [a[0]/l,a[1]/l,a[2]/l]},mix:(a,b,t)=>[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t,a[2]+(b[2]-a[2])*t]
}
const {add,sub,mul,dot,cross,len,unit,mix}=vec
export const quat={
  times:(a,b)=>[a[3]*b[0]+a[0]*b[3]+a[1]*b[2]-a[2]*b[1],a[3]*b[1]-a[0]*b[2]+a[1]*b[3]+a[2]*b[0],a[3]*b[2]+a[0]*b[1]-a[1]*b[0]+a[2]*b[3],a[3]*b[3]-a[0]*b[0]-a[1]*b[1]-a[2]*b[2]],
  back:q=>[-q[0],-q[1],-q[2],q[3]],
  turn:(q,v)=>{const t=mul(cross(q,v),2);return add(add(v,mul(t,q[3])),cross(q,t))},
  about:(axis,angle)=>{const s=Math.sin(angle/2);return [axis[0]*s,axis[1]*s,axis[2]*s,Math.cos(angle/2)]},
  // Turn that carries direction a to A, and the part of b across a to the part of B across A.
  frame:(a,b,A,B)=>{
    const m=(p,q)=>{p=unit(p);const s=unit(sub(q,mul(p,dot(p,q))));return [p,s,cross(p,s)]},f=m(a,b),g=m(A,B)
    const R=(i,j)=>g[0][i]*f[0][j]+g[1][i]*f[1][j]+g[2][i]*f[2][j],t=R(0,0)+R(1,1)+R(2,2)
    let q
    if(t>0){const s=2*Math.sqrt(1+t);q=[(R(2,1)-R(1,2))/s,(R(0,2)-R(2,0))/s,(R(1,0)-R(0,1))/s,s/4]}
    else if(R(0,0)>R(1,1)&&R(0,0)>R(2,2)){const s=2*Math.sqrt(1+R(0,0)-R(1,1)-R(2,2));q=[s/4,(R(0,1)+R(1,0))/s,(R(0,2)+R(2,0))/s,(R(2,1)-R(1,2))/s]}
    else if(R(1,1)>R(2,2)){const s=2*Math.sqrt(1+R(1,1)-R(0,0)-R(2,2));q=[(R(0,1)+R(1,0))/s,s/4,(R(1,2)+R(2,1))/s,(R(0,2)-R(2,0))/s]}
    else{const s=2*Math.sqrt(1+R(2,2)-R(0,0)-R(1,1));q=[(R(0,2)+R(2,0))/s,(R(1,2)+R(2,1))/s,s/4,(R(1,0)-R(0,1))/s]}
    return q
  }
}
const {times,back,turn,about,frame}=quat,I=[0,0,0,1],X=[1,0,0],Y=[0,1,0],Z=[0,0,1],rad=Math.PI/180
const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),ease=(a,b,x)=>{const t=clamp((x-a)/(b-a));return t*t*t*(t*(6*t-15)+10)}
const pulse=(t,a,b,c,d)=>ease(a,b,t)*(1-ease(c,d,t))
const euler=(x=0,y=0,z=0)=>times(about(Y,y*rad),times(about(X,x*rad),about(Z,z*rad)))

// rig: {names, parent, pivot: [[x,y,z]], hinge: {LeftForeArm: axis, LeftLeg: axis}, front: {LeftArm: …, LeftHand: palm}}
export class Mover{
  constructor(rig){
    Object.assign(this,rig)
    this.at=Object.fromEntries(rig.names.map((n,i)=>[n,i]))
    this.floor=0
    const p=n=>this.pivot[this.at[n]]
    this.p=p
    this.leg=len(sub(p('LeftLeg'),p('LeftUpLeg')))+len(sub(p('LeftFoot'),p('LeftLeg')))
    this.tall=Math.max(...rig.pivot.map(v=>v[1]))/.93
  }

  // pose: {root: offset of the hips, hips, chest, head: degrees [x, y, z], foot: {Left: {at: [x,y,z], pitch, yaw, out}}, arm: {Left: {dir, front, bend, palm, curl, wrist}}}
  solve(pose){
    const {at,p}=this,turns=this.names.map(()=>null),hips=add(p('Hips'),pose.root??[0,0,0]),H=euler(...(pose.hips??[]))
    const set=(n,q)=>{turns[at[n]]=q}
    set('Hips',H)
    const chest=pose.chest??[0,0,0],head=pose.head??[0,0,0]
    for(const [n,k] of [['Spine',.3],['Spine1',.65],['Spine2',1]])set(n,times(H,euler(...chest.map(v=>v*k))))
    const C=turns[at.Spine2]
    set('Neck',times(C,euler(...head.map(v=>v*.45))))
    set('Head',times(C,euler(...head)))
    for(const side of ['Left','Right']){
      const s=side==='Left'?1:-1,J=n=>p(side+n)
      const socket=add(hips,turn(H,sub(J('UpLeg'),p('Hips'))))
      const f=pose.foot[side],yaw=(f.yaw??7)*s
      // Knees go over the toes; the hinge is square to the plane of thigh and shin.
      const a=len(sub(J('Leg'),J('UpLeg'))),b=len(sub(J('Foot'),J('Leg')))
      let line=sub(f.at,socket),far=len(line)
      const u=unit(line)
      far=clamp(far,Math.abs(a-b)+.01,a+b-5e-4)
      const fore=turn(about(Y,((f.out??0)*s+yaw)*rad),Z),x=(a*a+far*far-b*b)/(2*far),pole=unit(sub(fore,mul(u,dot(fore,u))))
      const knee=add(add(socket,mul(u,x)),mul(pole,Math.sqrt(Math.max(0,a*a-x*x)))),hinge=unit(cross(u,mul(pole,-1)))
      const h=this.hinge[side+'Leg']
      set(side+'UpLeg',frame(sub(J('Leg'),J('UpLeg')),h,sub(knee,socket),hinge))
      set(side+'Leg',frame(sub(J('Foot'),J('Leg')),h,sub(f.at,knee),hinge))
      const foot=times(about(Y,yaw*rad),about(X,(f.pitch??0)*rad))
      set(side+'Foot',foot)
      set(side+'ToeBase',f.toes?times(foot,about(X,-f.toes*rad)):foot)

      const m=pose.arm[side],dir=unit(turn(C,[m.dir[0]*s,m.dir[1],m.dir[2]])),front=unit(turn(C,[m.front[0]*s,m.front[1],m.front[2]])),he=this.hinge[side+'ForeArm']
      const upper=sub(J('ForeArm'),J('Arm')),lower=sub(J('Hand'),J('ForeArm')),ahead=unit(sub(front,mul(dir,dot(front,dir)))),axis=unit(cross(dir,ahead))
      const A=frame(upper,he,dir,axis),F=times(about(axis,(m.bend??0)*rad),A)
      if(m.shrug)set(side+'Shoulder',times(C,about(Z,m.shrug*s*rad)))
      set(side+'Arm',A);set(side+'ForeArm',F)
      // The palm faces the way asked for, as far as the forearm can roll. `roll` says it from the elbow: 0 palm to the biceps' side, 90 to the body, 180 away.
      const along=unit(turn(F,lower)),want=m.roll==null?turn(C,[m.palm[0]*s,m.palm[1],m.palm[2]]):add(mul(turn(about(axis,(m.bend??0)*rad),ahead),Math.cos(m.roll*rad)),mul(axis,s*Math.sin(m.roll*rad))),now=turn(F,this.front[side+'Hand']),flat=v=>unit(sub(v,mul(along,dot(v,along)))),n=flat(now),w=flat(want)
      const roll=clamp(Math.atan2(dot(cross(n,w),along),dot(n,w)),-1.9,1.9)
      let D=times(about(along,roll),F)
      if(m.wrist)D=times(about(unit(cross(turn(D,lower),turn(D,this.front[side+'Hand']))),m.wrist*rad),D)
      set(side+'Hand',D)
      for(const finger of ['Thumb','Index','Middle','Ring','Pinky']){
        // Every joint has its own share, from a hand at rest to a fist, and the thumb comes last (skin/hands.js).
        let q=D
        curled(finger,m.curl??.18,n=>p(side+'Hand'+n),s).forEach((r,k)=>set(`${side}Hand${finger}${k+1}`,q=times(q,r)))
      }
    }
    // Everything not named rides on its parent.
    this.names.forEach((n,i)=>{if(!turns[i])turns[i]=this.parent[i]<0?I:turns[this.parent[i]]})
    return {hips,turns}
  }

  stand(){
    const foot={},arm={}
    for(const side of ['Left','Right']){
      const s=side==='Left'?1:-1,a=this.p(side+'Foot')
      foot[side]={at:[s*.0625*this.tall,a[1],a[2]],yaw:8}
      arm[side]={dir:[.16,-1,-.04],front:[.12,0,1],bend:9,palm:[-1,0,.12],curl:.2}
    }
    // The hips as high as nearly straight knees let them be: people stand with five degrees or so of bend, not with fifteen.
    const [h,k,f]=['LeftUpLeg','LeftLeg','LeftFoot'].map(n=>this.p(n)),far=.9988*(len(sub(k,h))+len(sub(f,k))),to=foot.Left.at
    const rise=to[1]+Math.sqrt(Math.max(0,far*far-(to[0]-h[0])**2-(to[2]-h[2])**2))-h[1]
    return {root:[0,Math.min(0,rise),0],hips:[0,0,0],chest:[0,0,0],head:[0,0,0],foot,arm}
  }

  at_(name,t){return MOVES[name].pose(this,t)}
}

const both=(o,f)=>{for(const s of ['Left','Right'])f(o[s],s==='Left'?1:-1,s)}
// A shift of weight: hips over one foot, the other knee softens.
const lean=(m,p,k)=>{p.root=add(p.root,[k*.036*m.tall,-.006*m.tall*Math.abs(k),0]);p.hips[2]-=k*3.2;p.chest[2]+=k*3.6}

export const MOVES={
  Stand:{seconds:4,pose(m,t){
    const p=m.stand(),b=Math.sin(2*Math.PI*t/4)
    p.chest=[1.2-b*.9,0,0];p.head=[-.6+b*.5,0,0]
    both(p.arm,a=>{a.dir=[.16+.006*b,-1,-.04]})
    return p
  }},
  Turn:{seconds:4,pose(m,t){ // trunk, head and arms swing round over planted feet
    const p=m.stand(),w=2*Math.PI*t/4,a=Math.sin(w),late=Math.sin(w-.35),arms=Math.sin(w-.55)
    lean(m,p,.75*a)
    p.root[1]-=.014*m.tall
    p.hips[1]=26*a;p.chest[1]=30*late;p.head[1]=26*Math.sin(w-.1)
    both(p.arm,(b,s)=>{const k=arms*s;b.dir=[.30+.16*Math.abs(arms),-1,-.05-.32*k];b.bend=18+20*Math.abs(arms);b.palm=[-1,0,.3]})
    both(p.foot,(f,s)=>{f.out=10*a*s})
    return p
  }},
  Arm:{seconds:7,pose(m,t){ // curl the left arm to a fist, let it down, then raise it out and overhead
    const p=m.stand(),c=pulse(t,.3,1.3,1.9,2.8),u=pulse(t,3.2,4.7,5.2,6.6),a=p.arm.Left
    lean(m,p,-.12*u)
    a.bend=9+129*c+10*u
    a.dir=unit(mix([.16,-1,-.04],[.12,-1,.16],c))
    // Out to the side, turning the palm up on the way, then overhead.
    const up=u*168*rad,out=[Math.sin(up)*.97,-Math.cos(up),.18*Math.sin(up)]
    if(u>0)a.dir=unit(mix(a.dir,out,ease(0,.15,u)))
    a.front=mix([.12,0,1],[-.15,.25,1],u)
    a.roll=82-74*ease(0,.7,c)-36*u
    a.curl=.2+.78*ease(.15,.9,c)-.12*u
    a.wrist=14*c
    p.head=[4*c-8*u,18*c+12*u,0];p.chest=[-1.5*u,3*c,-5*u]
    return p
  }},
  Leg:{seconds:6,pose(m,t){ // stand on the right leg, bring the left knee up, fold it back, then squat on both
    const p=m.stand(),up=pulse(t,.5,1.25,2.6,3.2),fold=pulse(t,1.2,1.7,2.1,2.7),down=pulse(t,3.6,4.5,4.8,5.8),f=p.foot.Left,h=m.leg
    const shift=pulse(t,.1,.6,2.9,3.5)
    lean(m,p,-1.5*shift)
    p.root=add(p.root,[-.012*m.tall*shift,-.004*m.tall*shift,0])
    f.at=add(f.at,[-.03*up,h*(.47*up+.02*fold),h*(.34*up-.42*fold)])
    f.pitch=16*up+38*fold
    p.chest=[4*up,0,3*shift]
    if(down){
      p.root=add(p.root,[0,-.50*h*down,-.20*h*down]);p.hips[0]+=36*down;p.chest[0]+=14*down;p.head[0]-=26*down
      both(p.foot,(g,s)=>{g.at=add(g.at,[s*.035*m.tall*0,0,0]);g.out=14*down;g.yaw=8+8*down})
      both(p.arm,a=>{a.dir=unit(mix([.16,-1,-.04],[.12,.02,1],down));a.front=mix([.12,0,1],[-.2,1,.1],down);a.bend=9+16*down;a.palm=mix([-1,0,.12],[-.4,-1,0],down)})
    }
    return p
  }},
  Hop:{seconds:2.6,pose(m,t){ // a small one: about ten centimetres, as long in the air as gravity says
    const p=m.stand(),h=m.leg,g=9.81,high=.10,rise=Math.sqrt(2*g*high),off=.95,dip=.12*h
    const top=.03,met=.022,fall=Math.sqrt(rise*rise+2*g*(top-met)),air=(rise+fall)/g,land=off+air,up=t-off,on=t-land // how high the hips are when the feet leave the floor and when they meet it again, knees a little bent
    let y,lift=0,toe
    if(up<0){ // down, then push off so that the hips leave the ground at the right speed
      const k=clamp((up+.26)/.26)
      y=k>0?-dip+(dip+top)*(k*k*(3-2*k))+rise*.26*(k*k*k-k*k):-dip*ease(.25,.61,t);toe=ease(-.16,0,up)
    }else if(on<0){ // the legs go on straightening for a moment, so the feet are not torn off the floor, and bend again to meet it
      const far=ease(.08,air,up),slow=.022
      y=top+rise*up-.5*g*up*up;lift=Math.max(0,y-top-rise*slow*(1-Math.exp(-up/slow))*(1-far)+(top-met)*far);toe=1-.35*ease(0,air,up)
    }else{ // the ankles give first, then the knees; sink, come up
      const w=8.5,z=.85,d=w*Math.sqrt(1-z*z) // no overshoot, or the knees would snap straight
      y=Math.exp(-z*w*on)*(met*Math.cos(d*on)+(z*w*met-fall)/d*Math.sin(d*on));toe=.65*clamp(1-on/.12)**2
    }
    // The trunk is upright before the feet leave, and bends after them.
    const bow=ease(.25,.61,t)*(1-ease(-.32,.06,up))+.75*ease(-.04,.2,on)*(1-ease(.2,.95,on))
    p.root=add(p.root,[0,y,-.22*bow*dip])
    p.hips[0]=15*bow;p.chest[0]=9*bow;p.head[0]=-12*bow
    both(p.foot,f=>{
      // On tiptoe the ankle turns about the ball of the foot.
      const pitch=38*toe,ball=sub(m.p('LeftToeBase'),m.p('LeftFoot')),q=about(X,pitch*rad),move=sub(ball,turn(q,ball))
      f.at=add(f.at,[0,move[1]+lift,move[2]]);f.pitch=pitch;f.toes=pitch*(1-.75*pulse(up,0,.09,air-.06,air));f.out=8*bow
    })
    const swing=-ease(.25,.6,t)*(1-ease(-.24,.02,up)),fly=pulse(t,off-.2,off+.05,land,land+.35)
    both(p.arm,a=>{a.dir=unit([.2+.16*fly,-1,-.04+.75*swing+.42*fly]);a.bend=12+26*Math.abs(swing)+30*fly})
    return p
  }}
}

// Poses to hold beside photographs of the same person: workspace/studies/pictures, asked for in studies/softbody/pictures.json.
const hold=f=>({seconds:1,pose(m){const p=m.stand();f(p,m);return p}})
// `bend` counts from the resting pose, where the elbow is a little bent already; a photograph shows the angle between the bones.
const elbow=(m,whole)=>{const u=unit(sub(m.p('LeftForeArm'),m.p('LeftArm'))),l=unit(sub(m.p('LeftHand'),m.p('LeftForeArm')));return whole-Math.acos(clamp(dot(u,l),-1))/rad}
export const HELD={
  Elbow90:hold((p,m)=>Object.assign(p.arm.Left,{dir:[.07,-1,.05],front:[0,0,1],bend:elbow(m,92),roll:25,curl:.15})),
  Elbow140:hold((p,m)=>Object.assign(p.arm.Left,{dir:[.07,-1,.28],front:[-.1,.28,1],bend:elbow(m,140),roll:20,curl:.25})),
  Knee120:hold((p,m)=>{const f=p.foot.Left,a=20*rad,b=112*rad-a,thigh=len(sub(m.p('LeftLeg'),m.p('LeftUpLeg'))),shin=len(sub(m.p('LeftFoot'),m.p('LeftLeg'))),h=m.p('LeftUpLeg');f.at=[h[0],h[1]-thigh*Math.cos(a)-shin*Math.cos(b),h[2]+thigh*Math.sin(a)-shin*Math.sin(b)];f.pitch=95;f.yaw=0;p.root=[0,-.004*m.tall,0]}),
  ArmUp:hold(p=>{Object.assign(p.arm.Left,{dir:[.16,1,.06],front:[-.15,-.1,1],bend:6,roll:60,curl:.1});p.chest=[0,0,-3]}),
  Squat:hold((p,m)=>Object.assign(p,MOVES.Leg.pose(m,4.65))),
  Fist:hold(p=>Object.assign(p.arm.Left,{dir:[.3,-.7,.6],front:[-.2,.6,.7],bend:85,palm:[0,0,1],curl:1,wrist:14})),
  HandOpen:hold(p=>Object.assign(p.arm.Left,{dir:[.35,-.8,.5],front:[-.2,.3,1],bend:95,palm:[0,0,-1],curl:-.06,wrist:-18})),
  HandLoose:hold(p=>Object.assign(p.arm.Left,{dir:[.35,-.8,.5],front:[-.2,.3,1],bend:95,palm:[0,0,-1],curl:.3})),
  LookAside:hold(p=>{p.head=[0,-52,0]})
}

/// One movement as evenly spaced frames of turns within each parent, the way an animation file stores it.
export function bake(rig,name,fps=60){
  const m=new Mover(rig),move=MOVES[name]??HELD[name],{seconds}=move,n=Math.round(seconds*fps),J=rig.names.length,times_=new Float32Array(n+1),root=new Float32Array(3*(n+1)),q=new Float32Array(4*J*(n+1))
  for(let f=0;f<=n;f++){
    const {hips,turns}=m.solve(move.pose(m,f===n?0:f/n*seconds))
    times_[f]=f/n*seconds
    root.set(hips,3*f)
    for(let j=0;j<J;j++){
      const k=4*(f*J+j)
      let l=rig.parent[j]<0?turns[j]:times(back(turns[rig.parent[j]]),turns[j])
      if(f){let d=0;for(let i=0;i<4;i++)d+=l[i]*q[k-4*J+i];if(d<0)l=l.map(v=>-v)}
      q.set(l,k)
    }
  }
  return {name,seconds,frames:n+1,times:times_,root,q}
}
