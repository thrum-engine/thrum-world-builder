// What a finger does to the skin: a dent under it, a pull that follows it, and a wobble when it lets go.
// This is the stage's stand-in until real tissue takes over. It works everywhere on the body, the face included, and costs one texture read a vertex.

import {GRAB,GRIP,PRESS,forceOf,radiusAt} from './finger.js'
import {Tissue,press,slide} from './tissue.js'
import {SUIT_MOVE,SUIT_PARS} from './suit.js'

const pars=`
uniform sampler2D stageGrip,stageBody,stageCloth;
uniform vec3 noseOrigin,noseSize,noseBend;
uniform vec4 handRest[2];  // resting point, reach
uniform vec4 handPull[2];  // pull in the world, depth of the dent
uniform vec4 handAim[2];   // the way the finger pushes, its radius
uniform vec4 airHit,airAim; // where the dryer strikes and how fast; its direction and width
uniform float airBeat,squeezeOn;
`
// \`transformed\` is in the world here, because the character stands at the origin. \`bend\` is what the change does to the normal.
// Same limit on relative extension as DRAWN in softbody/flesh.rs.
const STRAIN=.7,MAX_PULL=1.25
const AIR_WAVE=260 // a crest every 24 mm
const code=`
{
  ivec2 cell=ivec2(gl_VertexID%STAGE_SIDE,gl_VertexID/STAGE_SIDE);
  vec2 grip=texelFetch(stageGrip,cell,0).xy;
  if(dot(noseBend,noseBend)>0.){
    vec3 n=(position-noseOrigin)/noseSize;
    float d=length(n),s=clamp((1.-d)/.8,0.,1.);
    transformed+=noseBend*s*s*(3.-2.*s);
    vec3 grad=turn*(n/noseSize)*(-7.5*s*(1.-s)/max(d,1e-6));
    bend+=grad*dot(noseBend,facing)/max(.25,1.+dot(noseBend,grad));
  }
  for(int i=0;i<2;i++){
    float gate=grip[i];
    if(gate<=0.||handRest[i].w<=0.)continue;
    vec3 r=position-handRest[i].xyz;float d=length(r),R=handRest[i].w;
    if(d>=R)continue;
    float x=d/R,q=1.-x*x,f=q*q*q*gate,slope=-6.*x*q*q/R*gate;
    vec3 away=turn*(r/max(d,1e-5)),P=handPull[i].xyz,A=handAim[i].xyz;
    transformed+=P*f;bend+=away*slope*dot(P,facing);
    // A fingertip: a round hollow with the skin rising a little around it.
    // Two Gaussians of equal integrated volume. No raised ring in the
    // middle of the pad. Both displacement and slope start smoothly.
    float a=handAim[i].w,s=d/a,e=exp(-s*s),h=handPull[i].w,rim=exp(-.25*s*s);
    transformed+=A*h*(4.*e-rim)*gate/3.;
    bend+=away*dot(A,facing)*h*gate*s*(-8.*e+.5*rim)/(3.*a);
  }
  vec4 own=texelFetch(stageBody,cell,0); // squeezed in by clothes; inside the painted suit; how far it gives, in metres
  if(airHit.w>4.){ // soft skin shivers where a hard stream of air strikes it
    vec3 r=transformed-airHit.xyz;float d=length(r),k=d/airAim.w;
    if(k<2.6){
      float s=airHit.w*airHit.w*.0025*own.z*smoothstep(0.,.45,-dot(facing,airAim.xyz)),e=exp(-k*k),f=exp(-.7*k*k),a=d*AIR_WAVE-airBeat;
      transformed+=airAim.xyz*s*(.10*e+.045*f*sin(a));
      bend+=r/max(d,1e-5)*dot(airAim.xyz,facing)*s*(.045*f*AIR_WAVE*cos(a)-.2*k/airAim.w*e);
    }
  }
  transformed-=facing*own.x*squeezeOn;
  STAGE_SUIT
}`

// Pressed skin pales because the blood is pushed out of it; let go, it comes back and overshoots.
const tint=uniforms=>s=>{
  Object.assign(s.uniforms,uniforms)
  s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
uniform vec3 noseOrigin,noseSize,noseBend;
uniform vec4 handRest[2];uniform vec4 handPull[2];uniform vec4 handAim[2];uniform vec2 handBlood;`)
    .replace('#include <color_fragment>',`for(int i=0;i<2;i++){
  if(handRest[i].w<=0.)continue;
  float d=length(vStageRest-handRest[i].xyz),a=handAim[i].w*1.15,pale=clamp(handPull[i].w*160.,0.,1.)*exp(-d*d/(a*a)),red=handBlood[i]*exp(-d*d/(a*a*3.4))*(1.-pale);
  diffuseColor.rgb*=mix(vec3(1.),vec3(1.02,1.12,1.13),pale*(1.-cloth))*mix(vec3(1.),vec3(1.02,.80,.79),red*(1.-cloth));
}
#include <color_fragment>`)
}

export class Touch{
  constructor(stage){
    const {T,surface}=stage,n=surface.count,side=Math.ceil(Math.sqrt(n))
    Object.assign(this,{stage,side})
    this.grip=new Uint8Array(2*side*side)
    this.gripMap=new T.DataTexture(this.grip,side,side,T.RGFormat,T.UnsignedByteType)
    this.own=new Uint16Array(4*side*side)
    this.ownMap=new T.DataTexture(this.own,side,side,T.RGBAFormat,T.HalfFloatType)
    this.clothMap=new T.DataTexture(new Uint16Array(4),1,1,T.RGBAFormat,T.HalfFloatType)
    const field=stage.body?.userData?.tissue
    const tissue=this.tissue=field?new Tissue(stage,field):null
    this.soft=tissue?.limit??new Float32Array(n)
    for(let v=0;v<n;v++){
      if(!tissue)this.soft[v]=stage.give?stage.give[v]===255?0:stage.give[v]/1000:.012
      this.own[4*v+2]=T.DataUtils.toHalfFloat(this.soft[v])
    }
    this.gripMap.needsUpdate=this.ownMap.needsUpdate=true
    const vec=()=>({value:[new T.Vector4(0,0,0,0),new T.Vector4(0,0,0,0)]}) // three.js begins with w = 1, which would be a hand pressed on the whole body
    this.uniforms={stageGrip:{value:this.gripMap},stageBody:{value:this.ownMap},stageCloth:{value:this.clothMap},handRest:vec(),handPull:vec(),handAim:vec(),handBlood:{value:new T.Vector2()},airHit:{value:new T.Vector4()},airAim:{value:new T.Vector4(0,0,-1,.05)},airBeat:{value:0},suit:stage.uniforms.suit,suitKept:stage.uniforms.suitKept,suitCut:{value:0},squeezeOn:{value:1}}
    Object.assign(this.uniforms,{noseOrigin:{value:tissue?.center??new T.Vector3()},noseSize:{value:tissue?.radii??new T.Vector3(1,1,1)},noseBend:{value:tissue?.nose??new T.Vector3()}})
    this.gates=[0,1].map(()=>({list:new Uint32Array(n),n:0}))
    this.hands=[0,1].map(()=>({on:false,kind:'press',topic:null,point:new T.Vector3(),from:new T.Vector3(),normal:new T.Vector3(0,0,1),pull:new T.Vector3(),
      radius:.009,depth:0,bone:null,uv:new T.Vector2(),hit:null,held:0,give:0,V:new T.Vector3(),v:0,flush:0}))
    this.enabled=true
    const data=new Float32Array(n)
    this.tight=0 // the deepest squeeze anywhere, metres
    this.squeeze={data,changed:()=>{
      let most=0
      for(let v=0;v<n;v++){this.own[4*v]=T.DataUtils.toHalfFloat(data[v]);if(data[v]>most)most=data[v]}
      this.tight=most;this.ownMap.needsUpdate=true
    }}
    stage.deform('touch',{uniforms:this.uniforms,pars:pars+SUIT_PARS,code:code.replace('STAGE_SUIT',()=>SUIT_MOVE).replaceAll('STAGE_SIDE',String(side)).replaceAll('AIR_WAVE',AIR_WAVE.toFixed(1))})
    stage.patch(stage.body,'touch',tint(this.uniforms))
    surface.extra=(v,p,o)=>this.move(v,p,o)
  }

  // inside: metres inside the nearest hem. off: where the cloth stands off the resting skin. face: which way it faces there.
  setSuit({inside,off,face}){
    const {T,surface}=this.stage,h=T.DataUtils.toHalfFloat,n=inside.length,side=this.side
    this.inside=inside
    for(let v=0;v<n;v++)this.own[4*v+1]=h(Math.max(-1,Math.min(1,inside[v])))
    this.ownMap.needsUpdate=true
    this.uniforms.suitCut.value=off?1:0
    if(!off)return
    // Two pictures in one, side by side: where the cloth stands, and how its direction differs from the skin's.
    const data=new Uint16Array(8*side*side),N=surface.normal
    for(let v=0;v<n;v++){
      if(inside[v]<-.004)continue
      const o=4*(2*side*Math.floor(v/side)+v%side),q=o+4*side,k=3*v
      for(let d=0;d<3;d++){data[o+d]=h(off[k+d]);data[q+d]=h(N[k+d]-face[k+d])}
    }
    this.clothMap.dispose()
    this.clothMap=this.uniforms.stageCloth.value=new T.DataTexture(data,2*side,side,T.RGBAFormat,T.HalfFloatType)
    this.clothMap.needsUpdate=true
  }

  // How far the skin gives here, in metres of pull. Authored per vertex where the body model's regions are known, else guessed from the bone.
  giveAt(hit){
    const {surface,skeleton,give}=this.stage,I=surface.index,t=3*hit.tri
    if(this.tissue||give){
      const a=this.soft[I[t]],b=this.soft[I[t+1]],c=this.soft[I[t+2]]
      // The seam inherits its outside response. A lining by itself is not a grip.
      const u=a?1-hit.b1-hit.b2:0,v=b?hit.b1:0,w=c?hit.b2:0
      return u+v+w>0?(u*a+v*b+w*c)/(u+v+w):0
    }
    const bone=skeleton.bones[surface.skinIndex[4*I[t]]].name
    return /Hand|Foot|Toe/.test(bone)?.005:/Head|Eye/.test(bone)?.012:/Jaw|Neck/.test(bone)?.016:/ForeArm|Leg$/.test(bone)?.011:.02
  }

  take(i,hit,ray){
    const h=this.hands[i],{surface,skeleton}=this.stage,u=this.uniforms
    this.clear(i)
    const give=this.giveAt(hit)
    if(!give){
      h.on=false;h.topic=h.hit=null
      u.handRest.value[i].w=0;u.handPull.value[i].set(0,0,0,0)
      return
    }
    Object.assign(h,{on:true,kind:'press',topic:'body',hit:{tri:hit.tri,b1:hit.b1,b2:hit.b2},held:0,give,newtons:undefined,depth:0,v:0})
    h.from.set(hit.x,hit.y,hit.z)
    h.point.copy(h.from)
    h.normal.set(hit.nx,hit.ny,hit.nz)
    h.pull.set(0,0,0)
    h.V.set(0,0,0)
    const uv=surface.uvAt(hit,[0,0])
    h.uv.set(uv[0],uv[1])
    h.bone=skeleton.bones[surface.skinIndex[4*surface.index[3*hit.tri]]]
    h.site=this.tissue?.sample(h.hit)
    const most=(h.site?1:MAX_PULL)*h.give
    // The steepest slope of (1-x²)³ over [0,1] is 96/(25√5).
    const reach=Math.max(.018+2.1*h.give,most*96/(25*Math.sqrt(5)*STRAIN)),gate=this.gates[i]
    // Push along the finger, but never flatter to the skin than 45 degrees.
    const A=u.handAim.value[i],d=ray.direction,n=h.normal,k=Math.min(0,d.dot(n)+.7)
    h.radius=radiusAt(0)
    A.set(d.x-n.x*(k+.35),d.y-n.y*(k+.35),d.z-n.z*(k+.35),h.radius)
    const l=Math.hypot(A.x,A.y,A.z)||1;A.x/=l;A.y/=l;A.z/=l
    const c=surface.spread(hit,reach,(v,s,share)=>{
      // Store just the difference from the analytic radial brush so the
      // vertex shader can still evaluate the dent and its normal.
      const across=1-(s/reach)**2
      gate.list[gate.n++]=v
      this.grip[2*v+i]=Math.round(255*Math.min(1,share/(across**3)))
    },(this.tissue||this.stage.give)?{soft:this.soft,give:h.give,most,strain:STRAIN}:null)
    this.gripMap.needsUpdate=true
    u.handRest.value[i].set(c[0],c[1],c[2],reach)
    if(h.site)this.tissue.engage(h.site,u.handRest.value[i])
    u.handPull.value[i].set(0,0,0,0)
    this.live=true
  }

  // A press follows the triangle first. Only the visitor's screen travel
  // stretches it. Measure the drag at its current depth as the head moves.
  follow(i,camera,dx,dy){
    const h=this.hands[i]
    if(!h?.on||!h.hit)return
    const base=this.base(h,this.anchor??=new this.stage.T.Vector3())
    const p=(this.goal??=new this.stage.T.Vector3()).copy(base).project(camera)
    p.x+=dx;p.y+=dy
    this.drag(i,p.unproject(camera),base)
  }

  // The finger wants to be at this point in the world.
  drag(i,point,anchor){
    const h=this.hands[i]
    if(!h.on)return
    h.point.copy(point)
    if(h.kind==='press'&&h.point.distanceTo(anchor??h.from)>.0035)h.kind='pull'
  }

  drop(i){const h=this.hands[i];if(h.on){h.on=false;h.topic=null;h.flush=1}}

  clear(i){const g=this.gates[i];for(let k=0;k<g.n;k++)this.grip[2*g.list[k]+i]=0;g.n=0;this.gripMap.needsUpdate=true}

  // Where the held bit of skin would be if nobody held it.
  base(h,out){
    const {surface}=this.stage,extra=surface.extra
    if(!h.hit)return out.copy(h.from)
    surface.extra=null
    surface.moved()
    try{
      const q=surface.place({...h.hit})
      return out.set(q.x,q.y,q.z)
    }finally{surface.extra=extra;surface.moved()}
  }

  step(dt){
    if(!this.live)return
    const u=this.uniforms,{T}=this.stage,want=this.want??=new T.Vector3(),base=this.root??=new T.Vector3()
    let busy=false
    this.hands.forEach((h,i)=>{
      const rest=u.handRest.value[i],P=u.handPull.value[i]
      if(!rest.w)return
      let depth=0
      want.set(0,0,0)
      if(h.on&&this.enabled){
        h.held+=dt
        want.copy(h.point).sub(this.base(h,base))
        const into=want.dot(h.normal);if(into<0)want.addScaledVector(h.normal,-into) // a finger pulls skin along or away, never into the bone
        // The further it is pulled, the harder it resists.
        const far=want.length(),m=h.site,force=forceOf(h),A=u.handAim.value[i]
        h.radius=radiusAt(force)
        A.w=h.radius
        if(m){
          this.tissue.state(m,h)
          this.tissue.load(m,A,want,force)
          const limit=h.give*Math.sqrt(Math.max(0,1.7**2-(1+m.strain)**2)/(1.7**2-1))
          if(far>1e-6)want.multiplyScalar(slide(m,far,h.radius,limit,m.work,m.taut,m.strain)/far)
          depth=press(m,force,h.radius,m.work,m.taut,m.strain)
          A.w=Math.hypot(h.radius,Math.min(h.radius,m.fat+m.muscle))
        }else{
          const most=h.give*MAX_PULL
          if(far>1e-6)want.multiplyScalar(most*Math.tanh(far/(most+GRAB/GRIP))/far)
          depth=.42*h.give*force/PRESS
        }
        if(!m&&h.kind==='press')want.multiplyScalar(.35)
        // Where the physical solver carries the pinch, keep only the local
        // fingertip dent. Do this every draw, independently of worker cadence.
        if(this.solved?.(h)){
          want.set(0,0,0)
          depth=Math.min(depth,.0016)
        }
      }
      // Skin close to a firm backing returns quickly, with little
      // moving mass. Deep free fat can keep swinging after release.
      const w=h.on?70:h.site?.omega??2*Math.PI*(4.6+.05/Math.max(.006,h.give))
      const z=h.on?1:h.site?.damp??.17,steps=Math.ceil(dt/.004),s=dt/steps
      for(let k=0;k<steps;k++){
        for(const a of ['x','y','z']){h.V[a]=(h.V[a]+s*w*w*(want[a]-P[a]))/(1+2*z*w*s+w*w*s*s);P[a]+=s*h.V[a]}
        h.v=(h.v+s*w*w*(depth-P.w))/(1+2*(h.on?1:Math.max(.4,z))*w*s+w*w*s*s);P.w+=s*h.v
      }
      h.pull.set(P.x,P.y,P.z)
      h.depth=P.w
      h.flush=h.on?Math.min(1,h.flush+dt*2):h.flush*Math.exp(-dt/1.1)
      u.handBlood.value.setComponent(i,h.flush)
      if(!h.on&&h.pull.length()+Math.abs(P.w)<4e-5&&h.V.length()<4e-3&&h.flush<.02){this.clear(i);rest.w=0;P.set(0,0,0,0)}
      else busy=true
    })
    this.tissue?.advance(dt)
    this.live=busy||!!this.tissue?.nose.lengthSq()
  }

  // The dryer's stream, as the wind has it this frame.
  blown(wind,dt){
    const u=this.uniforms,H=wind.uniforms.windHit.value,J=wind.uniforms.windJet.value
    u.airHit.value.copy(H)
    u.airAim.value.set(wind.uniforms.windAim.value.x,wind.uniforms.windAim.value.y,wind.uniforms.windAim.value.z,Math.max(.03,.17*Math.hypot(H.x-J.x,H.y-J.y,H.z-J.z)))
    u.airBeat.value=(u.airBeat.value+dt*2*Math.PI*(9+2.5*Math.sin(5*this.stage.time)))%6283.185307
    this.airy=H.w>4
  }

  // The same movement on the CPU, for whatever stands on the skin.
  move(v,p,o){
    if(this.tight&&this.uniforms.squeezeOn.value){const k=this.squeeze.data[v];if(k){const n=this.stage.surface.facing(v,this.n??=[0,0,0]);p[o]-=n[0]*k;p[o+1]-=n[1]*k;p[o+2]-=n[2]*k}}
    if(this.airy){
      const u=this.uniforms,H=u.airHit.value,A=u.airAim.value,x=p[o]-H.x,y=p[o+1]-H.y,z=p[o+2]-H.z,d=Math.hypot(x,y,z),k=d/A.w
      if(k<2.6){
        const n=this.stage.surface.facing(v,this.n??=[0,0,0]),c=Math.min(1,Math.max(0,-(n[0]*A.x+n[1]*A.y+n[2]*A.z)/.45)),s=H.w*H.w*.0025*this.soft[v]*c*c*(3-2*c),m=s*(.10*Math.exp(-k*k)+.045*Math.exp(-.7*k*k)*Math.sin(d*AIR_WAVE-u.airBeat.value))
        p[o]+=A.x*m;p[o+1]+=A.y*m;p[o+2]+=A.z*m
      }
    }
    if(!this.live)return
    this.tissue?.move(v,p,o)
    const u=this.uniforms,R=this.stage.surface.position
    for(let i=0;i<2;i++){
      const g=this.grip[2*v+i]/255,rest=u.handRest.value[i]
      if(!g||!rest.w)continue
      const d=Math.hypot(R[o]-rest.x,R[o+1]-rest.y,R[o+2]-rest.z)
      if(d>=rest.w)continue
      const q=1-(d/rest.w)**2,f=q*q*q*g,P=u.handPull.value[i],A=u.handAim.value[i],s=d/A.w,e=P.w*g*(4*Math.exp(-s*s)-Math.exp(-.25*s*s))/3
      p[o]+=P.x*f+A.x*e;p[o+1]+=P.y*f+A.y*e;p[o+2]+=P.z*f+A.z*e
    }
  }
}
