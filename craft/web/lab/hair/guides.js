// The guide hairs: feeds the solver (hair.rs) with where head, shoulders and air are, once a frame.

import * as T from 'three'

const ROOMS={knobs:0,rest:1,start:2,trait:3,guide:4,side:5,bones:6,field:7,skin:8,skinUp:9,skinRing:10,air:11,out:12,outSide:13,near:14,wall:15,lead:16,hand:17}
const KNOBS={gravity:0,drag:1,pace:2,rub:3,top:4,together:5,stiff:6,hold:7,calm:8,least:9,cushion:10,volume:11,angles:12,grip:13}
const HANDS=4 // fingers and brushes that can be in her hair at once
const AIR=[6,7,6] // samples of the wind across the hair

// How far the stage's plain suit stands off each point of the skin, metres. Underwear that is part of the body is in its shape already.
export function suitHeight({surface,touch,uniforms}){
  const out=new Float32Array(surface.count),map=touch?.clothMap?.image,side=map?.height,N=surface.normal,half=T.DataUtils.fromHalfFloat
  for(let v=0;v<out.length;v++){
    const o=side>1?4*(2*side*Math.floor(v/side)+v%side):-1
    out[v]=o<0?.0014*(touch?.inside?.[v]>.002):Math.max(0,half(map.data[o])*N[3*v]+half(map.data[o+1])*N[3*v+1]+half(map.data[o+2])*N[3*v+2])
  }
  return {at:out,get worn(){return uniforms.suitKept?.value>.5?0:uniforms.suit?.value??0}}
}

export class Guides{
  static async load(stage,data){
    const bytes=await fetch(new URL('./hair.wasm',import.meta.url)).then(r=>r.arrayBuffer())
    return new Guides((await WebAssembly.instantiate(bytes,{})).instance.exports,stage,data)
  }

  constructor(raw,stage,data){
    const about=data.scalp,A=data.arrays,n=this.count=about.guides,p=this.points=about.points
    this.raw=raw;this.stage=stage;this.about=about
    this.held={}
    const pad=(a,k)=>{const m=a.length/k,o=new Float32Array(4*m);for(let i=0;i<m;i++)for(let c=0;c<k;c++)o[4*i+c]=a[k*i+c];return o}
    this.skinPoint=A['skin.point'];this.skinVertex=A['skin.vertex']
    const near=this.skinVertex.length
    this.put('knobs',new Float32Array(32))
    this.put('rest',pad(A['guide.rest'],3))
    this.put('start',pad(A['guide.start'],3))
    this.put('trait',Float32Array.from(A['guide.trait'],T.DataUtils.fromHalfFloat))
    this.put('guide',pad(A['guide.look'],2))
    this.put('side',pad(A['guide.side'],3))
    this.put('bones',new Float32Array(32))
    this.put('field',A.field)
    this.put('skin',new Float32Array(4*near))
    this.put('skinUp',new Float32Array(4*near))
    this.put('skinRing',Uint32Array.from(A['skin.ring']))
    this.put('near',Uint32Array.from(A['guide.near']))
    this.put('air',new Float32Array(4*AIR[0]*AIR[1]*AIR[2]))
    this.put('out',new Float32Array(4*n*p))
    this.put('outSide',new Float32Array(4*n*p))
    this.put('wall',new Float32Array(4*n*p))
    // A phone works out a third of the guides; each of the others keeps its own shape and moves with the nearest of those.
    this.put('lead',Uint32Array.from(A['guide.lead']))
    this.put('hand',new Float32Array(12*HANDS))
    this.sticks=Array(HANDS).fill(null)
    this.solved=stage.tier==='phone'?about.leaders:n
    raw.ready(this.solved,p,near)
    // How high in the pile a point lies, and whether it lies on the head, travel with the drawn positions.
    const rank=A['guide.rank'],out=this.view('out'),side=this.view('outSide')
    for(let i=0;i<n*p;i++){out[4*i+3]=T.DataUtils.fromHalfFloat(rank[2*i]);side[4*i+3]=T.DataUtils.fromHalfFloat(rank[2*i+1])}
    this.usual={...about.knobs}
    this.set(this.usual)
    if(this.usual.angles)raw.reshape()
    const k=this.view('knobs'),f=about.field
    k.set(f.corner,16);k[19]=f.cell;k.set(f.count,20)
    this.bones=['Head','Neck'].map(b=>{const i=stage.skeleton.bones.findIndex(x=>x.name===b);return {bone:stage.skeleton.bones[i],unbind:stage.skeleton.boneInverses[i]}})
    this.suit=suitHeight(stage)
    this.head=new T.Matrix4()
    this.low=new T.Vector3();this.high=new T.Vector3()
    this.tick=0
    this.wet=0
    const tex=name=>{const t=new T.DataTexture(this.view(name),p,n,T.RGBAFormat,T.FloatType);t.needsUpdate=true;return t}
    this.place=tex('out');this.sides=tex('outSide');this.walls=tex('wall')
    this.reset()
  }

  put(name,a){
    const at=this.raw.room(ROOMS[name],a.length)
    this.held[name]={at,length:a.length,kind:a.constructor}
    this.view(name).set(a)
  }
  view(name){const h=this.held[name];return new h.kind(this.raw.memory.buffer,h.at,h.length)}
  set(knobs){const v=this.view('knobs');for(const k in knobs)v[KNOBS[k]]=knobs[k]}

  look(all){
    const {stage,skinPoint,skinVertex}=this,skin=this.view('skin'),up=this.view('skinUp'),bones=this.view('bones'),flesh=stage.others?.softbody
    this.bones.forEach((b,i)=>{M.multiplyMatrices(b.bone.matrixWorld,b.unbind);M.toArray(bones,16*i);if(!i)this.head.copy(M)})
    // The flesh gives its points fresh every frame; without it the stage poses each vertex on request.
    if(flesh?.point&&flesh.normal){
      const {point,normal}=flesh
      for(let i=0;i<skinPoint.length;i++){const a=4*i,b=4*skinPoint[i];if(!(point[b]*point[b+1]*point[b+2]<1e9))continue;for(let c=0;c<3;c++){skin[a+c]=point[b+c];up[a+c]=normal[b+c]}}
    }else{
      const s=stage.surface,turn=this.tick%4
      for(let i=0;i<skinVertex.length;i++){
        const v=skinVertex[i],o=s.pose(v),a=4*i
        if(!(s.p[o]*s.p[o+1]*s.p[o+2]<1e9))continue // a point the flesh lost must not take the hair with it
        skin[a]=s.p[o];skin[a+1]=s.p[o+1];skin[a+2]=s.p[o+2]
        if(all||i%4===turn){s.facing(v,N);up[a]=N[0];up[a+1]=N[1];up[a+2]=N[2]}
      }
    }
    this.cover(all,skin,up)
  }

  // Hair rests on what is worn, not on the skin beneath it: the stage's suit, or the points of real clothes nearest to each point of skin.
  cover(all,skin,up){
    const {stage,skinVertex}=this,n=skinVertex.length,worn=this.suit.worn,wear=stage.others?.clothing,cloth=wear?.dresser?.solver?.at,laid=wear?.uniforms?.laid?.value
    if(worn>0)for(let i=0;i<n;i++){const h=this.suit.at[skinVertex[i]]*worn;if(h>0){const a=4*i;skin[a]+=up[a]*h;skin[a+1]+=up[a+1]*h;skin[a+2]+=up[a+2]*h}}
    if(!cloth?.length||laid){this.under=null;return}
    const first=!this.under
    this.under??=new Int32Array(n).fill(-1)
    const ranges=wear.head.garments.filter((g,k)=>wear.on[k]).map(g=>g.points)
    // Cloth slides, so a few points look around again each frame, and all of them after a jump.
    for(let k=0,m=first||all?n:10;k<m;k++){
      const i=this.seek=((this.seek??-1)+1)%n,a=4*i,x=skin[a],y=skin[a+1],z=skin[a+2]
      let best=.0009,at=-1
      for(const [p,q] of ranges)for(let j=4*p;j<4*q;j+=4){const d=(cloth[j]-x)**2+(cloth[j+1]-y)**2+(cloth[j+2]-z)**2;if(d<best){best=d;at=j}}
      this.under[i]=at
    }
    for(let i=0;i<n;i++){
      const j=this.under[i],a=4*i
      if(j<0)continue
      const x=cloth[j]-skin[a],y=cloth[j+1]-skin[a+1],z=cloth[j+2]-skin[a+2],over=x*up[a]+y*up[a+1]+z*up[a+2]
      // Cloth covers what is straight beneath it. Just above a collar the nearest cloth is its rim, off to the side.
      const aside=Math.sqrt(Math.max(0,x*x+y*y+z*z-over*over)),h=(over+.001)*Math.min(1,Math.max(0,(.014-aside)/.005))
      if(h>0&&h<.03){skin[a]+=up[a]*h;skin[a+1]+=up[a+1]*h;skin[a+2]+=up[a+2]*h}
    }
  }

  breeze(){
    const {wind}=this.stage,k=this.view('knobs')
    if(!wind||wind.calm){k[28]=0;return}
    const air=this.view('air'),low=this.low,cell=Math.max(...['x','y','z'].map((c,i)=>(this.high[c]-low[c]+.04)/(AIR[i]-1)))
    k[24]=low.x-.02;k[25]=low.y-.02;k[26]=low.z-.02;k[27]=cell;k.set(AIR,28)
    let a=0
    for(let z=0;z<AIR[2];z++)for(let y=0;y<AIR[1];y++)for(let x=0;x<AIR[0];x++,a+=4){
      wind.at(P.set(k[24]+x*cell,k[25]+y*cell,k[26]+z*cell),W)
      air[a]=W.x;air[a+1]=W.y;air[a+2]=W.z
    }
  }

  bounds(){
    const o=this.view('out'),n=this.count*this.points
    let a=1e9,b=1e9,c=1e9,d=-1e9,e=-1e9,f=-1e9
    for(let i=0;i<4*n;i+=4){const x=o[i],y=o[i+1],z=o[i+2];if(x<a)a=x;if(x>d)d=x;if(y<b)b=y;if(y>e)e=y;if(z<c)c=z;if(z>f)f=z}
    this.low.set(a,b,c);this.high.set(d,e,f)
  }

  // What touches the hair: a rounded stick of the stage from `from` to `to`, `radius` metres thick, to which hair clings a little (`cling`, 0 to 1). Whoever moves one says where it is before every step,
  // and null when it is gone. Hair stays where it was put, until restyle().
  touch(i,stick){this.sticks[i]=stick?{was:this.sticks[i]?.now,now:[...stick.from.toArray(),...stick.to.toArray()],radius:stick.radius,cling:stick.cling??.4}:null}
  hands(dt){
    const v=this.view('hand')
    this.sticks.forEach((s,i)=>{
      const a=12*i;v[a+7]=s?1:0
      if(!s)return
      const go=c=>s.was?((s.now[c]+s.now[3+c])-(s.was[c]+s.was[3+c]))/2/dt:0
      v.set([s.now[0],s.now[1],s.now[2],s.radius,s.now[3],s.now[4],s.now[5],1,go(0),go(1),go(2),s.cling],a)
      s.was=s.now
    })
  }
  restyle(){this.sticks.fill(null);this.raw.reshape();this.reset()}

  // Everything back to the style, on the body as it stands now, then a moment to hang.
  reset(seconds=.6){
    this.look(true)
    this.raw.reset()
    if(this.solved<this.count)this.raw.follow(this.count)
    this.bounds()
    this.view('knobs')[28]=0
    for(let i=0;i<seconds*60;i++)this.raw.frame(1/60)
    this.show()
  }

  // Hand the new shape to the graphics card. Memory that grew has moved, so look it up again.
  show(){
    if(this.solved<this.count)this.raw.follow(this.count)
    this.bounds()
    for(const [t,name] of [[this.place,'out'],[this.sides,'outSide'],[this.walls,'wall']]){
      if(t.image.data.buffer!==this.raw.memory.buffer)t.image.data=this.view(name)
      t.needsUpdate=true
    }
  }

  step(dt){
    this.tick++
    // A cut to another pose or a long pause would throw the hair; start it from its style instead.
    const h=this.bones[0].bone.matrixWorld.elements,w0=this.was,far=w0?Math.hypot(h[12]-w0[12],h[13]-w0[13],h[14]-w0[14]):0
    // Nobody turns a head by 2,000 degrees a second: that is a cut too, and hair carried along would wind round the neck.
    let same=0;if(w0)for(const c of [0,4,8])same+=(h[c]*w0[c]+h[c+1]*w0[c+1]+h[c+2]*w0[c+2])/(Math.hypot(h[c],h[c+1],h[c+2])*Math.hypot(w0[c],w0[c+1],w0[c+2])||1)
    const turned=w0?Math.acos(Math.max(-1,Math.min(1,(same-1)/2))):0
    this.was=h.slice()
    if(far>.25||turned>Math.max(.3,35*dt))return this.reset(.3)
    // The solver divides by the step, so a tiny one (a moment drawn again, two frames close together) would throw the hair: time is gathered until there is enough of it.
    this.owed=(this.owed??0)+(dt>0?dt:0)
    if(this.owed<.002)return
    dt=this.owed;this.owed=0
    const w=this.wet,u=this.usual
    this.set({drag:u.drag*(1-.65*w),calm:u.calm*(1+3*w),stiff:u.stiff*(1-.5*w),volume:u.volume*(1-.6*w),together:u.together*(1+2*w),rub:u.rub*(1+w)})
    this.look()
    this.breeze()
    this.hands(dt)
    this.raw.frame(dt)
    this.show()
  }

  dispose(){this.place.dispose();this.sides.dispose();this.walls.dispose()}
}
const M=new T.Matrix4(),N=[0,0,0],P=new T.Vector3(),W=new T.Vector3()
