// Do the lips really meet? Measures the surface that is drawn, triangle by triangle, against the moments the recording says they are shut.
// It knows nothing of how the movement was made, so it can catch mistakes in it.

import {animationRoot} from '../animation.js'

export async function gaugeFor(stage,places,request=fetch){
  const path=animationRoot(stage.id)+'/lab/speech/lips.json'
  const reply=await request(path)
  if(!reply.ok)throw Error('Missing lip triangles for '+stage.id)
  return new Gauge(stage,await reply.json(),places)
}

const mm=1000,hyp=Math.hypot
// Least distance between two flat segments; 0 if they cross.
function between(a,b){
  const [p,q]=a,[r,s]=b,side=(u,v,w)=>(v[0]-u[0])*(w[1]-u[1])-(v[1]-u[1])*(w[0]-u[0])
  if(side(p,q,r)*side(p,q,s)<0&&side(r,s,p)*side(r,s,q)<0)return 0
  return Math.min(toLine(p,r,s),toLine(q,r,s),toLine(r,p,q),toLine(s,p,q))
}
function toLine(p,a,b){const dx=b[0]-a[0],dy=b[1]-a[1],l=dx*dx+dy*dy,t=l?Math.min(1,Math.max(0,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/l)):0;return hyp(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy)}

export class Gauge{
  // triangles: lips.json, the body's own triangles of each lip
  constructor(stage,triangles,places){
    this.stage=stage;this.places=places
    this.up=triangles.upper_lip;this.low=triangles.lower_lip
    this.head=stage.skeleton.bones.findIndex(b=>b.name==='Head')
    this.inverse=new stage.T.Matrix4()
    this.bite()
  }
  // The cutting edge of the upper teeth that are on the face now.
  bite(){
    const P=(this.teeth=this.stage.meshes.UpperTeethGums.geometry).attributes.position,all=[]
    for(let i=0;i<P.count;i++)all.push([P.getX(i)*mm,P.getY(i)*mm,P.getZ(i)*mm])
    const near=all.filter(p=>Math.abs(p[0])<9),front=Math.max(...near.map(p=>p[2]))
    this.edge=x=>{const q=near.filter(p=>p[2]>front-6&&Math.abs(p[0]-x)<3.5),y=Math.min(...q.map(p=>p[1])),l=q.filter(p=>p[1]<y+.35);return [y,l.reduce((s,p)=>s+p[2],0)/l.length]}
  }
  // Where a body vertex is now, seen from the skull, mm.
  at(v){
    const s=this.stage.surface,o=s.pose(v),p=(this.v??=new this.stage.T.Vector3()).set(s.p[o],s.p[o+1],s.p[o+2]).applyMatrix4(this.inverse)
    return [p.x*mm,p.y*mm,p.z*mm]
  }
  // The cut through one lip at x: segments in (height, depth).
  cut(triangles,x,seen){
    const out=[],get=v=>{let p=seen.get(v);if(!p){p=this.at(v);seen.set(v,p)}return p}
    for(const t of triangles){
      const p=[get(t[0]),get(t[1]),get(t[2])],hit=[]
      for(let i=0;i<3;i++){const a=p[i],b=p[(i+1)%3];if((a[0]<x)!==(b[0]<x)){const f=(x-a[0])/(b[0]-a[0]);hit.push([a[1]+f*(b[1]-a[1]),a[2]+f*(b[2]-a[2])])}}
      if(hit.length===2)out.push(hit)
    }
    return out
  }
  read(stations=9){
    const {stage,places}=this,seen=new Map()
    if(stage.meshes.UpperTeethGums.geometry!==this.teeth)this.bite()
    this.inverse.fromArray(stage.joints,16*this.head).invert()
    const l=this.at(places.mouthLeft),r=this.at(places.mouthRight),mid=(l[0]+r[0])/2,half=(l[0]-r[0])/2,apart=[],front=[]
    for(let i=0;i<stations;i++){
      const x=mid+half*.84*(2*i/(stations-1)-1),U=this.cut(this.up,x,seen),L=this.cut(this.low,x,seen)
      if(!U.length||!L.length){apart.push(NaN);front.push(NaN);continue}
      let best=1e9
      for(const a of U)for(const b of L){if(best===0)break;best=Math.min(best,between(a,b))}
      apart.push(best)
      front.push(Math.min(...U.flat().map(p=>p[0]))-Math.max(...L.flat().map(p=>p[0]))) // what a camera at mouth height sees between them
    }
    const tooth=[-4,0,4].map(dx=>{ // the lower lip against the cutting edge: distance, negative if the edge is inside the lip
      const x=mid*0+dx,e=this.edge(x),L=this.cut(this.low,x,seen);let d=1e9,top=-1e9
      for(const s of L){d=Math.min(d,toLine(e,...s));const [a,b]=s;if((a[1]<e[1])!==(b[1]<e[1]))top=Math.max(top,a[0]+(e[1]-a[1])/(b[1]-a[1])*(b[0]-a[0]))}
      return top>e[0]?-d:d
    })
    return {apart,front,tooth,width:2*half,gap:Math.max(...apart.filter(Number.isFinite)),seen:Math.max(...front.filter(Number.isFinite))}
  }
}

const pct=(a,q)=>{const s=[...a].sort((x,y)=>x-y);return s.length?s[Math.min(s.length-1,Math.max(0,Math.round(q*(s.length-1))))]:NaN},r=(v,d=2)=>+v.toFixed(d)

// Runs lines frame by frame, without sound, and compares what the lips do with when the recording says they are shut.
export async function audit(play,{takes=null,moods=null,rate=60,touch=.25}={}){
  const {stage,features}=play,sp=stage.others.speech,ex=stage.others.expressions,G=await gaugeFor(stage,ex.face.space.about.places)
  const out={who:stage.id,with:[...features.list.values()].filter(f=>f.state==='on').map(f=>f.topic),shut:[],tuck:[],rate}
  play.hold(true)
  let clock=stage.time
  // A busy computer must not get a feature switched off half way through.
  const tick=dt=>{clock+=dt;for(const f of features.list.values())f.slow=0;stage.before(dt,clock);features.early(dt,clock);stage.pose()}
  for(const take of takes??sp.takes)for(const mood of moods??[take.feel]){
    await sp.ready?.(take)
    sp.show(null);ex.feel(take.face?null:mood);for(let i=0;i<90;i++)tick(1/30) // a filmed face brings its own feeling
    const F=[]
    for(let t=-.45;t<take.seconds+.25;t+=1/rate){sp.show(take,t);tick(1/rate);const m=G.read();F.push({t,gap:m.gap,seen:m.seen,tooth:Math.min(...m.tooth.map(Math.abs)),in:Math.min(...m.tooth),apart:m.apart})}
    sp.show(null)
    const closed=f=>f.gap<=touch
    for(const c of take.shut){
      const mid=(c.shut+c.open)/2,inside=F.filter(f=>f.t>=c.shut-1e-6&&f.t<=c.open),near=inside.length?inside:[F.reduce((a,b)=>Math.abs(b.t-mid)<Math.abs(a.t-mid)?b:a)]
      let i=F.indexOf(near.reduce((a,b)=>b.gap<a.gap?b:a)),a=i,b=i
      const met=closed(F[i])
      if(met){while(a>0&&closed(F[a-1]))a--;while(b<F.length-1&&closed(F[b+1]))b++}
      out.shut.push({take:take.file,mood,sounds:take.sounds.slice(c.sounds[0],c.sounds[1]+1).map(s=>s[0]).join(''),at:c.shut,met,least:F[i].gap,worst:Math.max(...near.map(f=>f.gap)),seen:Math.max(...near.map(f=>f.seen)),share:near.filter(closed).length/near.length,frames:near.length,early:met&&!c.rested?(c.shut-F[a].t)*1000:null,late:met&&!c.final?(F[b].t-c.open)*1000:null})
    }
    for(const [s,a,b] of take.sounds)if(s==='F'||s==='V'){
      const near=F.filter(f=>f.t>=a+.01&&f.t<=b-.01),q=near.length?near:[F.reduce((x,y)=>Math.abs(y.t-(a+b)/2)<Math.abs(x.t-(a+b)/2)?y:x)]
      out.tuck.push({take:take.file,mood,sound:s,at:a,least:Math.min(...q.map(f=>f.tooth)),middle:pct(q.map(f=>f.tooth),.5),deep:Math.min(...q.map(f=>f.in)),lips:Math.max(...q.map(f=>f.seen))})
    }
    await new Promise(f=>{const c=new MessageChannel();c.port1.onmessage=f;c.port2.postMessage(0)}) // let the page breathe. A timer would be slowed down in a hidden tab
  }
  ex.feel(null)
  const S=out.shut,T=out.tuck,early=S.map(s=>s.early).filter(v=>v!==null),late=S.map(s=>s.late).filter(v=>v!==null)
  const on=[...features.list.values()].filter(f=>f.state==='on').map(f=>f.topic)
  if(on.length<out.with.length)throw new Error('A feature dropped out during the check: '+out.with.filter(t=>!on.includes(t)))
  out.sum={closures:S.length,met:S.filter(s=>s.met).length,least_mm:[r(pct(S.map(s=>s.least),.5)),r(Math.max(...S.map(s=>s.least)))],worst_inside_mm:[r(pct(S.map(s=>s.worst),.5)),r(pct(S.map(s=>s.worst),.95)),r(Math.max(...S.map(s=>s.worst)))],daylight_mm:[r(pct(S.map(s=>s.seen),.5)),r(Math.max(...S.map(s=>s.seen)))],held:r(S.reduce((a,s)=>a+s.share,0)/S.length),
    early_ms:[r(pct(early,.05),0),r(pct(early,.5),0),r(pct(early,.95),0)],late_ms:[r(pct(late,.05),0),r(pct(late,.5),0),r(pct(late,.95),0)],
    fv:T.length,tooth_mm:[r(pct(T.map(t=>t.least),.5)),r(pct(T.map(t=>t.least),.95)),r(Math.max(...T.map(t=>t.least)))],tooth_middle_mm:[r(pct(T.map(t=>t.middle),.5)),r(Math.max(...T.map(t=>t.middle)))],inside_mm:r(Math.min(...T.map(t=>t.deep)))}
  return out
}
