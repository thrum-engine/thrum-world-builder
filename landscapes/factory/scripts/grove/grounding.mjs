// The same physical edge can be split by a UV seam or normal discontinuity.
// Recover contact edges from indexed solids, independent of authoring tools.
import assert from 'node:assert/strict'
import {Euler,Matrix4,Vector3 as Point} from 'three'

// The root end is the low ring even if a reduced or leaning snag tips it.
// Recover only edges whose endpoints are both below half the embedment.
export function footEdges(vertices,indices){
  let low=Infinity
  for(let i=1;i<vertices.length;i+=3)low=Math.min(low,vertices[i])
  assert(low<0,'Expected an embedded trunk')
  // Geometry optimisation can reorder triangles, swap their start index
  // or split a UV seam. The same physical rim must have the same ordering
  // for placement and floating-point sampling in every build.
  const edges=new Map()
  for(let i=0;i<indices.length;i+=3)for(let k=0;k<3;k++){
    const a=3*indices[i+k],b=3*indices[i+(k+1)%3]
    if(Math.max(vertices[a+1],vertices[b+1])>low*.5)continue
    const l=Array.from(vertices.slice(a,a+3)),r=Array.from(vertices.slice(b,b+3))
    const u=l.join('/'),v=r.join('/')
    if(u===v)continue
    if(u<v)edges.set(u+','+v,[l,r])
    else edges.set(v+','+u,[r,l])
  }
  assert(edges.size>=3,'Missing base edges')
  return [...edges.keys()].sort().map(key=>edges.get(key))
}

// The vertical difference is affine inside each floor triangle. Check
// the exact edge crossings at x, z and x-z grid lines as well as vertices.
export function rimHeight(vertices,pose,nav,height){
  const [ox,oz]=nav.origin,s=nav.step
  const p=new Point(),q=new Point(),v=new Point()
  let low=Infinity,high=-Infinity,tests=0,at
  const sample=u=>{
    v.lerpVectors(p,q,u)
    const gap=v.y-height(v.x,v.z)
    if(gap>high){high=gap;at=v.toArray()}
    low=Math.min(low,gap);tests++
  }
  const span=(a,b)=>{
    const hi=Math.max(a,b)
    for(let i=Math.floor(Math.min(a,b))+1;i<hi;i++)sample((i-a)/(b-a))
  }
  for(const [a,b] of vertices){
    p.fromArray(a).applyMatrix4(pose)
    q.fromArray(b).applyMatrix4(pose)
    sample(0);sample(1)
    const x=(p.x-ox)/s,z=(p.z-oz)/s,X=(q.x-ox)/s,Z=(q.z-oz)/s
    span(x,X);span(z,Z);span(x-z,X-Z)
  }
  return {low,high,at,tests}
}

export function canopyLevels(models,entry){
  return entry.levels.map(l=>{
    const part=models[l.name].parts.find(p=>p.material==='bark'||p.material==='stipe')
    if(part)return footEdges(part.attributes.POSITION,part.indices)
  })
}

function transform(p){
  const angle=new Euler(p.tilt[0],p.yaw,p.tilt[1],'ZXY')
  return new Matrix4().makeRotationFromEuler(angle).scale(new Point(...p.scale)).setPosition(p.x,p.y,p.z)
}

// One placement serves every distance. Move a trunk only when its skirt
// would show, preserving a small allowance for packed transforms on slopes.
export function seatTrunk(p,levels,nav,height,stats){
  const pose=transform(p)
  let gap=-Infinity
  for(const edges of levels)if(edges)gap=Math.max(gap,rimHeight(edges,pose,nav,height).high)
  assert(Number.isFinite(gap),'Missing solid stem base for '+p.asset)
  const extra=Math.max(0,gap+.006)
  if(stats){
    stats.samples++
    if(extra){
      stats.reseated++
      stats.maximumLowering=Math.max(extra,stats.maximumLowering)
    }
  }
  return p.y-extra
}

export function canopyProbe(source){
  const {scene,models,ground}=source
  const bases=new Map(),reports={}
  for(const [name,e] of Object.entries(source.registry)){
    if(!e.canopy)continue
    const levels=canopyLevels(models,e)
    assert(levels[0],'Missing canopy stem for '+name)
    bases.set(name,levels)
  }
  function check(p){
    const levels=bases.get(p.asset)
    if(!levels)return
    const pose=transform(p)
    const name=p.asset.split('-')[0]
    const row=reports[name]??={tested:0,levels:0,samples:0,exposed:0,suspended:0,worst:-Infinity,tiers:[]}
    row.tested++
    let exposed=false,suspended=false
    for(const [lod,edges] of levels.entries()){
      if(!edges)continue
      const {low,high,at,tests}=rimHeight(edges,pose,scene.ground,ground)
      const tier=row.tiers[lod]??={tested:0,exposed:0}
      tier.tested++;row.levels++;row.samples+=tests
      if(high>.003){exposed=true;tier.exposed++}
      if(low>.003)suspended=true
      if(high>row.worst){row.worst=high;row.where={id:p.id,asset:p.asset,lod,x:p.x,z:p.z,at}}
    }
    if(exposed)row.exposed++
    if(suspended)row.suspended++
  }
  return {check,reports}
}

