// Can the disk really reach a camera through the delivered terrain?
// Intersect the actual opaque triangles so optics can be tested independently
// of leaf alpha, LODs, the placements or interpretation of recipe heights.
import {join} from 'node:path'
import {readFileSync} from 'node:fs'
import {Ray,Vector3} from 'three'
import {json} from './files.mjs'
import assert from 'node:assert/strict'
const rad=Math.PI/180
function triangles(dir,source,accept){
  return source.draws.filter(accept).map(d=>{
    const mesh=d.mesh
    const raw=readFileSync(join(dir,'source',mesh+'.glb'))
    const boundary=20+raw.readUInt32LE(12)
    const gltf=JSON.parse(raw.subarray(20,boundary))
    const part=gltf.meshes[0].primitives[0]
    function data(attr,Constructor,n){
      const a=gltf.accessors[attr],v=gltf.bufferViews[a.bufferView]
      assert(!v.byteStride&&!a.sparse)
      return new Constructor(raw.buffer,raw.byteOffset+boundary+8+(v.byteOffset||0)+(a.byteOffset||0),n*a.count)
    }
    const p=data(part.attributes.POSITION,Float32Array,3),t=data(part.indices,Uint32Array,1)
    return {mesh,p,t}
  })
}
export function horizons(dir,source=json(join(dir,'probe.json'))){
  const scene=triangles(dir,source,d=>!d.mask&&!d.matrix)
  const a=new Vector3(),b=new Vector3(),c=new Vector3(),v=new Vector3()
  return function hits(eye,[yaw,pitch]=source.sun){
    const y=yaw*rad,x=pitch*rad
    const ray=new Ray(new Vector3(...eye),new Vector3(Math.sin(y)*Math.cos(x),Math.sin(x),-Math.cos(y)*Math.cos(x)))
    const results=[]
    for(const {mesh,p,t} of scene){
      for(let k=0;k<t.length;k+=3){
        if(!ray.intersectTriangle(a.fromArray(p,3*t[k]),b.fromArray(p,3*t[k+1]),c.fromArray(p,3*t[k+2]),true,v))continue
        results.push({mesh,distance:ray.origin.distanceTo(v),point:v.toArray()})
      }
    }
    return results.sort((a,b)=>a.distance-b.distance)[0]??null
  }
}


// For a fixed Sun, cut the opaque height field perpendicular to the beam.
// Look for an unbroken section above even the upper limb of the disk from
// the entire play volume. Evaluation is conservative. A gap (even a narrow
// saddle) or an unsupported survey leaves the usual caster policy intact.
export function ridgeScreen({p,t},bounds,[azimuth,altitude],options={}){
  const {step=3,disk=.32,extra=1}=options
  assert(step>=.5&&step<=32&&disk>=.27&&disk<=2&&extra>=0)
  assert(bounds.length===4&&bounds.every(Number.isFinite)&&bounds[0]<bounds[2]&&bounds[1]<bounds[3])
  assert(Number.isFinite(azimuth)&&Number.isFinite(altitude))
  if(altitude<0||altitude>=52)return null
  const heading=azimuth*rad,d=Math.sin(heading),c=Math.cos(heading)
  const side=(x,z)=>c*x+d*z,forward=(x,z)=>d*x-c*z
  // Angular extent in azimuth grows toward the zenith.
  const half=Math.asin(Math.sin(disk*rad)/Math.cos(altitude*rad))
  const slope=Math.tan((altitude+disk)*rad)/Math.cos(half)
  const [l,n,r,b]=bounds
  const corners=f=>[f(l,n),f(l,b),f(r,n),f(r,b)]
  const cross=corners(side),along=corners(forward)
  const low=Math.min(...cross),high=Math.max(...cross),begin=Math.min(...along)
  // Avoid the grid-aligned station exactly at the back edge of the volume.
  const first=Math.max(...along)+.417*step
  const u=new Float64Array(p.length/3),v=new Float64Array(p.length/3)
  for(let i=0;i<u.length;i++){
    u[i]=side(p[3*i],p[3*i+2])
    v[i]=forward(p[3*i],p[3*i+2])
  }
  const lines=new Map()
  for(let i=0;i<t.length;i+=3){
    const a=t[i],b=t[i+1],c=t[i+2]
    const from=Math.min(v[a],v[b],v[c]),to=Math.max(v[a],v[b],v[c])
    if(to<first)continue
    for(let k=Math.max(0,Math.ceil((from-first)/step));first+k*step<to;k++){
      const w=first+k*step
      const cut=(h,j)=>{
        const m=(w-v[h])/(v[j]-v[h])
        return [u[h]+m*(u[j]-u[h]),p[3*h+1]+m*(p[3*j+1]-p[3*h+1])]
      }
      const A=v[a]<=w,B=v[b]<=w,C=v[c]<=w
      if(A===B&&B===C)continue
      const x=A!==B?cut(a,b):cut(a,c)
      const y=B!==C?cut(b,c):cut(a,c)
      const list=lines.get(k)??[]
      list.push([Math.min(x[0],y[0]),Math.max(x[0],y[0]),Math.min(x[1],y[1])])
      lines.set(k,list)
    }
  }
  let best=null
  for(const [k,line] of lines){
    const w=first+k*step,distance=w-begin,spread=Math.tan(half)*distance
    const left=low-spread,right=high+spread
    let edge=left,min=Infinity
    line.sort((a,b)=>a[0]-b[0])
    for(const [a,b,y] of line){
      if(a>edge+1e-7||edge>=right)break
      if(b<=edge)continue
      min=Math.min(min,y)
      edge=b
    }
    const ceiling=min-slope*distance-extra
    if(edge>=right&&(!best||ceiling>best.ceiling)){
      best={ceiling,station:w,height:min,span:[left,right],distance,disk,extra}
    }
  }
  return best
}
// A blocked sun must remain blocked when any combination of sectors
// chooses its lower detail mesh. Preserve gaps, and lower the envelope
// by the largest vertical reduction error anywhere on the same survey.
export function surveyScreen(parts,bounds,sun,error=0,options={}){
  if(!parts.length)return null
  assert(Number.isFinite(error)&&error>=0)
  const p=new Float32Array(parts.reduce((v,s)=>v+s.p.length,0))
  const t=new Uint32Array(parts.reduce((v,s)=>v+s.t.length,0))
  let offset=0,i=0
  for(const part of parts){
    p.set(part.p,offset)
    for(const j of part.t)t[i++]=j+offset/3
    offset+=part.p.length
  }
  return ridgeScreen({p,t},bounds,sun,{...options,extra:(options.extra??1)+error})
}
export function terrainScreen(dir,source,bounds,options){
  const match=d=>/^far-survey(?:-\d+)?$/.test(d.mesh)&&d.shadow!==false&&!d.bank&&!d.matrix
  const error=Math.max(0,...source.draws.filter(match).flatMap(d=>(d.alternatives?.levels??[]).map(([,e])=>e)))
  return surveyScreen(triangles(dir,source,match),bounds,source.sun,error,options)
}

// For a fixed-time shot where the entire playable valley lies in shade,
// use the surrounding terrain as the Sun caster. Ambient sky exposure,
// contact and all geometry remain. This is a quality policy for the
// ground-level view, not a visibility proof for distant treetops.
export function sheltered(scene,dir,enabled){
  if(!enabled)return scene
  assert(enabled===true,'Use a boolean for shelteredSun')
  const walk=json(join(dir,'walk.json'))
  const floor=readFileSync(join(dir,'floor.f32'))
  assert(floor.length===walk.size[0]*walk.size[1]*4)
  let high=-Infinity
  for(let i=0;i<floor.length;i+=4)high=Math.max(high,floor.readFloatLE(i))
  assert(Number.isFinite(high))
  const bounds=walk.bounds.map((v,i)=>v+(i<2?-10:10))
  const overhead=Math.max(12,walk.player?.eyeHeight??0)
  const target=high+overhead
  const screen=terrainScreen(dir,scene,bounds)
  const [l,n,r,b]=bounds
  const inside=([x,y,z])=>x>=l&&x<=r&&z>=n&&z<=b&&y<=target
  const eligible=screen&&screen.ceiling>=target&&!scene.lights?.length&&scene.shots.every(s=>inside(s.eye))
  let spared=0
  if(eligible)for(const d of [...scene.draws,...scene.impostors??[]]){
    if(d.shadow===false||/^(far-|ridgeline)/.test(d.mesh??''))continue
    d.shadow=false
    spared++
  }
  scene.sunScreen={screen,bounds,high,overhead,spared}
  return scene
}
