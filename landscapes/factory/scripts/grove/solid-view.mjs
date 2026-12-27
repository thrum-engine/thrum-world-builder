// Reconstruct static Thrum draws from the retained delivery. Rigid transforms
// arrive in columns. Selection follows MeshLod::select at the render extent.
// No scene files or running renderer are changed by an inspection.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {Box3,Matrix4,Vector3 as V} from 'three'

const rounded=n=>+n.toFixed(5)
const tuple=p=>p.toArray().map(rounded)
const box=([lo,hi])=>new Box3(new V(...lo),new V(...hi))
export function selectSurface(d,{eye,fov},[,height]){
  if(!d.alternatives)return {mesh:d.mesh,level:0}
  const {bounds,pixel,levels}=d.alternatives
  const distance=box(bounds).distanceToPoint(new V(...eye))
  const focal=height*.5/Math.tan(fov*Math.PI/360)
  const index=levels.findLastIndex(([,error])=>error*focal<=pixel*distance)
  return {mesh:index<0?d.mesh:levels[index][0],level:index+1}
}
export function readBounds(file){
  const b=readFileSync(file),end=20+b.readUInt32LE(12)
  const doc=JSON.parse(b.subarray(20,end)),p=doc.meshes[0].primitives[0]
  const {min,max}=doc.accessors[p.attributes.POSITION]
  assert([min,max].every(q=>q?.length===3&&q.every(Number.isFinite)),'No solid bounds in '+file)
  return box([min,max])
}
const unit=new Matrix4()
export function placement(d){
  if(d.matrix)return new Matrix4().fromArray(d.matrix.flat())
  // Some static batches (including needle litter) have one identity entry.
  if(d.instances?.length!==1)return unit
  const {root,scale,yaw}=d.instances[0]
  return new Matrix4().makeRotationY(-yaw*Math.PI/180)
    .scale(new V(scale,scale,scale)).setPosition(...root)
}
// thrum-app/sky.rs projects from a plane 10 cm ahead of the eye.
// At the edge of a wide image the first visible point is further away.
export const nearPlane=.1
export function clipRays(shot,rays){
  const forward=new V(...shot.at).sub(new V(...shot.eye)).normalize()
  return rays.map(ray=>nearPlane/Math.max(1e-6,ray.direction.dot(forward)))
}
// The test against a world-space box eliminates distant terrain tiles
// before building an acceleration structure for their faces.
export async function visibleSolids({scene,shot,extent,source},rays,best,model,lookup=readBounds){
  const bounds=new Map(),work=[],start=clipRays(shot,rays)
  for(const [index,d] of scene.draws.entries()){
    if(d.bank||d.band||d.instances?.length>1)continue
    const {mesh,level}=selectSurface(d,shot,extent)
    assert(/^[a-z0-9-]+$/.test(mesh),'Invalid static mesh')
    if(!bounds.has(mesh))bounds.set(mesh,lookup(join(source,mesh+'.glb')))
    const transform=placement(d),region=bounds.get(mesh).clone().applyMatrix4(transform)
    if(!rays.some(r=>r.intersectsBox(region)))continue
    const near=region.distanceToPoint(rays[0].origin)
    work.push({index,d,mesh,level,transform,region,near})
  }
  work.sort((a,b)=>a.near-b.near)
  const at=new V(),corner=new V(),target=new V()
  for(const {index,d,mesh,level,transform,region,near} of work){
    const inverse=transform.clone().invert()
    let geometry
    for(const [j,ray] of rays.entries()){
      const limit=best[j]?.distance??4096
      if(near>=limit||(!region.containsPoint(ray.origin)&&
        (!ray.intersectBox(region,corner)||corner.distanceToSquared(ray.origin)>=limit*limit)))continue
      geometry??=await model({...d,mesh})
      const local=ray.clone().applyMatrix4(inverse)
      const units=local.at(1,target).applyMatrix4(transform).distanceTo(ray.origin)
      const end=limit/units
      const face=mesh.startsWith('drift-')?{}:null
      const t=geometry.cast(local,start[j]/units,end,face)
      if(t>=end)continue
      const distance=units*t
      ray.at(distance,at)
      const rigid=!!d.matrix&&mesh.startsWith('mesh-')
      const root=rigid?new V().setFromMatrixPosition(transform):at
      const probe=face?.index>=0?{probe:[face.index,local.at(t,target).toArray(),local.direction.toArray()]}:{}
      best[j]={...probe,kind:rigid?'rigid':'surface',draw:index,key:null,mesh,level,distance,
        location:tuple(at),root:tuple(root),scale:rounded(units),
        height:rigid?rounded(region.max.y-region.min.y):1.24}
    }
  }
}

// The chart stores bed, still-water level and two horizontal velocity
// components. Report the first crossing on the way to the picked solid.
// This deliberately ignores refraction, wakes and the instantaneous waves.
export function chartCrossing(spec,chart,ray,limit){
  const {origin:[x0,z0],step,size:[nx,nz]}=spec
  assert(chart.length===nx*nz*4)
  const fall=(chart[1]-chart[4*nx+1])/step
  const slope=spec.fall??fall
  const {origin:o,direction:d}=ray,den=d.y+slope*d.z
  if(Math.abs(den)<1e-10)return null
  const t=(chart[1]-slope*(o.z-z0)-o.y)/den
  if(t<=0||t>=limit)return null
  const at=ray.at(t,new V()),x=(at.x-x0)/step,z=(at.z-z0)/step
  if(x<0||x>nx-1||z<0||z>nz-1)return null
  const i=Math.min(nx-2,Math.floor(x)),j=Math.min(nz-2,Math.floor(z)),u=x-i,v=z-j
  const sample=k=>{
    const row=r=>(1-u)*chart[4*(i+r*nx)+k]+u*chart[4*(i+1+r*nx)+k]
    return (1-v)*row(j)+v*row(j+1)
  }
  const depth=sample(1)-sample(0)
  return depth>0?{location:tuple(at),distance:rounded(t),depth:rounded(depth),
    velocityXZ:[rounded(sample(2)),rounded(sample(3))]}:null
}


// A boulder's centre is often buried. Inspect the part of its silhouette
// that actually meets this game's terrain. Sample long edges before finding
// a sign change so that relief between coarse vertices remains visible.
export function solidContact(p,indices,matrix,floor){
  const vertices=Array.from({length:p.length/3},(_,i)=>new V().fromArray(p,3*i).applyMatrix4(matrix))
  const bounds=new Box3().setFromPoints(vertices)
  const separation=q=>q.y-floor(q.x,q.z)
  const contacts=[],done=new Set()
  let closest,minimum=Infinity,maximum=-Infinity
  function measure(q){
    const gap=separation(q)
    if(gap<minimum){minimum=gap;closest=q}
    maximum=Math.max(maximum,gap)
    return gap
  }
  for(let i=0;i<indices.length;i++){
    const a=indices[i],b=indices[i%3===2?i-2:i+1]
    const key=Math.min(a,b)*vertices.length+Math.max(a,b)
    if(done.has(key))continue
    done.add(key)
    const u=vertices[a],v=vertices[b],segments=Math.min(32,Math.ceil(u.distanceTo(v)/.082))
    let l=u,lo=measure(l)
    for(let j=1;j<=segments;j++){
      const r=j===segments?v:u.clone().lerp(v,j/segments),hi=measure(r)
      if(lo===0)contacts.push(l)
      else if(hi===0)contacts.push(r)
      else if((lo<0)!==(hi<0)){
        let x=l,y=r
        for(let k=0;k<11;k++){
          const mid=x.clone().lerp(y,.5)
          if((lo<0)===(separation(mid)<0))x=mid
          else y=mid
        }
        contacts.push(x.clone().lerp(y,.5))
      }
      l=r;lo=hi
    }
  }
  assert(closest&&Number.isFinite(minimum)&&Number.isFinite(maximum))
  return {bounds,contacts,closest,minimum,maximum}
}

// The eye stays beyond the actual oriented mesh on the chosen bearing.
// Record missing contact instead of inferring that a buried pivot is enough.
export function solidAngles(shot,hit,shape,floor){
  const {bounds,contacts,closest,minimum,maximum}=shape
  const centre=bounds.getCenter(new V()),size=bounds.getSize(new V())
  const radius=size.length()*.5
  const tiny=hit.kind==='gravel',clearance=tiny?.034:.193
  const [x,,z]=hit.root,base=Math.atan2(shot.eye[0]-x,shot.eye[2]-z)
  const direction=turn=>new V(Math.sin(base+turn*Math.PI/180),0,Math.cos(base+turn*Math.PI/180))
  function focus(dir){
    let best=-Infinity,chosen=closest
    for(const q of contacts){
      const offset=q.clone().sub(centre),along=offset.dot(dir)
      const score=along-.43*Math.abs(offset.x*dir.z-offset.z*dir.x)
      if(score>best){best=score;chosen=q}
    }
    return chosen.clone()
  }
  const whole=centre.clone()
  whole.y=Math.max(centre.y,(bounds.max.y+floor(x,z))*.5)
  function pose(target,dir,degrees,span,fov){
    const tilt=degrees*Math.PI/180
    const gaze=dir.clone().multiplyScalar(Math.cos(tilt));gaze.y=Math.sin(tilt)
    const eye=target.clone().addScaledVector(gaze,span)
    eye.y=Math.max(eye.y,floor(eye.x,eye.z)+(tiny?clearance:.22))
    return {eye:tuple(eye),at:tuple(target),fov}
  }
  const contact=(angle,tilt,fov)=>{
    const dir=direction(angle),q=focus(dir)
    return pose(q,dir,tilt,Math.max(tiny?.195:.49,Math.min(1.38,.69*radius)),tiny?Math.min(fov,20+radius*275):fov)
  }
  const full=(angle,tilt,fov)=>pose(whole,direction(angle),tilt,Math.max(tiny?.24:.82,radius*(tiny?2.45:2.15)),tiny?Math.min(fov,16+radius*440):fov)
  const selected=new V(...hit.location),out=new V(...shot.eye).sub(selected).normalize()
  const macro=selected.clone().addScaledVector(out,Math.max(tiny?.18:.39,Math.min(.86,.43*radius)))
  macro.y=Math.max(macro.y,floor(macro.x,macro.z)+(tiny?clearance:.19))
  const samples=[shot,full(9,12,57),contact(17,9,47),contact(-83,61,57),
    {eye:tuple(macro),at:tuple(selected),fov:tiny?Math.min(37,8+radius*290):37},contact(-42,-15,49),full(72,73,55),full(-142,-13,62)]
  return {samples,clearance,fit:{edgeSamples:contacts.length,lowest:rounded(minimum),highest:rounded(maximum),
    target:contacts.length?'sampled terrain crossing':'lowest sample',units:'metres'}}
}
