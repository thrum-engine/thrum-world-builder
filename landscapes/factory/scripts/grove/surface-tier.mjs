// A second, registered surface gives the host a spatial bound for each
// static draw as well as a cheaper mesh to choose when its error projects
// below the game's tolerance. Keep the fine geometry available everywhere.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {Box3,Matrix4} from 'three'
import {MeshoptSimplifier} from 'meshoptimizer'
import {scarpTier} from './scarp-tier.mjs'
import {terrainOcclusion,recessedFloor} from './burial.mjs'
import {hillTier} from './hills.mjs'
import {arrays,auditor,ridgeLoss} from './integration/root-clearance.mjs'

// A 2x2 patch can be drawn with just its corners. Never change a boundary
// edge or its normal. If an adjacent patch needs the middle of an edge,
// retain the centre as well and use a fan. The extrema of vertical error
// lie on the overlay of the two triangular grids, including two possible
// diagonal crossings in the fan. Work in metres on the stored float grid.
export function terrainTier(p,tolerance=.022,reserve){
  assert(p.length>=12&&p.length%3===0&&tolerance>0)
  const nx=p.findIndex((v,i)=>i%3===0&&i!==0&&v===p[0])/3
  const nz=p.length/(3*nx)
  if(nx<3||nz<3||!Number.isInteger(nz)||!(nx%2)||!(nz%2))return
  const y=i=>p[i*3+1],indices=[]
  const patches=[],retain=new Set()
  for(let z=0;z<nz-1;z+=2)for(let x=0;x<nx-1;x+=2){
    const a=z*nx+x,b=a+2*nx,c=b+2,d=a+2
    const l=a+nx,s=b+1,r=d+nx,n=a+1,o=l+1
    const corners=[a,b,c,d],edges=[l,s,r,n]
    const err=edges.map((q,j)=>Math.abs(y(q)-.5*(y(corners[j])+y(corners[(j+1)%4]))))
    const diag=Math.abs(y(o)-.5*(y(a)+y(c)))
    const cross=.5*Math.max(Math.abs(y(o)+y(b)-y(l)-y(s)),Math.abs(y(o)+y(d)-y(n)-y(r)))
    const full=Math.max(diag,cross,...err)>tolerance
    if(full)for(const e of edges)retain.add(e)
    if(!x)retain.add(l)
    if(!z)retain.add(n)
    if(x===nx-3)retain.add(r)
    if(z===nz-3)retain.add(s)
    patches.push({full,corners,edges,o,err,diag,cross})
  }
  let error=0,dense=0
  for(const {full,corners,edges,o,err,diag,cross} of patches){
    const [a,b,c,d]=corners,[l,s,r,n]=edges
    if(full){
      dense++
      indices.push(a,l,o,a,o,n,l,b,s,l,s,o,o,s,c,o,c,r,n,o,r,n,r,d)
      continue
    }
    if(!edges.some(v=>retain.has(v))){
      indices.push(a,b,c,a,c,d)
      reserve?.(p[a*3],p[a*3+2],Math.max(diag,...err))
      error=Math.max(error,diag,...err)
      continue
    }
    reserve?.(p[a*3],p[a*3+2],Math.max(cross,...err.map((v,i)=>retain.has(edges[i])?0:v)))
    error=Math.max(error,cross)
    for(let i=0;i<4;i++){
      const u=corners[i],v=corners[(i+1)%4],t=edges[i]
      if(retain.has(t))indices.push(o,u,t,o,t,v)
      else{indices.push(o,u,v);error=Math.max(error,err[i])}
    }
  }
  return {indices,error,dense,patches:patches.length}
}

export function gather(p,uv,n,index){
  const vertices=[],positions=[],tex=[],normals=[],map=new Map()
  for(const i of index){
    if(!map.has(i)){
      map.set(i,map.size)
      positions.push(p[3*i],p[3*i+1],p[3*i+2])
      normals.push(n[3*i],n[3*i+1],n[3*i+2])
      if(uv)tex.push(uv[i*2],uv[i*2+1])
      else tex.push(.27*p[3*i],.27*p[3*i+2])
    }
    vertices.push(map.get(i))
  }
  return {args:[positions,vertices,new Float32Array(tex),new Float32Array(normals)],
    bytes:map.size*32+4*vertices.length}
}
// A shorter chord can pass through a ridge or cut across a hollow.
// Restore only the connected pieces whose ground contact was lost.
// Keep the original indices, normals, texture coordinates and all borders.
export function seatedTier(points,original,reduced,{spec,heights},clearance){
  const failed=new Set()
  const reject=a=>failed.add(a)
  ridgeLoss(spec,heights,reject).check(points,reduced)
  // Even a continuously exposed root can bridge a dip and become taller
  // than the receiving player's step outside its trunk collision radius.
  const scan=clearance??auditor(spec,heights).scan
  scan(points,reduced,'reduced',reject)
  if(!failed.size)return {indices:reduced,retained:0}
  const link=Uint32Array.from({length:points.length/3},(_,i)=>i)
  const find=v=>{
    while(v!==link[v]){link[v]=link[link[v]];v=link[v]}
    return v
  }
  for(let i=0;i<original.length;i+=3){
    const first=find(original[i])
    link[find(original[i+1])]=first
    link[find(original[i+2])]=first
  }
  const locked=new Set([...failed].map(find))
  const indices=[]
  for(const faces of [reduced,original])for(let i=0;i<faces.length;i+=3){
    const a=faces[i],b=faces[i+1],c=faces[i+2]
    const keep=locked.has(find(a))
    if(keep!==locked.has(find(b))||keep!==locked.has(find(c)))return {indices:original,retained:locked.size}
    if(keep===(faces===original))indices.push(a,b,c)
  }
  return {indices,retained:locked.size}
}

export async function surfaceTiers(folder,draws,mesh,settings,bounds,ground){
  const {pixels=1.2,extraMiB=6,terrainError=.04,ridgeError=0,surveyError=0}=settings
  assert(Number.isFinite(surveyError)&&surveyError>=0&&surveyError<=.3)
  assert(Number.isFinite(ridgeError)&&ridgeError>=0&&ridgeError<=8)
  assert(Number.isFinite(terrainError)&&terrainError>0&&terrainError<=.3)
  assert(Number.isFinite(pixels)&&pixels>0&&pixels<=8&&Number.isFinite(extraMiB)&&extraMiB>=0&&extraMiB<=128)
  const limit=Math.floor(extraMiB*1048576)
  const cache=new Map(),reports={}
  const lower=ground?.tiles?.size&&settings.burial?recessedFloor(ground.spec,ground.heights):null
  let bytes=0,placements=0
  const counts=new Map()
  for(const d of draws)counts.set(d.mesh,(counts.get(d.mesh)??0)+1)
  await MeshoptSimplifier.ready
  const scale=m=>m.getMaxScaleOnAxis()
  const queue=[]
  // Share the collision index for all root clusters in this publication.
  let clearance
  for(const d of draws){
    const cap=/^far-survey-\d+$/.test(d.mesh)?surveyError:/^ridgeline-\d+$/.test(d.mesh)?ridgeError:0
    const ridge=cap>0
    if(d.alternatives||d.mask||d.instances||!ridge&&!/^((bed-\d+-floor$)|(joint-|holdfast-|mesh-windthrow-))/.test(d.mesh))continue
    assert(/^[a-z0-9-]+$/.test(d.mesh))
    if(!cache.has(d.mesh)){
      const [p,i,uv,n]=arrays(join(folder,d.mesh+'.glb'),true,true)
      const terrain=d.mesh.startsWith('bed-')
      let indices,error,details
      if(ridge){
        // Pick a useful error from the playable region, independent of
        // direction. The runtime still tests the actual eye and focal length.
        const b=new Box3().setFromArray(p)
        const x=(bounds[0]+bounds[2])*.5,z=(bounds[1]+bounds[3])*.5
        const reach=Math.hypot(Math.max(0,b.min.x-x,x-b.max.x),Math.max(0,b.min.z-z,z-b.max.z))
        const tolerance=Math.min(cap,Math.max(.06,pixels*reach/720))
        const tier=hillTier(p,i,tolerance)
        if(tier){
          indices=tier.indices;error=tier.error
          details={tolerance,removed:tier.removed,rounds:tier.rounds}
        }
      }else if(terrain){
        const tier=terrainTier(p,terrainError,lower?.reserve)
        if(tier){
          indices=tier.indices;error=tier.error
          details={dense:tier.dense,patches:tier.patches}
        }
      }else if(i.length>=36){
        const extent=MeshoptSimplifier.getScale(p,3)
        if(extent>0){
          const limit=d.mesh.startsWith('mesh-windthrow-')?.021:.025
          const target=3*Math.floor(i.length/3*.32)
          const [ids,e]=MeshoptSimplifier.simplify(new Uint32Array(i),p,3,target,limit/extent,['LockBorder'])
          indices=ids;error=e*extent
          if(ground&&d.mesh.startsWith('joint-')&&ids.length<i.length){
            clearance??=auditor(ground.spec,ground.heights).scan
            const tier=seatedTier(p,i,ids,ground,clearance)
            indices=tier.indices
            details={rootsRetained:tier.retained}
          }
        }
      }
      const result=indices?.length>0&&indices.length<i.length*(ridge?.985:.96)?{
        name:d.mesh+'-distance',source:d.mesh,bounds:new Box3().setFromArray(p),
        count:counts.get(d.mesh),high:i.length/3,low:indices.length/3,
        error:Math.max(.0001,error),details,...gather(p,uv,n,indices)}:null
      cache.set(d.mesh,result)
      if(result)queue.push(result)
    }
  }
  // Prefer repeated draws with large savings per resident byte. Share an
  // alternate across all transforms of a prototype, never duplicate it.
  const value=q=>q.count*(q.high-q.low)/q.bytes
  for(const q of queue.sort((a,b)=>value(b)-value(a))){
    if(bytes+q.bytes>limit)continue
    assert(mesh(q.name,folder,...q.args)===q.low)
    bytes+=q.bytes
    const {count,high,low,error,details}=q
    reports[q.source]={count,high,low,error,details,bytes:q.bytes}
  }
  for(const d of draws){
    if(!Object.hasOwn(reports,d.mesh)||d.alternatives||d.mask||d.instances)continue
    const q=cache.get(d.mesh)
    const m=d.matrix?new Matrix4().fromArray(d.matrix.flat()):new Matrix4()
    const b=q.bounds.clone().applyMatrix4(m).expandByScalar(.003)
    d.alternatives={bounds:[b.min.toArray(),b.max.toArray()],pixel:pixels,levels:[[q.name,q.error*scale(m)]]}
    placements++
  }
  const result={pixels,limit,bytes,placements,reports}
  if(lower){
    const margin=.006
    const cap=settings.scarpError??0
    assert(Number.isFinite(cap)&&cap>=0&&cap<=.25,'Use a cliff error bound in [0,.25] metres')
    const cliffs=[]
    const filter=terrainOcclusion(ground.spec,lower.low,margin)
    const burial=result.burial={margin,tested:0,triangles:0,vertices:0,meshes:0}
    // Never use a render optimisation as a new contact surface for plants.
    // Wait for seating, field bakes and the geological fingerprint to finish.
    for(const d of draws){
      if(!/^scarp--?\d+--?\d+$/.test(d.mesh)||d.matrix||d.alternatives||d.mask||counts.get(d.mesh)!==1)continue
      const [p,i,uv,n]=arrays(join(folder,d.mesh+'.glb'),true,true)
      const keep=filter(p,i)
      burial.tested+=i.length/3
      if(cap>0&&keep.length){
        const {cuts}=ground.tiles.get(d.mesh)
        const tier=scarpTier(p,i,cuts,cap)
        if(tier.removed){
          const alt=filter(p,tier.indices)
          if(alt.length&&alt.length<keep.length*.96){
            const name=d.mesh+'-distance',region=new Box3().setFromArray(p).expandByScalar(.003)
            cliffs.push({d,name,region,count:1,high:keep.length/3,low:alt.length/3,
              error:Math.max(.0001,tier.error),details:{rings:tier.removed},...gather(p,uv,n,alt)})
          }
        }
      }
      if(!keep.length||keep.length===i.length)continue
      const {args}=gather(p,uv,n,keep)
      // Gather the original normals. Recomputing from the remaining faces
      // would alter the shading of their exposed neighbours.
      assert(mesh(d.mesh,folder,...args)===keep.length/3)
      burial.triangles+=(i.length-keep.length)/3
      burial.vertices+=(p.length-args[0].length)/3
      burial.meshes++
    }
    for(const q of cliffs.sort((a,b)=>value(b)-value(a))){
      if(result.bytes+q.bytes>limit)continue
      const {d,name,region,bytes,high,low,error,details}=q
      assert.equal(mesh(name,folder,...q.args),low)
      d.alternatives={bounds:[region.min.toArray(),region.max.toArray()],pixel:pixels,levels:[[name,error]]}
      reports[d.mesh]={count:1,high,low,error,details,bytes}
      result.bytes+=bytes
      result.placements++
    }
  }
  return result
}

