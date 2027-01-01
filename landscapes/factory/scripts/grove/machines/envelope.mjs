// A resting footprint can miss the handle halfway round a machine. Project
// the entire motion of each corner of each member box onto the three axes.
// For a fixed axis the path is a circle. Its extremum in any direction is
// the centre plus the projected radius, so no sampling interval can miss it.
import assert from 'node:assert/strict'
import {Box3,Quaternion,Vector3} from 'three'
import {atPose,clearance,modelBounds} from './site.mjs'
import {failure,issue} from '../problems.mjs'

const vec=p=>new Vector3(...p)
const corners=bounds=>Array.from({length:8},(_,mask)=>new Vector3(
  bounds[mask&1][0],bounds[(mask>>1)&1][1],bounds[(mask>>2)&1][2]))

export function sweptBounds({body,parts,sockets,joints},bounds) {
  const box=new Box3(...bounds(body).map(vec))
  for(const part of parts){
    const joint=joints.find(j=>j.id===part.joint)
    assert(joint?.type==='revolute'&&joint.socket===part.socket,'Only rotary parts have a proven motion envelope')
    const pivot=vec(sockets[part.socket]),axis=vec(joint.axis)
    const rotation=new Quaternion(...part.rotation)
    assert(Math.abs(axis.length()-1)<1e-6&&Math.abs(rotation.length()-1)<1e-6,'Invalid mount axis or orientation')
    const width=axis.clone().set(...axis.toArray().map(a=>Math.sqrt(Math.max(0,1-a*a))))
    for(const point of corners(bounds(part.model))){
      point.applyQuaternion(rotation)
      const foot=axis.clone().multiplyScalar(point.dot(axis))
      const half=width.clone().multiplyScalar(point.distanceTo(foot))
      const centre=foot.add(pivot)
      box.expandByPoint(centre.clone().add(half))
      box.expandByPoint(centre.sub(half))
    }
  }
  assert(!box.isEmpty()&&box.getSize(new Vector3()).toArray().every(Number.isFinite),'No finite envelope')
  return [box.min.toArray(),box.max.toArray()]
}

export function machineSpace(id,pose,{kit,margin=.05},stock) {
  const asset=stock.kit(kit)
  assert.equal(asset.manifest.kind,'mechanism','Expected a mechanism at '+id)
  const bounds=sweptBounds(asset.manifest.semantics,file=>{
    asset.model(file)
    return modelBounds(asset.file(file))
  })
  const {at:[x,y,z],yaw}=pose,a=yaw*Math.PI/180
  const shape=atPose(id,x,z,Math.cos(a),Math.sin(a),bounds)
  shape.w+=margin
  shape.d+=margin
  const low=y+bounds[0][1],high=y+bounds[1][1]
  shape.slab=[low,high]
  return {id,kit,shape,margin,low,high,bounds}
}

// A mast can carry a wide overhead flag. Only the part intersecting the
// machine's vertical slab may obstruct it. Clip every edge, including the
// ones crossing the whole interval without a vertex on the slab.
export function withinSlab(id,{geometry,pivot},[x,y,z],yaw,[low,high],drop=0) {
  const box=new Box3()
  const origin=vec(pivot)
  const bottom=low-y-drop,top=high-y
  for(const {attributes:{POSITION:p},indices} of geometry) {
    for(let i=0;i<indices.length;i+=3) {
      const corners=[0,1,2].map(j=>new Vector3().fromArray(p,indices[i+j]*3).add(origin))
      for(let j=0;j<3;j++){
        const a=corners[j],b=corners[(j+1)%3]
        if(a.y>=bottom&&a.y<=top)box.expandByPoint(a)
        for(const h of [bottom,top]){
          if((a.y<h&&b.y>h)||(a.y>h&&b.y<h))box.expandByPoint(a.clone().lerp(b,(h-a.y)/(b.y-a.y)))
        }
      }
    }
  }
  if(box.isEmpty())return
  const turn=yaw*Math.PI/180
  return atPose(id,x,z,Math.cos(turn),Math.sin(turn),[box.min.toArray(),box.max.toArray()])
}

// Test each solid after its final pose is known, including hand-authored
// solids which deliberately bypass the cargo solver. A deck is a support.
export async function checkMachines(machines,objects){
  for(const [i,m] of machines.entries())for(const other of [...objects,...machines.slice(0,i)]){
    if(other.high<=m.low||other.low>=m.high)continue
    let gap=clearance(m.shape,other.shape)
    if(gap<0&&other.bytes){
      const {decodeProp}=await import('../prop.mjs')
      const hull=withinSlab(other.id,await decodeProp(other.bytes),other.at,other.yaw,m.shape.slab)
      if(!hull)continue
      gap=clearance(m.shape,hull)
    }
    if(gap<0)throw failure('Blocked machine '+m.id+' at '+other.id,
      issue('MACHINE_CLEARANCE',m.id+'/'+other.id,gap,0,
        'Move '+other.id+' outside the full sweep of '+m.id+', including its '+m.margin+' m margin.'))
  }
}
export function obstruction(id,{at:[x,y,z],yaw},bytes){
  const bounds=modelBounds(bytes),a=yaw*Math.PI/180
  return {id,bytes,at:[x,y,z],yaw,shape:atPose(id,x,z,Math.cos(a),Math.sin(a),bounds),low:y+bounds[0][1],high:y+bounds[1][1]}
}
