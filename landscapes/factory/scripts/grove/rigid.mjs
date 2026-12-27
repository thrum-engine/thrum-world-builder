// The same immutable rock models can use direct draws with distance levels
// or a decor batch. Measure deviations on the source mesh once per variant.
// These are sampled vertex-to-surface distances, not a Hausdorff bound.
import assert from 'node:assert/strict'
import {Box3,Matrix4,Triangle,Vector3,Euler} from 'three'

function vertexDistance(a,b){
  const vertices=b.attributes.POSITION,indices=b.indices
  const mesh=[]
  const point=i=>new Vector3().fromArray(vertices,3*indices[i])
  for(let i=0;i<indices.length;i+=3){
    const tri=new Triangle(point(i),point(i+1),point(i+2))
    if(tri.getArea()<1e-12)continue
    mesh.push({box:new Box3().setFromPoints([tri.a,tri.b,tri.c]),tri})
  }
  assert(mesh.length,'Degenerate solid')
  const target=new Vector3(),p=new Vector3(),lengths=[],v=a.attributes.POSITION
  for(let i=0;i<v.length;i+=3){
    p.fromArray(v,i)
    let best=Infinity
    for(const {box,tri} of mesh){
      box.clampPoint(p,target)
      if(target.distanceToSquared(p)>=best)continue
      tri.closestPointToPoint(p,target)
      best=Math.min(best,target.distanceToSquared(p))
    }
    lengths.push(Math.sqrt(best))
  }
  return lengths
}

export function reductions(parts){
  assert(parts.length>1&&parts.every(p=>p.material===parts[0].material),'Need matching rigid levels')
  const bounds=new Box3()
  let previous=0
  const errors=parts.map((p,i)=>{
    const v=p.attributes.POSITION
    assert(v.length>0&&v.every(Number.isFinite)&&v.length%3===0)
    bounds.union(new Box3().setFromArray(v))
    if(!i)return {maximum:0,metres:0}
    const raw=vertexDistance(parts[0],p).concat(vertexDistance(p,parts[0])).sort((a,b)=>a-b)
    const maximum=raw.at(-1),q95=raw[Math.ceil(.95*raw.length)-1]
    previous=Math.max(previous+.00001,maximum)
    return {maximum,q95,metres:previous}
  })
  return {bounds:[bounds.min.toArray(),bounds.max.toArray()],errors}
}

export function rigidShape(report,keys,placed,pixel){
  const {x,y,z,scale,yaw,tilt=[0,0]}=placed
  assert(Number.isFinite(pixel)&&pixel>0&&scale>0&&keys.length===report.errors.length)
  const matrix=new Matrix4().makeRotationFromEuler(new Euler(tilt[0],yaw,tilt[1],'ZXY')).scale(new Vector3(scale,scale,scale)).setPosition(x,y,z)
  const region=new Box3(...report.bounds.map(v=>new Vector3(...v))).applyMatrix4(matrix)
  // Include quantization and conversion to single precision.
  region.expandByScalar(.003)
  return {
    matrix:Array.from({length:4},(_,j)=>matrix.elements.slice(4*j,4*j+4)),
    alternatives:{bounds:[region.min.toArray(),region.max.toArray()],pixel,
      levels:keys.slice(1).map((id,i)=>[id,report.errors[i+1].metres*scale])}
  }
}


// Preserve batching for the many small stones. Give large ones solid
// materials and view-dependent error control within the game's draw budget.
// The designated study bounds belong to delivery. No route or lens enters.
export function boulders(byType,recipe){
  const keep=new Set()
  if(!recipe)return keep
  const {minScale=.74,max=144,pixel=4}=recipe
  assert(Number.isFinite(minScale)&&minScale>0&&Number.isInteger(max)&&max>=0&&max<=4096&&
    Number.isFinite(pixel)&&pixel>0&&pixel<=32,'Invalid boulder budget')
  const candidates=[]
  for(const [kind,rows] of byType){
    if(!kind.startsWith('rock-'))continue
    for(const {p,scale,distance} of rows){
      if(scale>=minScale&&distance<=5)candidates.push({id:p.key,scale})
    }
  }
  candidates.sort((a,b)=>b.scale-a.scale||(a.id<b.id?-1:a.id>b.id?1:0))
  for(const {id} of candidates.slice(0,max))keep.add(id)
  return keep
}

