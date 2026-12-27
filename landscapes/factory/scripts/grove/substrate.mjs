// Sample exposed, solid surfaces in world metres. The height is a conservative
// upper envelope. A bridge deck or a hollow log may still have air underneath.
// Reuse each prototype's triangle tree across all its translated instances.
import {Ray,Vector3 as V,Matrix4} from 'three'
import {triangles} from './lens.mjs'

const down=new V(0,-1,0)
export function substrate(ground){
  const cells=new Map(),templates=new Map(),pitch=1.5
  const key=(a,b)=>a+2097152*b
  const cell=x=>Math.floor(x/pitch)
  const ray=new Ray()
  function place(kind,name,read,matrix=new Matrix4()){
    if(!templates.has(name))templates.set(name,triangles(...read()))
    const model=templates.get(name)
    const box=model.bounds.clone().applyMatrix4(matrix)
    const inv=matrix.clone().invert()
    const offset=new V().applyMatrix4(inv)
    const direction=down.clone().applyMatrix4(inv).sub(offset)
    const length=direction.length()
    const row={kind,model,box,inv,length,direction:direction.normalize()}
    for(let i=cell(box.min.x);i<=cell(box.max.x);i++)for(let j=cell(box.min.z);j<=cell(box.max.z);j++){
      const index=key(i,j)
      if(!cells.has(index))cells.set(index,[])
      cells.get(index).push(row)
    }
  }
  function height(x,z,g=ground(x,z),hit){
    const layers=cells.get(key(cell(x),cell(z)))
    if(hit)hit.kind='ground'
    if(!layers)return g
    for(const {box:{min,max},model,kind,inv,length,direction} of layers){
      if(max.y<=g||max.x<x||min.x>x||max.z<z||min.z>z)continue
      const top=max.y+.01
      ray.origin.set(x,top,z).applyMatrix4(inv)
      ray.direction.copy(direction)
      const reach=(top-g)*length,d=model.cast(ray,0,reach)
      if(d<reach){
        if(hit)hit.kind=kind
        g=top-d/length
      }
    }
    return g
  }
  return {place,height}
}
