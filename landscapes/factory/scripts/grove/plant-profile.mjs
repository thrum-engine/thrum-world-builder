// Inspect decoded geometry once per form. The source verifier and the
// portable GLB viewer make the same choice as Grove's forest preview.
import {BufferAttribute} from 'three'
import {canopy,fitsPlant,leafChoice,meshBands,plantReach,plantShape,usefulMesh} from './plant-lod.mjs'

// Phase by itself cannot move a vertex. Thrum also distinguishes painted
// geometry from models which use the default wind weights.
export function motion(parts){
  if(parts.some(p=>!p.attributes._WIND))return 'default'
  return parts.some(p=>p.attributes._WIND.some((weight,i)=>i%4!==3&&weight))?'painted':'still'
}

export function plantProfile(parts,bounds,surfaces){
  const meshes=parts.map(({attributes,indices},name)=>({name,geometry:{
    index:{count:indices.length,array:indices},
    attributes:{position:new BufferAttribute(attributes.POSITION,3),_wind:attributes._WIND}
  }}))
  return {...plantShape(bounds,plantReach(parts)),bounds,wind:motion(parts),
    triangles:parts.reduce((n,p)=>n+p.indices.length/3,0),canopy:canopy(meshes,surfaces)}
}

export function plantPair(a,b){
  if(!usefulMesh(a.triangles,b.triangles)||a.wind!==b.wind||!fitsPlant(a,b))return
  const height=a.height-a.low
  const [pixels]=meshBands(a.triangles,[b.triangles],1.6*a.crown/height)
  const leaf=leafChoice(a.canopy,b.canopy,a.bounds,b.bounds)
  const drawTriangles=b.triangles+(leaf?.keep===undefined?0:a.canopy.leaves-b.canopy.leaves)
  return {height,pixels,leaf,drawTriangles}
}
