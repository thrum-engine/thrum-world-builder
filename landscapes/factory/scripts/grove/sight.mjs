// A soft obstruction is different from a collision. Voxelise the actual
// high mesh once per prototype. Query it in local space when scouting a QA
// route. This runs after publishing. It cannot change a single placement.
import {join} from 'node:path'
import {readFileSync} from 'node:fs'
import {Vector3,Matrix4,Quaternion} from 'three'
import {windowKeys,cellAt} from './pages.mjs'
import {decode} from './stream.mjs'
import {library,rotation} from './read.mjs'

const pitch=.31,bucket=8
const bin=(x,y,z)=>Math.floor(x/pitch)+512*Math.floor(z/pitch)+512*512*Math.floor(y/pitch)
function volume(model){
  const grid=new Set(),a=new Vector3(),b=new Vector3(),c=new Vector3(),p=new Vector3()
  let radius=0
  for(const {attributes,indices} of model.parts){
    const src=attributes.POSITION
    for(let i=0;i<indices.length;i+=3){
      a.fromArray(src,3*indices[i]);b.fromArray(src,3*indices[i+1]);c.fromArray(src,3*indices[i+2])
      const steps=Math.max(1,Math.ceil(Math.max(a.distanceTo(b),a.distanceTo(c),b.distanceTo(c))/(pitch*.84)))
      b.sub(a);c.sub(a)
      for(let j=0;j<=steps;j++)for(let k=0;k<=steps-j;k++){
        p.copy(a).addScaledVector(b,j/steps).addScaledVector(c,k/steps)
        radius=Math.max(radius,p.x*p.x+p.z*p.z)
        grid.add(bin(p.x,p.y,p.z))
      }
    }
  }
  return {grid,radius:Math.sqrt(radius)+.6}
}
export function lineOfSight(kit,area,names,local){
  const raw=readFileSync(join(area,'placements.bin'))
  const placements=decode(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.length),names)
  const tiles=new Map(),templates=new Map(),point=new Vector3()
  const models=kit.models??library(kit.dir,'library')
  const seen=new Set()
  const index=(x,z)=>Math.floor(x/bucket)*1048576+Math.floor(z/bucket)
  function add(p,brush){
    const entry=kit.registry[p.asset]
    if(!entry)return
    // Include the actual silhouette of tall brush at eye height. A path
    // can brush through a low shrub without taking a twig to the face.
    if(!entry.canopy&&!p.asset.startsWith('column-')&&
       (!/^(willow|salal|maple)-/.test(p.asset)||entry.levels[0].bounds[1][1]*p.scale[1]<.84))return
    if(!templates.has(p.asset))templates.set(p.asset,volume(models[entry.levels[0].name]))
    const {grid,radius}=templates.get(p.asset)
    const r=radius*Math.max(...p.scale)
    const matrix=new Matrix4().compose(new Vector3(p.x,p.y,p.z),new Quaternion().fromArray(rotation(p)),new Vector3(...p.scale))
    const record={x:p.x,z:p.z,r2:r*r,transform:matrix.invert(),grid,brush}
    for(let i=Math.floor((p.x-r)/bucket);i<=Math.floor((p.x+r)/bucket);i++)
      for(let j=Math.floor((p.z-r)/bucket);j<=Math.floor((p.z+r)/bucket);j++){
        const key=index(i*bucket,j*bucket)
        if(!tiles.has(key))tiles.set(key,[])
        tiles.get(key).push(record)
      }
  }
  for(const p of placements)add(p,false)
  // Understory is only available from fine pages. Decode them on demand
  // with a one-page halo, and keep brush a soft choice for the scout.
  let previous
  function nearby(x,z){
    if(!local)return
    const here=cellAt(local.layout,x,z).join(',')
    if(previous===here)return
    previous=here
    for(const key of windowKeys(local.layout,x,z,1)){
      if(seen.has(key))continue
      seen.add(key)
      for(const p of local.page(key).records(names))add(p,true)
    }
  }
  return (x,y,z,r=.17,includeBrush=false)=>{
    if(includeBrush)nearby(x,z)
    for(const obj of tiles.get(index(x,z))||[]){
      if(obj.brush&&!includeBrush)continue
      if((x-obj.x)**2+(z-obj.z)**2>obj.r2)continue
      const {x:a,y:b,z:c}=point.set(x,y,z).applyMatrix4(obj.transform)
      if(obj.grid.has(bin(a,b,c))||obj.grid.has(bin(a-r,b,c))||obj.grid.has(bin(a+r,b,c))||
         obj.grid.has(bin(a,b,c-r))||obj.grid.has(bin(a,b,c+r))||
         obj.grid.has(bin(a,b+r,c))||obj.grid.has(bin(a,b-r,c)))return true
    }
    return false
  }
}
