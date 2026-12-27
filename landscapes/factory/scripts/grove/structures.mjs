import {join} from 'node:path'
import {writeFileSync} from 'node:fs'
import {save,json,stamp,publish} from './files.mjs'
import {fingerprint,hashes,inspect} from './catalog.mjs'
import {Document} from './gltf.mjs'
import {blocks,city,concourse,finishes} from './civil-mesh.mjs'
import {bridge} from './viaduct.mjs'
import {plan} from './route-plan.mjs'
import {clamp} from './math.mjs'
export {finishes}

export const structureFiles=['structures.mjs','route-plan.mjs','civil-mesh.mjs','viaduct.mjs','stone.mjs','mesh.mjs','route.mjs','earthworks.mjs','math.mjs','gltf.mjs']
export function bake({track,plots},grid,h,seed){
  const {origin:[x0,z0],width:w,length:l}=grid
  const support=(x,z)=>h[clamp(Math.round(x-x0),0,w)+clamp(Math.round(z-z0),0,l)*(w+1)]
  const tiles=blocks()
  city(tiles,plots,seed)
  concourse(tiles,plots,track,seed)
  bridge(tiles,track,support,seed)
  return tiles.models()
}
export function assemblyFor(source){
  if(!source.scene.construction)return
  const data=json(join(source.site,'construction.json'))
  const {spec}=json(join(source.site,'inputs.json'))
  const models=bake(data,source.scene.world.grid,source.data.h,spec.seed)
  return {data,models}
}
class Assembly extends Document{
  material(name){
    if(!this.materials.has(name)){
      const {rough,metal,light}=finishes[name]
      const mat={name,pbrMetallicRoughness:{metallicFactor:metal??0,roughnessFactor:rough},emissiveFactor:light,
        doubleSided:true}
      this.materials.set(name,this.g.materials.push(mat)-1)
    }
    return this.materials.get(name)
  }
}
export async function publishWorks(base,world,spec,works){
  const {track,plots,work,h}=works
  const dir=join(base,'courses',spec.id+'-'+stamp([spec.construction,spec.graded,spec.seed,spec.name,world,fingerprint(structureFiles)]))
  const report=await publish(dir,async path=>{
    const models=bake(works,world.grid,h,spec.seed)
    const glb=new Assembly({wind:false})
    let triangles=0,bytes=0,detailTriangles=0
    for(const model of models){
      const stats=glb.add(model)
      glb.place(model.name)
      triangles+=stats.triangles
      bytes+=stats.bytes
      if(model.tags.detail)detailTriangles+=stats.triangles
    }
    const asset=join(path,'works.glb')
    glb.glb(asset)
    const validation=await inspect(asset)
    save(join(path,'course.json'),{track,plots,work,grid:world.grid,heightField:'graded.f32',source:spec.surface?.sha256,graded:spec.graded})
    writeFileSync(join(path,'graded.f32'),Buffer.from(h.buffer,h.byteOffset,h.byteLength))
    await plan({...world,name:spec.name},works,join(path,'plan.png'))
    return {length:track.length,seconds:track.seconds,jumps:track.drops.map(({from,airS,airborneM,catchM})=>({from,airS,airborneM,catchM})),
      plots:plots.length,locked:plots.filter(p=>p.fixed).map(p=>p.id),work,meshes:models.length,triangles,detailTriangles,bytes,validation,files:hashes(path)}
  })
  const {files,...summary}=report
  return {dir,...summary}
}
