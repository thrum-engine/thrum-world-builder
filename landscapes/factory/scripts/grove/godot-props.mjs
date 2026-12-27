// Use the same embedded bytes, surface transforms and texture compression
// as a game kit. The host can load every instance without an editor import.
import {join} from 'node:path'
import {writeFileSync} from 'node:fs'
import {publish,fileHash} from './files.mjs'
import {loadEmbeds} from './embed-plan.mjs'
import {basis} from './basis.mjs'

export async function godotEmbeds(source,base){
  if(!source.scene.embeds)return
  const {models,placements}=await loadEmbeds(source)
  const parts={},materials={},textures=new Map()
  for(const [id,model] of models){
    for(const [key,{data,rgba8Mips,linear}] of model.maps){
      const file=key+(linear?key.endsWith('-orm')?'.orm':'.normal':'')+'.png'
      textures.set(key,{file,data,rgba8Mips})
    }
    parts[id]={name:id,parts:model.geometry.map(({slot,attributes,indices})=>{
      const material=id+'-'+slot,paint=model.paints.get(slot)
      const {color,normal,relief,tint,rough,metal,orm,emissive,emission,energy=1}=paint
      materials[material]={prop:true,base:textures.get(color).file,tint,rough,metal,
        ...(orm?{orm:textures.get(orm).file}:{}),
        ...(emissive?{emissive:textures.get(emissive).file}:{}),
        ...(emission?{emission:emission.map(v=>v*energy)}:{}),
        ...(normal?{normal:textures.get(normal).file,strength:relief[1]}:{})}
      const count=attributes.POSITION.length/3
      const part={material,indices,attributes:{...attributes,
        COLOR_0:new Uint8Array(count*4).fill(255),_WIND:new Uint8Array(count*4)}}
      if(!normal)return part
      part.attributes.TANGENT=new Float32Array(count*4)
      return basis(part)
    })}
  }
  const dir=join(base,'props',source.scene.embeds)
  const {files}=await publish(dir,async path=>{
    const files={}
    for(const {file,data} of textures.values()){
      writeFileSync(join(path,file),data)
      files[file]=fileHash(join(path,file))
    }
    return {files}
  })
  const lookup=new Map(placements.map(p=>[p.id,p])),claimed=new Set()
  const instances=placements.map(({id,asset,at,yaw,scale,cooked,body,support,ends,runs,thickness,piles,lights})=>{
    const row={id,asset,at,yaw,scale,axes:cooked.slice(0,3)}
    if(lights)row.lights=lights
    if(runs)Object.assign(row,{runs,thickness,piles})
    if(body){
      // The rectangular panel ends on the pier axis. Each round pier
      // belongs to exactly one streamed body, even at a stepped corner.
      const caps=[]
      for(const end of ends)if(!claimed.has(end)){
        const p=lookup.get(end)
        caps.push({at:p.at,top:p.support.top,id:end})
        claimed.add(end)
      }
      Object.assign(row,{body,top:support.top,caps})
    }
    return row
  })
  const maps=Object.keys(files)
  const rgba8=Array.from(textures.values()).reduce((n,t)=>n+t.rgba8Mips,0)
  return {parts,materials,instances,dir,maps,rgba8}
}
