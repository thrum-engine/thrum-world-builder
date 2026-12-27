// Rebuild the supported static scene from the checked placement frame.
// The game may keep an arbitrary hierarchy, unused images and editor
// metadata in its GLB. Only active geometry and paints enter the library.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {local} from './project.mjs'
import {PackedDocument} from './packed-document.mjs'
import {asModel} from './read.mjs'
import {decodeProp,propMaterial} from './prop.mjs'
import {attachPoints} from './prop-light.mjs'
import {basis} from './basis.mjs'
import {finish} from './geometry-finish.mjs'
import {json} from './files.mjs'
import {propLevel} from './prop-level.mjs'

export async function releaseProp(game,pack,{id,levels}){
  const doc=new PackedDocument({wind:false,processPart:p=>finish(basis(p))})
  const materials=new Map(),written=new Set(),lods=[]
  for(const [i,level] of levels.entries()){
    const model=await decodeProp(readFileSync(local(game,'world/props/'+level.id+'.glb')))
    assert.equal(model.hash,level.sha256,level.id+' changed after inspection')
    function texture(key){
      const {file,data}=model.maps.get(key)
      if(!written.has(file)){
        writeFileSync(join(pack,'textures',file),data,{flag:'wx'})
        written.add(file)
      }
      return doc.texture('textures/'+file)
    }
    const parts=model.geometry.map(({slot,indices,hasUV,attributes:a})=>{
      const paint=model.paints.get(slot),sides=model.sided.has(slot)
      const mapped=model.textured.has(slot),key=JSON.stringify([paint,sides,mapped])
      if(!materials.has(key)){
        const name='finish-'+materials.size
        const material={name,...propMaterial(doc,paint,texture,{mapped,sides})}
        doc.materials.set(name,doc.g.materials.push(material)-1)
        materials.set(key,name)
      }
      const attributes={POSITION:a.POSITION,NORMAL:a.NORMAL}
      // Keep authored coordinates on plain metal too. A game can
      // retexture a fitting without unwrapping it a second time.
      if(mapped||hasUV)attributes.TEXCOORD_0=a.TEXCOORD_0
      if(paint.normal)attributes.TANGENT=new Float32Array(a.POSITION.length/3*4)
      return {material:materials.get(key),indices,attributes}
    })
    const name=id+'-lod'+i
    const stats=doc.add(asModel({name,parts}))
    assert.equal(stats.triangles,level.triangles)
    if(i)assert(stats.bytes<lods[i-1].bytes,name+' saves no bytes in the published file')
    doc.place(name)
    attachPoints(doc,model.lights)
    lods.push({scene:i,name,distance:level.distance,bytes:stats.bytes,triangles:stats.triangles,
      ...(model.lights.length?{lights:model.lights}:{}),
      size:model.size,bearing:level.bearing})
  }
  assert.equal(doc.tangentFallbacks,0,'Invalid tangent frames in '+id)
  doc.g.scenes=doc.g.scenes[0].nodes.map(i=>({name:doc.g.nodes[i].name,nodes:[i]}))
  doc.write(pack,id)
  // Verify the exact single-level file a game will get, including
  // quantised attributes, packed textures and child light transforms.
  const src=json(join(pack,id+'.gltf')),bin=readFileSync(join(pack,id+'.bin'))
  for(const lod of lods){
    const bytes=propLevel(src,bin,lod,uri=>readFileSync(local(pack,uri)))
    const copy=await decodeProp(bytes)
    assert.equal(copy.warnings,0,'Warnings in packed '+lod.name)
    assert.equal(copy.triangles,lod.triangles)
    assert(copy.size.every((v,k)=>Math.abs(v-lod.size[k])<=.001),'Level changed dimensions')
    assert(copy.pivot.every(v=>Math.abs(v)<=.001),'Level moved the placement centre')
    lod.sha256=copy.hash
  }
  return {biome:'props',lods,materials:materials.size}
}
