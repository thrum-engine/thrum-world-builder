// Start with the same finished triangles and collision data as the game.
// The interchange stores each chart once and one scene per variant/level.
import assert from 'node:assert/strict'
import {mkdirSync,readFileSync} from 'node:fs'
import {join} from 'node:path'
import validator from 'gltf-validator'
import {PackedDocument} from './packed-document.mjs'
import {stampMaps} from './stamp-maps.mjs'
import {stampSource} from './stamp-source.mjs'
import {json,sha} from './files.mjs'
import {asModel,library} from './read.mjs'
import {geometryCheck} from './production.mjs'
import {propLevel} from './prop-level.mjs'

function checkPacked(original,packed){
  assert.deepEqual(original.tags,packed.tags)
  assert.equal(packed.parts.length,original.parts.length)
  for(const [i,p] of packed.parts.entries()){
    const src=original.parts[i]
    assert.equal(p.material,src.material)
    assert.deepEqual(p.indices,src.indices)
    assert.deepEqual(Object.keys(p.attributes),Object.keys(src.attributes))
    for(const [field,a] of Object.entries(p.attributes)){
      const b=src.attributes[field]
      if(field==='NORMAL'||field==='TANGENT')
        assert(a.length===b.length&&a.every((v,k)=>Math.abs(v-b[k])<=.000016),'Direction changed in '+packed.name)
      else assert.deepEqual(a,b,field+' changed in '+packed.name)
    }
  }
}

export async function packStamps(dir,id,kind,kit,originals){
  assert.equal(kit.report.fallbacks,0,'Resolve fallback tangent frames before packing '+id)
  mkdirSync(join(dir,'textures'),{recursive:true})
  const registry=structuredClone(kit.registry),variants=[],doc=new PackedDocument()
  for(const [key,asset] of Object.entries(registry)){
    const index=Number(key.slice(kind.length+1))
    assert.equal(key,kind+'-'+index)
    variants.push(index)
    for(const [i,lod] of asset.levels.entries()){
      assert.equal(lod.name,key+'-'+i)
      const stats=doc.add(asModel(originals[lod.name]))
      assert.deepEqual(stats.bounds,lod.bounds)
      assert.equal(stats.triangles,lod.triangles)
      assert(stats.bytes<lod.bytes&&(!i||stats.bytes<asset.levels[i-1].bytes),'Unreduced stamp '+lod.name)
      doc.place(lod.name)
      Object.assign(lod,{mesh:stats.mesh,bytes:stats.bytes,scene:stats.mesh})
    }
  }
  await stampMaps(dir,kind,variants,doc.g.images)
  doc.g.scenes=doc.g.nodes.map(({name},i)=>({name,nodes:[i]}))
  doc.write(dir,id)
  const src=json(join(dir,id+'.gltf')),bin=readFileSync(join(dir,id+'.bin'))
  const models=library(dir,id),maps=new Map(src.images.map(({uri})=>[uri,readFileSync(join(dir,uri))]))
  const measurements={}
  for(const [key,{levels,ranges}] of Object.entries(registry)){
    const stats=[]
    for(const [i,lod] of levels.entries()){
      checkPacked(originals[lod.name],models[lod.name])
      const shape=geometryCheck(key,models[lod.name],i,lod,levels[i-1],ranges[i],ranges[i-1]??0)
      const glb=propLevel(src,bin,lod,uri=>maps.get(uri))
      const {issues}=await validator.validateBytes(new Uint8Array(glb))
      assert(!issues.numErrors&&!issues.numWarnings,lod.name+' '+JSON.stringify(issues.messages.slice(0,3)))
      lod.sha256=sha(glb)
      stats.push({name:lod.name,triangles:lod.triangles,bytes:lod.bytes,sha256:lod.sha256,topology:shape})
    }
    measurements[key]=stats
  }
  const {generator}=stampSource(kind,variants)
  const ranges=registry[Object.keys(registry)[0]].ranges
  // The library supplies these three tiles directly. Shared terrain
  // layers (including moss) keep the game's own independent cache.
  const {seams}=json(join(kit.dir,'maps.json'))
  const tiles=Object.fromEntries(Object.entries(seams).filter(([id])=>['bark','heartwood','drift'].includes(id)))
  return {dir,models,src,measurements,mesh:{biome:'families',family:kind,variants,ranges,registry,generator,tiles}}
}
