// One validator and one cost model for both studio candidates and published kits.
import {readFileSync,statSync} from 'node:fs'
import {join} from 'node:path'
import {createRequire} from 'node:module'
import assert from 'node:assert/strict'
import {inspectPayload,checkPayloadLinks} from '../../../../landscapes/factory/scripts/grove/kit-audit.mjs'
import {modelBounds} from '../../../../landscapes/factory/scripts/grove/machines/site.mjs'
import {symbol,word} from '../../../../landscapes/factory/scripts/grove/sdk/syntax.mjs'

const require=createRequire(process.cwd()+'/package.json')
const sharp=require('sharp')
const {dir,id,files,kind,entry,semantics}=JSON.parse(readFileSync(0,'utf8'))
symbol(id)
const budgets=await inspectPayload(dir,files)
const metrics={}
for(const [name,model] of Object.entries(budgets.models)){
  const path=join(dir,name)
  symbol(name.slice(0,-4))
  const raw=readFileSync(path)
  const doc=JSON.parse(raw.subarray(20,20+raw.readUInt32LE(12)))
  const blob=raw.subarray(28+raw.readUInt32LE(12))
  let texture_pixels=0
  for(const image of doc.images??[]){
    const {byteOffset=0,byteLength}=doc.bufferViews[image.bufferView]
    const {width,height}=await sharp(blob.subarray(byteOffset,byteOffset+byteLength)).metadata()
    assert(width%4===0&&height%4===0,'Texture needs four-pixel block alignment in '+name)
    texture_pixels+=width*height
  }
  const bounds=modelBounds(raw).map(row=>row.map(v=>+v.toFixed(6)))
  const size=bounds[1].map((v,i)=>+(v-bounds[0][i]).toFixed(6))
  const primitives=doc.meshes.flatMap(m=>m.primitives)
  const draws=primitives.length
  const pbr=doc.materials?.map(m=>m.pbrMetallicRoughness)??[]
  const flags={albedo:pbr.some(m=>m?.baseColorTexture),normal:doc.materials?.some(m=>m.normalTexture)??false,
    finish:pbr.some(m=>m?.metallicRoughnessTexture),wind:primitives.some(p=>p.attributes._WIND!==undefined)}
  metrics[name]={triangles:model.triangles,draws,vertices:model.vertices,bytes:statSync(path).size,
    texture_pixels,bounds_m:bounds,size_m:size,channels:flags}
}
for(const [name,m] of Object.entries(semantics.members)){
  word(name)
  const primary=metrics[m.model]
  assert(primary,'Missing member '+m.model)
  const {size_m,bounds_m,triangles,draws}=primary
  if(m.bounds_m)assert(m.bounds_m.every((row,i)=>row.every((v,k)=>Math.abs(v-bounds_m[i][k])<.001)),
    'Member bounds disagree with its geometry in '+name)
  Object.assign(m,{bounds_m,size_m,triangles,draws})
  let last=triangles
  for(const lod of m.lods??[]){
    assert(metrics[lod]?.triangles>0&&metrics[lod].triangles<last,'LODs must get lighter in '+name)
    last=metrics[lod].triangles
  }
}
checkPayloadLinks({kind,entry,files,semantics,budgets})
process.stdout.write(JSON.stringify({budgets,metrics,semantics}))
