// A published prop shares one bin and texture library across its scenes.
// A game imports one self-contained GLB at a time. Copy the packed accessors
// verbatim, selecting only the chosen scene's geometry, lights and maps.
import assert from 'node:assert/strict'
import {Document} from './gltf.mjs'
import {attachPoints,punctual} from './prop-light.mjs'

const vec='KHR_mesh_quantization'
export function propLevel(src,bin,lod,image){
  return levelDocument(src,bin,lod).binary(image)
}

export function levelDocument(src,bin,lod){
  const {name,scene,lights=[]}=lod
  assert.equal(src.buffers.length,1)
  assert.equal(src.buffers[0].byteLength,bin.length)
  const {nodes}=src.scenes[scene]
  assert.equal(nodes.length,1)
  const root=src.nodes[nodes[0]]
  assert.equal(root.name,name)
  assert.deepEqual(root.translation,[0,0,0])
  assert.deepEqual(root.rotation,[0,0,0,1])
  assert.deepEqual(root.scale,[1,1,1])
  assert(!root.matrix)
  const mesh=src.meshes[root.mesh]
  assert.equal(mesh.name,name)
  const doc=new Document({wind:false})
  if(src.extensionsRequired?.includes(vec))doc.g.extensionsRequired=[vec]
  if(src.extensionsUsed?.includes(vec))doc.g.extensionsUsed=[vec]
  const materials=new Map()
  function material(slot){
    if(materials.has(slot))return materials.get(slot)
    const m=structuredClone(src.materials[slot]),p=m.pbrMetallicRoughness
    for(const ref of [p.baseColorTexture,p.metallicRoughnessTexture,m.normalTexture,m.occlusionTexture,m.emissiveTexture]){
      if(!ref)continue
      const {source,sampler}=src.textures[ref.index]
      const uri=src.images[source].uri
      assert(sampler===undefined&&/^textures\/[\w.-]+\.(?:png|jpe?g)$/.test(uri),'Unexpected prop texture')
      ref.index=doc.texture(uri).index
    }
    for(const key of Object.keys(m.extensions??{})){
      assert.equal(key,'KHR_materials_emissive_strength')
      doc.g.extensionsUsed??=[]
      if(!doc.g.extensionsUsed.includes(key))doc.g.extensionsUsed.push(key)
    }
    const index=doc.g.materials.push(m)-1
    materials.set(slot,index)
    return index
  }
  function access(i){
    const a=src.accessors[i],v=src.bufferViews[a.bufferView]
    const {buffer,byteOffset:start=0,byteLength:length,target,byteStride}=v
    assert(buffer===0&&!a.sparse&&!v.extensions&&Number.isSafeInteger(start)&&Number.isSafeInteger(length)&&
      start>=0&&length>0&&start+length<=bin.length,'Unexpected prop buffer view')
    const bufferView=doc.bytes(bin.subarray(start,start+length),target)
    if(byteStride!==undefined)doc.g.bufferViews[bufferView].byteStride=byteStride
    return doc.g.accessors.push({...a,bufferView})-1
  }
  const primitives=mesh.primitives.map(p=>({material:material(p.material),indices:access(p.indices),
    attributes:Object.fromEntries(Object.entries(p.attributes).map(([field,i])=>[field,access(i)]))}))
  assert.equal(doc.size,lod.bytes,'Incorrect mesh size for '+name)
  doc.meshes.set(name,doc.g.meshes.push({name,primitives,...(mesh.extras?.species?{extras:mesh.extras}:{})})-1)
  doc.place(name)
  const sources=(root.children??[]).map(child=>{
    const node=src.nodes[child]
    assert(!node.matrix&&node.mesh===undefined&&!node.children,'Unexpected node under prop')
    const i=node.extensions[punctual].light
    const {type,color,intensity,range}=src.extensions[punctual].lights[i]
    assert.equal(type,'point')
    return {position:node.translation,color,intensity,range}
  })
  assert.deepEqual(sources,lights,'Point lights disagree with the published level')
  attachPoints(doc,sources)
  return doc
}
