// A compiler change can change a kit key without changing the shipped art.
// Fingerprint the actual level buffers, resolved materials, detail ranges
// and placement support independently of glTF offsets and atlas indices.
import {join} from 'node:path'
import assert from 'node:assert/strict'
import {json,sha,stamp,verify} from './files.mjs'
import {library} from './read.mjs'

const bytes=a=>[a.constructor.name,a.length,sha(Buffer.from(a.buffer,a.byteOffset,a.byteLength))]
export function inventory(dir){
  const {files,key}=verify(dir)
  const assets=library(dir,'library')
  const gltf=json(join(dir,'library.gltf'))
  const registry=json(join(dir,'registry.json'))
  const material=new Map()
  for(const entry of gltf.materials){
    const normalized=JSON.stringify(entry,(key,value)=>{
      if(!key.endsWith('Texture')||!Number.isInteger(value?.index))return value
      const {index,...fields}=value
      const id=gltf.images[gltf.textures[index].source].uri
      assert(files[id],'Missing texture '+id)
      return {...fields,id,image:files[id],mips:files[id+'.mips']}
    })
    material.set(entry.name,sha(normalized))
  }
  const variants={}
  for(const [id,{levels,ranges,...layout}] of Object.entries(registry)){
    const meshes=[],surfaces=[]
    for(const level of levels){
      const parts=assets[level.name].parts
      meshes.push(stamp(parts.map(p=>[bytes(p.indices),
        Object.keys(p.attributes).sort().map(k=>[k,...bytes(p.attributes[k])])])))
      surfaces.push(stamp(parts.map(p=>{
        assert(material.has(p.material),'Missing material '+p.material)
        return material.get(p.material)
      })))
    }
    const triangles=levels.map(l=>l.triangles)
    variants[id]={meshes,surfaces,ranges,triangles,layout:stamp(layout)}
  }
  const maps=Object.fromEntries(Object.entries(files).filter(([name])=>/\.(jpg|png|mips)$/.test(name)))
  return {kit:key,variants,maps}
}

const union=(a,b)=>[...new Set([...Object.keys(a),...Object.keys(b)])].sort()
export function affected(a,b){
  const changed=[],added=[],removed=[],same=[]
  const maps=union(a.maps,b.maps).filter(id=>a.maps[id]!==b.maps[id])
  for(const id of union(a.variants,b.variants)){
    const x=a.variants[id],y=b.variants[id]
    if(!x){added.push(id);continue}
    if(!y){removed.push(id);continue}
    const levels=field=>union(x[field],y[field]).filter(i=>x[field][i]!==y[field][i]).map(Number).sort((a,b)=>a-b)
    const meshes=levels('meshes'),surfaces=levels('surfaces'),ranges=levels('ranges')
    const support=x.layout!==y.layout
    if(meshes.length||surfaces.length||ranges.length||support)
      changed.push({id,meshes,surfaces,ranges,support,before:x.triangles,after:y.triangles})
    else same.push(id)
  }
  return {from:a.kit,to:b.kit,changed,added,removed,same,maps}
}

