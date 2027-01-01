import {join,resolve} from 'node:path'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {Quaternion,Euler} from 'three'
import {gunzipSync} from 'node:zlib'
import {unpack,cellAt,cellKey} from './pages.mjs'
import {roots} from './wood.mjs'
import {rootBed} from './land.mjs'
import {basis} from './basis.mjs'
import {verify,json,sha} from './files.mjs'
import {sample} from '../world/terrain.mjs'
import {refined} from '../../viewers/grove/relief.js'
import {decode} from './stream.mjs'
import {instanceKey} from './probe.mjs'

const types={5121:Uint8Array,5123:Uint16Array,5125:Uint32Array,5126:Float32Array}
const count={SCALAR:1,VEC2:2,VEC3:3,VEC4:4}
export function library(dir,base){
  return readLibrary(json(join(dir,base+'.gltf')),readFileSync(join(dir,base+'.bin')))
}
export function readLibrary(g,bytes){
  function slice(index){
    const a=g.accessors[index],v=g.bufferViews[a.bufferView],T=types[a.componentType]
    const start=v.byteOffset??0,offset=a.byteOffset??0,width=count[a.type]
    assert(v.buffer===0&&Number.isSafeInteger(start)&&start>=0&&Number.isSafeInteger(v.byteLength)&&
      start+v.byteLength<=bytes.byteLength&&Number.isSafeInteger(offset)&&offset>=0&&
      Number.isSafeInteger(a.count)&&a.count>0&&Number.isInteger(width)&&!a.sparse,'Invalid library view')
    if(a.componentType===5122){
      assert(a.normalized&&(width===3||width===4)&&v.byteStride===8&&
        offset===0&&v.byteLength===8*a.count,'Invalid packed direction')
      const q=new Int16Array(bytes.buffer,bytes.byteOffset+start,a.count*4)
      const f=new Float32Array(a.count*width)
      for(let i=0;i<a.count;i++)for(let j=0;j<width;j++)f[i*width+j]=Math.max(-1,q[i*4+j]/32767)
      return f
    }
    assert(T&&!v.byteStride&&offset+a.count*width*T.BYTES_PER_ELEMENT<=v.byteLength,'Invalid library accessor')
    return new T(bytes.buffer,bytes.byteOffset+start+offset,a.count*width)
  }
  return Object.fromEntries(g.meshes.map(m=>{
    const parts=m.primitives.map(p=>{
      const attrs=Object.fromEntries(Object.entries(p.attributes).map(([k,a])=>[k,slice(a)]))
      return {material:g.materials[p.material].name,attributes:attrs,indices:slice(p.indices)}
    })
    return [m.name,{name:m.name,tags:m.extras,parts}]
  }))
}
export function asModel({name,tags,parts}){
  return {name,tags,parts:()=>parts.map(data=>({buffers:()=>data}))}
}
export const rotation=p=>new Quaternion().setFromEuler(new Euler(p.tilt[0],p.yaw,p.tilt[1],'ZXY')).toArray()
export function loadPage(area,entry){
  const packed=readFileSync(join(area,entry.file))
  const raw=gunzipSync(packed,{maxOutputLength:entry.raw})
  assert.equal(sha(raw),entry.sha256,'Page digest mismatch '+entry.file)
  return unpack(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.length))
}
export function terrainAccess(area,world,layout){
  const cache=new Map()
  const raw=readFileSync(join(area,'heights.f32'))
  const {width,length,step}=world.grid
  const data={h:new Float32Array(raw.buffer,raw.byteOffset,raw.length/4),nx:width/step+1,nz:length/step+1}
  const coarse=(x,z)=>sample(data,world,x,z)
  function page(key){
    if(cache.has(key))return cache.get(key)
    const p=loadPage(area,layout.index[key])
    p.sample=refined(coarse,p.meta,p.heights)
    if(cache.size>=25)cache.delete(cache.keys().next().value)
    cache.set(key,p)
    return p
  }
  const at=(x,z)=>page(cellKey(...cellAt(layout,x,z)))
  const height=(x,z)=>at(x,z).sample(x,z)
  function cover(x,z){
    const {meta,surface}=at(x,z)
    const i=Math.round((x-meta.origin[0])/meta.step),j=Math.round((z-meta.origin[1])/meta.step)
    return surface.subarray((i+j*meta.nx)*4,(i+j*meta.nx)*4+4)
  }
  return {height,cover,page,data}
}
export function read(out,id,bounds,options={}){
  assert(/^[a-z][a-z0-9-]+$/.test(id))
  const descriptor=json(resolve(out,id+'.json'))
  const kit=resolve(out,descriptor.kit),site=resolve(out,descriptor.site)
  const kitReport=verify(kit),siteReport=verify(site)
  assert.equal(kitReport.key,siteReport.kit)
  assert.equal(siteReport.key,descriptor.site)
  const scene=json(join(site,'scene.json')),maps=json(join(kit,'maps.json'))
  const registry={...json(join(kit,'registry.json')),...json(join(site,'registry.json'))}
  const models={...library(kit,'library'),...(scene.attachments?library(site,'attachments'):{})}
  const area=resolve(out,descriptor.area)
  assert.equal(descriptor.area,siteReport.region)
  const ids=json(join(area,'placement-ids.json'))
  const bin=readFileSync(join(area,'placements.bin'))
  const instances=decode(bin.buffer.slice(bin.byteOffset,bin.byteOffset+bin.length),scene.stream.names)
  instances.forEach((p,i)=>{
    p.id=ids[i];assert.equal(instanceKey(p.id),p.key);delete p.previous
  })
  const {height:ground,cover,page,data}=terrainAccess(area,scene.world,scene.layout)
  const patch=bounds||scene.patch
  const [x0,z0,x1,z1]=patch
  const pages=[],solids=[]
  // Materialise only the requested export and its neighbourhood. The whole
  // world is available through the independent page index.
  for(const [key,p] of Object.entries(scene.layout.index)){
    // A census asks for an empty patch. The origin may lie inside a
    // page on a rectangular or offset site, rather than at its edge.
    if(x1<=x0||z1<=z0)break
    if(p.x>=x1||p.z>=z1||p.x+p.w<=x0||p.z+p.h<=z0)continue
    pages.push(key)
    const tile=page(key)
    for(const entry of tile.records(scene.stream.names)){
      assert.equal(instanceKey(entry.id),entry.key);delete entry.previous
      instances.push(entry)
    }
    solids.push(...tile.meta.solids)
  }
  const inside=p=>p.x>=x0&&p.x<x1&&p.z>=z0&&p.z<z1
  let bed
  const sockets=[],stems=new Map(solids.map(s=>[s.id,s.radius]))
  for(const p of instances){
    if(!inside(p))continue
    const e=registry[p.asset]
    if(!e.canopy||options.rootFilter&&!options.rootFilter(p))continue
    const radius=e.radius*p.scale[0]
    if(radius<(scene.canopy==='fir'?.123:.081))continue
    const id='roots/'+p.id,asset='socket-'+p.id
    bed??=rootBed(area,scene.ground.land)
    const levels=[0,1].map(level=>{
      const {model}=roots({...p,radius,hard:bed.hard,floor:scene.ground,player:scene.game?.player,stemRadius:stems.get(p.id)},ground,level)
      const parts=model.parts().map(s=>basis(s.buffers()))
      models[model.name]={name:model.name,tags:model.tags,parts}
      return {name:model.name,triangles:parts.reduce((s,p)=>s+p.indices.length/3,0)}
    })
    registry[asset]={levels,ranges:[8,23],parent:p.id}
    sockets.push({id,key:instanceKey(id),x:p.x,y:p.y,z:p.z,yaw:0,asset,scale:[1,1,1],tone:1,range:1,tilt:[0,0]})
  }
  instances.push(...sockets)
  scene.solids=solids;scene.patch=patch
  const detail={pages,cover,page}
  return {id,descriptor,kit,area,site,kitReport,siteReport,scene,maps,registry,models,instances,data,ground,detail}
}

