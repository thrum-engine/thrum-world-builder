// Standalone foliage comes from a registered species or an older family.
// In the latter the family registry is authoritative. Some distant models
// have no variant tag and use a padded cutout above the actual shoot.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {json} from './files.mjs'
import {families} from './recipe.mjs'
import {SPECIES} from './species-registry.mjs'
import {readLibrary} from './read.mjs'

const foliage=new Set(['fir','parasol','fern','sorrel','maple','willow','salal','tuft','flower'])
export const supportsMotion=kind=>foliage.has(kind)||Object.hasOwn(SPECIES,kind)

export function motionFiles(dir){
  const {request:{kind},registry}=json(join(dir,'family.json'))
  assert(supportsMotion(kind),'Choose a foliage family')
  return Object.entries(registry).flatMap(([name,row])=>{
    const variant=Number(name.slice(kind.length+1))
    assert(Number.isInteger(variant)&&name===kind+'-'+variant,'Unknown plant '+name)
    // Keep a single reference height so the three or four source levels
    // have the same period, even when a distant sheet has a taller rim.
    const height=row.levels[0].bounds[1][1]
    return row.levels.map(({file},lod)=>({path:join(dir,file),id:kind,variant,lod,height,role:row.role}))
  })
}

export function motionPlant(bytes,member){
  const end=20+bytes.readUInt32LE(12)
  const g=JSON.parse(bytes.subarray(20,end)),bin=bytes.subarray(end+8)
  const [mesh]=g.meshes
  assert(g.meshes.length===1&&!mesh.weights&&!g.animations&&g.nodes.length===1&&g.nodes[0].mesh===0,
    'Choose one unanimated Grove plant GLB')
  const tag=mesh.extras??{}
  const {id=tag.species,variant=tag.variant,lod=tag.lod}=member??{}
  assert(supportsMotion(id)&&Number.isInteger(variant)&&Number.isInteger(lod)&&
    (tag.species?tag.species===id&&tag.variant===variant&&tag.lod===lod:mesh.name===id+'-'+variant+'-'+lod),
    'Plant does not match its registry')
  assert(g.buffers.length===1&&!g.buffers[0].uri&&(g.images??[]).every(i=>i.bufferView!=null),'Use embedded textures')
  const [plant]=Object.values(readLibrary(g,bin))
  const use=[false,false,false]
  const bounds=mesh.primitives.map((p,i)=>{
    const w=g.accessors[p.attributes._WIND],position=g.accessors[p.attributes.POSITION]
    assert(w?.normalized&&w.type==='VEC4'&&w.componentType===5121&&w.count===position.count,
      'Expected normalized byte wind paint')
    const paint=plant.parts[i].attributes._WIND
    for(let j=0;j<paint.length;j+=4)for(let k=0;k<3;k++)if(paint[j+k])use[k]=true
    return position
  })
  const min=[0,1,2].map(i=>Math.min(...bounds.map(b=>b.min[i])))
  const max=[0,1,2].map(i=>Math.max(...bounds.map(b=>b.max[i])))
  const height=member?.height??max[1],sp=SPECIES[id]??families[id]
  const role=tag.growth?.role??sp.forms?.[variant]?.role??member?.role
  return {g,bin,mesh,plant,sp,id,variant,lod,role,min,max,height,use}
}
