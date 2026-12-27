// Standalone production does not load a game or compile a terrain. A GLB is
// the single-asset interchange. The library stores shared atlases only once.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {renameSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {familySpec,search,families} from './recipe.mjs'
import {json,save,publish,fileHash,stamp,tools} from './files.mjs'
import {admit} from './production.mjs'
import {catalog,inspect,hashes} from './catalog.mjs'
import {topology,textureStretch} from './topology.mjs'
import {asModel,library} from './read.mjs'
import {Document} from './gltf.mjs'

export function specimen(lib,name,out){
  const model=lib.models[name],doc=new Document()
  const stats=doc.add(asModel(model))
  doc.place(name)
  doc.glb(out,lib.kit)
  return {stats,topology:topology(model),stretch:model.parts.map(p=>textureStretch(p)).filter(Boolean)}
}

export async function makeFamily(out,brief,limits,options){
  const request=typeof brief==='string'?{kind:brief}:brief
  const {kind,id=kind}=request
  assert(/^[a-z][a-z0-9-]+$/.test(id),'Give a short family ID')
  const spec=familySpec(request)
  const kit=await catalog(out,spec,undefined,options)
  admit(kit,limits)
  if(request.limits!==undefined)admit(kit,{[kind]:request.limits})
  const input={request,kit:kit.key,writer:fileHash(join(tools,'family.mjs')),test:fileHash(join(tools,'topology.mjs'))}
  const key=id+'-'+stamp(input),dir=join(out,'families',key)
  const report=await publish(dir,async folder=>{
    const models=library(kit.dir,'library')
    const rows={}
    for(const [name,prototype] of Object.entries(kit.registry)){
      const levels=[]
      for(const [i,tier] of prototype.levels.entries()){
        const file=name+'-lod'+i+'.glb',path=join(folder,file)
        const {stats,topology,stretch}=specimen({models,kit:kit.dir},tier.name,path)
        assert(!topology.shading.inverted,'Inverted shading normals in '+tier.name+' '+JSON.stringify(topology.shading))
        assert.equal(stats.triangles,tier.triangles)
        const validation=await inspect(path)
        levels.push({file,range:prototype.ranges[i],triangles:stats.triangles,bytes:stats.bytes,bounds:stats.bounds,
          topology,stretch,validation,materials:Object.keys(topology.materials)})
      }
      rows[name]={role:prototype.role,height:prototype.height,radius:prototype.radius,reach:prototype.reach,
        support:prototype.foot,bole:prototype.bole,inspection:models[prototype.levels[0].name].tags?.inspect,levels}
    }
    const maps=json(join(kit.dir,'maps.json'))
    save(join(folder,'family.json'),{schema:1,id,name:families[kind].label,units:'metres',up:'+Y',pivot:'Ground at the local origin. Windthrows are balanced on the lower envelope of their support samples.',
      request,kit:kit.key,registry:rows,wind:['_WIND.x whole plant','y limb','z flutter','w phase'],textures:maps.textures})
    save(join(folder,'recipe.json'),spec)
    save(join(folder,'brief.json'),request)
    return {key,kit:kit.key,kind,prototypes:kit.report.prototypes,meshes:kit.report.meshes,
      production:kit.report.production,review:'Requires visual inspection of the exported meshes in context.',files:hashes(folder)}
  })
  const tmp=join(out,'families','.'+id+'-'+process.pid+'.json')
  save(tmp,{key,kit:kit.key})
  renameSync(tmp,join(out,'families',id+'.json'))
  return {dir,kit,report}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [name,out,...more]=process.argv.slice(2)
  if(!name||name==='list'){
    for(const row of search([out,...more].filter(Boolean).join(' ')))console.log(row.kind,' ',row.label,' ',row.forms.join(', '))
  }else{
    assert(out,'Usage: family.mjs <kind|brief.json> <output>')
    const recipe=name.endsWith('.json')?json(resolve(name)):name
    const {dir,report,kit}=await makeFamily(resolve(out),recipe)
    console.log(JSON.stringify({directory:dir,shared:kit.dir,prototypes:report.prototypes,levels:report.meshes}))
  }
}
