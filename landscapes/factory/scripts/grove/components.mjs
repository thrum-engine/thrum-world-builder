// A world consumes the same verified products as a standalone GLB.
// A changed family can replace its render data without regrowing its
// neighbours. The merged interchange stays self-contained for delivery.
import {join} from 'node:path'
import {copyFileSync,constants,existsSync} from 'node:fs'
import assert from 'node:assert/strict'
import {json,sha,tools} from './files.mjs'
import {library} from './read.mjs'
import {describe} from './gltf.mjs'
import {vista} from './atlas.mjs'
import {ATLAS_GROUPS,SPECIES} from './species-registry.mjs'

const common=['catalog','components','recipe','layers','texture-period','files','foot','balance',
  'basis','geometry-finish','production','outline','normal-field','topology','crossings','read','gltf','mesh','math',
  'materials','atlas','mips','mask-quad','leaves','broadleaf','organ-mesh']
const recipes={
  fir:['fir','shoot','shoot-fit','crown-prune','card-width'],parasol:['cinder','shell','graft','fibres'],glass:['rosette','shell','normal-fit','reduce'],
  column:['jointing','column','normal-fit','reduce'],rock:['normal-fit','stone-hull','stone','stone-tier','alluvium','reduce'],
  tuft:['verge','shoot-junction','leaf-space','sward','curve','specimen-sheet'],windthrow:['windthrow','fallen-bole','fuse','normal-fit','reduce','wood','cone','buttress'],
  stump:['windbreak','normal-fit','reduce','box-bake','fuse','tier-choice'],fern:['fern','shield','rachis'],
  maple:['maple','shoot-junction','willow','leaf-space','leaf-fit','posture','blade-reduce','blade-transfer'],willow:['willow','shoot-junction','posture','blade-reduce','blade-transfer'],
  salal:['card-width','verge','shoot-junction','posture','leaf-space','willow','blade-reduce','blade-transfer'],sorrel:['sorrel','tier-choice'],
  flower:['flowers','curve','flower-disc','specimen-sheet','tier-choice'],
  litter:['wood','cone','buttress','petiole','maple','shoot-junction','willow','leaf-space','leaf-fit','posture','blade-reduce','blade-transfer']
}
// Pin the registration the generator actually consumes, including the atlas
// compiler and growth function. Adding an unrelated import to species/index
// must not evict other plants. Module, helper and source files are separately
// pinned by catalogFiles and sourceIndex, covering closure data as well.
export function speciesRegistration(id){
  const species=SPECIES[id]
  assert(species?.id===id,'Missing species registration '+id)
  const groups=(species.atlas??[]).map(name=>{
    assert(Object.hasOwn(ATLAS_GROUPS,name),'Missing atlas group '+name)
    return [name,ATLAS_GROUPS[name]]
  })
  return sha(JSON.stringify({species,groups},(_,v)=>typeof v==='function'?Function.prototype.toString.call(v):v))
}

const speciesBase=['species-registry','registry-scope','botanical-atlas','blade-fit','archetypes','shoot-junction','leaf-space']
export function catalogFiles(kinds){
  const files=new Set(common)
  for(const kind of kinds){
    if(kind==='rock'||kind==='windthrow'){
      for(const file of ['stamp-source','stamp-cache','packed-document','kit-library','prop-level'])files.add(file)
    }
    if(Object.hasOwn(recipes,kind)){
      for(const file of recipes[kind])files.add(file)
    }else if(Object.hasOwn(SPECIES,kind)){
      for(const file of speciesBase)files.add(file)
      for(const file of SPECIES[kind].generators??[]){
        assert(/^[a-z][a-z0-9-]+$/.test(file),'Invalid generator dependency '+file)
        files.add(file)
      }
      const local=SPECIES[kind].gameModule
      if(local){
        files.add('game-species')
        if(local.template)files.add('species/'+local.template)
      }
      if(existsSync(join(tools,'species',kind+'.mjs')))files.add('species/'+kind)
    }else{
      assert.fail('Unregistered family '+kind)
    }
  }
  return [...files].sort().map(f=>f+'.mjs')
}

export function requests({canopy,understory,selected},growth){
  const result=[]
  if(canopy&&selected.length)result.push({kind:canopy,variants:selected,growth})
  // Keep the registry and placement keys in their original order.
  if(understory.stump)result.push({kind:'stump',variants:understory.stump})
  for(const [kind,variants] of Object.entries(understory))
    if(kind!=='stump')result.push({kind,variants})
  return result
}

// View a validated mesh as both a surface for the distant atlas and
// an already packed buffer for the document. No second tangent bake.
function surface(p,stats){
  const {POSITION:x,NORMAL:n,TEXCOORD_0:uv,COLOR_0:c}=p.attributes
  assert(p.material===stats.material&&stats.vertices*3===x.length&&p.indices.length===stats.triangles*3)
  return {material:p.material,p:x,n,uv,c,i:p.indices,count:stats.vertices,
    buffers:()=>({...p,layout:stats.layout})}
}

export async function combine({requests:jobs,load,dir,doc,registry,seams}){
  const linked=new Map(),evidence=new Map(),masks=new Map(),stand=[],components={}
  const fallen=jobs.some(({kind,variants})=>kind==='litter'&&variants.includes(2))
  for(const request of jobs){
    const kit=await load(request),{kind}=request
    components[kind]=kit.key
    const maps=json(join(kit.dir,'maps.json'))
    const report=json(join(kit.dir,'production.json'))
    const profiles=json(join(kit.dir,'profiles.json'))
    assert(kit.key===report.kit&&kit.key===profiles.kit)
    const models=library(kit.dir,'library')
    // Fallen salal owns the last quadrant. The three live charts use
    // the same positions and are reviewed again if the sheet changes.
    const extra=fallen&&kind!=='litter'
    for(const [file,hash] of Object.entries(kit.report.files)){
      if(!/\.(jpg|png|mips)$/.test(file))continue
      if(extra&&file.startsWith('verge.cutout.png'))continue
      if(linked.has(file)){
        assert.equal(hash,linked.get(file),'Incompatible shared map '+file)
        continue
      }
      copyFileSync(join(kit.dir,file),join(dir,file),constants.COPYFILE_EXCL|constants.COPYFILE_FICLONE)
      linked.set(file,hash)
    }
    for(const mask of maps.masks)
      if(!extra||mask.file!=='verge.cutout.png')masks.set(mask.file,mask)
    Object.assign(seams,maps.seams)
    doc.tangentFallbacks+=kit.report.fallbacks
    for(const [id,entry] of Object.entries(kit.registry)){
      assert(!Object.hasOwn(registry,id)&&id.startsWith(kind+'-'),'Unexpected prototype '+id)
      const shared=/^(salal|fern)-/.test(id)&&!/^fern-[01]$/.test(id)
      let unchanged=!shared
      const levels=entry.levels.map((tier,index)=>{
        const {name,tags,parts}=models[tier.name]
        if(extra&&parts.some(p=>describe(p.material).base==='verge.cutout.png'))unchanged=false
        const packed=parts.map((p,i)=>surface(p,tier.parts[i]))
        const model={name,tags,parts:()=>packed}
        const stats=doc.add(model)
        assert(stats.bytes===tier.bytes&&stats.triangles===tier.triangles)
        doc.place(name)
        if(shared&&!index)stand.push({id,source:model})
        return {name,...stats}
      })
      registry[id]={...entry,levels}
      // Only carry a prior review when every tier and material is
      // identical. The file hashes were checked by the product loader.
      if(unchanged)evidence.set(id,{asset:report.assets[id],profiles})
    }
  }
  if(stand.length){
    const views=await vista(dir,stand.map(v=>v.source),stand.length>16?1024:512,
      'underleaf',stand.map(({id})=>registry[id].levels.length))
    for(const [i,{id}] of stand.entries()){
      const entry=registry[id],{levels,ranges}=entry,card=views[i]
      assert.equal(card.name,id+'-'+levels.length)
      const start=ranges.at(-2),end=ranges.at(-1)
      entry.ranges=[...ranges.slice(0,-1),start+.42*(end-start),end]
      levels.push({name:card.name,...doc.add(card)})
      doc.place(card.name)
    }
  }
  return {components,masks,evidence}
}
