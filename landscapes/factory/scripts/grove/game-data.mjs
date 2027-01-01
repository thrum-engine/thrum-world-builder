// A biome supplies editable defaults. A world still owns its survey,
// deliberate placements, route, seed, player and device budgets.
import assert from 'node:assert/strict'
import {existsSync} from 'node:fs'
import {json} from './files.mjs'
import {local} from './project.mjs'
import {validateLayer} from './layers.mjs'
import {SPECIES,planPalette} from './species-registry.mjs'
import {failure,issue,requireValue} from './problems.mjs'

const object=v=>v&&typeof v==='object'&&!Array.isArray(v)
export const extensionName=id=>typeof id==='string'&&/^[a-z][a-z0-9-]{0,62}$/.test(id)&&!(id in Object.prototype)
const slots=['remainingMeshMiB','remainingMetalTextureMiB','remainingChromeTextureMiB','maxNewDraws']
function read(root,folder,id){
  assert(root&&extensionName(id),'Expected a game-local '+folder+' name, got '+JSON.stringify(id))
  const key='world/'+folder+'/'+id+'.json',file=local(root,key)
  assert(existsSync(file),'Missing '+key+'. Run grove list to see game extensions.')
  const value=json(file)
  assert(object(value),'Expected an object in '+key)
  return value
}

export function biomeData(root,id){
  const profile=read(root,'biomes',id)
  const allowed=['id','label','climate','canopy','understory','density','layers','paletteBudget','inundation']
  for(const k of Object.keys(profile))assert(allowed.includes(k),'Unknown biome option '+id+'.'+k)
  if(profile.id!==undefined)assert.equal(profile.id,id,'Biome ID disagrees with '+id+'.json')
  if(profile.label!==undefined)assert(typeof profile.label==='string'&&profile.label.trim(),'Missing biome label')
  if(profile.canopy!==undefined&&profile.canopy!==null)assert(extensionName(profile.canopy),'Expected a canopy family in '+id)
  for(const name of ['climate','understory','density','layers','paletteBudget','inundation'])
    if(profile[name]!==undefined)assert(object(profile[name]),'Expected an object in '+id+'.'+name)
  for(const [k,v] of Object.entries(profile.climate??{}))
    assert(['moisture','sun','cover'].includes(k)&&Number.isFinite(v)&&(k!=='cover'||v>=0),'Invalid '+id+'.climate.'+k)
  for(const [k,v] of Object.entries(profile.understory??{}))
    assert(extensionName(k)&&Array.isArray(v)&&v.length&&v.every(i=>Number.isSafeInteger(i)&&i>=0)&&
      new Set(v).size===v.length,'Invalid '+id+'.understory.'+k)
  for(const [k,v] of Object.entries(profile.density??{}))
    assert(extensionName(k)&&Number.isFinite(v)&&v>=0,'Invalid '+id+'.density.'+k)
  return {...profile,id}
}

// Null opts out of a named default. Arrays are replaced as a unit so the
// designer controls variant order. A zero density must survive the merge.
const merge=(base={},overrides={})=>Object.fromEntries(Object.entries({...base,...overrides}).filter(([,v])=>v!==null))
export function worldData(root,source){
  const layers=source.materials?.layers
  if(source.biome===undefined&&!Object.values(layers??{}).some(v=>typeof v==='string'))return source
  const spec={...source}
  const b=source.biome===undefined?{}:biomeData(root,source.biome)
  for(const name of ['understory','floor','climate','paletteBudget'])if(source[name]!==undefined)
    assert(object(source[name]),'Expected an object in '+name)
  if(Object.hasOwn(b,'canopy')&&spec.canopy===undefined&&!spec.canopyBrief)spec.canopy=b.canopy
  if(b.climate)spec.climate={...b.climate,...source.climate}
  if(b.understory||b.id&&spec.understory)spec.understory=merge(b.understory,source.understory)
  if(b.density||b.understory&&source.floor?.density){
    const {density:override,...settings}=source.floor??{}
    if(override!==undefined)assert(object(override),'Expected an object in floor.density')
    const density=merge(b.density,override)
    for(const [k,v] of Object.entries(source.understory??{}))if(v===null)delete density[k]
    spec.floor={density,...settings}
  }
  if(b.inundation)spec.floor={...spec.floor,inundation:merge(b.inundation,source.floor?.inundation)}
  if(b.paletteBudget)spec.paletteBudget={...b.paletteBudget,...source.paletteBudget}
  if(layers!==undefined)assert(object(layers),'Expected an object in materials.layers')
  if(layers||b.layers){
    const resolved=merge(b.layers,layers)
    for(const [role,ref] of Object.entries(resolved)){
      if(typeof ref==='string')resolved[role]=read(root,'materials',ref)
      validateLayer(role,resolved[role])
    }
    spec.materials={...source.materials,layers:resolved}
  }
  return spec
}

// Only registered botanical families consume the optional palette allowance.
// The measured device gate still checks every mesh and texture at delivery.
export function planWorldPalette(spec){
  const budget=spec.paletteBudget??{}
  assert(object(budget),'Expected paletteBudget to be an object')
  for(const [k,v] of Object.entries(budget))requireValue(slots.includes(k)&&Number.isFinite(v)&&v>=0&&
    (k!=='maxNewDraws'||Number.isSafeInteger(v)),'Invalid paletteBudget.'+k,'INVALID_BUDGET','paletteBudget/'+k,
    v,slots.includes(k)?0:slots,'Use a known allowance with a nonnegative value and whole draw counts.')
  const ids=Object.keys(spec.understory??{}).filter(k=>Object.hasOwn(SPECIES,k))
  const limits=Object.fromEntries(slots.map(k=>[k,budget[k]??Infinity]))
  const plan=planPalette(ids,limits)
  if(!plan.withinBudget){
    const errors=plan.dropped.flatMap(({id,required})=>slots.filter(k=>required[k]>limits[k]).map(k=>
      issue('PALETTE_LIMIT','paletteBudget/'+k,required[k],limits[k],
        'Select fewer families or share atlases before adding '+id+'.',{family:id,unit:k==='maxNewDraws'?'count':'MiB'})))
    throw failure('Palette exceeds allowance for '+plan.dropped.map(q=>q.id+' ('+q.reasons.join(', ')+')').join(', ')+
      '. Choose fewer families or revise paletteBudget.',...errors)
  }
  return plan
}
