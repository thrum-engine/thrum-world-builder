// A snapshot of the current compiler pass. A game can settle cargo the very
// first time a deck is emitted, even if it has no build directory yet.
import assert from 'node:assert/strict'
import {sha} from '../files.mjs'
import {deliveredSurvey,fixedShapes} from '../machines/site.mjs'

export function visible(items){
  // Include visible attachments even if the player can walk under them.
  return items.map(i=>!i.solid&&i.model.startsWith('crate::art::world::stock::')?{...i,solid:true}:i)
}

export function measuredStage({source,grid,stock,stage,items,decks,siteWater,ground,outputs}){
  assert(typeof ground==='function','Use the delivered terrain sampler')
  const {id}=source
  const emitted=name=>outputs?.get('assets/world/'+id+'/'+name)??outputs?.get(name)
  const heights=emitted('heights.data.bin')
  const anchors=Object.fromEntries(stage.anchors)
  const delivery={id,terrain:{grid},staging:{items,decks,anchors},source:source.descriptor??{}}
  const solids=fixedShapes({items:visible(items),decks},stock.receipt(),(id,file)=>stock.kit(id).file(file))
  // Keep the compiler's door approaches and deck margins free. It prunes
  // replaceable growth after dressing. Only held instances are immovable.
  const reserved=stage.clear.map(({id,x,z,w,d,cos:c,sin:s,slab})=>({id,x,z,w,d,c,s,slab}))
  const held=new Set(source.scene?.protected)
  if(held.size)for(const p of source.instances)if(held.has(p.id))reserved.push({
    id:p.id,x:p.x,z:p.z,radius:Math.max(.06,source.registry[p.asset]?.radius??0)*p.scale[1]})
  const terrain=heights&&source.physical?.spec?.hydrology?
    deliveredSurvey(source.physical,grid,heights,source.physical.spec.hydrologyReport,ground):{height:ground}
  const waterLevels=siteWater?.controls&&!terrain.fine?['mean','high','surge'].map(tide=>({
    tide,level(x,z){
      const sample=siteWater.sample(x,z),y=sample[tide]
      return y>ground(x,z)&&y+1e-6>=sample.flood_threshold?y:-Infinity
    }
  })):undefined
  return {emitted,delivery,solids,reserved,waterLevels,...terrain,heights:{sha256:heights&&sha(heights)}}
}
