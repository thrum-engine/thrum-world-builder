import assert from 'node:assert/strict'
import {join} from 'node:path'
import {checkContinuity,inspectSurfaces} from './macro-inspect.mjs'
import {modelFromRead} from './thrum-assets.mjs'
import {studioPart} from './prop-studio.mjs'
import {stampStudio} from './stamp-maps.mjs'
import {compareProps,transitionSheet} from './prop-coverage.mjs'

export async function inspectStamps(pack,label,dir,size){
  const {models,mesh,measurements}=pack
  const studio=await stampStudio(pack.dir,pack.src)
  const sheets=[],transitions=[],continuity={}
  for(const [key,{levels,ranges}] of Object.entries(mesh.registry)){
    const model=models[levels[0].name]
    const parts=model.parts.map(p=>studioPart({...p,slot:p.material},studio,studio.textures))
    const file=key+'.png'
    const shot=await inspectSurfaces({name:key,tags:model.tags,parts:()=>parts},studio.textures,join(dir,file),size,
      {title:label,subtitle:key+'   /   LOD 0   /   '+levels.length+' levels'})
    const islands=await checkContinuity(modelFromRead(model),pack.dir,ranges[0])
    sheets.push({asset:key,...shot,file,...islands})
    const changes=[]
    for(let i=1;i<levels.length;i++){
      const before=models[levels[i-1].name],after=models[levels[i].name]
      const comparison=compareProps(before.parts,after.parts,ranges[i-1])
      const {summary,views,reference}=comparison
      const file=key+'-transition-'+i+'.png'
      assert(await transitionSheet(comparison,key,i,join(dir,file),size),'Empty transition '+key)
      transitions.push({asset:key,level:i,file,summary,views,reference})
      changes.push({level:i,...summary})
    }
    continuity[key]=changes
  }
  mesh.continuity=continuity
  return {sheets,transitions,continuity,packed:measurements}
}
