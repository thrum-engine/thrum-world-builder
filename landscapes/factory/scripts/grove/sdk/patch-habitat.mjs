// Optional ecological recruitment for authored patches. Use the same light,
// moisture, soil and flood response as the main vegetation pass. A patch
// sees earlier canopies, never its own partially grown population.
import assert from 'node:assert/strict'
import {habitat} from '../ecology.mjs'
import {seedbed} from '../land.mjs'
import {trailEdge} from '../layout.mjs'
import {section} from '../survey.mjs'
import {suitability} from '../species-registry.mjs'
import {establishment,floodHistory,floodProfiles,viableForm} from '../flood-ecology.mjs'
import {recruitmentMoisture} from '../plant.mjs'

export function patchHabitat({physical:{spec,world},registry},data,kept){
  assert(data?.rows&&data?.fields,'Habitat requires a terrain survey')
  const cover=habitat(spec,world,data)
  const history=floodHistory(world,data),profiles=floodProfiles(spec.floor?.inundation)
  for(const p of kept){
    const entry=registry[p.asset]
    if(entry)cover.nurse(p,entry)
  }
  let dirty=true
  function prepare(patch,palette){
    const species=palette[0].species
    assert(species?.niche,'Habitat requires a species kit with published growing conditions for '+patch.id)
    if(dirty){cover.resolve();dirty=false}
    const profile=profiles[species.id]
    const indexes=palette.map((_,i)=>i)
    return function choose(x,z,y,grade,scale,index,chance){
      const row=section(world,z)
      const score=suitability(species,{dy:y-row.stage,slope:grade,
        moisture:recruitmentMoisture(spec.seed,x,z,cover),sun:cover.at(x,z,1),shade:cover.at(x,z,2),
        clearance:trailEdge(world,row,x,z,true)})
      if(chance>=score)return {reason:'habitat'}
      if(species.soilDepth>0&&chance>=seedbed(cover.land.at(x,z),species.soilDepth))return {reason:'soil'}
      const site=profile?history?.at(x,z,y):null
      if(chance>=score*establishment(site,profile))return {reason:'flood'}
      const member=viableForm(indexes,index,site,profile,i=>palette[i].height*scale*.92)
      return member===null?{reason:'flood'}:{index:member}
    }
  }
  function plant(p,model){
    if(!model.canopy)return
    cover.nurse(p,{canopy:true,reach:model.crown,height:model.height})
    dirty=true
  }
  return {prepare,plant}
}
