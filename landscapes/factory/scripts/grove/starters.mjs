// The bundle and init share a closed list. Keep the original pair usable
// by older scripts and only install game code for an explicit new starter.
import assert from 'node:assert/strict'

const pair=['river-bend','cinder']
export const starters={
  'river-bend':{file:'stand',companions:['world','habitat','stand-trial'],choices:true},
  cinder:{file:'cinder',companions:['cinder-trial','cinder-terrain']},
  canyon:{file:'canyon',local:true,species:['beavertail']},
  alpine:{file:'alpine',local:true}
}
export const selections=[...Object.keys(starters),'both','all','gorge']

export function selectStarters(example){
  assert(selections.includes(example),'Choose a starter from '+selections.join(', '))
  return example==='both'?pair:example==='all'?Object.keys(starters):[example]
}

// from is relative to the template directory, to is relative to a game.
// The lossless original travels once, in the verified source pack.
export function starterFiles(id,engines=['thrum','godot']){
  const {file,local,species=[],choices,companions=[id+'-terrain',id+'-trial',id+'.layout']}=starters[id]
  const prefix=local?'starters/'+id+'/':'world/'
  const result=[file,...companions].map(name=>({from:prefix+name+'.json',to:'world/grove/'+name+'.json'}))
  if(choices)result.push({from:prefix+id+'.choices.json',to:'world/grove/'+id+'.choices.json',optional:true})
  for(const engine of engines){
    if(engine!=='godot')continue
    result.push({from:prefix+id+'.'+engine+'.json',to:'world/'+id+'.'+engine+'.json'})
  }
  if(local)result.push({from:prefix+'biome.json',to:'world/biomes/'+id+'.json'})
  for(const kind of species)result.push(
    {from:prefix+kind+'.mjs',to:'world/species/'+kind+'.mjs'},
    {from:prefix+kind+'.rights.json',to:'world/rights/species/'+kind+'.json'},
    {source:kind,to:'world/art/'+kind+'.png'})
  return result
}
