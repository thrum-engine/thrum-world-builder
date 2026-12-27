// A test of extending an installed game. The two forms use the retained
// moss atlas to keep the visual fixture independent of any remote service.
import {join} from 'node:path'
import {mkdirSync,writeFileSync} from 'node:fs'
import {json,save} from '../files.mjs'

export function localGarden(game){
  const world=join(game,'world')
  for(const name of ['species','biomes','materials'])mkdirSync(join(world,name),{recursive:true})
  const spec={id:'ashmat',template:'cushionmoss',biome:'badlands',label:'Cinder cushion',scientific:'Caldera mat',
    variants:[0,1],pitch:.79,forms:[{lobes:6,radius:.28,height:.09},{lobes:9,radius:.39,height:.13}],
    niche:{dy:[.15,32],slope:[0,.94],moisture:[.12,.94],sun:[.13,.97],shade:[0,.9],trail:.15}}
  writeFileSync(join(world,'species/ashmat.mjs'),'export const spec='+JSON.stringify(spec,null,2)+'\n')
  writeFileSync(join(world,'species/unfinished.mjs'),'throw Error("Unselected draft ran")\n')
  for(const [id,path] of Object.entries(json(join(game,'grove.json')).worlds)){
    const file=join(game,path),s=json(file)
    const {climate,understory,floor:{density},materials:{layers}}=s
    const [role]=Object.keys(layers)
    save(join(world,'materials',id+'.json'),layers[role])
    save(join(world,'biomes',id+'.json'),{climate,layers:{[role]:id},
      understory:{...understory,ashmat:[0,1]},density:{...density,ashmat:id==='cinder'?.088:.075},
      paletteBudget:{remainingMeshMiB:1,remainingMetalTextureMiB:2,remainingChromeTextureMiB:6,maxNewDraws:8}})
    delete layers[role];delete s.climate;delete s.understory;delete s.floor.density
    save(file,{...s,biome:id})
  }
}
