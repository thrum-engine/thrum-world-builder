import test from 'node:test'
import assert from 'node:assert/strict'
import {join,dirname} from 'node:path'
import {tmpdir} from 'node:os'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {mkdtempSync,mkdirSync,rmSync,symlinkSync,writeFileSync} from 'node:fs'
import {json,save,fileHash} from './files.mjs'
import {gamePlan} from './game.mjs'
import {doctor,extensions,find,init,record} from './project.mjs'
import {worldData,biomeData,planWorldPalette} from './game-data.mjs'
import {landscape,geography} from './build.mjs'
import {assembly} from './recipe.mjs'
import sharp from 'sharp'

function game(t){
  const root=mkdtempSync(join(tmpdir(),'grove local data '))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  init(root,'preview','both')
  return root
}
const layer={source:'alluvial',gain:.98,depth:1.04,roughness:.82}
const biome={id:'tidelands',label:'Tidelands',canopy:'parasol',climate:{moisture:.04,cover:.8,sun:137},
  understory:{glass:[2],tuft:[1,3]},density:{glass:1.71,tuft:3},layers:{gravel:'rust'}}

test('doctor and list discover local content without executing modules or validating work in progress',t=>{
  const root=game(t)
  for(const name of ['biomes/tidelands.json','materials/rust.json','props/anchor.glb','species/rush.mjs']){
    const file=join(root,'world',name)
    mkdirSync(dirname(file),{recursive:true})
    writeFileSync(file,'throw Error("unfinished")')
  }
  const names=extensions(root)
  assert.deepEqual(names.map(e=>e.id),['tidelands','rust','anchor','rush'])
  assert.deepEqual(doctor(root).inventory.extensions,names)
  assert.equal(find(root,'anchor',null).filter(q=>q.path==='world/props/anchor.glb').length,1)
  assert.equal(find(root,'rush',null).find(q=>q.kind==='species').id,'rush')
  assert.equal(find(root,'biome tidelands',null)[0].path,'world/biomes/tidelands.json')
})

test('biome defaults respect the local survey, variant order, explicit zero density and per-world opt outs',t=>{
  const root=game(t)
  record(root,'world/biomes/tidelands.json',biome)
  record(root,'world/materials/rust.json',layer)
  const source={biome:'tidelands',seed:123,canopy:'fir',climate:{sun:5},understory:{glass:null,tuft:[3,1]},
    floor:{density:{tuft:0}},materials:{needles:false}}
  const before=structuredClone(source)
  const applied=worldData(root,source)
  assert.deepEqual(applied,{biome:'tidelands',seed:123,canopy:'fir',climate:{moisture:.04,cover:.8,sun:5},
    understory:{tuft:[3,1]},floor:{density:{tuft:0}},materials:{needles:false,layers:{gravel:layer}}})
  assert.deepEqual(source,before)
  assert.deepEqual(worldData(root,{biome:'tidelands',materials:{layers:{gravel:null}}}).materials.layers,{})
  assert.deepEqual(worldData(root,{materials:{layers:{duff:'rust'}}}).materials.layers.duff,layer)
})

test('both game worlds resolve named materials without changing existing survey or page inputs',t=>{
  const root=game(t)
  for(const plan of gamePlan(root,'all')){
    const {file,id}=plan,source=json(file),before=landscape(file,plan)
    const choices=join(root,'world/grove/river-bend.choices.json'),kept=fileHash(choices)
    const {climate,understory,floor,materials}=source
    const [role]=Object.keys(materials.layers)
    record(root,'world/materials/'+id+'.json',materials.layers[role])
    record(root,'world/biomes/'+id+'.json',{climate,understory,density:floor.density,layers:{[role]:id}})
    delete source.climate;delete source.understory;delete source.floor.density;delete source.materials.layers[role]
    save(file,{...source,biome:id})
    const after=landscape(file,plan)
    assert.deepEqual(assembly(after.spec),assembly(before.spec))
    const area=({spec,world,study})=>geography(spec,world,study,{registry:{}})
    assert.deepEqual(area(before),area(after))
    assert.equal(JSON.stringify(area(before)),JSON.stringify(area(after)))
    assert.equal(fileHash(choices),kept)
  }
})

test('budget estimates are optional and any requested excess is reported without removing a family',()=>{
  const spec={understory:{rock:[0],cedar:[0]}}
  assert.deepEqual(planWorldPalette(spec).admitted,['cedar'])
  assert.throws(()=>planWorldPalette({...spec,paletteBudget:{maxNewDraws:0}}),/cedar .*draws/)
  assert.throws(()=>planWorldPalette({...spec,paletteBudget:{remainingMeshMiB:-1}}),/paletteBudget/)
  assert.deepEqual(spec.understory,{rock:[0],cedar:[0]})
})

test('missing, linked and malformed game data fail at the named recipe',t=>{
  const root=game(t)
  record(root,'world/biomes/foreign.json',{id:'wrong'})
  record(root,'world/biomes/fault.json',{terrain:'world.json'})
  record(root,'world/biomes/swamp.json',{climate:{covered:1}})
  record(root,'world/materials/rust.json',layer)
  symlinkSync('rust.json',join(root,'world/materials/link.json'))
  assert.throws(()=>biomeData(root,'foreign'),/ID disagrees/)
  assert.throws(()=>biomeData(root,'lost'),/Missing world\/biomes\/lost/)
  assert.throws(()=>biomeData(root,'fault'),/fault.terrain/)
  assert.throws(()=>biomeData(root,'swamp'),/climate.covered/)
  assert.throws(()=>worldData(root,{materials:{layers:{duff:'link'}}}),/linked/)
  assert.throws(()=>worldData(root,{materials:{layers:{duff:'../outside'}}}),/game-local/)
  assert.throws(()=>worldData(root,{biome:'__proto__'}),/game-local/)
})

test('material --as writes a portable pinned recipe and refuses to replace independent edits',async t=>{
  const root=game(t),file=join(root,'world/materials/shale.json')
  const cli=fileURLToPath(new URL('./cli.mjs',import.meta.url))
  const run=name=>JSON.parse(execFileSync(process.execPath,[cli,'material','gravel','bed.png','--tileable','--as',name],
    {cwd:root,stdio:'pipe'}))
  await sharp({create:{width:128,height:128,channels:3,background:'#797375'}}).png().toFile(join(root,'bed.png'))
  const first=run('shale')
  assert.equal(first.materials.layers.gravel,'shale')
  assert.equal(first.named.reused,false)
  assert.equal(run('shale').named.reused,true)
  assert.deepEqual(json(file),{source:{file:'bed.png',sha256:fileHash(join(root,'bed.png')),tileable:true}})
  assert.deepEqual(worldData(root,first).materials.layers.gravel,json(file))
  save(file,layer)
  assert.throws(()=>run('shale'),/Existing file differs/)
  assert.deepEqual(json(file),layer)
  assert.throws(()=>run('../shale'),/Expected a material name/)
})
