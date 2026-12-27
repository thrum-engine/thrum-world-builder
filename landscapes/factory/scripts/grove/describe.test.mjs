import test from 'node:test'
import assert from 'node:assert/strict'
import {join,dirname} from 'node:path'
import {tmpdir} from 'node:os'
import {execFileSync} from 'node:child_process'
import {existsSync,mkdtempSync,rmSync,writeFileSync,mkdirSync,symlinkSync} from 'node:fs'
import Ajv from 'ajv'
import {tools,json,save,family} from './files.mjs'
import {init,adopt,record} from './project.mjs'
import {assembly,familySpec} from './recipe.mjs'
import {optionsFor} from './cli.mjs'
import {ridgeGame} from './ridge.mjs'
import {deltaGame} from './delta.mjs'
import {gamePlan} from './game.mjs'
import {landscape} from './build.mjs'
import {compileLayout} from './layout.mjs'
import {publishSpeciesAsset} from './thrum-assets.mjs'
import {validateLayer} from './layers.mjs'
import {validateZone} from './zones.mjs'
import {localGarden} from './integration/local-garden.mjs'

function temp(t){
  const root=mkdtempSync(join(tmpdir(),'grove discovery '))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  return root
}
const describe=(root,...args)=>JSON.parse(execFileSync(process.execPath,[join(tools,'cli.mjs'),'--game',root,'describe',...args],{
  env:{...process.env,GEMINI_API_KEY:'never echo this credential',THRUM_ASSETS:join(root,'kits')},maxBuffer:2**21}))
const schemas=describe(tmpdir(),'schema')
const ajv=new Ajv({strict:true})
const validators=Object.fromEntries(Object.entries(schemas).map(([name,schema])=>[name,ajv.compile(schema)]))
function valid(name,value){
  const fn=validators[name]
  assert(fn(value),name+' '+ajv.errorsText(fn.errors))
}

test('discovery works before init and each command example parses with the shipping CLI',t=>{
  const root=temp(t),data=describe(root)
  assert.deepEqual(data.game,{configured:false,worlds:[]})
  assert.equal(data.tools.nanoBananaKeyInEnvironment,true)
  assert(!JSON.stringify(data).includes('never echo this credential'))
  assert.deepEqual(data.schemas,Object.keys(schemas))
  assert.deepEqual(data.units.map,['x','z'])
  assert.deepEqual(data.units.riverCourse,['z','x'])
  const byName=new Map(data.commands.map(row=>[row.name,row]))
  assert.equal(byName.size,data.commands.length)
  for(const item of data.commands){
    assert(item.forms.length&&item.examples.length,item.name)
    for(const f of item.forms)assert(/^[A-Z]/.test(f.description),f.usage+' '+f.description)
    for(const key of item.schemas)assert(Object.hasOwn(schemas,key),key)
    for(const argv of item.examples){
      const {cmd,f}=optionsFor(argv)
      assert.equal(cmd,item.name)
      for(const key of Object.keys(f))assert(Object.hasOwn(item.flags,key),cmd+' --'+key)
    }
  }
  assert.equal(byName.get('craft').forms.length,3)
  assert.equal(byName.get('blueprint').forms[0].usage,'blueprint [world|all]')
  assert.deepEqual(describe(root,'blueprint'),byName.get('blueprint'))
  assert.deepEqual(describe(root,'command','craft'),byName.get('craft'))
  assert.deepEqual(describe(root,'schema','feature'),schemas.feature)
  assert.equal(byName.get('adopt').writesProject,true)
  assert.equal(byName.get('build').mayImportSpecies,true)
  assert.equal(byName.get('blueprint').mayImportSpecies,false)
  assert.equal(byName.get('trace').game,false)
  assert(!existsSync(join(root,'build')))
})

test('shipped schema examples pass strict Draft 7 and the actual recipe and layout parsers',()=>{
  for(const [name,schema] of Object.entries(schemas)){
    if(name!=='blueprint')assert(schema.examples.length,name)
    for(const example of schema.examples??[])valid(name,example)
  }
  const [world]=schemas.terrain.examples
  for(const path of schemas.path.examples)compileLayout({...world,paths:[path]})
  for(const f of schemas.feature.examples)compileLayout({...world,features:[f]})
  for(const b of schemas.brief.examples)assembly(familySpec(b))
  for(const m of schemas.material.examples)validateLayer('gravel',m)
  for(const z of schemas.zone.examples)validateZone(z)
  for(const rows of [[],[[]],[[0,'1']],[[1,2,null]],[[1,2,.359]],[[0,0,.4,3]],new Array(129).fill([0,5])])
    assert(!validators.visit(rows),'Invalid stop list passed validation')
  assert.equal(new Set(schemas.feature.examples.map(f=>f.kind)).size,14)
})

function validateGame(root){
  valid('game',json(join(root,'grove.json')))
  for(const plan of gamePlan(root)){
    const {id,file}=plan,recipe=json(file)
    valid('world',recipe)
    valid('terrain',json(join(dirname(file),recipe.terrain)))
    if(recipe.trial)valid('trial',json(join(dirname(file),recipe.trial)))
    if(recipe.canopyBrief)valid('brief',json(join(dirname(file),recipe.canopyBrief)))
    if(recipe.biome)valid('biome',json(join(root,'world/biomes',recipe.biome+'.json')))
    const layout=join(dirname(file),id+'.layout.json')
    if(existsSync(layout))valid('layout',json(layout))
    const decisions=join(dirname(file),id+'.choices.json')
    if(existsSync(decisions))valid('choices',json(decisions))
    for(const engine of ['godot','thrum']){
      const settings=join(root,'world',id+'.'+engine+'.json')
      if(existsSync(settings)&&json(settings).visit)valid('visit',json(settings).visit)
    }
  }
}

test('every starter world, trial, held tree and family brief round-trips through describe schema',t=>{
  const base=temp(t)
  for(const engine of ['godot','thrum','preview']){
    const root=join(base,engine)
    init(root,engine,'all')
    validateGame(root)
  }
  const ridge=join(base,'ridge'),circuit=join(base,'circuit')
  ridgeGame(ridge,{engine:'preview'})
  deltaGame(circuit)
  validateGame(ridge)
  validateGame(circuit)
  const root=join(base,'garden')
  init(root,'preview','both')
  localGarden(root)
  validateGame(root)
  for(const id of ['river-bend','cinder']){
    valid('biome',json(join(root,'world/biomes',id+'.json')))
    valid('material',json(join(root,'world/materials',id+'.json')))
  }
})

test('invalid layouts, source pins, grades and device profiles are rejected before generation',()=>{
  const {feature,game,path,material,world,terrain}=validators
  const get=kind=>schemas.feature.examples.find(f=>f.kind===kind)
  assert(!feature({...get('pond'),radius:8}))
  assert(!feature({...get('line'),path:'test'}))
  assert(!feature({...get('walkway'),levels:[1,2]}))
  for(const boardGap of [0,.001,.012])assert(feature({...get('walkway'),boardGap}))
  for(const boardGap of [null,'0.004',-.001,.0005,.013])assert(!feature({...get('walkway'),boardGap}))
  assert(!feature({...get('embed'),entry:{side:'north',width:1,depth:2}}))
  assert(!feature({...get('pad'),elevaton:3}))
  assert(!path({...schemas.path.examples[0],maxGrade:0}))
  assert(!validators.brief({kind:'sorrel',limits:{levels:{last:{maxTextureBytes:1}}}}))
  assert(!validators.brief({kind:'fir',limits:{levels:{'01':{maxTriangles:2}}}}))
  assert(validators.brief({kind:'fir',limits:{maxTextureBytes:1024,levels:{0:{maxParts:7}}}}))
  const pin={file:'art/dust.png',sha256:'0'.repeat(64)}
  assert(material({source:pin,crop:[0,0,16]}))
  assert(!material({source:{...pin,file:'../art/dust.png'}}))
  assert(!material({source:pin,crop:[0,0,15]}))
  assert(!material({source:{...pin,flipY:true}}))
  assert(!material({source:{...pin,orm:pin},roughness:.7}))
  const profile=structuredClone(schemas.game.examples[0])
  profile.delivery.terrainSamplesPerMetre=8
  assert(!game(profile))
  assert(game({...profile,engine:'godot'}))
  assert(!world({...schemas.world.examples[0],climate:{cover:-.5}}))
  assert(!terrain({...schemas.terrain.examples[0],grid:{origin:[0,0],step:.1,width:128,length:128}}))
})

test('discovery and surveying never import local modules, including families used by zones',t=>{
  const root=temp(t)
  init(root,'preview','cinder')
  const [plan]=gamePlan(root)
  const dir=join(root,'world/species')
  mkdirSync(dir)
  writeFileSync(join(dir,'unfinished.mjs'),'throw Error("do not run")')
  const zone={id:'quiet',center:[24,22],radius:7,density:{unfinished:.25}}
  record(root,'world/grove/cinder.zones/quiet.json',zone)
  record(root,'world/biomes/dunes.json',{climate:{cover:.32}})
  writeFileSync(join(root,'world/biomes/stale.json'),'{')
  adopt(root,json(join(family,'recipes/windswept.json')))
  assert.deepEqual(landscape(plan.file,plan).spec.zones,[zone])
  const species=describe(root,'species')
  assert(species.stock.some(row=>row.id==='cedar'&&row.variants.length))
  assert.deepEqual(species.game,[{id:'unfinished',kind:'species',path:'world/species/unfinished.mjs'}])
  const biomes=describe(root,'biomes')
  assert.equal(biomes.game.find(q=>q.id==='dunes').defaults.climate.cover,.32)
  assert(biomes.game.find(q=>q.id==='stale').issue)
  const assets=describe(root,'assets')
  assert(assets.game.some(e=>e.kind==='family'&&e.id==='windswept'))
  assert.equal(assets.library.available,false)
  writeFileSync(join(root,'grove.json'),'{')
  assert.equal(describe(root).game.configured,false)
  assert(!existsSync(join(root,'build')))
})

test('asset discovery verifies live bytes with the cache loader and ignores paths in the library index',async t=>{
  const root=temp(t),kits=join(root,'kits'),id='cushionmoss'
  await publishSpeciesAsset(id,kits,{panelSize:128})
  const index=json(join(kits,'index.json'))
  index.assets[0].path='../../outside'
  index.assets.push({id:'../no',biome:'bad'})
  save(join(kits,'index.json'),index)
  const result=describe(root,'assets').library
  assert.equal(result.assets.length,1)
  const [asset]=result.assets
  assert.equal(asset.cache,'hit')
  assert(asset.verified&&asset.path.startsWith('assets/')&&existsSync(join(kits,asset.preview)))
  writeFileSync(join(kits,asset.path,id+'.bin'),'changed')
  const [changed]=describe(root,'assets',id).library.assets
  assert(!changed.verified&&changed.cache==='fallback')
  const dir=join(kits,'assets',asset.biome)
  symlinkSync(root,join(dir,'linked'))
  index.assets.push({...index.assets[0],id:'linked'})
  save(join(kits,'index.json'),index)
  assert.equal(describe(root,'assets','linked').library.assets[0].verified,false)
})
