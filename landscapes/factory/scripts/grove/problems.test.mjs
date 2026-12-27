import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,mkdtempSync,rmSync} from 'node:fs'
import {join} from 'node:path'
import {spawnSync} from 'node:child_process'
import {tmpdir} from 'node:os'
import Ajv from 'ajv'
import {tools,json,save} from './files.mjs'
import {run} from './cli.mjs'
import {init} from './project.mjs'
import {inputSchemas} from './input-schema.mjs'
import {diagnostic,rejectChecks} from './problems.mjs'
import {planWorldPalette} from './game-data.mjs'
import {budget} from './check.mjs'
import {compileLayout} from './layout.mjs'
import {pathProfiles} from './path-profile.mjs'
import {bearing,foundation} from './foundation.mjs'
import {checkProp} from './prop.mjs'
import {checkWalkway} from './walkway-check.mjs'
import {webFit} from './browser-fit.mjs'

const ajv=new Ajv({strict:true})
const validate=ajv.compile(inputSchemas().error)
function checked(error,code){
  assert(validate(error),ajv.errorsText(validate.errors))
  assert.equal(error.code,code,error.message)
  assert(!('stack' in error))
  return error
}
function caught(code,work){
  try{work()}catch(error){return checked(diagnostic(error),code)}
  assert.fail('Expected '+code)
}
function project(t){
  const root=mkdtempSync(join(tmpdir(),'grove diagnostic '))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  init(root,'thrum','cinder')
  return root
}
function cli(root,code,...args){
  const {status,stderr}=spawnSync(process.execPath,[join(tools,'cli.mjs'),'--game',root,...args],{encoding:'utf8'})
  assert.equal(status,1,stderr)
  assert.equal(stderr.trim().split('\n').length,1,stderr)
  return checked(JSON.parse(stderr),code)
}

test('library and CLI report the same diagnostic with an actionable location and no raw JSON excerpts',async t=>{
  const root=project(t),cfg=join(root,'grove.json')
  const profile=json(cfg)
  const missing=cli(root,'UNKNOWN_WORLD','blueprint','nowhere')
  assert.deepEqual(missing.limit,['cinder'])
  assert.equal(missing.actual,'nowhere')
  await assert.rejects(run(root,['blueprint','nowhere']),e=>{
    assert.deepEqual(diagnostic(e),missing)
    return true
  })
  const invalid=cli(root,'INVALID_ARGUMENT','native','cinder','--duration','0')
  assert.equal(invalid.path,'--duration')
  assert.deepEqual(invalid.limit,[1,3600])
  cli(root,'INVALID_ARGUMENT','blueprint','--bogus')
  cli(root,'UNKNOWN_COMMAND','bluperint')
  profile.delivery.terrainSamplesPerMetre=8
  save(cfg,profile)
  assert.deepEqual(cli(root,'TERRAIN_RESOLUTION','build').limit,[2,4])
  profile.delivery.terrainSamplesPerMetre=4
  profile.delivery.devices.mac.textureMiB=0
  save(cfg,profile)
  assert.equal(cli(root,'INVALID_BUDGET','check').path,'grove.json#/delivery/devices/mac/textureMiB')
  writeFileSync(cfg,'{ "private": "do not log this", }')
  const invalidJSON=cli(root,'INVALID_JSON','doctor')
  assert.equal(invalidJSON.path,cfg)
  assert(!JSON.stringify(invalidJSON).includes('do not log'))
})

test('incomplete layouts identify the offending field, point, crossing or source file',t=>{
  const root=project(t),file=join(root,'world/grove/cinder-terrain.json')
  const terrain=json(file)
  const path={id:'ford-trial',points:[[-36,-10],[34,-10]],width:3}
  save(file,{...terrain,paths:[{...path,witdh:2}]})
  const field=cli(root,'LAYOUT_FIELD','blueprint')
  assert.equal(field.path,'paths/ford-trial/witdh')
  assert(field.limit.includes('width'))
  save(file,{...terrain,paths:[{...path,points:[[3,5],[1,1800]]}]})
  const point=cli(root,'LAYOUT_BOUNDS','blueprint')
  assert.equal(point.path,'paths/ford-trial/points/1')
  assert.deepEqual(point.actual,[1,1800])
  save(file,{...terrain,paths:[path]})
  const wet=cli(root,'PATH_WATER','blueprint')
  assert(wet.actual>=0&&wet.at.length===2&&wet.limit===0&&wet.suggestion.includes('ford'))
  save(file,{...terrain,features:[{id:'shed',kind:'embed',asset:'../props/shed.glb',center:[48,8],size:[6,5]}]})
  const before=readFileSync(file)
  const error=cli(root,'MISSING_ASSET','embed')
  assert.equal(error.path,'features/shed/asset')
  assert.equal(error.actual,'../props/shed.glb')
  assert.deepEqual(readFileSync(file),before)
})

const grid={origin:[-20,-20],width:40,length:40,step:1}
const world={grid,river:{enabled:false},trail:{enabled:false}}
test('the first violation and all remaining device, grade and contact failures survive the CLI boundary',()=>{
  const path={id:'switchback',width:2,maxGrade:.1,points:[[-9,-1],[6,-1]]}
  const paths=pathProfiles({...world,paths:[path]},null,{maxGrade:1},{height:x=>x*.25}).map(p=>p.summary)
  const report=budget({shared:{meshBytes:2000000,rgba8:4000000,blocks:1600000,largest:['rock.png']},
    peak:{instances:{instances:450,cell:[0,1]},bytes:{bytes:3456},shapes:{shapes:110}}},
    {maxInstances:400,maxShapes:120,maxPlacementKiB:2,devices:{mac:{meshMiB:1,textureMiB:1,uploadMiBPerFrame:1}}})
  const stats={paths,budget:report,fits:{boulder:{suspended:3},cedar:{exposed:1}}}
  const problem=caught('PATH_GRADE',()=>rejectChecks(stats,'winter','report.json'))
  assert.equal(problem.path,'paths/switchback')
  assert.equal(problem.unit,'rise/run')
  assert.equal(problem.limit,.1)
  assert.equal(problem.actual,.25)
  assert.equal(problem.report,'report.json')
  assert.deepEqual(problem.more.map(e=>e.code),['BUDGET_INSTANCES','BUDGET_BYTES','BUDGET_MESH','BUDGET_BLOCKS',
    'CONTACT_SUSPENDED','CONTACT_EXPOSED'])
  assert.deepEqual(problem.more[0].cell,[0,1])
  assert.equal(problem.more[1].limit,2048)
  assert.equal(problem.more[2].limit,1048576)
  assert.equal(problem.more[3].path,'grove.json#/delivery/devices/mac/textureMiB')
  assert.deepEqual(problem.more[3].largest,['rock.png'])
})

test('measure foundation, doorway and stair failures before explaining a correction',()=>{
  const pad=foundation({id:'shelter',kind:'embed',asset:'hut.glb',center:[0,0],size:[5,4],
    entry:{side:'-z',width:.4,depth:2}},()=>true)
  const foot=caught('FOUNDATION_CONTACT',()=>bearing(pad,x=>x===2.5?1.012:1,1))
  assert(Math.abs(foot.actual-.012)<1e-8)
  assert.equal(foot.limit,.001)
  assert.equal(foot.at[0],2.5)
  const narrow=caught('ENTRY_WIDTH',()=>checkProp(pad,{}, {radius:.24,eyeHeight:1.6}))
  assert.equal(narrow.actual,.4)
  assert.equal(narrow.limit,.48)
  const [stairs]=compileLayout({...world,features:[{id:'jetty',kind:'walkway',points:[[0,0],[4,0]],tread:.4,
    width:2,asset:'board.glb',support:{asset:'pile.glb',spacing:2,inset:.2},levels:[0,.9]}]}).walkways
  const step=caught('WALKWAY_STEP',()=>checkWalkway(stairs,world,()=>0,{stepHeight:.08}))
  assert.equal(step.run,0)
  assert.equal(step.unit,'m')
  assert(Math.abs(step.actual-.1)<1e-8)
  const slope=caught('WALKWAY_GRADE',()=>checkWalkway(stairs,world,()=>0,{maxGrade:.15}))
  assert.equal(slope.actual,.25)
  assert.equal(slope.limit,.15)
  const contact=caught('WALKWAY_CONTACT',()=>checkWalkway(stairs,world,()=>.05))
  assert.equal(contact.tread,0)
  assert.equal(contact.limit,.01)
  assert.equal(contact.actual,-.05)
})

test('palette planning and actual device fitting disclose the costs that failed admission',()=>{
  const palette=caught('PALETTE_LIMIT',()=>planWorldPalette({understory:{cedar:[0,1]},
    paletteBudget:{maxNewDraws:0,remainingMeshMiB:.2}}))
  assert.equal(palette.family,'cedar')
  assert.equal(palette.unit,'MiB')
  assert(palette.actual>palette.limit)
  assert.equal(palette.more[0].unit,'count')
  assert(palette.more[0].actual>0&&palette.more[0].limit===0)
  const budget=caught('BUDGET_TEXTURE',()=>webFit([{name:'test.png',width:512,height:512}],512))
  assert.equal(budget.unit,'bytes')
  assert.equal(budget.actual,16384)
  assert.equal(budget.limit,512)
})
