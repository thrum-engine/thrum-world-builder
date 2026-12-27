import test from 'node:test'
import assert from 'node:assert/strict'
import {join,dirname} from 'node:path'
import {tmpdir} from 'node:os'
import {execFileSync} from 'node:child_process'
import {existsSync,mkdtempSync,mkdirSync,readFileSync,rmSync,symlinkSync,writeFileSync} from 'node:fs'
import {edit} from './edit.mjs'
import {init} from './project.mjs'
import {json,fileHash,save,tools} from './files.mjs'
import {gamePlan} from './game.mjs'
import {landscape} from './build.mjs'
import {blueprint} from './blueprint.mjs'
import {makeRails} from './integration/refuge.mjs'
import {instanceKey} from './probe.mjs'
import {artDirection} from './zones.mjs'
import {layoutFor} from './layout.mjs'
import {inputSchemas} from './input-schema.mjs'
import Ajv from 'ajv'
import sharp from 'sharp'

const valid=new Ajv({strict:true}).compile(inputSchemas().layout)
const dry={'dry-run':true}
const rejected=code=>error=>{
  assert.equal(error.diagnostic?.code,code,error.stack)
  return true
}
function fresh(t){
  const root=mkdtempSync(join(tmpdir(),'grove editor '))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  init(root,'preview','both')
  const [plan]=gamePlan(root,'river-bend')
  const folder=dirname(plan.file),file=join(folder,'river-bend.layout.json')
  const choices=join(folder,'river-bend.choices.json'),terrain=join(folder,'world.json')
  const recipe=json(plan.file)
  for(const name of ['study','shoals','strata'])delete recipe[name]
  recipe.marks=[]
  recipe.surface={file:'hill.f32',detail:true}
  const hill=join(folder,'hill.f32')
  writeFileSync(hill,Buffer.from(Float32Array.from({length:65*65},(_,i)=>(i%65)*.05).buffer))
  save(plan.file,recipe)
  save(terrain,{grid:{origin:[-32,-32],width:64,length:64,step:1},seed:32,views:[
    {name:'North',height:1.6,x:0,z:16,pitch:-6,yaw:0}
  ],features:[{id:'house',kind:'parcel',center:[-19,-22],size:[6,5]}]})
  const kept={...json(choices).trees[0],x:-16,z:0}
  const move={...kept,x:-12,z:-8,id:'fir/-3/-4',key:instanceKey('fir/-3/-4')}
  const omit={action:'omit',id:'fir/5/5',key:instanceKey('fir/5/5')}
  save(choices,{schema:1,id:plan.id,trees:[kept,move,omit]})
  const patch=join(root,'new layout.json')
  const apply=data=>{
    save(patch,{schema:1,id:plan.id,...data})
    return ['apply',patch]
  }
  const run=(args,flags)=>edit(root,[plan.id,...args],flags)
  return {root,plan,choices,terrain,file,hill,run,apply}
}

test('preview, save, repeat, replace and remove preserve choices and the original survey',async t=>{
  const {root,plan,choices,terrain,file,hill,run,apply}=fresh(t)
  const originals=[choices,terrain,hill,plan.file,join(root,'grove.json')]
  const hashes=originals.map(fileHash)
  const args=apply({
    paths:[{id:'climb',width:2,points:[[3,5],[14,6],[15,9]]}],
    features:[{id:'open',kind:'clearing',center:[15,9],radius:7}],
    zones:[{id:'thin',center:[12,12],radius:6,density:{fir:.35}}]})
  const preview=await run(args,dry)
  assert.equal(preview.survey.choices,3)
  assert.equal(preview.survey.paths[0].id,'climb')
  assert(!preview.saved&&!existsSync(file)&&!existsSync(join(root,'build')))
  const first=await run(args,{expect:'new'})
  assert.equal(first.changes.length,3)
  assert(first.saved&&valid(json(file)))
  assert.equal(first.after,preview.after)
  assert.equal(first.after,fileHash(file))
  const original=readFileSync(file,'utf8')
  assert(original.includes('[3, 5],\n'))
  const land=landscape(plan.file,plan)
  const {summary}=blueprint(land,plan.profile.player)
  assert.equal(summary.heights,first.survey.heights)
  assert.deepEqual(summary.choices.map(c=>c.id),json(choices).trees.map(c=>c.id))
  assert.equal(artDirection(land.spec.zones).density('fir',12,12),.35)
  assert.equal(layoutFor(land.world).cover(15,9).canopy,0)
  assert.equal(land.world.features[0].id,'house')
  assert(!landscape(plan.file,{...plan,wild:true}).world.paths)
  const repeat=await run(args)
  assert(!repeat.saved&&!repeat.changes.length)
  assert.equal(readFileSync(file,'utf8'),original)
  const change=['carve','open','15','9','8']
  await assert.rejects(run(change),rejected('EDIT_REVIEW'))
  const revision=await run(change,dry)
  assert.equal(revision.changes[0].before.radius,7)
  const updated=await run(change,{expect:revision.before})
  assert.equal(readFileSync(file,'utf8'),original.replace('"radius": 7','"radius": 8'))
  await assert.rejects(run(['remove','open'],{expect:revision.before}),rejected('EDIT_STALE'))
  assert.equal(fileHash(file),updated.after)
  const removed=await run(['remove','open'],{expect:updated.after})
  assert(!json(file).features)
  assert.deepEqual(removed.changes.map(q=>q.id),['open'])
  assert.deepEqual(originals.map(fileHash),hashes)
  await assert.rejects(run(['remove','house'],dry),rejected('EDIT_MISSING'))
})

test('the real CLI fits a game GLB, preserves negative coordinates and thins the selected canopy',async t=>{
  const {root,plan,file}=fresh(t)
  const props=join(root,'world/props')
  mkdirSync(props)
  for(const [name,background] of [['drift','#997852'],['drift.normal','#8080ff']])
    await sharp({create:{width:8,height:8,channels:3,background}}).png().toFile(join(props,name+'.png'))
  makeRails(props)
  const cli=(...args)=>JSON.parse(execFileSync(process.execPath,[join(tools,'cli.mjs'),'--game',root,'edit',plan.id,...args]))
  const fitted=cli('embed','sign','../props/marker.glb','-7','12','2','2','-32','--map')
  assert.equal(fitted.survey.placements,1)
  assert(existsSync(fitted.map)&&existsSync(fitted.summary))
  assert.equal(json(fitted.summary).features.find(p=>p.id==='sign').yaw,-32)
  assert(cli('link','walk','2','0','0','-2','10').saved)
  assert(cli('thin','screen','-9','1','9','0').saved)
  assert(cli('carve','camp','12','6','4').saved)
  const {layout,revision}=cli('show')
  assert.equal(revision,fileHash(file))
  assert.deepEqual(layout.zones[0].density,{fir:0})
  assert.deepEqual(layout.paths[0].points,[[0,0],[-2,10]])
  assert.equal(layout.features.length,2)
  assert(valid(layout))
  const cinder=await edit(root,['cinder','thin','screen','32','14','7','.4'])
  assert.deepEqual(json(cinder.file).zones[0].density,{parasol:.4})
  assert.equal(revision,fileHash(file))
})

test('unsafe batches, high grades, missing assets and a stroke through a chosen tree leave no partial additions',async t=>{
  const {root,run,apply,file,choices}=fresh(t)
  const hash=fileHash(choices)
  const safe={id:'open',kind:'clearing',center:[16,-16],radius:6}
  const line={id:'bank',points:[[-26,0],[-9,0]],width:1.5}
  await assert.rejects(run(apply({features:[safe],paths:[line]})),rejected('EDIT_CONFLICT'))
  await assert.rejects(run(apply({id:'cinder',features:[safe]})),rejected('LAYOUT_WORLD'))
  await assert.rejects(run(apply({features:[safe],zones:[{id:'open'}]})),rejected('LAYOUT_ID'))
  await assert.rejects(run(apply({paths:[{...line,points:[[0,0],[12,0]],maxGrade:.001}]})),rejected('PATH_GRADE'))
  await assert.rejects(run(['embed','shed','missing.glb','19','8','4','7']),rejected('MISSING_ASSET'))
  await assert.rejects(run(['thin','open','1','1','1','1.01']),rejected('EDIT_ARGUMENT'))
  await assert.rejects(run(['thin','open','34','-4','6','.4']),rejected('LAYOUT_BOUNDS'))
  await assert.rejects(run(apply({zones:[{id:'open',center:[1,1],radius:7,density:{fir:.35},fade:3}]})),
    rejected('LAYOUT_FIELD'))
  await assert.rejects(run(['carve','camp','4','4','2'],{wild:true}),rejected('EDIT_ARGUMENT'))
  await assert.rejects(run(['link','bad','3','0','0','20','-']),rejected('EDIT_ARGUMENT'))
  assert.equal(fileHash(choices),hash)
  assert(!existsSync(file)&&!existsSync(join(root,'build')))
})

test('concurrent writers, changed inputs and symlink destinations cannot silently replace a reviewed layout',async t=>{
  const {root,run,file,choices}=fresh(t)
  const newer=['carve','east','14','10','5'],older=['carve','west','-6','13','4']
  const pending=run(older,{map:true})
  const saved=await run(newer)
  await assert.rejects(pending,rejected('EDIT_STALE'))
  assert.equal(fileHash(file),saved.after)
  assert(!existsSync(file+'.lock'))
  const changed=run(older,{map:true})
  writeFileSync(choices,readFileSync(choices,'utf8')+'\n')
  await assert.rejects(changed,rejected('EDIT_SOURCE'))
  assert.equal(fileHash(file),saved.after)
  mkdirSync(file+'.lock')
  await assert.rejects(run(older),rejected('EDIT_BUSY'))
  assert(existsSync(file+'.lock'))
  const other=join(root,'world/grove/cinder.layout.json')
  symlinkSync(file,other)
  await assert.rejects(edit(root,['cinder',...older]),/linked destination/)
  assert.equal(fileHash(file),saved.after)
})
