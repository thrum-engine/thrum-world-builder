import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {existsSync,mkdtempSync,readdirSync,readFileSync,rmSync,symlinkSync,writeFileSync} from 'node:fs'
import {json,save,sha,stamp,tools} from './files.mjs'
import {gamePlan} from './game.mjs'
import {init} from './project.mjs'
import {activate,changes,editions,keepEdition,readEdition} from './editions.mjs'
import {keepSdk} from './sdk-editions.mjs'
import {previous,publishGame} from './sdk/managed.mjs'
import {stagedScene} from './staged-scene.mjs'

const adapter='src/rules/world.rs'
const trees='assets/world/river-bend/fir.glb',basalt='assets/world/cinder/stone.glb'
const read=path=>readFileSync(path,'utf8')
function setup(t){
  const root=mkdtempSync(join(tmpdir(),'grove sdk editions '))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  init(root,'thrum','both')
  const base=join(root,'build/grove')
  const [river,cinder]=gamePlan(root,'all')
  const game=river.profile.name
  const retained=join(base,'sdk-editions')
  const object=data=>join(retained,'objects',sha(data))
  const stage=(name,old=false)=>{
    const outputs=new Map([[adapter,'module '+name],[trees,Buffer.from('fir '+name)],[basalt,'basalt']])
    if(old)outputs.set('assets/world/river-bend/old.data.bin','basalt')
    const report={game,worlds:[river,cinder].map(({id})=>({
      id,placements:id===river.id&&old?5:3,source:{id,area:id===river.id?name:'fixed'}
    }))}
    publishGame(root,outputs,report,{dryRun:true})
    return keepSdk(root,{outputs,report}).edition
  }
  return {root,base,river,cinder,stage,retained,object}
}

test('one SDK edition switches both worlds, retires only owned files and rolls back with a broken recipe',async t=>{
  const {root,base,river,cinder,stage,retained}=setup(t)
  const first=stage('fall',true)
  const live=join(root,adapter),terrain=join(root,trees)
  assert(!existsSync(live))
  assert((await activate(root,base,cinder,first,true)).dry)
  assert(!existsSync(live))
  await activate(root,base,river,first)
  const unmanaged=join(root,'assets/world/cinder/notes.txt')
  writeFileSync(unmanaged,'field notes')
  const second=stage('winter')
  assert.equal(first,(await editions(root,base,cinder)).version)
  assert.equal(read(live),'module fall')
  assert.equal(readdirSync(join(retained,'objects')).length,5)
  const diff=await changes(root,base,river,second)
  assert.deepEqual(diff.changed,[trees,adapter])
  assert.deepEqual(diff.removed,['assets/world/river-bend/old.data.bin'])
  assert.deepEqual(diff.worlds.map(w=>w.changed),[true,false])
  const result=await activate(root,base,cinder,second)
  assert.equal(result.previous,first)
  assert.equal(result.active,second)
  assert.equal(keepSdk(root,{report:previous(root).report}).edition,second)
  assert.equal(read(terrain),'fir winter')
  assert(!existsSync(join(root,diff.removed[0])))
  assert.equal(read(unmanaged),'field notes')
  writeFileSync(river.file,'{')
  await activate(root,base,river,first)
  assert.equal(read(river.file),'{')
  assert.equal(read(live),'module fall')
  assert.equal(read(join(root,diff.removed[0])),'basalt')
  assert.equal((await editions(root,base,cinder)).editions.find(q=>q.active).edition,first)
  assert.throws(()=>stagedScene(base,cinder,first),/grove visit/)
})

test('the first stage after direct SDK delivery retains the prior game for comparison and rollback',async t=>{
  const {root,base,river,cinder,stage}=setup(t)
  const worlds=[river,cinder].map(({id})=>({id,source:{id,area:'v1'},placements:4}))
  publishGame(root,new Map([[adapter,'first']]),{game:river.profile.name,worlds})
  const next=stage('winter')
  const prior=(await changes(root,base,river,next)).before
  await activate(root,base,river,next)
  await activate(root,base,cinder,prior)
  assert.equal(read(join(root,adapter)),'first')
  assert(!existsSync(join(root,trees)))
})

test('SDK activation checks every retained object, receipt, game and linked destination before publishing',async t=>{
  const {root,base,river,cinder,stage,retained,object}=setup(t)
  const first=stage('autumn'),next=stage('spring')
  await activate(root,base,river,first)
  const live=join(root,adapter),file=join(retained,next+'.json')
  const own=join(root,trees)
  const change=()=>activate(root,base,cinder,next)
  const bytes=read(file)
  save(file,{...json(file),files:{}})
  await assert.rejects(change(),/edition has changed/)
  writeFileSync(file,bytes)
  assert.throws(()=>readEdition(base,{...river,profile:{...river.profile,name:'Other'}},next),/this game/)
  assert.throws(()=>readEdition(base,river,'../bad'),/identifier/)
  const profile=join(root,'grove.json'),data=read(profile),config=json(profile)
  delete config.worlds[river.id]
  save(profile,config)
  await assert.rejects(change(),/world list changed/)
  writeFileSync(profile,data)
  writeFileSync(live,'hand edit')
  await assert.rejects(change(),/local edit/)
  assert.equal(read(live),'hand edit')
  writeFileSync(live,'module autumn')
  writeFileSync(object('module spring'),'stale')
  await assert.rejects(change(),/Changed SDK edition/)
  rmSync(object('module spring'))
  symlinkSync(live,object('module spring'))
  await assert.rejects(change(),/linked destination/)
  assert.equal(read(own),'fir autumn')
  assert.equal(read(live),'module autumn')
})

test('private bindings stay readable for inspection and cannot replace a public SDK game',async t=>{
  const {root,base,river,stage}=setup(t)
  const current=stage('summer')
  await activate(root,base,river,current)
  const version=stamp('historical')
  const descriptor={id:river.id,kit:'kit-'+version,area:'area-'+version,site:'site-'+version}
  const old=await keepEdition(base,river,{descriptor,ok:true,verifiedAllKeys:true},
    {binding:{version,descriptor}},{kit:descriptor.kit})
  const list=(await editions(root,base,river)).editions
  assert(list.find(r=>r.edition===old).archived)
  assert.equal(list.filter(r=>r.active).length,1)
  await assert.rejects(activate(root,base,river,old),/read-only/)
  await assert.rejects(changes(root,base,river,old),/two SDK editions/)
  assert.equal(read(join(root,adapter)),'module summer')
})

test('Grove ships a single public SDK game compiler without private native or browser builders',()=>{
  for(const name of ['thrum-game/Cargo.in','thrum-target.mjs','thrum-run.mjs','thrum-cargo.mjs',
    'browser-host.mjs','browser-pack.mjs','integration/station.in','integration/inventory.rs'])
    assert(!existsSync(join(tools,name)),name)
  for(const name of ['sdk.mjs','sdk/visit.mjs','sdk-editions.mjs','editions.mjs','reuse.mjs']){
    const source=read(join(tools,name))
    assert.doesNotMatch(source,/THRUM_(ROOT|COOK)|grove-worlds|thrum-game\/|crates\/thrum-/)
  }
})
