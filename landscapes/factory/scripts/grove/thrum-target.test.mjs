import test from 'node:test'
import assert from 'node:assert/strict'
import {tmpdir} from 'node:os'
import {mkdtempSync,existsSync,mkdirSync,readFileSync,rmSync,writeFileSync,symlinkSync} from 'node:fs'
import {join,relative} from 'node:path'
import {publishBridge} from './thrum-target.mjs'
import {cargoPatches} from './thrum-cargo.mjs'
import {json,fileHash,save} from './files.mjs'
function fixture(t){
  const game=mkdtempSync(join(tmpdir(),'field station '))
  t.after(()=>rmSync(game,{recursive:true,force:true}))
  const engine=join(game,'vendor/Thrum SDK'),base=join(game,'build/grove')
  return {game,engine,base}
}
test('host and standalone patches follow the SDK without leaking build paths into the game',t=>{
  const {game,engine}=fixture(t)
  assert.equal(cargoPatches(engine,game),'')
  const add=crate=>{
    const dir=join(engine,'vendor',crate)
    mkdirSync(dir,{recursive:true})
    writeFileSync(join(dir,'Cargo.toml'),'[package]\n')
  }
  add('wgpu-core-30.0.1')
  add('wgpu-hal-30.0.1')
  const old=cargoPatches(engine,game)
  assert(!old.includes(game)&&!old.includes('wgpu ='))
  assert.match(old,/^wgpu-core = .*"vendor\/Thrum SDK\/vendor\/wgpu-core-30.0.1"/m)
  add('raw-window-metal-1.1.0')
  add('wgpu-30.0.1')
  const complete=cargoPatches(engine,game)
  assert(complete.startsWith(old))
  assert.match(complete,/^raw-window-metal = .*"vendor\/Thrum SDK\/vendor\/raw-window-metal-1.1.0"/m)
  assert.match(complete,/^wgpu = .*"vendor\/Thrum SDK\/vendor\/wgpu-30.0.1"/m)
  assert.equal(cargoPatches(engine).replaceAll(game.replaceAll('\\','/')+'/',''),complete)
})
test('a game-local library can move with the project and has no playtest executable',async t=>{
  const {engine,base}=fixture(t)
  const plan=await publishBridge(base,engine,true)
  assert(!existsSync(base))
  assert.deepEqual(await publishBridge(base,engine),plan)
  const next=await publishBridge(base,engine)
  assert.equal(next.changed,false)
  const manifest=readFileSync(join(plan.dir,'Cargo.toml'),'utf8')
  assert(manifest.includes(relative(plan.dir,engine).replaceAll('\\','/')))
  assert(!manifest.includes(base)&&!manifest.includes('@THRUM@'))
  const root=join(plan.dir,'versions',plan.version),receipt=join(root,'product.json')
  const record=json(receipt)
  assert.equal(record.version,plan.version)
  for(const name of ['main.rs','walk.rs','browser.rs','window.rs','measure.rs'])assert(!existsSync(join(root,name)))
  for(const name of ['host.rs','composition.rs','support.rs','scatter.rs','scatter.wgsl','uplands.wgsl'])
    assert.equal(fileHash(join(root,name)),record.files[name])
  delete record.files['host.rs']
  save(receipt,record)
  await assert.rejects(publishBridge(base,engine),/library has changed/)
})
test('relocating an SDK updates only an intact path dependency',async t=>{
  const {game,engine,base}=fixture(t)
  const first=await publishBridge(base,engine)
  const next=await publishBridge(base,join(game,'elsewhere'))
  assert(next.changed)
  assert.equal(first.version,next.version)
  const file=join(first.dir,'Cargo.toml')
  writeFileSync(file,readFileSync(file,'utf8')+'# local edit\n')
  const before=fileHash(file)
  await assert.rejects(publishBridge(base,engine),/Preserve/)
  assert.equal(fileHash(file),before)
})
test('adapter keeps an unrelated or linked game directory intact',async t=>{
  const {game,base,engine}=fixture(t)
  mkdirSync(join(base,'bridge'),{recursive:true})
  const file=join(base,'bridge/Cargo.toml')
  writeFileSync(file,'[workspace]')
  await assert.rejects(publishBridge(base,engine),/Preserve/)
  assert.equal(readFileSync(file,'utf8'),'[workspace]')
  if(process.platform!=='win32'){
    const other=join(game,'other')
    mkdirSync(other)
    symlinkSync(base,join(other,'bridge'))
    await assert.rejects(publishBridge(other,engine),/linked/)
  }
})


test('native reservation support is opt-in and follows the project engine checkout',async t=>{
  const {engine,base}=fixture(t)
  const {dir}=await publishBridge(base,engine)
  const read=()=>readFileSync(join(dir,'Cargo.toml'),'utf8')
  assert(!read().includes('thrum-npc'))
  for(const name of ['thrum-npc','thrum-sim3d']){
    const crate=join(engine,'crates',name)
    mkdirSync(crate,{recursive:true})
    writeFileSync(join(crate,'Cargo.toml'),'[package]\n')
  }
  assert((await publishBridge(base,engine)).changed)
  const file=read()
  assert.match(file,/^npc = \["game-bridge", "dep:thrum-npc", "dep:thrum-sim3d"\]$/m)
  assert.match(file,/thrum-npc = .*optional = true/)
  assert.match(file,/default = \["game-bridge"\]/)
  assert.equal((await publishBridge(base,engine)).changed,false)
})
