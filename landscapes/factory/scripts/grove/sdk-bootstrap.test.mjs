import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {existsSync,mkdirSync,mkdtempSync,readFileSync,rmSync,symlinkSync,writeFileSync} from 'node:fs'
import {init} from './project.mjs'
import {json,fileHash} from './files.mjs'
import {bootstrap} from './sdk/bootstrap.mjs'
import {reviewPlan} from './sdk/visit.mjs'

function project(t,which='gorge'){
  const dir=mkdtempSync(join(tmpdir(),'grove walk '))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const program=join(dir,'sdk')
  writeFileSync(program,`#!/bin/sh
set -eu
test "$1" = new
test "$3" = --template
test "$THRUM_OFFLINE" = 1
mkdir -p "$2/src"
printf 'lib %s' "$4" > "$2/src/lib.rs"
printf 'rules %s' "$4" > "$2/src/rules.rs"
printf '[package]\\nname = "%s"\\n[dependencies]\\nthrum-engine = { path = "/kit/sdk" }\\n' "$2" > "$2/Cargo.toml"
`,{mode:0o700})
  const root=join(dir,'river-hollow')
  init(root,'thrum',which)
  return {root,program}
}

test('the first walk creates a dry-run plan, uses the public SDK and keeps authored marks',t=>{
  const {root,program}=project(t)
  const file=join(root,'world/production.json'),input=fileHash(file)
  const dry=bootstrap(root,{program,dryRun:true})
  assert(!existsSync(join(root,'Cargo.toml')))
  assert.deepEqual(bootstrap(root,{program}).files,dry.files)
  assert.equal(fileHash(file),input)
  assert.match(readFileSync(join(root,'Cargo.toml'),'utf8'),/thrum-engine = \{ path = "\.\./)
  const script=readFileSync(join(root,'src/rules.rs'),'utf8')
  assert.match(script,/world::gorge::tides/)
  assert(script.includes('scene.landscape(|level| world::gorge::install(level, TREES));'))
  assert.equal(script.split('world::gorge::install').length,2)
  assert(script.indexOf('scene.on_enter(build_gorge)')<script.indexOf('travel(scene, world::gorge::GUST);'))
  assert.match(script,/!level.open_sky\(eyes\)/)
  const screen=readFileSync(join(root,'src/lib.rs'),'utf8')
  assert.match(screen,/scene.each_frame\(\(adapt, soundscape\)\)/)
  for(const on of ['Ground','Roof'])assert(screen.includes('rain_on(thrum::RainOn::'+on+', bed.sound)'))
  assert.match(script,/if world::gorge::SHORE_SOUND/)
  assert(!script.includes('@'))
  assert(!script.includes('Key::Tab'))
  const routes=json(join(root,'world/visits.json'))
  reviewPlan(routes,'gorge')
  assert.equal(routes.visits.gorge.frames.length,4)
  assert.deepEqual(bootstrap(root,{program:null}).files,[])
})

test('custom code and links block the entire walk before any edits',t=>{
  const {root,program}=project(t)
  mkdirSync(join(root,'src'))
  writeFileSync(join(root,'src/rules.rs'),'edited')
  writeFileSync(join(root,'src/lib.rs'),'lib 3d-empty')
  writeFileSync(join(root,'Cargo.toml'),'[package]\nname = "hollow"\n[dependencies]\nthrum-engine="0.1"')
  assert.throws(()=>bootstrap(root,{program}),/Keeping existing game code/)
  assert.equal(readFileSync(join(root,'src/rules.rs'),'utf8'),'edited')
  assert.equal(readFileSync(join(root,'src/lib.rs'),'utf8'),'lib 3d-empty')
  assert(!existsSync(join(root,'world/visits.json')))
  symlinkSync(program,join(root,'world/visits.json'))
  assert.throws(()=>bootstrap(root,{program}),/linked/)
})

test('an unchanged first-person template can adopt two typed scenes',t=>{
  const {root,program}=project(t,'both')
  mkdirSync(join(root,'src'))
  for(const name of ['lib','rules'])writeFileSync(join(root,'src',name+'.rs'),name+' first-person')
  const cargo=join(root,'Cargo.toml')
  writeFileSync(cargo,'[package]\nname = "hollow"\n[dependencies]\nthrum-engine="0.1"')
  const input=fileHash(cargo)
  bootstrap(root,{program})
  assert.equal(fileHash(cargo),input)
  const script=readFileSync(join(root,'src/rules.rs'),'utf8')
  assert.match(script,/Key::Tab/)
  assert(!script.includes('scene.landscape'))
  for(const name of ['RiverBend','Cinder'])assert(script.includes('scenes.go_to('+name+');'))
  const settings=json(join(root,'world/production.json'))
  for(const id of ['river-bend','cinder'])assert.equal(settings.worlds[id].marks[0].at.length,2)
})
