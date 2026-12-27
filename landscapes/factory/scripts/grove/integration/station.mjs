// A receiving game that can build and run before the toolchain is installed.
// Only Cargo.toml and the empty level module change when the game opts in.
import assert from 'node:assert/strict'
import {join,relative,resolve,sep} from 'node:path'
import {readFileSync,writeFileSync,mkdirSync,existsSync,copyFileSync} from 'node:fs'
import {cargoPatches} from '../thrum-cargo.mjs'

export function fieldStation({base,game,fixture,child,read,hash,render}){
  assert(process.env.THRUM_ROOT&&process.env.THRUM_COOK,'Set THRUM_ROOT and THRUM_COOK')
  const checkout=resolve(process.env.THRUM_ROOT)
  const target=resolve(process.env.GROVE_CARGO_TARGET||join(base,'target'))
  const bin=join(target,'release/field-station')
  const src=join(game,'src'),build=join(game,'build/grove')
  const entry=join(game,'Cargo.toml'),level=join(src,'level.rs')
  const patches=cargoPatches(checkout,game)
  const manifest=readFileSync(join(fixture,'station.in'),'utf8')
    .replaceAll('@THRUM@',()=>JSON.stringify(relative(game,checkout).split(sep).join('/')).slice(1,-1))+'\n'+patches
  mkdirSync(src,{recursive:true})
  const link=/^grove-worlds = .*$/m
  writeFileSync(entry,manifest.replace(link,''))
  copyFileSync(join(checkout,'Cargo.lock'),join(game,'Cargo.lock'))
  copyFileSync(join(fixture,'station.rs'),join(src,'main.rs'))
  copyFileSync(join(fixture,'player_controller.rs'),join(src,'player_controller.rs'))
  copyFileSync(join(fixture,'empty.rs'),level)
  const brief=readFileSync(join(fixture,'host/BRIEF.md'),'utf8')
    .replace('orange survey pin','survey point')
    .replace('desktop profile','Mac and browser profiles')
    .replace('64 MiB of texture assets and 8 MiB per frame for uploads.',
      '64 MiB of texture assets and 8 MiB per frame for uploads on Mac. For the browser target 64 MiB of meshes, 72 MiB of textures and 4 MiB per frame for uploads.')
  writeFileSync(join(game,'BRIEF.md'),brief)
  const identity=()=>Object.fromEntries(['Cargo.toml','BRIEF.md','src/main.rs','src/level.rs','src/player_controller.rs'].map(k=>[k,hash(join(game,k))]))
  const original=identity()
  const compile=label=>child(label,process.env.CARGO||'cargo',['build','--release','--offline','--target-dir',target,'-j','3'])
  const art=(label,id)=>join(base,label+'-'+id)
  const move=(label,id)=>JSON.parse(child(label+'-move',bin,['build/grove',id,art(label,id),'--physics']))
  const frame=(label,id)=>{
    const dir=art(label,id)
    child(label+'-draw',bin,['build/grove',id,dir])
    const r=read(join(dir,'game.json'))
    assert.equal(r.controller,'Ranger')
    assert.deepEqual(r.views.map(v=>v.tick),[0,30,60,90,120])
    assert.equal(r.omissions,0)
    assert(r.views.every(v=>v.camera==='RangerLens'&&hash(join(dir,v.file))))
    return r
  }
  let executable,connected
  const verify=(r,id)=>{
    assert.equal(r.id,id)
    assert.equal(r.ticks,120)
    assert(Math.abs((r.eyeHeight??r.eye)-1.52)<1e-5)
    assert(r.contacts>110&&r.metres>2.95&&r.metres<3.31)
    if(id==='river-bend')assert.deepEqual(r.marker,[26,16])
  }
  const empty=()=>{
    compile('before-install-compile')
    const r=move('no-scenery','river-bend')
    verify(r,'river-bend')
    assert.equal(r.foot[1],0)
    return r
  }
  const connect=binding=>{
    assert.deepEqual(identity(),original)
    assert.equal(binding.cargoPatches,patches)
    assert.equal(binding.dependency,'grove-worlds = { path = "build/grove/bridge" }')
    writeFileSync(entry,manifest.replace(link,()=>binding.dependency))
    copyFileSync(join(fixture,'connected.rs'),level)
    connected=identity()
    assert.deepEqual(Object.keys(original).filter(k=>original[k]!==connected[k]),['Cargo.toml','src/level.rs'])
    compile('compile-with-scenery')
    executable=hash(bin)
    return connected
  }
  const publication=id=>read(join(build,'mounts',id+'.json'))
  const run=(label,id='river-bend')=>{
    assert.equal(hash(bin),executable)
    assert.deepEqual(identity(),connected)
    const b=publication(id)
    assert.equal(b.id,id)
    for(const blob of Object.values(b).filter(o=>o?.path))assert.equal(hash(join(build,blob.path)),blob.sha256)
    const scene=read(join(build,b.scene.path))
    assert(!scene.route&&!scene.looks&&!scene.capture&&!scene.survey,'Playtest data leaked into the host')
    const motion=move(label,id)
    verify(motion,id)
    let receipt
    if(render){
      const r=frame(label,id)
      verify(r,id)
      assert.deepEqual(r.marker,motion.marker)
      assert.deepEqual(r.foot,motion.foot)
      assert(r.views.every(v=>v.generation===1))
      assert.deepEqual(r.completed.draw.errors,[])
      assert(!r.completed.cover.error&&r.completed.cover.active>0)
      receipt={renderer:r.renderer,file:relative(base,join(art(label,id),'game.json')),
        frames:Object.fromEntries(r.views.map(q=>[q.file,hash(join(art(label,id),q.file))]))}
    }
    return {...motion,descriptor:b.descriptor,publication:b.publication,version:b.version,executable,receipt}
  }
  function preview(id){
    assert(!existsSync(join(build,'mounts',id+'.json')))
    assert(!existsSync(join(build,'bridge/Cargo.toml')))
    assert.deepEqual(identity(),original)
  }
  return {identity,original,empty,connect,preview,run}
}

