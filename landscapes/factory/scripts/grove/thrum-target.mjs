// Publish the same Thrum inputs the game playtests use. The outer project
// owns its Cargo root, camera, update loop and sky configuration. A rebuild
// changes a small game-local binding after all the referenced data exists.
import {join,relative,resolve,sep,basename,dirname} from 'node:path'
import {readFileSync,readdirSync,writeFileSync,mkdirSync,renameSync,existsSync,lstatSync} from 'node:fs'
import {randomUUID} from 'node:crypto'
import assert from 'node:assert/strict'
import {nativeScene} from './thrum-run.mjs'
import {cargoPatches} from './thrum-cargo.mjs'
import {local,names} from './project.mjs'
import {tools,sha,fileHash,publish,stamp,verify} from './files.mjs'
const text=p=>readFileSync(p,'utf8')
const pathFrom=(base,p)=>relative(base,p).split(sep).join('/')
const bridgeMark='# Grove managed file '
function managedBinding(text){
  try{
    const {digest,...fields}=JSON.parse(text)
    return fields.owner==='grove'&&fields.schema===1&&digest===sha(JSON.stringify(fields))
  }catch{return false}
}
function change(path,value,protect,write){
  const payload=protect?bridgeMark+sha(value)+'\n'+value:value
  if(existsSync(path)){
    assert(lstatSync(path).isFile(),'Expected a regular file '+path)
    const old=text(path)
    if(old===payload)return false
    const end=old.indexOf('\n')
    assert(protect?old.slice(0,end)===bridgeMark+sha(old.slice(end+1)):
      managedBinding(old),
      'Preserve the existing file at '+path)
  }
  if(write){
    mkdirSync(dirname(path),{recursive:true})
    const scratch=path+'.'+randomUUID()+'.tmp'
    writeFileSync(scratch,payload,{flag:'wx'})
    renameSync(scratch,path)
  }
  return true
}
function manifest(dir,engine,version){
  const source=text(join(tools,'thrum-game/Cargo.in'))
  const prefix=JSON.stringify(pathFrom(dir,engine)||'.').slice(1,-1)
  const deps=source.split('[dependencies]\n')[1]
  const lines=deps.trim().split('\n')
  const core=lines.filter(line=>!/^(thrum-app|wgpu|pollster|png) = /.test(line))
  const app=lines.find(line=>line.startsWith('thrum-app = '))
  const gpu=lines.find(line=>line.startsWith('wgpu = '))
  const futures=text(join(tools,'thrum-game/Web.in')).match(/\[dependencies.wasm-bindgen-futures\]\nversion = (.+)/)[1]
  assert(app&&gpu&&futures)
  const npc=['thrum-npc','thrum-sim3d'].every(name=>existsSync(join(engine,'crates',name,'Cargo.toml')))
  if(npc)for(const name of ['thrum-npc','thrum-sim3d'])core.push(name+' = { path = "@THRUM@/crates/'+name+'", optional = true }')
  return `[package]
name = "grove-worlds"
version = "0.1.0"
edition = "2024"
publish = false

[lib]
path = "versions/${version}/host.rs"

[features]
default = ["game-bridge"]
game-bridge = []
tier-counters = []
${npc?'npc = ["game-bridge", "dep:thrum-npc", "dep:thrum-sim3d"]':''}
diagnostics = ["thrum-asset-gpu/draw-probe"]

[dependencies]
${core.join('\n')}

[target.'cfg(not(target_arch = "wasm32"))'.dependencies]
${app}
${gpu}

[target.'cfg(target_arch = "wasm32")'.dependencies]
${app.replace(', features = ["pinned-metal"]','')}
${gpu.replace('"metal"','"webgpu"')}
wasm-bindgen-futures = ${futures}
`.replaceAll('@THRUM@',()=>prefix)
}

export async function publishBridge(base,engine,dry=false){
  const dir=local(base,'bridge')
  const src=join(tools,'thrum-game')
  const omit=['main.rs','measure.rs','browser.rs','walk.rs','reach.rs','window.rs']
  const names=readdirSync(src).sort().filter(f=>/\.(rs|wgsl)$/.test(f)&&!omit.includes(f))
  const files=Object.fromEntries(names.map(k=>[k,fileHash(join(src,k))]))
  const version=stamp(files),dest=local(dir,'versions/'+version)
  const file=local(dir,'Cargo.toml')
  const next=manifest(dir,resolve(engine),version)
  const changed=change(file,next,true,false)
  if(!dry){
    const product=await publish(dest,async stage=>{
      for(const name of names)writeFileSync(join(stage,name),readFileSync(join(src,name)))
      return {files,version}
    })
    assert.deepEqual(product.files,files,'The published game library has changed')
    change(file,next,true,true)
  }
  return {version,changed,dependency:'grove-worlds',dir}
}

export async function stageThrum(root,id,base,flags={}){
  const dry=!!flags['dry-run']
  const engine=process.env.THRUM_ROOT
  assert(engine&&existsSync(join(engine,'crates/thrum-app/Cargo.toml')),'Set THRUM_ROOT for the game adapter')
  const file=local(base,'mounts/'+id+'.json')
  const {args,detail,dir,store,delivery,cover,exhibit}=await nativeScene(root,id,base,'mount',flags)
  // The host chooses how the player moves. No playtest route goes into it.
  delete args.route
  delete args.looks
  delete args.survey
  delete args.localBank
  const scene=JSON.stringify(args)+'\n'
  const hash=sha(scene)
  const version=stamp([delivery.descriptor,exhibit.publication.head,hash,sha(detail.bytes)])
  const folder=local(base,'mounts/'+id+'-'+version)
  const blob=(p,hash=fileHash(p))=>({path:pathFrom(base,p),sha256:hash})
  const sceneFile=join(folder,'scene.json'),plants=join(folder,'plants.bin')
  const binding={schema:1,owner:'grove',id,version,descriptor:delivery.descriptor,publication:exhibit.publication.head,
    scene:blob(sceneFile,hash),plants:blob(plants,sha(detail.bytes)),
    floor:blob(join(dir,'floor.f32')),walk:blob(join(dir,'walk.json')),
    head:blob(join(store,'HEAD')),
    ...(args.water?{water:blob(join(dir,'water.bin'))}:{}),
    ...(cover?{scatter:blob(join(cover.root,'product.json'))}:{})}
  const value=encode(binding)
  const changed=change(file,value,false,false)
  const bridge=await publishBridge(base,engine,true)
  if(!dry){
    const product=await publish(folder,async stage=>{
      writeFileSync(join(stage,'scene.json'),scene)
      writeFileSync(join(stage,'plants.bin'),detail.bytes)
      return {version,files:{'scene.json':hash,'plants.bin':binding.plants.sha256}}
    })
    assert.deepEqual(product.files,{'scene.json':hash,'plants.bin':binding.plants.sha256})
  }
  return {artifact:{binding,bridge:bridge.version,engineLock:fileHash(join(engine,'Cargo.lock'))},
    preview:details(root,binding,bridge,file,changed,dry)}
}

const encode=b=>JSON.stringify({...b,digest:sha(JSON.stringify(b))},null,2)+'\n'

function details(root,binding,bridge,file,changed,dry){
  return {id:binding.id,dry,unchanged:!changed&&!bridge.changed,binding:file,version:binding.version,
    bridge,publication:binding.publication,inputs:basename(dirname(binding.floor.path)),
    cargoPatches:cargoPatches(process.env.THRUM_ROOT,root),
    dependency:'grove-worlds = { path = '+JSON.stringify(pathFrom(root,bridge.dir))+' }'}
}
export function mountedThrum(base,id){
  assert(names.test(id))
  const file=local(base,'mounts/'+id+'.json')
  if(!existsSync(file))return
  const payload=text(file)
  assert(managedBinding(payload),'Preserve the existing file at '+file)
  const {digest,...binding}=JSON.parse(payload)
  assert(binding.id===id)
  return binding
}

// Reload the retained assembly without reading the latest recipe or
// re-running the generator. Check cover pages and cooked products as well
// as the small file that switches the host to another world.
export async function activateThrum(root,id,base,artifact,dry=false){
  const {binding,engineLock}=artifact,engine=process.env.THRUM_ROOT
  assert(engine&&existsSync(join(engine,'crates/thrum-app/Cargo.toml')),'Set THRUM_ROOT for the game adapter')
  assert.equal(fileHash(join(engine,'Cargo.lock')),engineLock,'Thrum dependencies changed. Rebuild the world for this SDK.')
  assert(names.test(id)&&binding.id===id&&binding.schema===1&&binding.owner==='grove')
  assert.equal(binding.version,stamp([binding.descriptor,binding.publication,binding.scene.sha256,binding.plants.sha256]))
  for(const name of ['scene','plants','floor','walk','head','water','scatter']){
    const b=binding[name]
    if(!b&&['water','scatter'].includes(name))continue
    assert(b&&typeof b.path==='string'&&!b.path.includes('..'),'Invalid binding for '+name)
    const p=local(base,b.path)
    assert.equal(fileHash(p),b.sha256,'Changed staged '+name)
    if(name==='scatter')verify(dirname(p))
  }
  const {inventoryTool,inspected}=await import('./cook-cache.mjs')
  const publication=inspected(inventoryTool(base),dirname(local(base,binding.head.path)))
  assert.equal(publication.head,binding.publication,'The staged publication has changed')
  const file=local(base,'mounts/'+id+'.json')
  const value=encode(binding),changed=change(file,value,false,false)
  const bridge=await publishBridge(base,engine,true)
  assert.equal(bridge.version,artifact.bridge,'Use the matching adapter or rebuild the world')
  if(!dry){
    const installed=await publishBridge(base,engine)
    assert.equal(installed.version,bridge.version)
    change(file,value,false,true)
  }
  return details(root,binding,bridge,file,changed,dry)
}
