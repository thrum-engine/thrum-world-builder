// Feed verified placement pages to a real, independent Thrum host.
// Usage: node spots.mjs path/to/build/grove world-id path/to/layer
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {mkdirSync,readFileSync,writeFileSync,existsSync,copyFileSync} from 'node:fs'
import {spawnSync} from 'node:child_process'
import assert from 'node:assert/strict'
import {json,fileHash,stamp,save} from '../files.mjs'
import {cargoPatches} from '../thrum-cargo.mjs'
const args=process.argv.slice(2)
assert(args.length===3&&/^[a-z][a-z0-9-]*$/.test(args[1])&&process.env.THRUM_ROOT,'Give build root, world, layer and THRUM_ROOT')
const [build,id,layer]=[resolve(args[0]),args[1],resolve(args[2])]
const mount=json(join(build,'mounts',id+'.json'))
const index=json(join(layer,'index.json'))
assert([1,2].includes(index.schema)&&index.world===id&&index.area===mount.descriptor.area,'Use a layer from the same world and terrain build')
const layers=new Map((index.layers??[index]).map(e=>[e.id,e]))
const ids=new Set(),rows=[]
for(const cell of index.cells){
  assert(/^cell-\d+-\d+\.json$/.test(cell.file))
  const path=join(layer,cell.file)
  assert.equal(fileHash(path),cell.sha256)
  const records=json(path)
  assert(Array.isArray(records)&&records.length===cell.count)
  for(const s of records){
    const source=layers.get(index.layers?s.layer:index.id)
    assert(source&&!ids.has(s.id)&&s.id.startsWith(source.id+'/'))
    assert(!source.waterAccess||s.access)
    assert(!source.near||s.parent&&Number.isFinite(s.distance))
    assert(!index.layers&&!source.alternatives||s.asset===source.asset||source.alternatives?.includes(s.asset))
    ids.add(s.id);rows.push(s)
  }
}
const engine=resolve(process.env.THRUM_ROOT),bridge=join(build,'bridge')
const dep=p=>JSON.stringify(p)
const crate=name=>dep(join(engine,'crates',name))
const manifest=`[package]
name = "grove-spots"
version = "0.1.0"
edition = "2024"
publish = false
[workspace]
resolver = "3"
[dependencies]
grove-worlds = { path = ${dep(bridge)}, features = ["npc"] }
thrum-core = { path = ${crate("thrum-core")} }
thrum-npc = { path = ${crate("thrum-npc")} }
serde_json = "=1.0.154"
`+cargoPatches(engine)
const src=fileURLToPath(new URL('./spots.rs',import.meta.url)),lock=join(engine,'Cargo.lock')
const target=resolve(process.env.GROVE_CARGO_TARGET||join(build,'native','cargo'))
const base=join(build,'native','sites',stamp([manifest,fileHash(src),fileHash(lock),fileHash(join(bridge,'Cargo.toml'))]))
mkdirSync(join(base,'src'),{recursive:true})
const copy=(file,data)=>{
  if(!existsSync(file)||readFileSync(file,'utf8')!==data)writeFileSync(file,data)
}
copy(join(base,'Cargo.toml'),manifest)
copy(join(base,'src/main.rs'),readFileSync(src,'utf8'))
if(!existsSync(join(base,'Cargo.lock')))copyFileSync(lock,join(base,'Cargo.lock'))
function run(cmd,args,input){
  const r=spawnSync(cmd,args,{cwd:base,encoding:'utf8',input,env:{...process.env,RUSTC_WRAPPER:process.env.RUSTC_WRAPPER??''}})
  if(r.error)throw r.error
  if(r.status!==0)throw Error(r.stderr.slice(-2000))
  return r.stdout
}
run(process.env.CARGO||'cargo',['build','--release','--offline','--target-dir',target,'-j','2'])
const bin=join(target,'release',process.platform==='win32'?'grove-spots.exe':'grove-spots')
const data=JSON.stringify(rows)
const verify=()=>JSON.parse(run(bin,[build,id],data))
const result=verify()
assert.deepEqual(verify(),result)
const report={...result,layer:index.id,area:index.area,publication:mount.publication,
  binary:fileHash(bin),index:fileHash(join(layer,'index.json')),repeat:true}
const file=join(base,id+'-'+stamp(report)+'.json')
save(file,report)
console.log(JSON.stringify({file,...report}))
assert(result.verified>0&&!result.remainingClaims&&!result.rejected.length,'Check the dry approach, depth or site fit')
