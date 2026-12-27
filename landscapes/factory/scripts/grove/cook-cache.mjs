// A fresh publication always starts at generation one. Never carry over
// another generation's HEAD, path cache, epoch or lock. Seed only Thrum's
// memoized actions and immutable products from this game's recent builds.
// The cooker retains control of action identity and invalidation.
import assert from 'node:assert/strict'
import {join,resolve,dirname} from 'node:path'
import {spawnSync,execFileSync} from 'node:child_process'
import {existsSync,readFileSync,writeFileSync,mkdtempSync,renameSync,mkdirSync,
  readdirSync,lstatSync,copyFileSync,constants,rmSync} from 'node:fs'
import {tools,fileHash,json} from './files.mjs'
import {programTarget,keepProgram} from './thrum-cargo.mjs'
const hex=/^[a-f0-9]{64}$/

export function inventoryTool(base){
  const root=resolve(process.env.THRUM_ROOT),lock=join(root,'Cargo.lock')
  const src=join(tools,'integration','inventory.rs')
  const path=join(root,'crates','thrum-asset')
  const manifest='[package]\nname = "grove-inventory"\nversion = "0.1.0"\nedition = "2024"\npublish = false\n[workspace]\n[dependencies]\nthrum-asset = {path='+JSON.stringify(path)+'}\n'
  const program=programTarget(manifest,[fileHash(src),fileHash(lock)])
  const dir=join(base,'native','inventory',program.key)
  mkdirSync(join(dir,'src'),{recursive:true})
  const cargo=join(dir,'Cargo.toml')
  if(!existsSync(cargo)||readFileSync(cargo,'utf8')!==program.manifest)writeFileSync(cargo,program.manifest)
  const dest=join(dir,'src/main.rs')
  if(!existsSync(dest)||fileHash(dest)!==fileHash(src))copyFileSync(src,dest)
  if(!existsSync(join(dir,'Cargo.lock')))copyFileSync(lock,join(dir,'Cargo.lock'))
  const target=resolve(process.env.GROVE_CARGO_TARGET||join(base,'native','cargo'))
  const result=spawnSync(process.env.CARGO||'cargo',['build','--manifest-path',cargo,
    '--target-dir',target,'--offline','--release','-j','2'],{encoding:'utf8',env:{...process.env,RUSTC_WRAPPER:process.env.RUSTC_WRAPPER??''}})
  if(result.error)throw result.error
  if(result.status!==0)throw Error('Thrum publication reader failed: '+result.stderr.slice(-1180))
  return keepProgram(dir,join(target,'release',program.file)).bin
}

export function inspected(exe,store){
  const lines=execFileSync(exe,[store],{encoding:'utf8',maxBuffer:16<<20}).trim().split('\n')
  const [head,generation,n]=lines.shift().split(' '),entries=Number(n)
  assert(hex.test(head)&&Number.isSafeInteger(entries)&&entries>=0&&/^\d+$/.test(generation))
  const products=new Map()
  for(const line of lines){
    const [key,len]=line.split(' '),size=Number(len)
    assert(hex.test(key)&&Number.isSafeInteger(size)&&size>0&&!products.has(key))
    products.set(key,size)
  }
  assert(products.size<=entries)
  return {head,generation,products,entries}
}

function named(path,re){
  if(!existsSync(path)||!lstatSync(path).isDirectory())return []
  return readdirSync(path,{withFileTypes:true}).filter(d=>re.test(d.name)).map(d=>({d,file:join(path,d.name)}))
}

export function recent(base,into,digest,final){
  const roots=[join(base,'thrum'),join(base,'exhibit'),join(base,'browser','portable')]
  const stores=[]
  for(const root of roots){
    const files=[]
    for(const {file,d} of named(root,/^(?:[a-z][a-z0-9-]*-)?[a-f0-9]{20}$/)){
      if(!d.isDirectory()||resolve(file)===resolve(into))continue
      const record=join(file,final?'final-publication.json':'publication.json')
      if(!existsSync(record)||!lstatSync(record).isFile())continue
      files.push({file,record,age:lstatSync(record).mtimeMs})
    }
    for(const {file,record} of files.sort((a,b)=>b.age-a.age)){
      try{
        const meta=json(record),store=join(file,final?'final-store':'store')
        if(meta.cooker!==digest||!!meta.final!==!!final||!hex.test(meta.head)||
          !lstatSync(store).isDirectory()||!lstatSync(join(store,'HEAD')).isFile())continue
        const actions=join(store,'actions')
        if(!lstatSync(actions).isDirectory())continue
        stores.push({store,manifest:meta.head})
        break
      }catch{continue}
    }
  }
  return stores
}

// Use independent files. Repairing a bad product in the work store must
// never change a previous publication that a game may still have open.
export function prefill(stores,stage){
  let bytes=0,products=0,records=0
  function seed(input,output,match,kind){
    for(const {d,file} of named(input,match)){
      if(!d.isFile())continue
      const target=join(output,d.name)
      if(existsSync(target))continue
      mkdirSync(output,{recursive:true})
      copyFileSync(file,target,constants.COPYFILE_EXCL|constants.COPYFILE_FICLONE)
      if(kind==='asset'){products++;bytes+=lstatSync(target).size}
      else records++
    }
  }
  for(const {store,manifest} of stores){
    seed(join(store,'actions'),join(stage,'actions'),hex,'actions')
    for(const {d,file} of named(join(store,'cas'),/^[a-f0-9]{2}$/)){
      if(d.isDirectory())seed(file,join(stage,'cas',d.name),{test:key=>hex.test(key)&&key.startsWith(d.name)&&key!==manifest},'asset')
    }
  }
  return {bytes,products,records}
}

// Inventory has already verified the content and byte length of each entry.
// Move only the current closure into the immutable publication. In particular
// a replaced atlas must not leak into a browser export or residency total.
export function seal(stage,dest,inventory){
  assert(!existsSync(dest))
  const ready=join(dirname(stage),'publish')
  mkdirSync(ready)
  for(const hash of [inventory.head,...inventory.products.keys()]){
    assert(hex.test(hash))
    const path=join('cas',hash.slice(0,2),hash)
    const source=join(stage,path),file=join(ready,path)
    assert(lstatSync(source).isFile(),'Invalid publication product')
    if(hash!==inventory.head)assert.equal(lstatSync(source).size,inventory.products.get(hash))
    mkdirSync(dirname(file),{recursive:true})
    renameSync(source,file)
  }
  for(const file of ['actions','EPOCH','HEAD']){
    const source=join(stage,file)
    if(file!=='HEAD'&&!existsSync(source))continue
    assert(!lstatSync(source).isSymbolicLink())
    renameSync(source,join(ready,file))
  }
  renameSync(ready,dest)
}

export function withProducts(base,dir,store,digest,final,prepare){
  // The standalone cooker is still sufficient to deliver in the absence
  // of a development checkout. Cross-build reuse needs the matching reader.
  if(!base||!process.env.THRUM_ROOT||process.env.GROVE_COLD_COOK==='1')return prepare(store)
  const exe=inventoryTool(base)
  function check(path,result){
    const meta=inspected(exe,path)
    assert.equal(meta.entries,result.entries)
    assert.equal(meta.generation,result.generation)
    assert.equal(meta.head,result.head)
    return meta
  }
  if(existsSync(store)){
    const result=prepare(store)
    check(store,result)
    return result
  }
  const temp=mkdtempSync(join(dir,'.prepare-')),stage=join(temp,'work')
  try{
    const stores=recent(base,dir,digest,final)
    const prefetched=prefill(stores,stage)
    const result=prepare(stage)
    const meta=check(stage,result)
    seal(stage,store,meta)
    return {...result,cache:{stores:stores.length,...prefetched,verified:meta.products.size}}
  }finally{rmSync(temp,{force:true,recursive:true})}
}
