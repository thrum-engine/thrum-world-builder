// Reuse a full-world check only while every input, the rules that checked
// it and the receipt itself agree. Explicit checks always run the full scan.
import {join,resolve,basename,dirname,relative} from 'node:path'
import {existsSync,readdirSync,lstatSync,mkdirSync,renameSync} from 'node:fs'
import {randomUUID} from 'node:crypto'
import assert from 'node:assert/strict'
import {fileHash,json,save,tools,sha,verify} from './files.mjs'
import {inspected,inventoryTool} from './cook-cache.mjs'

const digest=v=>sha(JSON.stringify(v))
const regular=p=>{assert(lstatSync(p).isFile(),'Expected a regular file '+p);return fileHash(p)}
// Use the checked-in source tree and dependency lock. An unrelated change
// may cost a cold check, but can never silently preserve an old verdict.
export function rules(){
  const files={}
  for(const dir of [tools,resolve(tools,'../world'),resolve(tools,'../../viewers/grove')]){
    for(const f of readdirSync(dir).sort()){
      if(!/\.(?:mjs|js)$/.test(f)||f.endsWith('.test.mjs'))continue
      const path=join(dir,f)
      files[relative(tools,path)]=regular(path)
    }
  }
  for(const name of ['integration/inventory.rs','../../package-lock.json']){
    const p=join(tools,name)
    if(existsSync(p))files[name]=regular(p)
  }
  return digest([process.version,files])
}
export function inputs(out,id){
  const descriptor=json(join(out,id+'.json'))
  assert.equal(descriptor.id,id)
  const receipts={}
  for(const kind of ['kit','area','site']){
    const name=descriptor[kind]
    assert(new RegExp('^'+kind+'-[a-f0-9]{20}$').test(name),'Expected a generated '+kind)
    const dir=join(out,name)
    assert(lstatSync(dir).isDirectory())
    const report=verify(dir)
    assert.equal(report.key,name)
    receipts[kind]=regular(join(dir,'product.json'))
  }
  return {descriptor,receipts}
}
function memo(base,record){
  const key=digest(record),file=join(base,'checks/cache',key+'.json')
  return {
    load(){
      if(!existsSync(file))return
      assert(lstatSync(file).isFile())
      const proof=json(file)
      assert.equal(proof.digest,digest([key,proof.value]),'A build receipt changed')
      return proof.value
    },
    save(value){
      mkdirSync(dirname(file),{recursive:true})
      const temp=file+'.'+randomUUID()+'.tmp'
      save(temp,{digest:digest([key,value]),value})
      renameSync(temp,file)
    }
  }
}
export function checked(base,source,format,force,run){
  const check=memo(base,['validation',source,format])
  const prior=!force&&check.load()
  if(prior){
    assert(prior.ok&&prior.verifiedAllKeys)
    assert.deepEqual(prior.descriptor,source.descriptor)
    return {stats:prior,reused:true}
  }
  const stats=run()
  if(stats.ok&&stats.verifiedAllKeys)check.save(stats)
  return {stats,reused:false}
}

function tree(dir){
  assert(lstatSync(dir).isDirectory(),'Expected a delivery directory')
  const files={}
  for(const name of readdirSync(dir).sort()){
    const p=join(dir,name)
    files[name]=lstatSync(p).isDirectory()?tree(p):regular(p)
  }
  return files
}
export function products(dir,final){
  const data={}
  for(const name of ['source','v07','world'])data[name]=tree(join(dir,name))
  for(const name of ['placements.json','bindings.json',final?'final-publication.json':'publication.json'])
    data[name]=regular(join(dir,name))
  return digest(data)
}

export async function publishThrum(base,source,final,prepare){
  // The receiving SDK verifies the active store and every cooked object.
  // A build without that reader always hands control to the cooker.
  const exe=process.env.THRUM_COOK
  if(!exe||!process.env.THRUM_ROOT||process.env.GROVE_COLD_COOK==='1')return prepare()
  const tool=regular(resolve(exe)),output=join(base,'thrum')
  const memoized=memo(base,['publication',source,tool,!!final])
  const old=!final&&memoized.load()
  if(old){
    const {signature,data,name}=old
    assert.deepEqual(data.descriptor,source.descriptor)
    assert.equal(data.publication.cooker,tool)
    assert(new RegExp('^'+source.descriptor.id+'-[a-f0-9]{20}$').test(name))
    const dir=join(output,name)
    assert(lstatSync(dir).isDirectory())
    assert.equal(products(dir,final),signature,'A file in the Thrum delivery changed')
    const report=inspected(inventoryTool(base),join(dir,'store'))
    assert.equal(report.head,data.publication.head)
    assert.equal(report.generation,data.publication.generation)
    assert.equal(report.entries,data.expected)
    const {runs,cache,...publication}=data.publication
    return {...data,dir,publication:{...publication,runs:[],cache:{existing:true,verified:report.products.size}}}
  }
  const result=await prepare()
  const {dir,...data}=result
  if(!final)memoized.save({signature:products(dir,final),data,name:basename(dir)})
  return result
}

