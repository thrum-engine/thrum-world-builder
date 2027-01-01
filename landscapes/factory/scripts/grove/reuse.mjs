// Reuse a full-world check only while every input, the rules that checked
// it and the receipt itself agree. Explicit checks always run the full scan.
import {join,resolve,dirname,relative} from 'node:path'
import {existsSync,readdirSync,lstatSync,mkdirSync,renameSync} from 'node:fs'
import {randomUUID} from 'node:crypto'
import assert from 'node:assert/strict'
import {fileHash,json,save,tools,sha,verify} from './files.mjs'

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
  for(const name of ['erosion/main.rs','erosion/kernel.rs','erosion/water.rs','../../package-lock.json']){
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
