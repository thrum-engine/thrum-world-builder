import {createHash} from 'node:crypto'
import {readFileSync,writeFileSync,mkdirSync,existsSync,renameSync,rmSync,mkdtempSync,statSync} from 'node:fs'
import {join,dirname,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {issue} from './problems.mjs'
export const tools=fileURLToPath(new URL('.',import.meta.url))
export const repo=resolve(tools,'../../..'), family=join(repo,'factory/environments/grove')
export const sources=join(family,'sources')
export function json(file){
  const data=readFileSync(file,'utf8')
  try{return JSON.parse(data)}
  catch(error){
    // The parser message can include a fragment of a private input.
    const position=/position (\d+)/.exec(error.message)
    const message='Invalid JSON in '+file+(position?' at offset '+position[1]:'')
    error.message=message
    error.diagnostic=issue('INVALID_JSON',String(file),null,'JSON',
      'Correct the JSON syntax. Use double quotes and remove trailing commas.',
      {message,...(position?{offset:Number(position[1])}:{})})
    throw error
  }
}
export const sha=data=>createHash('sha256').update(data).digest('hex')
export const save=(file,data)=>writeFileSync(file,JSON.stringify(data,null,2)+'\n')
export const fileHash=file=>sha(readFileSync(file))
export const stamp=(entries)=>sha(JSON.stringify(entries)).slice(0,20)
// The installed runtime also has this lock. It covers the review decisions,
// provenance and notice even when a caller skips the asset resolver.
export function reviewedSources(dir,lock){
  assert.equal(lock.license,'MIT','Only MIT packs are supported')
  for(const name of ['LICENSE','inputs.json','windbreak.json','rights.json']){
    const digest=lock.sha256['sources/'+name]
    assert.equal(fileHash(join(dir,name)),digest,'Unverified asset record '+name)
  }
  const policy=json(join(dir,'rights.json'))
  const files=json(join(dir,'inputs.json'))
  assert.equal(policy.license,'MIT')
  assert.deepEqual(Object.keys(files).sort(),Object.keys(policy.sources).sort())
  for(const [id,item] of Object.entries(files)){
    const row=policy.sources[id]
    assert.equal(item.license,'MIT',id+' must be MIT')
    assert.equal(row.decision,'approved',id+' requires licensing review')
    assert.equal(row.sha256,item.sha256,id+' needs a new review')
    assert.equal(row.record,sha(JSON.stringify(item)),id+' provenance changed')
  }
  return files
}
export function sourceIndex(include){
  return checkSources(include,fileHash)
}
function checkSources(include,digest){
  const files=reviewedSources(sources,json(join(repo,'assets.lock.json')))
  if(include)for(const id of include)assert(files[id],'Source missing '+id)
  for(const [name,item] of Object.entries(files)){
    if(include&&!include.includes(name)){delete files[name];continue}
    assert.equal(digest(join(sources,item.file)),item.sha256,'Source changed '+name)
  }
  return files
}

// One catalogue can visit the same large ingredient through a world,
// several families and their kit fingerprints. Share only the digest for
// the duration of that operation. Keep checking the lock, rights, selected
// sources and each finished payload. Never retain a decoded source image.
export function inputChecks(){
  const seen=new Map()
  function digest(file){
    const {dev,ino,size,mtimeNs,ctimeNs}=statSync(file,{bigint:true})
    const hit=seen.get(file)
    if(hit&&hit.dev===dev&&hit.ino===ino&&hit.size===size&&hit.mtimeNs===mtimeNs&&hit.ctimeNs===ctimeNs)return hit.value
    const value=fileHash(file)
    seen.set(file,{dev,ino,size,mtimeNs,ctimeNs,value})
    return value
  }
  return {digest,sources:include=>checkSources(include,digest)}
}
export function verify(dir){
  const report=json(join(dir,'product.json'))
  for(const [name,sha] of Object.entries(report.files))assert.equal(fileHash(join(dir,name)),sha,'Changed product '+name)
  return report
}
export async function publish(folder,fn){
  if(existsSync(folder))return verify(folder)
  const parent=dirname(folder)
  mkdirSync(parent,{recursive:true})
  const scratch=mkdtempSync(join(parent,'.build-'))
  try{
    const report=await fn(scratch)
    save(join(scratch,'product.json'),report)
    const candidate=verify(scratch)
    try{
      renameSync(scratch,folder)
    }catch(error){
      if(!['ENOTEMPTY','EEXIST'].includes(error.code))throw error
      // Parallel builds can share a family. Only accept the first publisher
      // if the stored bytes are intact and both receipts agree.
      const winner=verify(folder)
      assert.deepEqual(winner,candidate,'Competing builds disagree for '+folder)
      return winner
    }
    return report
  }finally{
    if(existsSync(scratch))rmSync(scratch,{recursive:true})
  }
}

