// A proof run and a game mount can start before either has a finished
// projection. Both may publish. Their payload and engine head must agree,
// although one cooker may reuse more cached products than the other.
import {join,dirname} from 'node:path'
import {existsSync,mkdirSync,mkdtempSync,renameSync,rmSync} from 'node:fs'
import assert from 'node:assert/strict'
import {json,fileHash,save} from './files.mjs'

const receipt=final=>final?'final-publication.json':'publication.json'
export function inspectProjection(dir,final,head){
  const report=json(join(dir,'projection.json'))
  assert.equal(!!report.publication.final,!!final,'Unexpected cook profile')
  for(const [file,hash] of Object.entries(report.receipts))
    assert.equal(fileHash(join(dir,file)),hash,'Changed projection '+file)
  assert.deepEqual(json(join(dir,receipt(final))),report.publication,'Changed publication record')
  assert.equal(head(join(dir,final?'final-store':'store')),report.publication.head,'Thrum store publication changed')
  return report
}
export function equivalent(a,b){
  function content(report){
    const {publication,receipts,...data}=report
    const {cache,runs,...product}=publication
    const {[receipt(product.final)]:counts,...files}=receipts
    return {...data,product,files}
  }
  assert.deepEqual(content(a),content(b),'Competing Thrum projections disagree')
}

export async function publishProjection(destination,final,head,make){
  const selected=(report,cached)=>({...report,dir:destination,cached})
  if(existsSync(destination))return selected(inspectProjection(destination,final,head),true)
  const parent=dirname(destination)
  mkdirSync(parent,{recursive:true})
  const scratch=mkdtempSync(join(parent,'.scene-'))
  try{
    const report=await make(scratch)
    save(join(scratch,'projection.json'),report)
    try{
      renameSync(scratch,destination)
      return selected(report,false)
    }catch(error){
      if(!['ENOTEMPTY','EEXIST'].includes(error.code))throw error
      const winner=inspectProjection(destination,final,head)
      // Compare serialized metadata, including omissions and signed zeros.
      equivalent(json(join(scratch,'projection.json')),winner)
      return selected(winner,true)
    }
  }finally{
    if(existsSync(scratch))rmSync(scratch,{recursive:true,force:true})
  }
}

