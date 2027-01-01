// All render studies run the receiving game through the same public SDK.
// Verify that the retained frames belong to this exact delivered program.
import assert from 'node:assert/strict'
import {join,relative} from 'node:path'
import {fileHash,json} from '../files.mjs'
import {local} from '../project.mjs'
import {sdk} from '../sdk.mjs'
import {previous} from '../sdk/managed.mjs'
import {visit} from '../sdk/visit.mjs'

export async function publishStudy(game,{render=false}={}){
  if(render){
    const {bootstrap}=await import('../sdk/bootstrap.mjs')
    await bootstrap(game,{dryRun:false})
  }
  const result=await sdk(game)
  assert(result.checks.length&&result.checks.every(c=>c.ok),'Missing world checks')
  return previous(game)
}

export function checkCapture(receipt,content,dir){
  const {name,delivery,frames,plan,target}=receipt
  assert(['offscreen','chrome-webgpu'].includes(target),'Unexpected study target')
  assert(content.report.worlds.some(w=>w.id===name),'Unknown study world '+name)
  assert.equal(delivery.adapter,content.files['src/rules/world.rs'],'Different SDK game')
  assert.equal(delivery.key,content.report.key,'Different SDK recipe')
  assert(frames.length>0)
  assert.deepEqual(frames.map(f=>f.id),plan.frames.map(f=>f.id))
  for(const frame of frames){
    assert.equal(frame.file,frame.id+'.png')
    assert.equal(fileHash(local(dir,frame.file)),frame.sha256,'Changed frame '+frame.file)
    if(target==='offscreen')assert.deepEqual([frame.width,frame.height],plan.size)
  }
}

export async function captureStudy(game,content,id,target,out){
  const {dir,sheet}=await visit(game,id,{target,out})
  const file=join(dir,'report.json')
  const receipt=json(file)
  assert.equal(receipt.name,id)
  assert.equal(receipt.target,target)
  checkCapture(receipt,content,dir)
  return {scene:receipt.plan.scene,target,dir,sheet,file,frames:receipt.frames}
}

export async function reviewStudy(game,content,id,target,proof){
  const shot=await captureStudy(game,content,id,target,proof)
  return {scene:shot.scene,target,receipt:relative(proof,shot.file),sheet:relative(proof,shot.sheet),
    images:shot.frames.map(({id,file,sha256})=>({id,file:relative(proof,join(shot.dir,file)),sha256}))}
}
