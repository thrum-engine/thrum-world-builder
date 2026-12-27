// Replaying a full prefix preserves the exposure, mist, LOD, TAA and
// streaming history that jumping directly to a selected camera can lose.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {json,fileHash} from './files.mjs'
export function retainWalk(scene,receipt,flags={}){
  assert.equal(receipt.mode,'film','Use a fixed-step Metal film to inspect motion again')
  assert(scene.fps===30&&scene.interval===1&&scene.shots.length===receipt.summary.frames,'Expected the original frame sequence')
  assert(!flags.views&&!flags.benchmark,'A motion replay uses the recorded route')
  assert(!flags.walk||scene.capture?.walk,'Replay the original speed')
  const count=flags.duration===undefined?scene.shots.length:flags.duration*scene.fps
  assert(Number.isInteger(count)&&count>0&&count<=scene.shots.length,'Choose a duration inside the retained film')
  scene.shots=scene.shots.slice(0,count)
  assert(scene.shots.some(s=>s.follow),'Include part of the walk')
  scene.review={frames:count}
}
export function cameraAgreement(before,after){
  assert(after.length&&after.length<=before.length)
  let maxEyeM=0,maxTargetM=0,maxClockUs=0,firstChanged=null
  for(const [i,q] of after.entries()){
    const p=before[i]
    const d=k=>Math.hypot(...[0,1,2].map(j=>q[k][j]-p[k][j]))
    const eye=d('eye'),at=d('at'),clock=Math.abs(q.simulationUs-p.simulationUs)
    assert([eye,at,clock].every(Number.isFinite),'Missing camera record')
    if(firstChanged===null&&(eye>.0001||at>.0001||clock>1||q.fov!==p.fov))firstChanged=i
    maxEyeM=Math.max(maxEyeM,eye)
    maxTargetM=Math.max(maxTargetM,at)
    maxClockUs=Math.max(maxClockUs,clock)
  }
  return {frames:after.length,firstChanged,maxEyeM,maxTargetM,maxClockUs,matched:firstChanged===null}
}
export function checkWalk(dir,after){
  const record=join(dir,'thrum.json'),receipt=json(join(dir,'receipt.json'))
  assert.equal(receipt.hash,fileHash(record),'Retained camera history changed')
  return cameraAgreement(json(record).shots,after.shots)
}
