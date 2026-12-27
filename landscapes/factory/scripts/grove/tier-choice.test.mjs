import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {tierChoice,switchHeight,chooseTier} from './tier-choice.mjs'
import {sorrel,sorrelTrials} from './sorrel.mjs'

test('the last reduction must preserve projected area and save both triangles and bytes',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-tier-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const policy={heightPx:24,minMean:.722,minView:.644,minArea:.79,maxArea:1.19,minSaving:.16}
  for(let i=0;i<4;i++){
    const source=sorrel(i,2),trial=sorrel(i,3)
    const result=await tierChoice(dir,source,trial,policy)
    assert(result.chosen)
    assert(result.stats.saving>=policy.minSaving)
    assert.deepEqual(trial.tags.specimens,source.tags.specimens)
    assert.deepEqual((await tierChoice(dir,source,source,policy)).reasons,['insufficient saving'])
    // Too flat looks fine in the overhead mask. A hiker or a low camera
    // sees the area vanish. Keep the more expensive model in that case.
    const m=trial.surfaces.sorrel
    for(let k=1;k<m.p.length;k+=3)m.p[k]*=.48
    const cheap=await tierChoice(dir,source,trial,policy)
    assert(!cheap.chosen&&cheap.reasons.includes('projected area'))
  }
})

test('screen height at a tier boundary ignores the buried foot and tracks the lens',()=>{
  const plant=(h,y=-1)=>({parts:()=>[{p:[0,y,0,0,h,1]}]})
  assert.equal(switchHeight(plant(.16),8),13)
  assert.equal(switchHeight(plant(.32),16),13)
  assert.equal(switchHeight(plant(.26,.1),8),13)
  assert.equal(switchHeight(plant(.001),8),4)
  assert.equal(switchHeight(plant(26),.8),512)
  assert.throws(()=>switchHeight(plant(-1),8))
  assert.throws(()=>switchHeight(plant(1),0))
})

test('a cheaper tuft of sorrel stays close to the unmerged outline at inspection and switch scales',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-screen-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const policy={heightPx:24,minMean:.722,minView:.644,minArea:.79,maxArea:1.19,minSaving:.16}
  let improvements=0
  for(let id=0;id<4;id++){
    const source=sorrel(id,2),original=sorrel(id,3)
    const {choice,trial}=await chooseTier(dir,source,original,sorrelTrials(source),policy,7.45,new Map())
    assert(choice.chosen)
    assert.equal(choice.switch.heightPx,switchHeight(source,7.45))
    assert.deepEqual(trial.tags.specimens,original.tags.specimens)
    if(!choice.prior)continue
    for(const k of ['stats','switch']){
      assert(choice[k].mean>=choice.prior[k].mean-.015)
      assert(choice[k].min>=choice.prior[k].min-.03)
    }
    assert(choice.alternative.triangles<choice.prior.alternative.triangles)
    improvements++
  }
  assert(improvements>0)
})
