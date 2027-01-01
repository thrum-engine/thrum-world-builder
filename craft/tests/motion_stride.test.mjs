import test from 'node:test'
import assert from 'node:assert/strict'
import {strideAt,exitAt} from '../web/lab/motion/stride.js'

const walk={row:{landings:[.3,1.3,2.7]},long:4}
const names=['Stop','StopStride2','StopStride3']
const clips=new Map(names.map(name=>[name,{row:{name}}]))
clips.get('Stop').row.strides=names

test('handoff selects the matching source stride, including at the timeline boundary',()=>{
  const next={name:'Stop',phase:.5}
  for(const [t,i,span] of [[.805,0,1],[2.005,1,1.4],[3.505,2,1.6]]){
    const picked=exitAt(walk,t,next,clips)
    assert.equal(picked.chosen.row.name,names[i])
    assert.ok(Math.abs(picked.span-span)<1e-10)
    assert.ok(Math.abs(picked.seconds-.005)<1e-10)
  }
  assert.equal(strideAt(walk,.1).i,2)
  assert.equal(strideAt(walk,.3).i,0)
  assert.ok(Math.abs(strideAt(walk,4).phase-strideAt(walk,0).phase)<1e-10)
})

test('prior recordings keep the single transition and correct time',()=>{
  const only=new Map([['Stop',{row:{name:'Stop'}}]])
  assert.equal(exitAt(walk,2.1,{name:'Stop',phase:.5},only).chosen,only.get('Stop'))
  assert.deepEqual(strideAt({row:{},long:1.75},.875),{i:0,phase:.5,span:1.75})
})
