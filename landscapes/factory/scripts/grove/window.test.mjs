import test from 'node:test'
import assert from 'node:assert/strict'
import {windowStats} from './window.mjs'

test('window timing excludes the unloaded world, counts matching presentations and records true render extent',()=>{
  const move={grounded:true,travelM:3.75}
  const frames=[0,5e6,5020000,5040000,5120000].map((presentUs,i)=>({
    playing:i>0,submission:i+22,presentUs,move,output:[1280,720],cover:{missing:i===3?1:0}}))
  const samples=frames.map(({presentUs,submission},i)=>({
    submission,observationUs:presentUs-2000,presented:true,timed:i<=1,render:[960,540],renderUs:2134
  })).reverse()
  const run={frames,samples,pictures:[],record:false}
  const r=windowStats(run,5)
  assert.equal(r.warmup,1)
  assert.equal(r.intervals.p95,80)
  assert.equal(r.fps,25)
  assert.equal(r.timed,1)
  assert.equal(r.render['960×540'],4)
  assert.equal(r.misses,1)
  assert.equal(r.observation.p95,80)
  assert.throws(()=>windowStats(run,4))
  assert.throws(()=>windowStats({...run,error:'No route'},5))
})

import {windowSamples} from './stream-audit.mjs'
test('a surface walk ends at its destination and rejects late, missing and out-of-order observations',()=>{
  const eye=[.02,1.63,9.78]
  const frames=[0,1,1,2,2,2,2].map((x,i)=>({playing:true,submission:i,eye,
    presentUs:10000*i,move:{travelM:x,leg:x+1,knots:4,grounded:true},cover:{eye,sequence:i+1}}))
  const run={frames,samples:frames.map(f=>({...f,presented:true})).reverse()}
  assert.deepEqual(windowSamples(run).map(r=>r.ms),[null,10,10,10])
  const fail=(f,reason)=>{const copy=structuredClone(run);f(copy);assert.throws(()=>windowSamples(copy),reason)}
  fail(o=>o.frames[1].eye=[1,1,1],/differ/)
  fail(o=>o.frames[1].cover.sequence=2+1,/Stale/)
  fail(o=>o.samples.pop(),/Unmatched/)
  fail(o=>o.frames.splice(1,1),/Skipped/)
  frames.at(-1).move.blocked=1
  assert.equal(windowSamples(run).length,7)
})

