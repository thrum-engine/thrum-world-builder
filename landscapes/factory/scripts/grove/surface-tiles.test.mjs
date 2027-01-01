import test from 'node:test'
import assert from 'node:assert/strict'
import {field,generate} from './surface-tiles.mjs'
test('periodic including negative coordinates',()=>{
 const f=field(13)
 for(const x of [-.375,0,.5,.75])assert.equal(f(x,.25,7,11),f(x+1,-.75,7,11))
})
test('tile order, seed and repeatability',()=>{
 const spec={side:32,seed:81,tiles:['rock','cascade','ripples','bark','alloy','foliage','glass','cloud']}
 const a=generate(spec)
 assert.equal(a.rgba.length,8*4096)
 assert.deepEqual(a,generate(spec))
 assert.deepEqual(a.rgba.subarray(4096,8192),generate({...spec,tiles:['cascade']}).rgba)
 assert.notEqual(a.receipt.sha256,generate({...spec,seed:82}).receipt.sha256)
})
test('bad recipes fail before writing',()=>{
 for(const data of [{side:6},{tiles:[]},{tiles:['toString']},{tiles:['missing']},{side:2048,tiles:['rock','rock','rock']}])
 assert.throws(()=>generate({side:8,tiles:['rock'],...data}))
})
test('cloud particles fade all the way to transparent on every edge',()=>{
  const {rgba}=generate({side:64,tiles:['cloud']})
  const alpha=(x,y)=>rgba[4*(64*y+x)+3]
  for(let i=0;i<64;i++){
    assert.equal(alpha(i,0)+alpha(0,i)+alpha(i,63)+alpha(63,i),0)
  }
  assert.ok(alpha(32,32)>0)
})
