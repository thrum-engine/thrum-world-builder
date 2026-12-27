import test from 'node:test'
import assert from 'node:assert/strict'
import {localContact} from './occlusion.mjs'

test('a sheaf of blades shares one shadow, including when stems coincide',()=>{
  function centre(n,s=1){
    const p={asset:'tuft-3',x:0,z:0,yaw:.3,scale:[s,s,s]}
    const registry={'tuft-3':{foot:Array(n).fill([0,0,0])}}
    const result=localContact({instances:[p],registry,scene:{patch:[-1,-1,1,1]}},65)
    assert.equal(result[0],1)
    return result[32+32*65]
  }
  assert(Math.abs(centre(1)-centre(15))<1e-6)
  assert(centre(10)>.49&&centre(10)<.71)
  assert(centre(4,.13)>.9)
})

