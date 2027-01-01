import test from 'node:test'
import assert from 'node:assert/strict'
import {Red} from '../web/lab/mouth/red.js'

test('only the master-registered pigment follows the calibrated edge directly',()=>{
  const uniforms={mouthRegistered:{value:0},mouthStrong:{value:{set(){}}}}
  const about={}
  const host={lips:{data:{about}},uniforms,exposed(){}}
  const run=portrait=>{ Red.prototype.lines.call(host,null,{},portrait);return uniforms.mouthRegistered.value }
  const fitted={red:[[1],[1]],shape:{}}
  assert.equal(run(fitted),0)
  about.registration={master:'original-pair'}
  assert.equal(run(fitted),1)
  assert.equal(run({shape:{}}),0)
  assert.equal(run(undefined),0)
})
