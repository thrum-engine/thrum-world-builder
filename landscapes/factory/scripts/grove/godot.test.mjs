import test from 'node:test'
import assert from 'node:assert/strict'
import {meshPayload} from './godot.mjs'

test('treeless Godot habitats require no bark or root sockets',()=>{
  const pack=canopy=>meshPayload({scene:{canopy},models:{}})
  const plain=pack(null)
  assert.equal(plain.bytes.length,0)
  assert.deepEqual(plain.sockets,[])
  assert.deepEqual(plain.materials,{})
  const forest=pack('fir')
  assert.equal(forest.sockets.length,4)
  assert(forest.sockets.every(s=>s.levels.length===2&&s.levels.every(name=>forest.models[name].length)))
  assert.equal(forest.materials.bark.base,'bark.jpg')
})
