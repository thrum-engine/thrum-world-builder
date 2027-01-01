import test from 'node:test'
import assert from 'node:assert/strict'
import {matchPair, unitBar} from '../web/references/compare.js'

test('landmark pair registration allows rotation and uniform scale without reshaping the source', () => {
  const basis = [{x:30,y:20},{x:70,y:20}]
  const source = [{x:2,y:10},{x:2,y:30}]
  const [a,b,c,d,e,f] = matchPair(basis,source)
  const map = ({x,y}) => ({x:a*x+c*y+e,y:b*x+d*y+f})
  assert.deepEqual(source.map(map),basis)
  assert.deepEqual(map({x:12,y:10}),{x:30,y:0})
  assert.throws(() => matchPair(basis,[source[0],source[0]]),/separated/)
})

test('the physical ruler stays legible from a fingertip to a district', () => {
  for (const pixelsPerMetre of [.02,.6,2,43,850,11300]) {
    const length = unitBar(pixelsPerMetre)*pixelsPerMetre
    assert(length>=40 && length<=104)
  }
})
