import test from 'node:test'
import assert from 'node:assert/strict'
import {mouthViews} from '../web/lab/mouth/reference.js'

test('local comparisons only read the fitted crop and retain the original camera',async t=>{
  const picture='c'.repeat(64)+'.png'
  const fetch=t.mock.method(globalThis,'fetch',async()=>Response.json([{picture,corner:[14,21]}]))
  const [v]=await mouthViews('actor-v2')
  assert.equal(fetch.mock.calls[0].arguments[0],'/.local-reference/actor-v2/mouth/views.json')
  assert.equal(v.picture,'/.local-reference/actor-v2/mouth/'+picture)
  assert.deepEqual(v.sourceCorner,[0,0])
  assert.deepEqual(v.corner,[14,21])
  const [old]=await mouthViews('actor-v2','/custom/')
  assert.equal(fetch.mock.calls[1].arguments[0],'/custom/workspace/studies/mouth/real/actor-v2/views.json')
  assert.equal(old.picture,'/custom/'+picture)
  assert.deepEqual(old.sourceCorner,old.corner)
})

test('a missing index explains how to build it and a local index cannot reach other pictures',async t=>{
  const fetch=t.mock.method(globalThis,'fetch',async()=>new Response('<html></html>'))
  await assert.rejects(mouthViews('test'),/mouth_fit/)
  fetch.mock.mockImplementation(async()=>Response.json([{picture:'../other.png'}]))
  await assert.rejects(mouthViews('test'),/filename/)
  await assert.rejects(mouthViews('a/b'),/actor/)
})
