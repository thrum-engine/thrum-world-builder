import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import { Lens } from '../web/lab/lens.js'

// Record the actual scene draws, excluding passes over the full-screen quad.
function sample(frames, times, gather) {
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(35, 1, .01, 10)
  camera.setViewOffset(640, 480, 35, 47, 300, 360)
  const base = camera.projectionMatrix.clone(), draws = []
  let set, target = null
  const renderer = {
    autoClear: true, shadowMap: {autoUpdate: true},
    getPixelRatio: () => 1,
    getDrawingBufferSize: v => v.set(300, 360),
    getRenderTarget: () => target,
    setRenderTarget: t => { target = t },
    render(s, c) {
      if (s === scene) draws.push({set, offset: c.projectionMatrix.elements.slice(8, 10)})
    }
  }
  const lens = new Lens({T, renderer, camera})
  lens.turns.push(i => { set = i })
  lens.times = times
  lens.gather = gather
  try {
    for (let i = 0; i < frames; ++i) {
      set = undefined
      lens.render(scene)
      assert.ok(camera.projectionMatrix.equals(base))
      assert.equal(target, null)
      assert.ok(renderer.shadowMap.autoUpdate)
    }
  } finally { lens.dispose() }
  return draws
}

test('live smoothing samples the pixel grid without replacing fine strands between frames', () => {
  const draws = sample(18, 1, true)
  assert.deepEqual(draws.map(d => d.set), Array(18).fill(0))
  assert.equal(new Set(draws.map(d => d.offset.join(','))).size, 8)
})

test('multiple strand sets are combined within a still exposure only', () => {
  assert.deepEqual(sample(2, 4, true).map(d => d.set), [1, 2, 3, 0, 1, 2, 3, 0])
  assert.deepEqual(sample(2, 1, false).map(d => d.set), [0, 0])
})
