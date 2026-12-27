import test from 'node:test'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {period,texturePeriod} from './texture-period.mjs'

const field=n=>{
  let seed=192
  return Uint8Array.from({length:n*n},()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed>>>24})
}

test('repeating material has a strong interior match even with nonmatching edges',async()=>{
  const n=64,pixels=field(n)
  assert(period(pixels).peak<.2)
  for(let y=0;y<32;y++)for(let x=0;x<32;x++)pixels[n*(y+32)+x]=pixels[n*y+x+32]
  assert.deepEqual(period(pixels),{peak:1,shift:[-.5,.5],overlap:.25})
  const image=await sharp(pixels,{raw:{width:n,height:n,channels:1}}).png().toBuffer()
  const match=await texturePeriod(image)
  assert(match.peak>.94)
  assert.deepEqual(match.shift,[-.5,.5])
})
test('flat colours and tiny overlaps do not nominate repeats',()=>{
  assert.deepEqual(period(new Float32Array(4096).fill(.71)),{peak:0,shift:null,overlap:0})
  const pixels=field(64)
  for(let y=0;y<8;y++)for(let x=0;x<8;x++)pixels[(y+56)*64+x]=pixels[y*64+x]
  assert(period(pixels).peak<.2)
  assert.throws(()=>period(pixels,128))
})

