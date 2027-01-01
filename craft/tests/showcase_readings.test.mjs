import test from 'node:test'
import assert from 'node:assert/strict'
import {chapters} from '../web/lab/showcase/chapters.js'
import {reading} from '../web/lab/speech/readings.js'

const takes=[{id:'one',voice:'camera'},{id:'one',voice:'a'},{id:'two',voice:'a'}]

test('a line choice and a voice choice give priority to different fields',()=>{
  assert.equal(reading(takes,'one','a',true),takes[1])
  assert.equal(reading(takes,'two','camera'),takes[2])
  assert.equal(reading(takes,'two','camera',true),takes[0])
  assert.equal(reading(takes,'missing','a'),undefined)
  assert.equal(reading(takes,'one','missing',true),undefined)
})

test('the as-filmed voice starts a recorded line if unavailable on the held one',()=>{
  const speech={voice:'a',voices:['camera','a'],names:{camera:'As filmed',a:'First'},
    lineFor:(voice,id)=>reading(takes,id,voice,true)?.id}
  const p={part:()=>speech,reference:{held:{id:'two'}},speak:id=>reading(takes,id,speech.voice)}
  const [camera,first]=chapters(p).find(c=>c.id==='voice').options(p)[0].voices
  assert.equal(camera.go(p),takes[0])
  assert.ok(camera.on(p))
  assert.equal(first.go(p),takes[2])
})
