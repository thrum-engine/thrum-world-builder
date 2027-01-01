import test from 'node:test'
import assert from 'node:assert/strict'
import {Filmed} from '../web/lab/speech/filmed.js'

function film(gaze){
  const about={gaze,numbers:1,samples:2,scale:1,turn:1,rate:24,from:12}
  return new Filmed(about,new Int16Array(8),x=>x,{seconds:2})
}

test('recorded gaze follows irregular timings, including the first and last frame',()=>{
  const line=film([[-.5,2,-4],[.5,4,0],[.75,8,2]])
  for(const [t,expected] of [[-1,[2,-4,1]],[0,[3,-2,1]],[.625,[6,1,1]],[2,[8,2,1]]]){
    const out=[0,0,0]
    line.addGaze(t,1,out)
    assert.deepEqual(out,expected)
  }
})

test('the last line fades as another starts',()=>{
  const out=[0,0,0]
  film([[0,4,0]]).addGaze(.5,.25,out)
  film([[0,0,-8]]).addGaze(-.1,.75,out)
  assert.deepEqual(out,[1,-6,1])
})

test('speech without measured eyes leaves the procedural gaze free',()=>{
  const out=[0,0,0]
  for(const data of [undefined,[]])film(data).addGaze(.5,1,out)
  film([[0,6,9]]).addGaze(.5,0,out)
  assert.deepEqual(out,[0,0,0])
})
