import test from 'node:test'
import assert from 'node:assert/strict'
import {chapters} from '../web/lab/showcase/chapters.js'
import {performances,filmTime} from '../web/lab/showcase/reference.js'

test('alternate voices have the same film with independent validated clocks',()=>{
  const direct={voice:'first',file:'line.mp4',clock:[[0,0],[1,1]]}
  const other={voice:'other',clock:[[0,0],[2,1]]}
  const entries=performances({line:{...direct,alternates:[other,{...other,clock:[]},null,{voice:'bad',clock:[[1,0],[0,2]]}]}})
  const takes=entries.get('line')
  assert.equal(takes.size,2)
  assert.equal(takes.get('other').file,takes.get('first').file)
  assert.equal(filmTime(takes.get('other').clock,1),.5)
  assert.equal(filmTime(takes.get('first').clock,1),1)
  assert.equal(performances({line:direct}).get('line').size,1)
})

test('changing the voice preserves the held line and selecting a voice never writes the cast',()=>{
  const speech={voice:'a',voices:['a','b'],names:{a:'First',b:'Second'},now:{line:'early'}}
  const played=[],p={part:()=>speech,reference:{held:{id:'later'}},speak:id=>played.push(id)}
  const options=chapters(p).find(c=>c.id==='voice').options
  const choices=options(p)[0].voices
  assert.ok(choices[0].on(p))
  choices[1].go(p)
  assert.deepEqual(played,['later'])
  assert.ok(choices[1].on(p))
  assert.deepEqual(speech.voices,['a','b'])
  speech.voices.pop()
  assert.equal(options(p)[0].voices,undefined)
})
