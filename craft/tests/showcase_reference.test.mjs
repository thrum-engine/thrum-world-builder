import test from 'node:test'
import assert from 'node:assert/strict'
import {chapters} from '../web/lab/showcase/chapters.js'
import {filmTime,validTrack} from '../web/lab/showcase/reference.js'

const clock=[[-.45,0],[0,.46],[.75,1.3],[1.75,2.1]]
const row={clock,voice:'recording',file:'line-one.mp4'}

test('the film follows the fitted audio, including lead-in, drift and both ends',()=>{
  assert.equal(filmTime(clock,-.6),0)
  assert.equal(filmTime(clock,.75),1.3)
  assert.ok(Math.abs(filmTime(clock,1.25)-1.7)<1e-12)
  assert.equal(filmTime(clock,2.5),2.1)
})

test('local film selection requires a named take and strictly increasing clocks',()=>{
  assert.ok(validTrack(row))
  for(const bad of [null,{}, {voice:''},{file:'../clip.mp4'},{file:'film.mov'},
    {clock:[[0,0]]},{clock:[[0,0],[0,1]]},{clock:[[0,1],[1,.5]]},
    {clock:[[0,-.1],[.5,.4]]},{clock:[[0,0],[1,NaN]]}]){
    assert.ok(!validTrack(bad&&Object.keys(bad).length?{...row,...bad}:bad))
  }
})

test('film controls are local, preserve the line, and release a held pose on exit',()=>{
  const calls=[]
  const speech={now:{}}
  const page={stage:{},quiet:()=>calls.push('quiet'),part:k=>k==='speech'?speech:null,
    speak:name=>calls.push(name),shoot:name=>calls.push(name)}
  const voice=chapters(page).find(c=>c.id==='voice')
  const choose=id=>voice.options(page).find(o=>o.id===id)
  assert.equal(choose('reference'),undefined)
  page.reference={available:true,enabled:false,set(on){this.enabled=on}}
  choose('reference').go(page)
  assert.ok(choose('reference').on(page))
  choose('voice mouth').go(page)
  assert.deepEqual(calls,['back','mouth'])
  speech.now.line='brother'
  choose('reference').go(page)
  choose('reference').go(page)
  page.reference.held={id:'help'}
  assert.equal(choose('brother').on(page),false)
  assert.equal(choose('help').on(page),true)
  voice.close(page)
  assert.equal(page.reference.enabled,false)
  assert.deepEqual(calls,['back','mouth','quiet'])
})
