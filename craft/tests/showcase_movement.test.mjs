import test from 'node:test'
import assert from 'node:assert/strict'
import {motionBook,motionFrame,matchedView} from '../web/lab/showcase/sequence.js'
import {chapters} from '../web/lab/showcase/chapters.js'
import {Play} from '../web/lab/play.js'

const track='1234567890abcdef'.repeat(4),body='abcdef1234567890'.repeat(4)
const stride={name:'Stride',file:'Stride.abcde123.bin',body,samples:6,fps:3,loop:true,source:{track_sha256:track}}
const library=new Map([['Stride',{row:stride}]])
const take={
  track,body,clip:stride.file,file:track.slice(0,16)+'.mp4',size:[1536,704],
  views:[{yaw:90,bearing:1.55,panel:[512,0,512,704]},{yaw:-120,bearing:-2.1,panel:[1024,0,512,704]}],
  ticks:[0,1,1,3,4,5],fps:2,hz:3,path:[1,1.5,2,2.5,3,3.5,4],loop:true
}
const read=(change={})=>motionBook({Stride:{...take,...change}},library).get('Stride')

test('a take without a verified front camera can still follow the turn',()=>{
  const row=read()
  assert.equal(row.clock.length,6)
  assert.equal(row.clock[3][1],1.5)
  assert.equal(matchedView(row,1.55,0).yaw,90)
  assert.equal(matchedView(row,Math.PI-2.1,Math.PI).yaw,-120)
})

test('the first observation wins duplicate exposures and a missing tick picks the nearest film frame',()=>{
  const row=read()
  assert.equal(motionFrame(row,0).index,1)
  assert.equal(motionFrame(row,.5).index,1)
  assert.equal(motionFrame(row,.8).index,3)
  assert.equal(motionFrame(row,1.95).index,4)
  assert.equal(motionFrame(row,2).index,4)
  assert.equal(motionFrame(row,.5).rate,.75)
  assert.equal(motionFrame(row,.5).target,.5)
  assert.equal(motionFrame(row,.8,-1).rate,-.75)
})

test('a non-looping prop hold stays at the same exposure',()=>{
  const clips=new Map([['Stride',{row:{...stride,loop:false}}]])
  const row=motionBook({Stride:{...take,path:[0,.4,1.8,5,5,5],loop:false}},clips).get('Stride')
  assert.equal(motionFrame(row,1.35).index,5)
  assert.equal(motionFrame(row,1.35).rate,0)
})

test('never pair a stale, unbound, corrupt, or mismatched film with a clip',()=>{
  for(const patch of [{clip:'Other.bin'},{file:'../lost.mp4'},{track:'a'.repeat(64)},{body:'b'.repeat(64)},
    {views:[]},{views:[take.views[0],take.views[0]]},{views:[take.views[0],{...take.views[1],bearing:null}]},
    {path:[0,1]},{path:[0,1,2,3,2,4,5]},{path:[0,1,2,3,4,5,6]},{hz:24},{fps:0},{loop:false},
    {ticks:[0,2,1,3,4,5]},{ticks:[0,1,1,3,5,6]},{size:null}])assert.equal(read(patch),undefined,JSON.stringify(patch))
  assert.equal(motionBook({Unknown:take},library).size,0)
})

test('movement lists the comparison only when matching films exist',()=>{
  const page={stage:{clips:['Walk','Stride','Idle']},part:()=>null}
  const move=chapters(page).find(x=>x.id==='move')
  assert.ok(!move.options(page).some(x=>x.id==='reference'))
  const calls=[]
  page.reference={motionAvailable:true,watch:on=>calls.push(on)}
  page.move=key=>calls.push(key)
  move.options(page).find(x=>x.id==='reference').go(page)
  assert.equal(calls[0],true)
  move.close(page)
  assert.deepEqual(calls.slice(-2),[false,'Idle'])
})

test('inspecting a motion frame holds the simulation and preserves view changes',()=>{
  let turn=0,posed=0,after=0
  const p={clock:32,stage:{after(dt){assert.equal(dt,0);after++}},held:new Set(),
    rig:{step(dt){turn+=dt}},inspect:()=>true,posed(){posed++}}
  Play.prototype.move.call(p,.1)
  assert.deepEqual([p.clock,turn,posed,after],[32,.1,1,1])
})
