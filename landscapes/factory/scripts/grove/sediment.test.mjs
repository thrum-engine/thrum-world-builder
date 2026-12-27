import test from 'node:test'
import assert from 'node:assert/strict'
import {settleGravel,retention} from './sediment.mjs'

const registry={'rock-0':{levels:[{bounds:[[-1,-.28,-.45],[1,.55,.45]]}]}}
const rock=(id,x,z,s=1,yaw=0)=>({id,x,z,asset:'rock-0',scale:[s,s,s],yaw})
const blade=(id,x,z)=>({...rock(id,x,z),asset:'tuft-3'})
test('fixed outcrops shelter the line of gravel but exclude overlapping shoots and cobbles',()=>{
  const slab=rock('fixed',.08,0)
  const colliding=rock('catch/boulder/2',.52,0,.2)
  const fine=[colliding,blade('shelter',.08,.563),blade('in',.76,0),rock('far',1.25,0,.13)]
  const {rows,stats}=settleGravel(registry,[slab],fine)
  assert.deepEqual(rows.map(p=>p.id),['shelter','far'])
  assert.deepEqual(stats,{loose:2,underRock:1,crowded:0,plantsInside:1,catchRemoved:1})
  slab.yaw=Math.PI/2
  assert.deepEqual(settleGravel(registry,[slab],fine).rows.map(p=>p.id),['in','far'])
})
test('competing gravel sees the neighbouring page independent of traversal order',()=>{
  const rocks=[rock('a',-.13,0,.263),rock('b',.127,0,.273),rock('c',.327,0,.293),
    rock('tie/b',.693,0,.156),rock('tie/a',.722,0,.156),blade('rush',1.07,0)]
  const select=(list,core)=>settleGravel(registry,[],list,core).rows
    .filter(p=>!core||p.x>=core[0]&&p.x<core[2]).map(p=>p.id).sort()
  const ids=select(rocks)
  assert.deepEqual(ids,['c','rush','tie/a'])
  assert.deepEqual(select(rocks.toReversed()),ids)
  assert.deepEqual(select(rocks,[-10,-10,0,10]).concat(select(rocks.toReversed(),[0,-10,10,10])).sort(),ids)
  const stats=settleGravel(registry,[],rocks,[-10,-10,0,10]).stats
  assert.equal(stats.loose,1)
  assert.equal(stats.crowded,1)
})

test('mobile stones and fragile growth respond to the final grade, while anchored placements stay put',()=>{
  const slab=rock('catch/boulder/2',.13,0,.165)
  const fine=[slab,blade('tuft/1/1',.84,0),rock('far',1.25,0,.1)]
  const tree={...blade('held',1.2,0),asset:'fir-1'}
  fine.push(tree)
  const steep=(x,z)=>1.2*x+.4*z
  const mild=(x,z)=>.16*x+.22*z
  const core=[0,-1,1,1]
  assert.deepEqual(retention(fine,mild,core,1).rows,fine)
  assert.deepEqual(retention(fine,steep,core,1),{rows:[tree],stats:{shedStones:1,shedShoots:1,shedCatch:1}})
  const terrain=(x,z)=>.8*Math.sin(x*1.1)+.32*z
  const selected=(list,patch)=>retention(list,terrain,patch,57).rows.map(p=>p.id).sort()
  assert.deepEqual(selected([...fine].reverse(),[1,-1,2,1]),selected(fine,core))
})
