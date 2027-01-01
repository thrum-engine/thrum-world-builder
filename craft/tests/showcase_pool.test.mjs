import test from 'node:test'
import assert from 'node:assert/strict'
import {availablePool,switchActor} from '../web/lab/showcase/pool.js'

const a={id:'a-v1',label:'One',body:'abc',speech:true}
const b={id:'b-v2',label:'Two',body:'def',speech:false}
const c={id:'c-v1',label:'Three',body:'ghi',speech:true}
const pool={members:[a,b,c]},here='http://localhost:5217/showcase.html?c=a-v1&keep=1&tier=phone'

test('the comparison menu requires a current, independently verified active body',()=>{
  const ready=(doc,body)=>availablePool(doc,[a,b],a.id,body)
  assert.deepEqual(ready(pool,'abc'),[a,b])
  for(const doc of [null,{}, {members:[b,c]}, {members:[a,a,b]}, {members:[a,{...b,body:'abc'}]},
    {members:[a,{...b,label:'   '}]}, {members:[a,{...b,id:'../id'}]}, {members:[a,{...b,speech:2}]}]){
    assert.deepEqual(ready(doc,'abc'),[])
  }
  assert.deepEqual(ready(pool,'older'),[])
  assert.deepEqual(availablePool(pool,[a],a.id,'abc'),[])
})

test('the next actor gets the same movement, film comparison, quality and clothes',()=>{
  const next=switchActor(here+'&open=move&choice=reference',b,{clip:'Turn',watching:true,clothes:'sport'})
  assert.equal(next.origin,'http://localhost:5217')
  assert.deepEqual(Object.fromEntries(next.searchParams),
    {c:b.id,keep:'1',tier:'phone',open:'move',choice:'Turn',compare:'1',wear:'sport'})
  assert.equal(switchActor(next,b,{clip:'Jump',watching:false}).searchParams.has('compare'),false)
})

test('never request recordings from a different speaker',()=>{
  const start=here+'&open=voice&choice=other-voice&compare=1'
  const no=switchActor(start,b,{}),yes=switchActor(start,c,{})
  assert.equal(no.searchParams.get('open'),'close')
  assert.equal(no.searchParams.get('choice'),'face')
  assert.equal(yes.searchParams.get('open'),'voice')
  assert.ok(!yes.searchParams.has('choice')&&!yes.searchParams.has('compare'))
  assert.equal(switchActor(here+'&open=study&choice=Joy',b,{}).searchParams.get('choice'),'Joy')
})
