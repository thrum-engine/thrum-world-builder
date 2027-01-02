import {gaugeFor} from '../web/lab/speech/measure.js'
import test from 'node:test'
import assert from 'node:assert/strict'
import {entry,selectAnimation,animationRoot,films,checkAnimation} from '../web/lab/animation.js'

const actor={id:'a-v3',studio:'1'.repeat(64),body:'2'.repeat(64),speech:true,recordings:{Wave:'3'.repeat(64)}}
const studio={sha256:actor.studio}
const catalogue=()=>({version:1,release:'4'.repeat(64),members:[structuredClone(actor),{...actor,id:'b-v5'}]})
const request=reply=>async url=>url.endsWith('index.json')?reply:Response.json(studio)

test('public pages never look for local builds or films',async()=>{
  for(const host of ['example.com','127.0.0.1.example.org','::','']){
    assert.equal(await selectAnimation(actor.id,host,()=>assert.fail('requested private data')),null)
  }
  assert.equal(animationRoot(actor.id),'')
})

test('an absent local catalogue or unlisted actor keeps the ordinary actor',async()=>{
  for(const res of [new Response(null,{status:404}),new Response('<html>',{headers:{'content-type':'text/html'}}),
    Response.json({...catalogue(),members:[]})]){
    assert.equal(await selectAnimation('unknown','localhost',request(res)),null)
  }
  assert.equal(animationRoot('unknown'),'')
  assert.equal(films('unknown'),'/.local-reference/')
})

test('a stale actor, ambiguous binding or malformed index never falls back to demo clips',async()=>{
  const doc=catalogue()
  assert.throws(()=>entry(doc,actor.id,{sha256:actor.body}),/changed/)
  assert.throws(()=>entry({...doc,members:[actor,actor]},actor.id,studio),/binding/)
  assert.throws(()=>entry({...doc,release:'../private'},actor.id,studio),/catalogue/)
  for(const recordings of [[],{},null,{Wave:''},{'':actor.body}]){
    assert.throws(()=>entry({...doc,members:[{...actor,recordings}]},actor.id,studio),/binding/)
  }
  await assert.rejects(selectAnimation('x','localhost',request(new Response(null,{status:500}))),/catalogue/)
  await assert.rejects(selectAnimation('x','localhost',request(Response.json({}))),/catalogue/)
})

test('one open viewer keeps one release for the model, delayed movement and speech',async()=>{
  const doc=catalogue()
  const a=await selectAnimation(actor.id,'127.0.0.1',request(Response.json(doc)))
  assert.deepEqual(a.partners,['b-v5'])
  assert.equal(a.root,'/.local-reference/showcase/'+doc.release)
  assert.equal(animationRoot(actor.id),a.root)
  const requests=[]
  await assert.rejects(gaugeFor({id:actor.id},{},url=>{
    requests.push(url)
    return new Response(null,{status:404})
  }),/Missing lip triangles/)
  assert.deepEqual(requests,[a.root+'/lab/speech/lips.json'])
  assert.equal(films(actor.id),a.root+'/films/')
  assert.equal(animationRoot('b-v5'),'')
  assert.equal(await selectAnimation(actor.id,'127.0.0.1',()=>assert.fail('switched versions')),a)
  assert.throws(()=>{a.recordings.Wave=''},TypeError)
})

test('a same-named embedded clip or another recorded take cannot satisfy a filmed action',()=>{
  const selected=entry(catalogue(),actor.id,studio)
  const clips=new Map(),stage={id:actor.id,about:{sha256:actor.body},others:{
    motion:{clips},eyes:{},softbody:{},clothing:{},expressions:{},mouth:{},speech:{lines:['hi']}}}
  for(const row of [{},{body:actor.body},{body:actor.body,source:{track_sha256:actor.studio}},
    {body:actor.studio,source:{track_sha256:actor.recordings.Wave}}]){
    clips.set('Wave',{row})
    assert.throws(()=>checkAnimation(selected,stage),/motion Wave/)
  }
  clips.set('Wave',{row:{body:actor.body,source:{track_sha256:actor.recordings.Wave}}})
  checkAnimation(selected,stage)
  for(const key of ['eyes','softbody','clothing','expressions','mouth','speech']){
    assert.throws(()=>checkAnimation(selected,{...stage,others:{...stage.others,[key]:null}}),/completely/)
  }
  checkAnimation(null,{})
})
