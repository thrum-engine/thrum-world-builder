import test from 'node:test'
import assert from 'node:assert/strict'
import {recording} from '../web/lab/speech/recordings.js'
import {available} from '../web/lab/showcase/cast.js'
import {Other} from '../web/lab/presence/other.js'

const name='reader-one',v1=name+'-v1',v2=name+'-v2'
const path=k=>'/lab/speech/'+k+'/speech.json'
const page=(id,which=name)=>({character:which,takes:[{id:'one'}],
  ...(id?{binding:{actor:id,rest_sha256:'a'.repeat(64)}}:{})})
const mock=files=>async url=>files[url] instanceof Response?files[url]:
  url in files?Response.json(files[url]):new Response('',{status:404})

test('two versions can use the same recordings with different face fits',async()=>{
  const read=mock({[path(v1)]:page(v1),[path(v2)]:page(v2),[path(name)]:page()})
  for(const id of [v1,v2]){
    const {folder,script}=await recording(id,read)
    assert.equal(folder,id)
    assert.equal(script.binding.actor,id)
    assert.deepEqual(await available(id,['speech'],mock({[path(id)]:page(id)})),['speech'])
  }
})
test('a traditional unversioned voice is still available, including behind a static web fallback',async()=>{
  const read=mock({[path(v1)]:new Response('<html>',{headers:{'Content-Type':'text/html'}}),[path(name)]:page()})
  assert.equal((await recording(v1,read)).folder,name)
  assert.equal(await recording(v2,mock({})),null)
})
test('a mismatched fit, invalid file or failed server cannot silently play a different face',async()=>{
  for(const bad of [page(v2),page(),page(v1,'unknown'),new Response('error',{status:500}),new Response('{')]){
    await assert.rejects(recording(v1,mock({[path(v1)]:bad,[path(name)]:page()})))
  }
  await assert.rejects(recording(v1,async()=>{throw new Error('dropped')}))
})
test('a conversation can find a versioned partner while preserving the name in the script',async t=>{
  const second='visitor-two',actor=second+'-v5'
  const read=mock({[path(v1)]:page(v1),[path(actor)]:page(actor,second),
    '/actors/index.json':[{id:v1},{id:actor}],'/lab/speech/conversations.json':[]})
  t.mock.method(globalThis,'fetch',read)
  const chat=new Other({id:v1},name)
  await chat.find()
  assert.equal(chat.name,second)
  assert.equal(chat.folder,actor)
  assert.deepEqual(chat.script,[[name,'one'],[second,'one']])
})
test('a failed attempt to find our lines can be retried after a build finishes',async t=>{
  const second='visitor-two',actor=second+'-v5'
  const files={[path(actor)]:page(actor,second),'/actors/index.json':[{id:v1},{id:actor}],'/lab/speech/conversations.json':[]}
  t.mock.method(globalThis,'fetch',mock(files))
  const chat=new Other({id:v1},name)
  await assert.rejects(chat.find(),/no voice/)
  assert.equal(chat.book,null)
  files[path(v1)]=page(v1)
  await chat.find()
  assert.deepEqual(chat.script,[[name,'one'],[second,'one']])
})
test('attaching the live speech module asks for the rig before the family',async t=>{
  const {attach}=await import('../web/lab/speech.js')
  const seen=[]
  t.mock.method(globalThis,'fetch',async url=>{
    if(url.startsWith('/lab/speech/'))seen.push(url)
    return new Response('',{status:404})
  })
  // Neither face nor sound is installed. Exercise the real asynchronous entry.
  await assert.rejects(attach({id:v2}))
  assert.deepEqual(seen,[path(v2),path(name)])
})

