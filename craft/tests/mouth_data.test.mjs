import test from 'node:test'
import assert from 'node:assert/strict'
import {loadMouth} from '../web/lab/mouth/data.js'

test('geometry and portrait always come from the same mouth, including old bookmarks', async t=>{
  const before=Object.getOwnPropertyDescriptor(globalThis,'location')
  Object.defineProperty(globalThis,'location',{configurable:true,value:{search:'?mouth=try'}})
  t.after(()=>{if(before)Object.defineProperty(globalThis,'location',before);else delete globalThis.location})
  const bitmap=Object.getOwnPropertyDescriptor(globalThis,'createImageBitmap')
  Object.defineProperty(globalThis,'createImageBitmap',{configurable:true,value:async blob=>blob})
  t.after(()=>{if(bitmap)Object.defineProperty(globalThis,'createImageBitmap',bitmap);else delete globalThis.createImageBitmap})
  const paths=[]
  t.mock.method(globalThis,'fetch',async path=>{
    paths.push(path)
    if(path.endsWith('.bin'))return new Response(new Uint8Array([9,8]))
    if(path.endsWith('.png'))return new Response('pixels',{headers:{'content-type':'image/png'}})
    if(path.endsWith('fitted.json'))return Response.json({lips:true,arrays:{sample:{type:'uint8',at:1,shape:[1]}}})
    if(path.endsWith('portrait.json'))return Response.json({across:42})
    return new Response('<html></html>',{headers:{'content-type':'text/html'}})
  })
  const mouth=await loadMouth('actor-v2','fitted')
  assert.deepEqual([...mouth.sample],[8])
  assert.equal(mouth.portrait.across,42)
  assert.equal(mouth.shade,null)
  assert.equal(mouth.films,null)
  assert.deepEqual(paths.sort(),['films.json','fitted.bin','fitted.json','lips.png','portrait.json','shade.json','turned.json'].map(f=>'/lab/mouth/actor-v2/'+f))
})
