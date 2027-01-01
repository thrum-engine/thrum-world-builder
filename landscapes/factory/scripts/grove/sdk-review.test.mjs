import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {mkdtempSync,mkdirSync,readFileSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import sharp from 'sharp'
import {aim,gallery,meter,replies,routeKey} from './sdk/frame-review.mjs'
import {adapter} from './sdk/compile.mjs'
import {authoring} from './sdk/dependencies.mjs'

const receipt={name:'return',target:'offscreen',plan:{scene:'East',frames:[
  {id:'one',title:'</script><img src=x>'},{id:'two',title:'B',points:[[.1,.4]]},{id:'end',title:'End'}]},
  delivery:{key:'B',adapter:'a'.repeat(64)},frames:[{id:'one',title:'</script><b>script</b>',file:'one.png',tick:1,
    sha256:'5'.repeat(64),picks:[]}]}
const note={frame:'two',tick:10,image:'e'.repeat(64),at:[.87,.42],decision:'keep',note:'Keep glaze'}
const input={schema:1,visit:'return',route:routeKey(receipt),notes:[note,{...note,note:'Raise this',at:[.4,.4]}]}
function create(t){
  const path=mkdtempSync(join(tmpdir(),'grove-review-'))
  t.after(()=>rmSync(path,{recursive:true,force:true}))
  return path
}

test('replays only to the last marked frame and routes two identical copies to their own recipes',()=>{
  const plan=aim(receipt,input)
  assert.equal(plan.frames.length,2)
  assert.deepEqual(plan.frames[1].points,input.notes.map(n=>n.at))
  assert.equal(receipt.plan.frames.length,3)
  assert.deepEqual(receipt.plan.frames[1].points,[[.1,.4]])
  const asset='world/stock/clay/jar',origins={}
  const scene={report:{groups:[],staging:{moorings:[],actors:[]}},
    code:'one\ntwo',owners:new Map([[0,{id:'left'}],[1,{id:'right'}]])}
  const code=adapter([scene,{...scene,code:'three\nfour'}],origins)
  const lines=code.split('\n'),picks=['three','two'].map(key=>{
    const line=lines.indexOf(key)+1
    return {identity:{known:true,at:[0,1,2],things:[{asset,made:{file:'src/rules/world.rs',line}}]}}
  })
  const frame={id:'two',tick:10,sha256:'f'.repeat(64),picks}
  const response=replies([frame],input,origins)
  assert.deepEqual(response.map(r=>r.things[0].owner.id),['left','right'])
  assert.deepEqual(response[0].at,note.at)
  assert.deepEqual(response[0].hit,[0,1,2])
  assert(!response[0].matchedImage)
  assert.throws(()=>replies([{...frame,tick:11}],input,origins),/different tick/)
  assert.throws(()=>aim({...receipt,target:'chrome-webgpu'},input),/device/)
  assert.throws(()=>aim(receipt,{...input,notes:[{...note,at:[2,0]}]}),/Invalid/)
})

test('the offline review escapes titles and retains the actual render digest',t=>{
  const dir=create(t)
  const html=readFileSync(gallery(dir,receipt),'utf8')
  assert(!html.includes('</script><b>script</b>'))
  assert(html.includes('5'.repeat(64)))
  assert(!html.includes('/*RECORD*/null'))
  assert.equal(html.match(/<script>/g).length,1)
  assert(!html.includes('http://'))
})

test('display quantiles catch black interiors but allow intentionally dark regions',async()=>{
  const image=await sharp({create:{width:24,height:12,channels:3,background:'#fff'}})
    .composite([{input:{create:{width:12,height:12,channels:3,background:'#040404'}},left:0,top:0}]).png().toBuffer()
  const a=await meter(image,{area:[0,0,.5,1],median:[.1,.7],minContrast:.2})
  assert.deepEqual(a.issues,['dark','flat'])
  const b=await meter(image,{area:[.5,0,1,1],median:[.1,.7],maxClipped:.04})
  assert.deepEqual(b.issues,['bright','highlights'])
  assert.deepEqual((await meter(image)).issues,[])
  await assert.rejects(meter(image,{area:[0,.9,1,.1]}),/ascending/)
})

test('a pinned image inside its pack still gets incremental builds and stale checks',t=>{
  const dir=create(t),path=join(dir,'world/refs/pack')
  mkdirSync(path,{recursive:true})
  const file=join(dir,'world/map.json')
  writeFileSync(file,'{}')
  writeFileSync(join(dir,'grove.json'),'{}')
  writeFileSync(join(path,'manifest.json'),'{"views":[{"file":"isolated.png"}]}')
  writeFileSync(join(path,'isolated.png'),'content')
  const key=authoring(dir,[{file}],null)
  assert(key)
  writeFileSync(join(dir,'world/brief.json'),'{}')
  assert.equal(authoring(dir,[{file}],null),key)
  writeFileSync(join(path,'isolated.png'),'revision')
  assert.notEqual(authoring(dir,[{file}],null),key)
})
