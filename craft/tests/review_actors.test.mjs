import {test} from 'node:test'
import assert from 'node:assert/strict'
import {mkdirSync,mkdtempSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'
import {reviewActor,reviewCast} from '../web/lab/review-actors.mjs'

test('reviews follow the same selected actor and fitted files as the explorer',t=>{
  const dir=mkdtempSync(join(tmpdir(),'cast-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const web=pathToFileURL(dir+'/')
  const write=(name,value)=>{
    const url=new URL(name,web)
    mkdirSync(new URL('.',url),{recursive:true})
    writeFileSync(url,JSON.stringify(value))
  }
  assert.deepEqual(reviewCast(web),[])
  write('public/lab/softbody/old-v2/flesh.json',{})
  assert.equal(reviewActor(undefined,web).id,'old-v2')
  write('public/actors/index.json',[{id:'other-v4'},{id:'new-v1',aliases:['old-v2'],featured:true}])
  assert.deepEqual(reviewCast(web).map(a=>a.id),['other-v4','new-v1'])
  assert.equal(reviewActor(undefined,web).id,'new-v1')
  assert.throws(()=>reviewActor('absent',web),/No published character/)
  const studio='a'.repeat(64),body='b'.repeat(64),release='c'.repeat(64)
  write('public/actors/new-v1/actor.json',{sha256:studio})
  write('.local-reference/showcase/index.json',{version:1,release,members:[
    {id:'new-v1',speech:true,studio,body,recordings:{say:'d'.repeat(64)}}
  ]})
  const picked=reviewActor('old-v2',web)
  const expected=new URL('.local-reference/showcase/'+release+'/',web)
  assert.equal(picked.model.href,new URL('actors/new-v1/',expected).href)
  assert.equal(picked.lab.href,new URL('lab/',expected).href)
  assert.equal(reviewActor('other-v4',web).lab.href,new URL('public/lab/',web).href)
  write('public/actors/new-v1/actor.json',{sha256:body})
  assert.throws(()=>reviewActor('old-v2',web),/studio model has changed/)
})
