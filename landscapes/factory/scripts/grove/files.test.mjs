import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {mkdtempSync,readdirSync,renameSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {inputChecks,publish,sha,sourceIndex,verify} from './files.mjs'

test('one build reuses verified inputs but notices replacements, removals and changed source selections',t=>{
  const root=mkdtempSync(join(tmpdir(),'grove-input-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const checks=inputChecks(),path=join(root,'tile'),other=join(root,'next')
  writeFileSync(path,'seed')
  assert.equal(checks.digest(path),sha('seed'))
  assert.equal(checks.digest(path),sha('seed'))
  writeFileSync(other,'tree')
  renameSync(other,path)
  assert.equal(checks.digest(path),sha('tree'))
  writeFileSync(path,'a different size')
  assert.equal(checks.digest(path),sha('a different size'))
  rmSync(path)
  assert.throws(()=>checks.digest(path),{code:'ENOENT'})
  assert.deepEqual(checks.sources(['bark','moss']),sourceIndex(['bark','moss']))
  assert.deepEqual(checks.sources(['moss']),sourceIndex(['moss']))
  assert.throws(()=>checks.sources(['missing-plant-input']),/Source missing/)
})

test('two compilers can publish the same bytes and disagreeing publishers fail closed',async t=>{
  const root=mkdtempSync(join(tmpdir(),'publish-'))
  t.after(()=>rmSync(root,{recursive:true}))
  const emit=(key,s)=>publish(join(root,key),async dir=>{
    writeFileSync(join(dir,'mesh'),s)
    return {key,files:{mesh:sha(s)}}
  })
  const results=await Promise.all([emit('same','a'),emit('same','a')])
  assert.deepEqual(results[0],results[1])
  const [first,second]=await Promise.allSettled([emit('other','a'),emit('other','b')])
  assert.equal(first.status,'fulfilled')
  assert.match(second.reason.message,/disagree/)
  assert.equal(verify(join(root,'other')).files.mesh,sha('a'))
  assert.deepEqual(readdirSync(root).sort(),['other','same'])
  writeFileSync(join(root,'same/mesh'),'unrelated')
  await assert.rejects(emit('same','a'),/Changed product mesh/)
})


import {fileHash,save} from './files.mjs'
import {publishProjection} from './projection-store.mjs'
test('two game clients can request one Thrum projection with different cache hits',async t=>{
  const root=mkdtempSync(join(tmpdir(),'publish-thrum-'))
  t.after(()=>rmSync(root,{recursive:true}))
  const stage=(name,head,reused,scene='a')=>publishProjection(join(root,name),false,()=>head,dir=>{
    const publication={final:false,head,runs:[{reused,cooked:7-reused}],cache:{bytes:1000+reused}}
    const receipts={}
    for(const [k,v] of [['publication.json',publication],['probe.json',{scene}]]){
      const f=join(dir,k)
      save(f,v)
      receipts[k]=fileHash(f)
    }
    return {publication,receipts,settings:{height:7,x:-0}}
  })
  const results=await Promise.all([stage('same','h',3),stage('same','h',7)])
  assert.deepEqual(results.map(r=>r.cached),[false,true])
  assert.deepEqual(results[0].publication,results[1].publication)
  const [a,b]=await Promise.allSettled([stage('conflict','h',4),stage('conflict','h',4,'b')])
  assert.equal(a.status,'fulfilled')
  assert.match(b.reason.message,/disagree/)
  await assert.rejects(stage('conflict','changed',4),/publication changed/)
  writeFileSync(join(root,'same/probe.json'),'bad')
  await assert.rejects(stage('same','h',7),/Changed projection/)
  await assert.rejects(publishProjection(join(root,'fail'),false,()=>'',async()=>{throw Error('interrupted')}),/interrupted/)
  assert.deepEqual(readdirSync(root).sort(),['conflict','same'])
})

