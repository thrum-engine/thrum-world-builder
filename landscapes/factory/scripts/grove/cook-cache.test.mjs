import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,writeFileSync,mkdirSync,readFileSync,rmSync,existsSync,symlinkSync} from 'node:fs'
import {prefill,recent,seal} from './cook-cache.mjs'
function setup(t){
  const root=mkdtempSync(join(tmpdir(),'grove-stores-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const folder=join(root,'exhibit','bank-'+ 'c'.repeat(20)),store=join(folder,'store')
  const bank=join(store,'cas','ab'),stale='ab'+'d'.repeat(62),key='ab'+'c'.repeat(62),head='ab'+'e'.repeat(62)
  mkdirSync(bank,{recursive:true})
  const action=join(store,'actions')
  mkdirSync(action)
  writeFileSync(join(action,'0'.repeat(64)),'0')
  writeFileSync(join(store,'HEAD'),'only old')
  writeFileSync(join(store,'stat-cache.bin'),'only old')
  writeFileSync(join(bank,key),'ok')
  writeFileSync(join(bank,head),'only old')
  writeFileSync(join(bank,stale),'old')
  writeFileSync(join(folder,'publication.json'),JSON.stringify({cooker:'digest',head,final:false}))
  return {root,store,key,folder,head,stale,bank,stage:join(root,'work')}
}

test('reuse is limited to this cooker, quality and project, and the previous generation stays independent',t=>{
  const {root,store,key,folder,head,bank,stage}=setup(t)
  assert.deepEqual(recent(root,folder,'digest',false),[])
  assert.deepEqual(recent(root,stage,'another',false),[])
  assert.deepEqual(recent(root,stage,'digest',true),[])
  const stores=recent(root,stage,'digest',false)
  assert.deepEqual(stores,[{store,manifest:head}])
  symlinkSync(join(bank,key),join(bank,'ab'+'2'.repeat(62)))
  const result=prefill([...stores,...stores],stage)
  assert.deepEqual(result,{bytes:5,products:2,records:1})
  assert(!existsSync(join(stage,'cas','ab',head)))
  assert(!existsSync(join(stage,'HEAD')))
  assert(!existsSync(join(stage,'stat-cache.bin')))
  writeFileSync(join(stage,'cas','ab',key),'repair')
  assert.equal(readFileSync(join(bank,key),'utf8'),'ok')
})

test('publishing a changed image excludes every stale asset and checks byte lengths first',t=>{
  const {root,stage,stale,key}=setup(t)
  prefill(recent(root,stage,'digest',false),stage)
  const head='ab'+'1'.repeat(62)
  writeFileSync(join(stage,'cas','ab',head),'generation')
  writeFileSync(join(stage,'HEAD'),'new')
  const final=join(root,'active')
  seal(stage,final,{head,products:new Map([[key,2]])})
  assert.equal(readFileSync(join(final,'HEAD'),'utf8'),'new')
  assert.equal(readFileSync(join(final,'cas','ab',key),'utf8'),'ok')
  assert(!existsSync(join(final,'cas','ab',stale)))
  assert(existsSync(join(stage,'cas','ab',stale)))
  assert.throws(()=>seal(stage,final,{head,products:new Map()}))
})

test('an incomplete candidate cannot be installed',t=>{
  const {root,stage,key}=setup(t)
  prefill(recent(root,stage,'digest',false),stage)
  const head='ab'+'1'.repeat(62)
  writeFileSync(join(stage,'cas','ab',head),'generation')
  writeFileSync(join(stage,'HEAD'),'new')
  const final=join(root,'active')
  assert.throws(()=>seal(stage,final,{head,products:new Map([[key,5]])}))
  assert(!existsSync(final))
})

