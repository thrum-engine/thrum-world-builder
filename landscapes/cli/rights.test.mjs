import {test} from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,copyFileSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {reviewedSources,sources,json,repo,fileHash} from '../factory/scripts/grove/files.mjs'
test('the factory rejects changed notices and unapproved records even on a repin',t=>{
  const dir=mkdtempSync(join(tmpdir(),'rights-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const lock=json(join(repo,'assets.lock.json'))
  for(const name of ['LICENSE','rights.json','windbreak.json','inputs.json'])copyFileSync(join(sources,name),join(dir,name))
  const files=reviewedSources(dir,lock)
  assert.ok(files.bark)
  const file=join(dir,'rights.json'),policy=json(file)
  policy.sources.bark.decision='pending'
  writeFileSync(file,JSON.stringify(policy))
  assert.throws(()=>reviewedSources(dir,lock),/Unverified asset record/)
  lock.sha256['sources/rights.json']=fileHash(file)
  assert.throws(()=>reviewedSources(dir,lock),/requires licensing review/)
  writeFileSync(join(dir,'LICENSE'),'MIT')
  assert.throws(()=>reviewedSources(dir,lock),/Unverified asset record LICENSE/)
})
