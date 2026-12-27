import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,rmSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {fileHash,publish,save} from './files.mjs'
import {builtFamily} from './kit-review.mjs'

test('review opens the built family with its added distance tier, excluding other kinds and stale maps',async t=>{
  const root=mkdtempSync(join(tmpdir(),'grove-review-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const key='kit-9876543210aabbccddee',folder=join(root,key)
  const model={levels:[0,1,2,3]}
  const registry={'fern-5':model,'fern-3':model,'fern-large-0':model,'unrelated-5':model}
  const review=[{id:'fern-3',level:3},{id:'fern-large-0',level:2}]
  const family={variants:2,levels:8,triangles:944,sharedMaps:['sword.png']}
  await publish(folder,async dir=>{
    save(join(dir,'registry.json'),registry)
    save(join(dir,'production.json'),{kit:key,families:{fern:family},review})
    const files=Object.fromEntries(['registry.json','production.json'].map(k=>[k,fileHash(join(dir,k))]))
    return {key,files}
  })
  const head=join(root,'new-wood.json')
  const select=(name='fern')=>builtFamily(root,'new-wood',name)
  assert.throws(select,/Build new-wood/)
  save(head,{id:'new-wood',kit:key})
  const got=select()
  assert.equal(got.dir,folder)
  assert.deepEqual(got.family,family)
  assert.equal(got.report.meshes,8)
  assert.deepEqual(got.report.production.review,[review[0]])
  assert.deepEqual(Object.keys(got.kit.registry),['fern-5','fern-3'])
  assert.throws(()=>select('tuft'),/No tuft/)
  assert.throws(()=>select('../fern'))
  assert.throws(()=>builtFamily(root,'../new-wood','fern'))
  save(head,{id:'other',kit:key})
  assert.throws(select,/kit reference/)
  save(head,{id:'new-wood',kit:key})
  save(join(folder,'registry.json'),{})
  assert.throws(select,/Changed product/)
})
