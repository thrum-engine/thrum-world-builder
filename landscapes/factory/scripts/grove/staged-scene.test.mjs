import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdirSync,mkdtempSync,writeFileSync,rmSync} from 'node:fs'
import {fileHash,stamp,save} from './files.mjs'
import {keepEdition} from './editions.mjs'
import {stagedScene} from './staged-scene.mjs'
import {replayTarget} from './continuity.mjs'

test('a staged replay follows the retained edition, even with no active mount or renderer',async t=>{
  const base=mkdtempSync(join(tmpdir(),'grove replay '))
  t.after(()=>rmSync(base,{recursive:true,force:true}))
  const id='ridge',plan={id,profile:{name:'Project',engine:'thrum'}}
  const key=stamp(id),folder='exhibit/'+id+'-'+key+'/',mount='mounts/'+id+'-'+key+'/'
  const descriptor={id,site:'site-'+key,area:'area-'+key,kit:'kit-'+key}
  for(const name of [folder+'store',mount])mkdirSync(join(base,name),{recursive:true})
  const blob=(path,data=path)=>{
    const dest=join(base,path)
    writeFileSync(dest,data)
    return {path,sha256:fileHash(dest)}
  }
  const b={id,descriptor,version:key,publication:stamp('publication'),
    scene:blob(mount+'scene.json',JSON.stringify({extent:[512,256]})),plants:blob(mount+'plants.bin'),
    floor:blob(folder+'floor.f32'),walk:blob(folder+'walk.json'),head:blob(folder+'store/HEAD')}
  const orig=blob(folder+'plants.bin'),probe=blob(folder+'probe.json')
  const projection={publication:{head:b.publication},stats:{},source:descriptor,receipts:{
    'plants.bin':orig.sha256,'probe.json':probe.sha256,'floor.f32':b.floor.sha256,'walk.json':b.walk.sha256}}
  const file=join(base,folder,'projection.json')
  save(file,projection)
  const edition=await keepEdition(base,plan,{ok:true,verifiedAllKeys:true,descriptor},{binding:b},{kit:descriptor.kit})
  const open=id=>stagedScene(base,{...plan,id},edition)
  const run=replayTarget(base,id,open)
  assert.equal(run.edition,edition)
  assert.equal(run.bankFile,join(base,mount,'plants.bin'))
  assert.equal(run.projection,id+'-'+key)
  assert.deepEqual(run.scene.extent,[512,256])
  assert.throws(()=>open('other'))
  save(file,{...projection,source:{...descriptor,kit:'kit-'+stamp('changed')}})
  assert.throws(()=>open(id),/Different projection/)
  save(file,projection)
  for(const doc of [orig,probe,b.floor,b.head,b.plants]){
    blob(doc.path,'changed')
    assert.throws(()=>open(id),/Changed/)
    blob(doc.path)
  }
})
