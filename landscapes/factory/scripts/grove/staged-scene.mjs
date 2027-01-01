// Recover the actual staged delivery for offline checks. The authored
// recipe can change after a mount was published. Never combine generations.
import assert from 'node:assert/strict'
import {dirname,basename,join} from 'node:path'
import {fileHash,json} from './files.mjs'
import {local} from './project.mjs'
import {readEdition} from './editions.mjs'

export function stagedScene(base,plan,edition){
  const {engine,artifact,descriptor,version}=readEdition(base,plan,edition)
  assert.equal(engine,'thrum','Choose an edition staged for Thrum')
  const b=artifact.binding
  assert(b,'This diagnostic reads historical Thrum bindings. Use grove visit for a public SDK edition.')
  function input(key){
    const path=local(base,b[key].path)
    assert.equal(fileHash(path),b[key].sha256,'Changed staged '+key)
    return path
  }
  const floor=input('floor'),dir=dirname(floor)
  assert.equal(floor,join(dir,'floor.f32'))
  assert.equal(input('walk'),join(dir,'walk.json'))
  const {source,publication,receipts,stats}=json(local(dir,'projection.json'))
  assert.deepEqual(source,descriptor,'Different projection')
  assert.equal(publication.head,b.publication,'Different publication')
  assert.equal(input('head'),join(dir,publication.final?'final-store':'store','HEAD'))
  assert.equal(receipts['floor.f32'],b.floor.sha256)
  assert.equal(receipts['walk.json'],b.walk.sha256)
  for(const name of ['probe.json','plants.bin'])
    assert.equal(fileHash(local(dir,name)),receipts[name],'Changed projection '+name)
  // Mounting can reorder and thin the original plant banks. Read both
  // the ranges and the poses from this mount, never one from each build.
  const sceneFile=input('scene'),bankFile=input('plants')
  if(b.scatter)assert.equal(input('scatter'),local(base,'scatter/'+stats.scatter.version+'/product.json'))
  assert.equal(bankFile,join(dirname(sceneFile),'plants.bin'))
  return {sceneFile,bankFile,version,engine,stats,edition,manifest:b.scene.sha256,
    scene:json(sceneFile),folder:dirname(sceneFile),source:join(dir,'source'),exhibit:dir,projection:basename(dir),build:source}
}
