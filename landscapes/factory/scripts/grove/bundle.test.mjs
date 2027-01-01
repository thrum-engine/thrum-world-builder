import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,rmSync,appendFileSync} from 'node:fs'
import {bundle} from './bundle.mjs'
import {starters,starterFiles} from './starters.mjs'
import {json} from './files.mjs'
import {skillLinks} from './integration/skill-links.mjs'

test('portable kits contain the complete starter inputs and offline skill links',t=>{
  const root=mkdtempSync(join(tmpdir(),'grove kit '))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const {dir}=bundle(root,undefined,false)
  const {runtime,game}=json(join(dir,'manifest.json'))
  for(const id of Object.keys(starters))for(const {from,source} of starterFiles(id)){
    const file=source?'factory/environments/grove/sources/'+source+'.png':'examples/'+from
    assert(runtime[file],file)
  }
  assert(!Object.keys(runtime).some(file=>file.endsWith('.test.mjs')))
  const scripts='factory/scripts/grove/'
  assert(game['.grove/soundscapes.md'])
  for(const file of ['sdk/soundscape.mjs','sdk/soundscape.rs.in'])
    assert(runtime[scripts+file],file)
  for(const file of ['sdk.mjs','sdk-editions.mjs','sdk/visit.mjs','integration/public-study.mjs','integration/sdk-game.mjs'])
    assert(runtime[scripts+file],file)
  assert(!Object.keys(runtime).some(name=>/\/(?:thrum-game\/|thrum-(?:run|target|cargo)\.mjs|browser-(?:host|pack)\.mjs|integration\/station\.in)/.test(name)))
  for(const id of ['river-bend','cinder'])assert(runtime['examples/world/'+id+'.thrum.json'])
  for(const file of ['grove.json','README.md','world/river.json','world/stand.json','river-cases.json','reach-cases.json','ferry-walk.json'])
    assert(runtime['factory/examples/flood/'+file],file)
  for(const file of ['flood.mjs','drywalk.mjs','machines/README.md'])
    assert(runtime[scripts+file],file)
  assert(!runtime[scripts+'kit.mjs'])
  for(const file of ['kit-library.mjs','kit-audit.mjs','kit-search.mjs','kit-parts.mjs','kit-room.mjs','fit-foundation.mjs',
    'sdk/compile.mjs','sdk/managed.mjs','sdk/read.rs.in',
    'machines/routes.mjs','machines/index.mjs','soil/family.mjs','soil/silt.mjs','soil/courses.mjs',
    'settle.mjs','settle/solve.mjs','settle/site.mjs','settle/stage.mjs','settle/contact.mjs','settle/preview.mjs'])
    assert(runtime[scripts+file],file)
  const tree=join(dir,'game')
  skillLinks(tree,game)
  appendFileSync(join(tree,'.agents/skills/build-game-world/SKILL.md'),
    '\n[Broken](../../../.grove/guide.md#missing-section)\n')
  assert.throws(()=>skillLinks(tree,game),/missing-section/)
})
