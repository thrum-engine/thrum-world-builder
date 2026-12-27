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
  const tree=join(dir,'game')
  skillLinks(tree,game)
  appendFileSync(join(tree,'.agents/skills/build-game-world/SKILL.md'),
    '\n[Broken](../../../.grove/guide.md#missing-section)\n')
  assert.throws(()=>skillLinks(tree,game),/missing-section/)
})
