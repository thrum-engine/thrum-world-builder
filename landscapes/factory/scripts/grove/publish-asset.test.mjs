import test from 'node:test'
import assert from 'node:assert/strict'
import {spawnSync} from 'node:child_process'
import {existsSync,mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {tools} from './files.mjs'

test('publishing without an assets checkout stops and writes nothing',t=>{
  const dir=mkdtempSync(join(tmpdir(),'publish-'))
  t.after(()=>rmSync(dir,{recursive:true}))
  const run=spawnSync(process.execPath,[join(tools,'publish-asset.mjs'),'salal'],
    {cwd:dir,encoding:'utf8',env:{...process.env,THRUM_ASSETS:join(dir,'missing')}})
  assert.notEqual(run.status,0)
  assert.match(run.stderr,/No assets checkout found/)
  assert(!existsSync(join(dir,'missing')))
})
