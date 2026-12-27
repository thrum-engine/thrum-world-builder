import test from 'node:test'
import assert from 'node:assert/strict'
import {spawnSync} from 'node:child_process'
import {mkdtempSync,rmSync,writeFileSync,readdirSync,readFileSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {fileURLToPath} from 'node:url'

const tool=fileURLToPath(new URL('./scratch.mjs',import.meta.url))
for(const expected of [0,7,'missing']) test('scratch cleanup and isolation on '+expected,t=>{
  const root=mkdtempSync(join(tmpdir(),'two runs-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const other=mkdtempSync(join(root,'run-'))
  const keep=join(other,'keep')
  writeFileSync(keep,'game')
  const args=expected==='missing'?[join(root,'absent')]:[process.execPath,'-e',`
    const fs=require('node:fs'),run=process.env.THRUM_RUN
    require('node:assert/strict').equal(require('node:os').tmpdir(),run)
    fs.writeFileSync(process.argv[1],'generated')
    fs.symlinkSync(process.argv[2],run+'/link','junction')
    console.log(run)
    process.exitCode=${expected}
  `,'{run}/sample',other]
  const result=spawnSync(process.execPath,[tool,...args],{env:{...process.env,THRUM_SCRATCH_ROOT:root},encoding:'utf8'})
  assert.equal(result.status,expected==='missing'?1:expected,result.stderr)
  if(expected!=='missing') assert.ok(result.stdout.trim().startsWith(join(root,'run-')))
  assert.deepEqual(readdirSync(root),[other.slice(root.length+1)])
  assert.equal(readFileSync(keep,'utf8'),'game')
})
