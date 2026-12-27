import test from 'node:test'
import assert from 'node:assert/strict'
import {join,basename} from 'node:path'
import {mkdtempSync,readFileSync,writeFileSync,rmSync,statSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {tools,fileHash} from './files.mjs'
import {keepProgram,programTarget} from './thrum-cargo.mjs'

const template=readFileSync(join(tools,'thrum-game','Cargo.in'),'utf8')

test('a shared Cargo target separates native and browser builds by shaders, engine and options',()=>{
  const variant={sources:{'uplands.wgsl':'survey'},revision:'first',diagnostics:false}
  const a=programTarget(template,variant)
  assert.deepEqual(programTarget(template,variant),a)
  const name='grove-thrum-probe-'+a.key
  assert(a.manifest.includes('name = "'+name+'"'))
  assert.equal(a.file,process.platform==='win32'?name+'.exe':name)
  for(const [manifest,version] of [
    [template,{...variant,sources:{'uplands.wgsl':'experiment'}}],
    [template,{...variant,revision:'next'}],[template,{...variant,diagnostics:true}],
    [template.replaceAll('@THRUM@','other'),variant]
  ]){
    assert.notEqual(programTarget(manifest,version).file,a.file)
    assert.notEqual(programTarget(manifest,version,true).file,programTarget(template,variant,true).file)
  }
  const b=programTarget(template,variant,true)
  assert.notEqual(a.key,b.key)
  assert.equal(b.file,'grove_thrum_probe_'+b.key+'.wasm')
  assert.throws(()=>programTarget('[package]',variant),/package name/)
})

test('relinking during scene preparation cannot replace a recorded player or the bytes for bindgen',t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-cargo-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  for(const web of [false,true]){
    const target=programTarget(template,'test',web)
    const source=join(dir,target.file)
    writeFileSync(source,'original '+web,{mode:0o755})
    const a=keepProgram(dir,source)
    assert.equal(basename(a.bin),target.file)
    assert.notEqual(a.bin,source)
    assert.equal(fileHash(source),a.binary)
    assert.deepEqual(keepProgram(dir,source),a)
    if(process.platform!=='win32')assert(statSync(a.bin).mode&0o100)
    writeFileSync(source,'replacement '+web)
    const b=keepProgram(dir,source)
    assert.notEqual(a.bin,b.bin)
    assert.equal(fileHash(a.bin),a.binary)
    assert.equal(fileHash(b.bin),b.binary)
    writeFileSync(b.bin,'corrupt')
    assert.throws(()=>keepProgram(dir,source),/Retained program changed/)
    assert.equal(fileHash(source),b.binary)
  }
})
