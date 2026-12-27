import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {mkdirSync,mkdtempSync,readFileSync,readdirSync,rmSync,symlinkSync,unlinkSync,writeFileSync} from 'node:fs'
import {sha} from '../factory/scripts/grove/files.mjs'
import {recover} from './recover.mjs'

test('offline recovery refuses a changed archive, an edited source and a symlink without touching other pointers',async t=>{
  const root=mkdtempSync(join(tmpdir(),'grove-recovery-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const folder='factory/environments/grove/sources'
  const git=(...args)=>execFileSync('git',['-c','user.name=Test','-c','user.email=test@example.invalid',
    '-c','commit.gpgSign=false','-c','core.hooksPath='+join(root,'hooks'),...args],{cwd:root})
  git('init','-q')
  mkdirSync(join(root,folder),{recursive:true})
  const bytes=Buffer.from('test body')
  const pointer=Buffer.from('version https://git-lfs.github.com/spec/v1\noid sha256:'+sha(bytes)+'\nsize '+bytes.length+'\n')
  const a=join(root,folder,'a.png'),b=join(root,folder,'b.glb')
  for(const path of [a,b])writeFileSync(path,pointer)
  git('add','--',folder)
  git('commit','-qm','pointers')
  const archive=join(root,'bad.tar.gz')
  writeFileSync(archive,'truncated')
  await assert.rejects(recover(root,archive),/Unexpected source archive/)
  assert.deepEqual(readdirSync(join(root,'.cache')),[])
  assert.deepEqual(readFileSync(a),pointer)
  writeFileSync(b,'intentional change')
  await assert.rejects(recover(root,archive),/Keeping local changes/)
  assert.equal(readFileSync(b,'utf8'),'intentional change')
  unlinkSync(b)
  symlinkSync(a,b)
  await assert.rejects(recover(root,archive),/regular file/)
  assert.deepEqual(readFileSync(a),pointer)
  unlinkSync(b)
  for(const path of [a,b])writeFileSync(path,bytes)
  assert.equal(await recover(root,archive),0)
})

test('a later master comes from cache or a fresh LFS transfer without the historical archive',async t=>{
  const root=mkdtempSync(join(tmpdir(),'grove-new-master-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const git=(args,input)=>execFileSync('git',['-c','user.name=Test','-c','user.email=test@example.invalid',
    '-c','commit.gpgSign=false','-c','core.hooksPath='+join(root,'hooks'),...args],{cwd:root,input})
  git(['init','-q'])
  const folder='factory/environments/grove/sources',file=join(root,folder,'bark.png')
  mkdirSync(join(root,folder),{recursive:true})
  writeFileSync(join(root,'.gitattributes'),'*.png filter=lfs diff=lfs merge=lfs -text\n')
  const bytes=Buffer.alloc(64*1024,73)
  const pointer=git(['lfs','clean'],bytes)
  writeFileSync(file,pointer)
  git(['add','--','.gitattributes',folder])
  git(['commit','-qm','master'])
  assert.equal(await recover(root),1)
  assert.deepEqual(readFileSync(file),bytes)
  assert.equal(await recover(root),0)
  // An actual transfer writes progress on stderr as well as binary data
  // on stdout. Exercise that path against a local origin, offline.
  const clone=mkdtempSync(join(tmpdir(),'grove-skip-smudge-'))
  t.after(()=>rmSync(clone,{recursive:true,force:true}))
  execFileSync('git',['clone','-q','--no-local',root,clone],{env:{...process.env,GIT_LFS_SKIP_SMUDGE:'1'}})
  const fresh=join(clone,folder,'bark.png')
  assert.deepEqual(readFileSync(fresh),pointer)
  assert.equal(await recover(clone),1)
  assert.deepEqual(readFileSync(fresh),bytes)
  assert.equal(execFileSync('git',['status','--porcelain'],{cwd:clone}).length,0)
})
