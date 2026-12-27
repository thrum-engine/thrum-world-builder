// Exercise a relocatable distribution in a scratch game. The failures here
// must leave every host-owned file untouched, even during an upgrade.
import assert from 'node:assert/strict'
import {spawnSync} from 'node:child_process'
import {join,resolve,dirname} from 'node:path'
import {readFileSync,writeFileSync,mkdtempSync,mkdirSync,cpSync,existsSync,rmSync,symlinkSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {createHash} from 'node:crypto'

assert(process.argv[2],'node install-check.mjs <extracted release> [--offline]')
const dir=mkdtempSync(join(tmpdir(),'grove-install-'))
const release=resolve(process.argv[2]),game=join(dir,'Game with spaces')
const opts=process.argv.includes('--offline')?['--offline']:[]
const load=file=>readFileSync(file,'utf8')
const hash=file=>createHash('sha256').update(readFileSync(file)).digest('hex')
const present=(path,value)=>{mkdirSync(dirname(path),{recursive:true});writeFileSync(path,value)}
const calls=[]
function attempt(label,args=[],fail=null,source=release) {
  const cmd=spawnSync(process.execPath,[join(source,'install.mjs'),game,...opts,...args],{cwd:dir,encoding:'utf8'})
  if(cmd.error)throw cmd.error
  if(fail){
    assert.notEqual(cmd.status,0,label)
    assert.match(cmd.stderr,fail,label+' '+cmd.stderr.slice(-500))
  }else assert.equal(cmd.status,0,cmd.stderr.slice(-600))
  calls.push(label)
  return cmd.stdout
}
try{
  const path=join(game,'tools','grove.mjs'),user=join(game,'src','ranger.gd')
  const skill=join(game,'.agents/skills/build-game-world/SKILL.md')
  const original='Game authored skill\n'
  present(user,'extends CharacterBody3D\n')
  const stamp=hash(user)
  present(skill,original)
  attempt('preflight collision',[],/Resolve local edits/)
  assert.equal(load(skill),original)
  assert(!existsSync(path)&&!existsSync(join(game,'.grove')))
  rmSync(skill)
  if(process.platform!=='win32'){
    const outside=join(dir,'outside')
    mkdirSync(outside)
    symlinkSync(outside,join(game,'tools'))
    attempt('linked destination',[],/Refusing to follow a link/)
    assert(!existsSync(join(outside,'grove.mjs')))
    rmSync(join(game,'tools'))
  }
  const dry=JSON.parse(attempt('dry run',['--dry-run']))
  assert(dry.dry&&dry.files.length>0)
  if(process.platform!=='win32'){
    const alias=join(dir,'linked release')
    symlinkSync(release,alias)
    assert.deepEqual(JSON.parse(attempt('launch from alias',['--dry-run'],null,alias)),dry)
  }
  assert(!existsSync(path)&&!existsSync(join(game,'.grove')))
  const altered=join(dir,'altered')
  cpSync(release,altered,{recursive:true})
  const src=join(altered,'game/tools/grove.mjs')
  writeFileSync(src,'// changed\n')
  attempt('damaged package',[],/Changed package input/,altered)
  assert(!existsSync(path)&&!existsSync(join(game,'.grove')))
  attempt('first install')
  let manifest=JSON.parse(load(join(game,'.grove/installed.json')))
  assert.equal(hash(path),manifest.game['tools/grove.mjs'])
  const runtime=join(game,'.grove/runtime',manifest.revision,'factory/scripts/grove/catalog.mjs')
  const baseline=hash(runtime)
  const prior=load(skill)
  writeFileSync(skill,original)
  attempt('protect modified skill',[],/Resolve local edits/)
  assert.equal(load(skill),original)
  assert.equal(hash(runtime),baseline)
  writeFileSync(skill,prior)
  rmSync(path)
  attempt('restore missing entry')
  assert.equal(hash(path),manifest.game['tools/grove.mjs'])
  assert.deepEqual(JSON.parse(attempt('reinstall')).files,[])
  const next=join(dir,'Moved game')
  cpSync(game,next,{recursive:true})
  const probe=spawnSync(process.execPath,['tools/grove.mjs','list','willow'],{cwd:next,encoding:'utf8'})
  assert.equal(probe.status,0,probe.stderr)
  assert.match(probe.stdout,/Sitka willow/)
  calls.push('relocate')
  writeFileSync(runtime,'// local change\n')
  attempt('protect modified runtime',[],/Local toolchain is modified/)
  assert.equal(load(runtime),'// local change\n')
  assert.equal(hash(user),stamp)
  console.log(JSON.stringify({ok:true,revision:manifest.revision,calls}))
}finally{rmSync(dir,{recursive:true,force:true})}
