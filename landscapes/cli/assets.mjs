// Materialize just the pinned pack. A local --from checkout works offline.
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
import {existsSync, readFileSync, mkdirSync, mkdtempSync, lstatSync, copyFileSync, renameSync, rmSync} from 'node:fs'
import {join,resolve,dirname} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'
import assert from 'node:assert/strict'

const root=dirname(dirname(fileURLToPath(import.meta.url)))
const {values:{from,recover,archive}}=parseArgs({options:{from:{type:'string'},recover:{type:'boolean'},archive:{type:'string'}}})
assert(!recover||!from,'Choose --recover or --from')
assert(!archive||recover,'Use --archive with --recover')
const lock=JSON.parse(readFileSync(join(root,'assets.lock.json')))
assert.equal(lock.license,'MIT','Only reviewed MIT packs can be installed')
for(const key of ['sources/LICENSE','sources/rights.json','sources/inputs.json','sources/windbreak.json'])
  assert.match(lock.sha256[key],/^[a-f0-9]{64}$/)
const cache=join(root,'.cache')
const dest=join(root,'factory/environments/grove')
const target=k=>join(dest,k==='families.json'?'recipes/'+k:k)
const info=Object.entries(lock.sha256)
if(recover){
  assert.equal(lock.repository,'local','Recovery is only available for the local LFS pack')
  const {recover:restore}=await import('./recover.mjs')
  console.log('Recovered',await restore(root,archive),'verified Git LFS files')
}
function verify(get){
  function check(k,h){
    const file=get(k)
    assert(lstatSync(file).isFile(),k)
    const b=readFileSync(file)
    assert(!b.subarray(0,40).toString().startsWith('version https://git-lfs.'),'Fetch the asset pack to get '+k)
    assert.equal(createHash('sha256').update(b).digest('hex'),h,'Wrong source revision for '+k)
  }
  for(const [k,h] of info)check(k,h)
  const files=Object.values(JSON.parse(readFileSync(get('sources/inputs.json'))))
  for(const f of files){
    assert(/^[a-z0-9-]+\.(png|glb|json)$/.test(f.file))
    assert.equal(f.license,lock.license,'Unlicensed source '+f.file)
    check('sources/'+f.file,f.sha256)
  }
  return [...Object.keys(lock.sha256),...files.map(f=>'sources/'+f.file)]
}
let cached=false
if(!from){
  try{verify(target);cached=true}catch(err){
    if(lock.repository==='local')throw Error('Local source verification failed. For LFS pointers use git lfs pull or npm run setup -- --recover. '+err.message)
    if(!['ENOENT','ERR_ASSERTION'].includes(err.code))throw err
  }
}
if(!cached){
  mkdirSync(cache,{recursive:true})
  const scratch=mkdtempSync(join(cache,'pack-'))
  try{
    const dir=from?resolve(from):join(scratch,'library')
    if(!from){
      const git=(...args)=>execFileSync('git',args,{encoding:'utf8'})
      git('-c','advice.detachedHead=false','clone','-q','--depth','1','--branch',lock.version,lock.repository,dir)
      assert.equal(git('-C',dir,'rev-parse','HEAD').trim(),lock.commit,'Asset release tag moved')
      execFileSync(process.execPath,[join(dir,'scripts/fetch.mjs')],{cwd:dir,stdio:'inherit'})
    }
    const source=k=>join(dir,'packs',lock.pack,k)
    const files=verify(source)
    for(const k of files){
      const to=target(k)
      if(existsSync(to)&&readFileSync(to).equals(readFileSync(source(k))))continue
      mkdirSync(dirname(to),{recursive:true})
      const temp=join(scratch,'next')
      copyFileSync(source(k),temp)
      renameSync(temp,to)
    }
    verify(target)
  }finally{rmSync(scratch,{recursive:true,force:true})}
}
console.log(lock.pack,lock.version,cached?'verified cache':'verified sources')
