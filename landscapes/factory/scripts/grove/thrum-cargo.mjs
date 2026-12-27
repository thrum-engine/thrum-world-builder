// Cargo applies workspace patches from the receiving root. A path
// dependency on the engine or the game bridge cannot supply them.
import assert from 'node:assert/strict'
import {existsSync,constants,copyFileSync,mkdtempSync,renameSync,rmSync} from 'node:fs'
import {basename,join,relative,resolve,sep} from 'node:path'
import {fileHash,stamp} from './files.mjs'

export function cargoPatches(engine,root){
  const crates=['wgpu-core-30.0.1','wgpu-hal-30.0.1','wgpu-30.0.1','raw-window-metal-1.1.0']
  const lines=[]
  for(const name of crates){
    const dir=resolve(engine,'vendor',name)
    if(!existsSync(join(dir,'Cargo.toml')))continue
    const path=(root?relative(root,dir)||'.':dir).split(sep).join('/')
    lines.push(name.slice(0,name.lastIndexOf('-'))+' = { path = '+JSON.stringify(path)+' }')
  }
  return lines.length?'[patch.crates-io]\n'+lines.join('\n')+'\n':''
}

// Cargo serializes a shared build directory only until a build exits.
// The scene can take minutes to prepare afterwards. Give every variant
// its own release name, including the shader inputs and engine checkout.
export function programTarget(manifest,version,web=false){
  const key=stamp([manifest,version,web])
  const match=manifest.match(/^name = "(grove-[a-z-]+)"$/m)
  assert(match,'Missing Grove package name')
  const name=match[1]+'-'+key
  const file=web?name.replaceAll('-','_')+'.wasm':name+(process.platform==='win32'?'.exe':'')
  return {key,file,manifest:manifest.replace(match[0],'name = "'+name+'"')}
}

// Even the same variant can be relinked, e.g. after changing the local
// engine. Execute and package the exact bytes covered by the receipt.
export function keepProgram(dir,source){
  const binary=fileHash(source),name=basename(source)
  const folder=join(dir,'program-'+binary),bin=join(folder,name)
  if(!existsSync(folder)){
    const scratch=mkdtempSync(join(dir,'.program-'))
    try{
      const copy=join(scratch,name)
      copyFileSync(source,copy,constants.COPYFILE_FICLONE)
      assert.equal(fileHash(copy),binary,'Compiled program changed during capture')
      try{
        renameSync(scratch,folder)
      }catch(error){
        if(!['ENOTEMPTY','EEXIST'].includes(error.code))throw error
      }
    }finally{
      if(existsSync(scratch))rmSync(scratch,{recursive:true})
    }
  }
  assert.equal(fileHash(bin),binary,'Retained program changed')
  return {bin,binary}
}
