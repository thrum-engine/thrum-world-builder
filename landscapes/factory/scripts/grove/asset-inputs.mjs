// Art may stay private indefinitely. Only a separate, explicit review of
// the exact game inputs can qualify them for a shared MIT kit.
import assert from 'node:assert/strict'
import {existsSync,readFileSync} from 'node:fs'
import {isAbsolute} from 'node:path'
import {local} from './project.mjs'
import {fileHash,json,sha,sourceIndex} from './files.mjs'
import {families} from './recipe.mjs'
import {SPECIES} from './species-registry.mjs'

export function assetInputs(root){
  const files={},stock={}
  function resolve(path){
    assert(typeof path==='string'&&!isAbsolute(path)&&!path.includes('\\')&&
      path.split('/').every(k=>k&&k!=='.'&&k!=='..'),'Use a game-relative asset file')
    return local(root,path)
  }
  function pin(path,hash){
    resolve(path)
    if(Object.hasOwn(files,path))assert.equal(files[path],hash,path+' changed during review')
    files[path]=hash
  }
  function read(path){
    const bytes=readFileSync(resolve(path))
    pin(path,sha(bytes))
    return bytes
  }
  function recipe(path,optional=false){
    if(optional&&!existsSync(local(root,path)))return {}
    return JSON.parse(read(path))
  }
  function include(ids){
    if(!ids.length)return
    for(const [id,entry] of Object.entries(sourceIndex(ids)))stock[id]=entry.sha256
  }
  function species(id){
    const s=SPECIES[id]
    assert(s,'Unknown species '+id)
    include(families[id].sources)
    const m=s.gameModule
    if(m){
      pin(m.path,m.sha256)
      for(const {source} of Object.values(m.groups))pin(source.file,source.sha256)
    }
  }
  function review(kind,id){
    for(const [path,digest] of Object.entries(files))
      assert.equal(fileHash(local(root,path)),digest,path+' changed during review')
    if(!Object.keys(files).length)return {license:'MIT',stock}
    const path='world/rights/'+kind+'/'+id+'.json'
    const file=local(root,path)
    if(!existsSync(file))return {license:null,stock,files,missing:path}
    const r=json(file)
    const text=v=>typeof v==='string'&&v.trim()&&v.length<=1024&&!/[\x00-\x1f]/.test(v)
    assert(r?.decision==='approved'&&r.license==='MIT'&&text(r.copyright)&&text(r.source),
      path+' needs an approved MIT decision, copyright and source')
    assert.deepEqual(r.files,files,path+' must cover the exact current input hashes')
    return {license:'MIT',stock,files,copyright:r.copyright,source:r.source,record:sha(JSON.stringify(r))}
  }
  return {pin,read,recipe,include,species,review}
}
