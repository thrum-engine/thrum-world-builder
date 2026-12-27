// Games own their art. References stay relative to the game, including in
// receipts. Check bytes before a kit cache hit so a silent repaint cannot
// accidentally reuse the previous artwork.
import {isAbsolute,join,relative,resolve,sep} from 'node:path'
import {constants,copyFileSync,readFileSync,realpathSync,statSync} from 'node:fs'
import assert from 'node:assert/strict'
import {tools,stamp,sha,publish,fileHash,sources} from './files.mjs'
import {texturePeriod} from './texture-period.mjs'
export const groundRoles=['duff','moss','gravel','gneiss','needles','basalt','riverstone']
const channels=['base','normal','orm']
const object=x=>x&&typeof x==='object'&&!Array.isArray(x)
const relativeFile=name=>typeof name==='string'&&/^[^\\:\0]+\.(png|jpe?g|webp)$/i.test(name)
  &&!isAbsolute(name)&&name.split('/').every(v=>v&&v!=='.'&&v!=='..')
const digest=s=>typeof s==='string'&&/^[a-f0-9]{64}$/.test(s)
export function validateLayer(role,o){
  assert(groundRoles.includes(role),'Unknown layer '+role)
  assert(object(o),'Invalid material for '+role)
  const {source:s}=o
  if(typeof s==='string')assert(/^[a-z][a-z0-9-]{0,62}$/.test(s),'Invalid retained source for '+role)
  else{
    assert(object(s)&&Object.keys(s).every(k=>['file','sha256','normal','orm','tileable','flipY'].includes(k)),'Expected a game image for '+role)
    for(const key of channels){
      if(key!=='base'&&!Object.hasOwn(s,key))continue
      const v=key==='base'?s:s[key]
      assert(object(v)&&relativeFile(v.file)&&digest(v.sha256)&&(key==='base'||Object.keys(v).length===2),'Pin a game-relative '+key+' image and SHA-256 for '+role)
    }
    if(Object.hasOwn(s,'tileable'))assert(typeof s.tileable==='boolean')
    if(Object.hasOwn(s,'flipY'))assert(s.normal&&typeof s.flipY==='boolean','flipY needs a tangent normal map')
    if(s.orm)assert(o.roughness===undefined,'The supplied ORM controls roughness')
  }
  const limits={gain:[.1,3],depth:[0,5],roughness:[.05,1]}
  for(const [k,v] of Object.entries(o))if(k!=='source'){
    if(k==='tint'){
      assert(Array.isArray(v)&&v.length===3&&v.every(n=>Number.isFinite(n)&&n>=.1&&n<=3),
        'Expected three colour gains between 0.1 and 3 for '+role)
      continue
    }
    if(k==='crop'){
      assert(Array.isArray(v)&&v.length===3&&v.every(n=>Number.isSafeInteger(n)&&n>=0&&n<=8192)&&v[2]>=16,
        'Expected [left, top, size] in source pixels for '+role)
      continue
    }
    const range=limits[k]
    assert(Array.isArray(range)&&Number.isFinite(v)&&v>=range[0]&&v<=range[1],'Invalid '+role+' '+k)
  }
}
function bytes(root,file){
  assert(relativeFile(file),'Use a PNG, JPEG or WebP path inside the game')
  const base=realpathSync(root),path=realpathSync(join(base,file))
  const rel=relative(base,path)
  assert(!isAbsolute(rel)&&rel!=='..'&&!rel.startsWith('..'+sep),'Material resolves outside the game')
  const info=statSync(path)
  assert(info.isFile()&&info.size>0&&info.size<=64*1024*1024,'Use a nonempty image up to 64 MiB')
  return readFileSync(path)
}
export function localLayer(root,source){
  if(typeof source==='string')return null
  assert(root,'Game material needs its project root')
  const data={}
  for(const key of channels){
    const ref=key==='base'?source:source[key]
    if(!ref)continue
    data[key]=bytes(root,ref.file)
    assert.equal(sha(data[key]),ref.sha256,'Material changed. Review and re-pin '+ref.file)
  }
  return data
}
export function pinLayer(root,role,paths,options={}){
  assert(paths.length>0&&paths.length<=3,'Supply base colour and optionally a tangent normal and an ORM image')
  const refs=paths.map(path=>{
    if(path==='-')return null
    const file=relative(resolve(root),resolve(root,path)).split(sep).join('/')
    return {file,sha256:sha(bytes(root,file))}
  })
  const [base,normal,orm]=refs
  assert(base,'Base colour required')
  const source={...base,...(normal&&{normal}),...(orm&&{orm})}
  if(options.tileable)source.tileable=true
  if(options.flipY)source.flipY=true
  const layer=options.crop?{source,crop:options.crop}:{source}
  validateLayer(role,layer)
  return layer
}
// A new seed, species or lighting test should reuse the expensive cut and
// channel conversion independently of the rest of the kit.
export async function publishLayer(out,role,layer,source,local,destination){
  validateLayer(role,layer)
  const {material,tileSizes}=await import('./materials.mjs')
  const {default:sharp}=await import('sharp')
  const size=tileSizes[role]
  const files=['materials','layers','math','texture-period'].map(f=>fileHash(join(tools,f+'.mjs')))
  const key='material-'+stamp([role,size,source,layer,files,process.version,sharp.versions])
  const dir=join(out,'materials',key)
  const record=await publish(dir,async path=>{
    const report=await material(path,role,size,null,layer,local)
    report.period={source:await texturePeriod(local?.base??join(sources,layer.source+'.png')),
      tile:await texturePeriod(join(path,role+'.jpg'))}
    const names=['.jpg','.normal.jpg','.orm.jpg'].map(s=>role+s)
    return {key,role,report,files:Object.fromEntries(names.map(name=>[name,fileHash(join(path,name))]))}
  })
  if(destination)for(const name of Object.keys(record.files)){
    copyFileSync(join(dir,name),join(destination,name),constants.COPYFILE_FICLONE|constants.COPYFILE_EXCL)
  }
  return {dir,...record}
}
