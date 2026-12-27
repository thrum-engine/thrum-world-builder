import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,mkdirSync,rmSync,writeFileSync,readFileSync,copyFileSync,symlinkSync,renameSync} from 'node:fs'
import {program,programFiles,maps,openPackage} from './browser-server.mjs'
import {exportBrowser,productType} from './browser-export.mjs'
import {sha,json,save,fileHash,sources} from './files.mjs'
import {brotliDecompressSync} from 'node:zlib'

function ktx(kind){
  const block=Buffer.alloc(24)
  Buffer.from('ab4b5458203230bb0d0a1a0a','hex').copy(block)
  block.writeUInt32LE(kind,12)
  return block
}
function fixture(t){
  const dir=mkdtempSync(join(tmpdir(),'grove-web-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const put=(name,data)=>{writeFileSync(join(dir,name),data);return sha(data)}
  const files=Object.fromEntries(program.map(k=>[k,put(k,'payload of '+k)]))
  for(const name of maps)put(name,'fixture '+name)
  put('secrets.txt','should stay private')
  const cas=data=>{
    const hash=sha(data),prefix='cas/'+hash.slice(0,2)
    mkdirSync(join(dir,prefix),{recursive:true})
    put(prefix+'/'+hash,data)
    return hash
  }
  const portableHead=cas('THRMMANI fixture')
  cas('THRMMESH example')
  for(const kind of [43,145,157])cas(ktx(kind))
  const head=Buffer.alloc(56)
  head.write('THRMHEAD');head.write(portableHead,24,'hex');put('HEAD',head)
  const config={title:'Bend',textureLimit:64<<20,portable:true}
  return {dir,channel:false,fallback:dir,source:dir,report:{id:'river-bend',packageId:'unit-grove',portableHead,
    files,config,webAssembly:{revision:'test'}}}
}
test('the offline browser export is repeatable and contains only the portable generation',async t=>{
  const game=fixture(t)
  const a=await exportBrowser(game,game.dir,true)
  const b=await exportBrowser(game,join(game.dir,'second'),true)
  assert.equal(a.sha256,b.sha256)
  assert.deepEqual(a.counts,{mesh:1,manifest:1,rgba:1,unused:2})
  assert.equal(a.requests,program.length+maps.length+3)
  const index=json(join(a.dir,'index.json'))
  assert(!index['/water.bin']&&!index['/secrets.txt']&&!index['/cas/'+sha(ktx(145))])
  for(const name of program){
    const row=index['/'+name]
    const raw=brotliDecompressSync(readFileSync(join(a.dir,'payload',row.hash+'.br')))
    assert.equal(raw.length,row.size)
    assert.equal(sha(raw),game.report.files[name])
  }
  assert.throws(()=>productType(ktx(144)),/Unknown/)
  assert.throws(()=>productType(Buffer.alloc(56)),/Unexpected/)
  await assert.rejects(exportBrowser({...game,report:{...game.report,config:{portable:false}}},game.dir),/fallback/)
})
test('playtest instructions reflect actual water and carry the pinned asset notice outside the web root',async t=>{
  const game=fixture(t)
  const dry=await exportBrowser(game,game.dir,false)
  const wet=await exportBrowser({...game,channel:true},game.dir,false)
  assert.notEqual(wet.key,dry.key)
  assert.doesNotMatch(readFileSync(join(dry.dir,'README.md'),'utf8'),/river|bank|water|valley/i)
  assert.match(readFileSync(join(wet.dir,'README.md'),'utf8'),/deep water/)
  const name='THRUM-ASSETS-LICENSE.txt',file=join(wet.dir,name)
  const index=json(join(wet.dir,'index.json'))
  assert(index['/water.bin']&&!index['/'+name])
  assert.equal(fileHash(file),fileHash(join(sources,'LICENSE')))
  writeFileSync(file,'edited notice')
  assert.throws(()=>openPackage(wet.dir),/Changed file THRUM-ASSETS-LICENSE/)
})
test('inline wasm-bindgen modules travel with the game and remain required after relocation',async t=>{
  const game=fixture(t),folder='snippets/thrum-app-6900351f07c2a841'
  const module=folder+'/inline0.js',content='export const ready=true'
  mkdirSync(join(game.dir,folder),{recursive:true})
  writeFileSync(join(game.dir,module),content)
  game.report.files[module]=sha(content)
  const names=programFiles({...game.report.files,'snippets/../private.js':'','snippets/help.txt':'',
    [folder+'/unrelated.js']:'',[folder+'/../inline0.js']:''})
  assert.deepEqual(names,[...program,module])
  const {dir}=await exportBrowser(game,game.dir,false)
  const pkg=openPackage(dir),indexFile=join(dir,'index.json'),index=json(indexFile)
  assert.deepEqual(pkg.report.snippets,[module])
  const hash=index['/'+module].hash
  assert.equal(brotliDecompressSync(readFileSync(join(dir,'payload',hash+'.br'))).toString(),content)
  delete index['/'+module]
  save(indexFile,index)
  pkg.report.files['index.json']=fileHash(indexFile)
  save(join(dir,'product.json'),pkg.report)
  assert.throws(()=>openPackage(dir),/Missing file/)
  writeFileSync(join(game.dir,module),'changed')
  await assert.rejects(exportBrowser(game,join(game.dir,'changed'),false),/Changed browser program/)
})
test('relocation rejects damaged payloads and index paths outside the game',async t=>{
  const game=fixture(t)
  const {dir}=await exportBrowser(game,game.dir,false)
  const indexFile=join(dir,'index.json'),product=join(dir,'product.json')
  const data=json(indexFile),info=json(product)
  const first=join(dir,'payload',data['/client.js'].hash+'.br')
  renameSync(first,first+'.safe')
  copyFileSync(join(dir,'README.md'),first)
  assert.throws(()=>openPackage(dir),/Damaged/)
  renameSync(first+'.safe',first)
  openPackage(dir)
  save(indexFile,{...data,'/../secrets.txt':data['/client.js']})
  assert.throws(()=>openPackage(dir),/Changed/)
  info.files['index.json']=fileHash(indexFile)
  save(product,info)
  assert.throws(()=>openPackage(dir),/Unexpected path/)
  if(process.platform!=='win32'){
    renameSync(indexFile,indexFile+'.safe')
    symlinkSync(indexFile+'.safe',indexFile)
    assert.throws(()=>openPackage(dir),/Unexpected path/)
  }
})

test('nested game mounts only serve verified payloads and keep unrelated routes free',async t=>{
  const game=fixture(t)
  const {dir}=await exportBrowser(game,game.dir,false)
  const pkg=openPackage(dir)
  for(const name of ['/','/../','/level','/assets//','/a/../'])assert.throws(()=>pkg.mount(name),/game path/)
  const handle=pkg.mount('/games/assets/forest/')
  const req=(url,method='GET',origin='same-origin')=>({url,method,headers:{'sec-fetch-site':origin}})
  const code=[]
  const res={writeHead:value=>code.push(value),end:()=>{}}
  assert.equal(handle(req('/games/play/'),res),false)
  for(const path of ['secrets.txt','product.json','index.json','../world.js','%2e%2e/world.js','/world.js','serve.mjs']){
    assert.equal(handle(req('/games/assets/forest/'+path),res),true)
    assert.equal(code.pop(),404)
  }
  handle(req('/games/assets/forest/head','POST'),res)
  assert.equal(code.pop(),403)
  handle(req('/games/assets/forest/head','GET','cross-site'),res)
  assert.equal(code.pop(),403)
  assert.equal(handle.traffic.requests,0)
})

