// Assemble only the assets an actual portable device will request. The
// runtime package is a private local playtest, separate from the SDK.
import {join,basename} from 'node:path'
import {execFileSync} from 'node:child_process'
import {mkdirSync,writeFileSync,readFileSync,readdirSync,lstatSync} from 'node:fs'
import {brotliCompressSync,brotliDecompressSync,constants} from 'node:zlib'
import assert from 'node:assert/strict'
import {tools,repo,sources,json,publish,sha,fileHash,stamp,save} from './files.mjs'
import {programFiles,isSnippet,maps,openPackage} from './browser-server.mjs'
const server=join(tools,'browser-server.mjs')
const archive=join(tools,'distribution/archive.py')
const hashRE=/^[a-f0-9]{64}$/

export function productType(bytes){
  const magic=bytes.subarray(0,8).toString('ascii')
  if(magic==='THRMMESH')return 'mesh'
  if(magic==='THRMMANI')return 'manifest'
  assert.equal(bytes.subarray(0,12).toString('hex'),'ab4b5458203230bb0d0a1a0a','Unexpected browser product')
  const format=bytes.readUInt32LE(12)
  if([37,43].includes(format))return 'rgba'
  assert([145,146,157,158].includes(format),'Unknown KTX2 format')
  return 'unused'
}
function playGuide(config,wet){
  return ['# '+config.title+' · Thrum WebGPU','',
    'This private playtest runs from a local folder. You need Node.js 22+ and Chrome with hardware WebGPU.',
    'Unpack it, open a terminal in this folder and run `node serve.mjs`. Open the printed address in Chrome.',
    'The first load compiles shaders and prepares the landscape. Keep this terminal open while playing.',
    'Press Ctrl+C in the terminal to stop. No credentials, engine checkout or package installation are needed.','',
    'Walk with WASD, hold Shift to run and use the arrow keys to look around.',
    'Click the view to lock the mouse. Escape releases it. Press R to return to the start.','',
    'Steep slopes, '+(wet?'deep water, ':'')+'solid obstacles and the terrain boundary limit movement.',
    'The landscape loads on entry. Foliage detail changes with distance.'+
      (config.scatter?' Small ground details stream from this local server as you walk.':''),'',
    'The package selects RGBA8 and allows '+(config.textureLimit/1048576)+' MiB for textures'+(config.scatter?', including live ground cover':'')+'.',
    'That allowance excludes render targets, geometry, staging buffers and WebAssembly memory.','',
    'The asset notice is in THRUM-ASSETS-LICENSE.txt. Check the game, engine and dependency notices before distribution.','',
    '## Use in your browser game','',
    'On your Node server, import openPackage from ./serve.mjs. Call openPackage(folder).mount("/worlds/sample/") once.',
    'The returned function takes (req, res). If it returns true the request is handled. Keep your normal origin policy.',
    'In the browser import openWorld from /worlds/sample/world.js and await openWorld(canvas).',
    'Your game owns its camera, input and frame clock. The module sets the canvas resolution.',
    'Use world.opening for the first eye and target. Call world.camera(eye, target, verticalFovDegrees) and world.frame(elapsedMs).',
    'A busy frame returns false. Call world.close() to release the running world before leaving.',
    'Use world.ground.support(x, z) and world.ground.advance(foot, dx, dz) for foot positions. An invalid move returns undefined.',
    'Inspect world.status() occasionally for rendering and streaming diagnostics.',''].join('\n')
}
function regular(path){
  assert(lstatSync(path).isFile(),'Expected a regular file '+basename(path))
  return readFileSync(path)
}
export async function exportBrowser(game,base,tar=true){
  const {id,config,packageId,webAssembly,portableHead}=game.report
  assert(config.portable,'Export with --fallback to target all supported devices')
  assert(/^[a-z0-9_-]+$/.test(id)&&hashRE.test(portableHead))
  const notice=regular(join(sources,'LICENSE')),digestNotice=sha(notice)
  assert.equal(digestNotice,json(join(repo,'assets.lock.json')).sha256['sources/LICENSE'],'Unverified asset notice')
  const key=stamp([packageId,portableHead,!!game.channel,digestNotice,fileHash(server),fileHash(join(tools,'browser-export.mjs')),process.versions.brotli])
  const dir=join(base,'browser','exports',id+'-web-'+key)
  const report=await publish(dir,async path=>{
    const files={},index={}
    const write=(name,raw)=>{
      writeFileSync(join(path,name),raw,{flag:'wx'})
      files[name]=sha(raw)
    }
    write('serve.mjs',regular(server))
    write('README.md',playGuide(config,game.channel))
    write('THRUM-ASSETS-LICENSE.txt',notice)
    mkdirSync(join(path,'payload'))
    const counts={mesh:0,manifest:0,rgba:0,unused:0}
    let decoded=0,encoded=0
    const store=(name,raw)=>{
      assert(!index[name]&&raw.length>0)
      const bytes=brotliCompressSync(raw,{params:{[constants.BROTLI_PARAM_QUALITY]:5}})
      assert(bytes.length>0&&brotliDecompressSync(bytes).equals(raw),'Compression changed '+name)
      const hash=sha(bytes),file='payload/'+hash+'.br'
      if(!files[file])write(file,bytes)
      index[name]={hash,size:raw.length}
      encoded+=bytes.length;decoded+=raw.length
    }
    const program=programFiles(game.report.files)
    for(const name of program){
      const raw=regular(join(game.dir,name))
      assert.equal(sha(raw),game.report.files[name],'Changed browser program '+name)
      store('/'+name,raw)
    }
    for(const name of maps)if(name!=='water.bin'||game.channel)
      store('/'+name,regular(join(game.source,name)))
    if(game.cover)for(const [name,hash] of Object.entries(game.cover.product.files)){
      assert(hashRE.test(hash)&&name===hash+'.bin')
      const raw=regular(join(game.cover.root,name))
      assert.equal(sha(raw),hash)
      store('/scatter/'+name,raw)
    }
    const head=regular(join(game.fallback,'HEAD'))
    assert(head.subarray(0,8).toString()==='THRMHEAD'&&head.subarray(24,56).toString('hex')===portableHead,'Wrong publication')
    store('/head',head)
    const cas=join(game.fallback,'cas')
    for(const prefix of readdirSync(cas).sort()){
      if(!/^[a-f0-9]{2}$/.test(prefix))continue
      assert(lstatSync(join(cas,prefix)).isDirectory())
      for(const hash of readdirSync(join(cas,prefix)).sort()){
        if(!hashRE.test(hash))continue
        assert(hash.startsWith(prefix))
        const raw=regular(join(cas,prefix,hash)),kind=productType(raw)
        counts[kind]++
        if(kind==='manifest')assert.equal(hash,portableHead)
        if(kind!=='unused')store('/cas/'+hash,raw)
      }
    }
    assert.equal(counts.manifest,1)
    assert.equal(counts.unused,2*counts.rgba)
    save(join(path,'index.json'),index)
    files['index.json']=fileHash(join(path,'index.json'))
    return {format:'grove-web-v1',module:'world.js',id,key,packageId,webAssembly:{revision:webAssembly.revision,binary:webAssembly.binary},
      config,portableHead,counts,snippets:program.filter(isSnippet),requests:Object.keys(index).length,decoded,encoded,files}
  })
  openPackage(dir)
  const result={id,dir,key,packageId,counts:report.counts,requests:report.requests,decoded:report.decoded,encoded:report.encoded}
  if(!tar)return result
  const file=dir+'.tar.gz'
  execFileSync('python3',[archive,dir,file,'web'])
  const digest=fileHash(file)
  writeFileSync(file+'.sha256',digest+'  '+basename(file)+'\n')
  return {...result,file,bytes:lstatSync(file).size,sha256:digest}
}
