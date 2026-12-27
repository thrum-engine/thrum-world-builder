// This file is also the entire launcher in a standalone game. Node builtins only.
import {createServer} from 'node:http'
import {join,dirname,extname,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {once} from 'node:events'
import {createReadStream,readFileSync,lstatSync,statSync,realpathSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const entry=fileURLToPath(import.meta.url)
export const program=['plants.bin','client.js','world.js','valley.js','valley_bg.wasm','scene.json','settings.json']
// wasm-bindgen writes inline JavaScript to a crate-specific subdirectory.
// Only serve modules named by the verified build, including on nested mounts.
export const isSnippet=name=>/^snippets\/[A-Za-z0-9_-]+-[a-f0-9]{16}\/inline[0-9]+\.js$/.test(name)
export function programFiles(files){
  return [...program,...Object.keys(files).filter(isSnippet).sort()]
}
export const maps=['floor.f32','walk.json','water.bin']
const html='<!doctype html><meta charset="utf-8"><title>Loading Thrum…</title><style>body{margin:0;display:grid;place-items:center;height:100dvh;background:#101414;color:#e3eadc;font:16px system-ui}canvas{display:block;max-width:100%;max-height:100dvh;object-fit:contain;outline:none}</style><canvas tabindex="0"></canvas><script src="/client.js" type="module"></script>'
const byHash=/^\/cas\/([0-9a-f]{64})$/
const byPatch=/^\/scatter\/([0-9a-f]{64})\.bin$/
const checksum=path=>createHash('sha256').update(readFileSync(path)).digest('hex')

function counters(){
  return {detailPages:0,detailBytes:0,requests:0,products:0,productBytes:0,deliveredBytes:0,bodyBytes:0}
}
function send(res,path,obj,traffic){
  const hash=byHash.test(path)
  const {file,br}=obj
  const length=statSync(file).size,size=obj.size??length
  const mime={'.json':'application/json','.js':'text/javascript','.wasm':'application/wasm'}[extname(path)]
  traffic.requests++;traffic.deliveredBytes+=size;traffic.bodyBytes+=length
  if(byPatch.test(path)){traffic.detailPages++;traffic.detailBytes+=size}
  if(hash){traffic.products++;traffic.productBytes+=size}
  if(br){
    res.setHeader('Content-Encoding','br')
    if(hash||byPatch.test(path))res.setHeader('Cache-Control','private, max-age=31536000, immutable')
  }
  res.writeHead(200,{'Content-Type':mime||'application/octet-stream','Content-Length':length})
  const reader=createReadStream(file)
  reader.on('error',()=>res.destroy())
  res.once('close',()=>reader.destroy())
  reader.pipe(res)
}

// For games with their own HTTP server. The game owns the origin and
// top-level routing. Only files verified against this package are visible.
function mount(prefix,files){
  assert(/^\/(?:[A-Za-z0-9_~-][A-Za-z0-9_.~-]*\/)+$/.test(prefix),'Use a game path like /worlds/river-bend/')
  const traffic=counters()
  function handle(req,res){
    if(!req.url?.startsWith(prefix))return false
    const end=code=>{res.writeHead(code);res.end();return true}
    if(req.method!=='GET'||req.headers['sec-fetch-site']==='cross-site')return end(403)
    const raw=req.url.split('?',1)[0]
    const path=raw.slice(prefix.length-1)
    const obj=files.get(path)
    if(!obj)return end(404)
    res.setHeader('Cross-Origin-Resource-Policy','same-origin')
    res.setHeader('X-Content-Type-Options','nosniff')
    res.setHeader('Cache-Control','no-store')
    try{send(res,path,obj,traffic)}
    catch{if(res.headersSent)res.destroy();else return end(500)}
    return true
  }
  handle.traffic=traffic
  return handle
}

export async function loopback(lookup,port=0){
  assert(Number.isSafeInteger(port)&&port>=0&&port<65536,'Use a port between 0 and 65535')
  const traffic=counters()
  const server=createServer((req,res)=>{
    const end=code=>{res.writeHead(code);res.end()}
    try{
      const host='127.0.0.1:'+server.address().port
      if(req.method!=='GET'||req.headers.host!==host||req.headers['sec-fetch-site']==='cross-site')return end(403)
      const u=new URL(req.url,'http://'+host)
      if(u.origin!=='http://'+host)return end(403)
      const path=u.pathname
      res.setHeader('Cross-Origin-Resource-Policy','same-origin')
      res.setHeader('X-Content-Type-Options','nosniff')
      res.setHeader('Cache-Control','no-store')
      if(path==='/'){
        res.setHeader('Content-Security-Policy',"default-src 'self'; style-src 'unsafe-inline'; script-src 'self' 'wasm-unsafe-eval'; frame-ancestors 'none'")
        res.writeHead(200,{'Content-Type':'text/html;charset=utf-8'})
        return res.end(html)
      }
      if(path==='/favicon.ico')return end(204)
      const hash=byHash.exec(path)?.[1]
      const obj=lookup(path,hash,u.searchParams.get('portable')==='1')
      if(!obj||!statSync(obj.file,{throwIfNoEntry:false})?.isFile())return end(404)
      send(res,path,obj,traffic)
    }catch{if(!res.headersSent)end(400);else res.destroy()}
  })
  server.listen(port,'127.0.0.1')
  await once(server,'listening')
  return {server,traffic,url:'http://127.0.0.1:'+server.address().port}
}

export function openPackage(dir){
  const root=realpathSync(dir)
  function local(name){
    const path=join(root,name)
    assert(lstatSync(path).isFile()&&realpathSync(path)===path,'Unexpected path '+name)
    return path
  }
  const receipt=JSON.parse(readFileSync(local('product.json'),'utf8'))
  assert(receipt.format==='grove-web-v1'&&receipt.config.portable,'Expected a portable Grove game')
  const verified=['serve.mjs','README.md','index.json']
  if(Object.hasOwn(receipt.files,'THRUM-ASSETS-LICENSE.txt'))verified.push('THRUM-ASSETS-LICENSE.txt')
  for(const name of verified)
    assert.equal(checksum(local(name)),receipt.files[name],'Changed file '+name)
  const data=JSON.parse(readFileSync(local('index.json'),'utf8'))
  const snippets=receipt.snippets??[]
  assert(Array.isArray(snippets)&&snippets.every(name=>typeof name==='string'&&isSnippet(name)),'Unexpected WebAssembly module')
  const allowed=new Set(['head',...program,...maps,...snippets].map(k=>'/'+k))
  const files=new Map()
  for(const [path,{hash,size}] of Object.entries(data)){
    assert(byHash.test(path)||byPatch.test(path)||allowed.has(path),'Unexpected path '+path)
    assert(/^[a-f0-9]{64}$/.test(hash)&&Number.isSafeInteger(size)&&size>0,'Invalid game index')
    const name='payload/'+hash+'.br',file=local(name)
    assert.equal(receipt.files[name],hash,'Unlisted file '+path)
    assert.equal(checksum(file),hash,'Damaged file '+path)
    files.set(path,{file,br:true,size})
  }
  const required=receipt.module?program:program.filter(k=>k!=='world.js')
  for(const name of ['head',...required,...maps.slice(0,2),...snippets])assert(files.has('/'+name),'Missing file '+name)
  assert(files.has('/cas/'+receipt.portableHead),'Missing game manifest')
  return {dir:root,report:receipt,start:port=>loopback(path=>files.get(path),port),
    mount:prefix=>{assert(files.has('/world.js'),'Re-export this world for use in another game');return mount(prefix,files)}}
}
if(process.argv[1]&&resolve(process.argv[1])===entry){
  const game=openPackage(dirname(entry))
  const {url}=await game.start(Number(process.argv[2]??0))
  console.log(game.report.config.title+' · Thrum WebGPU\nOpen '+url+' in Chrome. Press Ctrl+C here to stop.')
}

