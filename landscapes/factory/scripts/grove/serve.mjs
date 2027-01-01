import {createServer} from 'node:http'
import {join,resolve,extname} from 'node:path'
import {readFileSync,createReadStream,appendFileSync,readdirSync,statSync,existsSync} from 'node:fs'
import {repo,tools,json} from './files.mjs'
import {pathToFileURL} from 'node:url'

const viewer=join(repo,'factory/viewers/grove'),three=join(repo,'factory/node_modules/three')
const files={
  '/':join(viewer,'index.html'),'/three.js':join(three,'build/three.module.min.js'),
  '/loaders/GLTFLoader.js':join(three,'examples/jsm/loaders/GLTFLoader.js'),
  '/meshopt.js':join(repo,'factory/node_modules/meshoptimizer/meshopt_decoder.module.js'),
  '/utils/BufferGeometryUtils.js':join(three,'examples/jsm/utils/BufferGeometryUtils.js'),
  '/terrain.mjs':join(tools,'../world/terrain.mjs'),'/habitat.mjs':join(tools,'../world/habitat.mjs'),
  '/scripts/world/habitat.mjs':join(tools,'../world/habitat.mjs'),'/scripts/world/terrain.mjs':join(tools,'../world/terrain.mjs'),
  '/scripts/world/deck.mjs':join(tools,'../world/deck.mjs'),
  '/stream.mjs':join(tools,'stream.mjs'),'/pages.mjs':join(tools,'pages.mjs'),
  '/plant-lod.mjs':join(tools,'plant-lod.mjs'),
  '/grove/math.mjs':join(tools,'math.mjs'),'/grove/mesh.mjs':join(tools,'mesh.mjs'),
  '/grove/cone.mjs':join(tools,'cone.mjs'),'/grove/buttress.mjs':join(tools,'buttress.mjs'),'/grove/wood.mjs':join(tools,'wood.mjs'),'/world/terrain.mjs':join(tools,'../world/terrain.mjs')
}
const mime={'.html':'text/html','.css':'text/css','.mjs':'text/javascript','.js':'text/javascript','.png':'image/png','.jpg':'image/jpeg','.json':'application/json','.gltf':'model/gltf+json','.glb':'model/gltf-binary'}
export function serve(out,port=5746){
  const host='127.0.0.1'
  function catalogue(){
    return readdirSync(out).filter(f=>/^[a-z][a-z0-9-]+\.json$/.test(f))
      .map(f=>json(join(out,f))).filter(p=>p?.id&&p.site&&p.kit).map(p=>({...p,name:json(join(out,p.site,'scene.json')).name}))
  }
  const server=createServer(async (req,res)=>{
    const send=(status,value)=>{res.writeHead(status,{'Content-Type':'application/json','Cache-Control':'no-store'});res.end(JSON.stringify(value))}
    try{
      const origin='http://'+host+':'+server.address().port
      if(req.headers.host!==origin.slice(7))return send(403,'Local access only')
      const url=new URL(req.url,origin),path=url.pathname
      if(path==='/pins'&&req.method==='POST'){
        if(req.headers.origin!==origin||req.headers['content-type']!=='application/json')return send(403,'Check origin')
        let text=''
        req.setEncoding('utf8')
        for await(const part of req){text+=part;if(text.length>4096)return send(413,'Pin too long')}
        const {id,site,pose,note,light,time,wind,weather,cut,logHidden,hit}=JSON.parse(text)
        if(!catalogue().some(c=>c.id===id&&c.site===site)||!Array.isArray(pose)||pose.length!==5||
          !pose.every(Number.isFinite)||typeof note!=='string'||!note.trim()||note.length>800||!Number.isFinite(light))return send(400,'Invalid pin')
        if(hit!==undefined){
          if(!['sky','water','asset','ground','horizon'].includes(hit?.kind)||
            ![time,weather,wind].every(Number.isFinite)||!Array.isArray(hit?.pixel)||!hit.pixel.every(Number.isFinite))return send(400,'Invalid observation')
        }
        appendFileSync(join(out,'pins.ndjson'),JSON.stringify({id,site,pose,note,light,time,wind,weather,cut,logHidden,hit})+'\n')
        return send(200,true)
      }
      if(req.method!=='GET')return send(405,'GET only')
      if(path==='/list')return send(200,catalogue())
      if(path==='/pins'){
        const f=join(out,'pins.ndjson')
        return send(200,existsSync(f)?readFileSync(f,'utf8').trim().split('\n').filter(Boolean).map(s=>JSON.parse(s)):[])
      }
      let file=files[path]
      if(/^\/[a-z][a-z-]+\.(js|css)$/.test(path))file??=join(viewer,path.slice(1))
      const product=/^\/data\/((?:kit|site|area)-[a-f0-9]{20})\/([A-Za-z0-9-]+(?:\.[a-zA-Z0-9]+)+)$/.exec(path)
      if(product&&Object.hasOwn(json(join(out,product[1],'product.json')).files,product[2]))file=join(out,product[1],product[2])
      if(!file||!statSync(file).isFile())return send(404,'Unknown file')
      res.writeHead(200,{'Content-Type':mime[extname(file)]||'application/octet-stream',
        ...(extname(file)==='.gz'?{'Content-Encoding':'gzip'}:{}),'Content-Length':statSync(file).size,'Cache-Control':product?'private, max-age=86400, immutable':'no-store'})
      createReadStream(file).on('error',()=>res.destroy()).pipe(res)
    }catch(error){send(error.code==='ENOENT'?404:400,'Could not serve this request')}
  })
  server.listen(port,host,()=>console.log('Grove review http://'+host+':'+server.address().port+'/'))
  return server
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  if(!process.argv[2])throw Error('Usage: node serve.mjs <output> [port]')
  serve(resolve(process.argv[2]),Number(process.argv[3]||5746))
}

