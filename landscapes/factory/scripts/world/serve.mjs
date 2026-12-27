import {createServer} from 'node:http'
import {appendFileSync,readFileSync,existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {resolve,dirname,join,basename,extname} from 'node:path'
import {bakeBanks} from './banks.mjs'
import {generate} from './export.mjs'
const repo=fileURLToPath(new URL('../../../',import.meta.url))
const recipe=resolve(process.argv[2]||join(repo,'examples/world/world.json'))
const dir=dirname(recipe), root=process.env.WORLD_OUTPUT
  ? resolve(process.env.WORLD_OUTPUT) : join(repo,'tmp/worlds',basename(dir))
const web=join(repo,'factory/viewers/world')
const port=Number(process.env.PORT||5743), host='127.0.0.1:'+port
const notes=join(dir,'feedback.jsonl')
let current, previous
function rebuild(){
  const next=generate(recipe,root)
  const habitat=join(dir,'habitat.json')
  if(existsSync(habitat)){
    const {manifest,path}=bakeBanks(next,habitat)
    next.report.banks=manifest
    next.bankPath=path
  }
  if(current && (current.folder!==next.folder || current.report.banks?.id!==next.report.banks?.id)) previous=current
  current=next
  console.log(current.folder)
}
rebuild()
const files={'/banks.js':join(web,'banks.js'),'/habitat.mjs':join(repo,'factory/scripts/world/habitat.mjs'),'/':join(web,'index.html'),'/scene.js':join(web,'scene.js'),'/style.css':join(web,'style.css'),
  '/three.js':join(repo,'factory/node_modules/three/build/three.module.js'),
  '/terrain.mjs':join(repo,'factory/scripts/world/terrain.mjs')}
if(existsSync(join(dir,'reference.png')))files['/reference.png']=join(dir,'reference.png')
const types={'.html':'text/html','.css':'text/css','.mjs':'text/javascript','.js':'text/javascript','.png':'image/png','.json':'application/json'}
createServer(async(req,res)=>{
  res.setHeader('Cache-Control','no-store')
  const send=(code,data)=>{res.writeHead(code,{'Content-Type':'application/json'});res.end(JSON.stringify(data))}
  if(req.headers.host!==host) return send(403,'Local access only')
  try{
    if(req.method==='POST'){
      if(req.headers.origin!=='http://'+host || req.headers['content-type']!=='application/json') return send(403,'Invalid origin')
      if(req.url==='/refresh'){rebuild();return send(200,current.report.revision)}
      if(req.url!=='/notes') return send(404,'Unknown route')
      let body=''
      req.setEncoding('utf8')
      for await(const part of req){body+=part;if(body.length>6000)return send(413,'Too long')}
      const {revision,text,point,camera}=JSON.parse(body)
      if(![current,previous].some(b=>b&&b.report.revision===revision))return send(409,'Refresh view')
      if(typeof text!=='string'||!text.trim()||text.length>800||
        ![point,camera].every((v,i)=>Array.isArray(v)&&v.length===[3,5][i]&&v.every(Number.isFinite)))return send(400,'Invalid note')
      const entry={revision,time:new Date().toISOString(),point,camera,text:text.trim()}
      appendFileSync(notes,JSON.stringify(entry)+'\n')
      return send(201,entry)
    }
    if(req.method!=='GET')return send(405,'GET only')
    if(req.url==='/notes')return send(200,existsSync(notes)?readFileSync(notes,'utf8').trim().split('\n').filter(Boolean).map(s=>JSON.parse(s)):[])
    if(req.url==='/state')return send(200,{current:current.report,previous:previous?.report,reference:!!files['/reference.png']})
    let path=files[req.url]
    for(const b of [current,previous].filter(Boolean)){
      const tile=req.url.match(/^\/banks\/([a-f0-9]{16})\/(-?\d+_-?\d+)\.json$/)
      if(tile && b.report.banks?.id===tile[1] && Object.hasOwn(b.report.banks.tiles,tile[2]))
        path=join(b.bankPath,tile[2]+'.json')
      for(const f of Object.keys(b.report.hashes))if(req.url==='/'+b.report.revision+'/'+f)path=join(b.folder,f)
    }
    if(typeof path!=='string')return send(404,'Unknown file')
    const data=readFileSync(path)
    res.writeHead(200,{'Content-Type':types[extname(path)]||'application/octet-stream'})
    res.end(data)
  }catch(e){console.error(e.message);send(400,'Check input and server log')}
}).listen(port,'127.0.0.1',()=>console.log('http://'+host))
