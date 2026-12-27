// Exercise a moved production delivery in a different site's own canvas.
// Requires Chrome with working WebGPU and Playwright, no engine checkout.
import {createServer} from 'node:http'
import {once} from 'node:events'
import {createRequire} from 'node:module'
import {pathToFileURL,fileURLToPath} from 'node:url'
import {resolve,join} from 'node:path'
import {createHash} from 'node:crypto'
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const [folder,destination,layer]=process.argv.slice(2)
assert(folder&&destination,'node browser-game.mjs <web export folder> <new directory>')
const dir=resolve(folder),out=resolve(destination)
mkdirSync(out)
const save=(name,data)=>writeFileSync(join(out,name+'.json'),JSON.stringify(data,null,2)+'\n')
const {openPackage}=await import(pathToFileURL(join(dir,'serve.mjs')))
const pkg=openPackage(dir),prefix='/levels/field-station/',sendWorld=pkg.mount(prefix)
const controller=readFileSync(fileURLToPath(new URL('./ranger.mjs',import.meta.url)))
const hash=bytes=>createHash('sha256').update(bytes).digest('hex')
const html='<!doctype html><meta charset="utf-8"><title>Field Station</title><body style="margin:0"><canvas hidden width="1" height="1"></canvas><canvas id="viewport"></canvas><script src="/game.js" type="module"></script>'
const server=createServer((req,res)=>{
  const reply=(status,type,body)=>{res.writeHead(status,{'Content-Type':type});res.end(body)}
  if(req.headers.host!=='127.0.0.1:'+server.address().port||req.headers['sec-fetch-site']==='cross-site')return reply(403,'text/plain')
  if(sendWorld(req,res))return
  if(layer&&/^\/encounters\/(?:sites\.mjs|index\.json|cell-\d+-\d+\.json)$/.test(req.url)){
    const data=readFileSync(join(layer,req.url.slice('/encounters/'.length)))
    return reply(200,req.url.endsWith('.mjs')?'text/javascript':'application/json',data)
  }
  if(req.url==='/field/')return reply(200,'text/html',html)
  if(req.url==='/game.js')return reply(200,'text/javascript',controller)
  return reply(req.url==='/favicon.ico'?204:404,'text/plain')
})
const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||'playwright')
const errors=[],requests=[],samples=[]
let browser
try{
  server.listen(0,'127.0.0.1')
  await once(server,'listening')
  browser=await chromium.launch({channel:process.env.GROVE_BROWSER||'chrome',headless:true,args:['--enable-gpu']})
  const page=await browser.newPage({viewport:{width:1280,height:720}})
  page.on('pageerror',e=>errors.push(String(e.stack||e)))
  page.on('requestfailed',q=>errors.push(q.url()+' '+q.failure()?.errorText))
  page.on('response',r=>{
    requests.push(new URL(r.url()).pathname)
    if(r.status()>=400)errors.push(r.url()+' '+r.status())
  })
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,600))})
  await page.goto('http://127.0.0.1:'+server.address().port+'/field/')
  const start=await page.evaluate(async()=>{
    const station=await Promise.race([window.fieldStation,new Promise((_,fail)=>setTimeout(()=>fail(Error('Load timed out')),360000))])
    return {...station.verify(),title:document.title,decoy:document.querySelector('canvas').width,globalDriver:'valley' in window}
  })
  save('startup',start)
  assert.equal(start.decoy,1)
  assert.equal(start.title,'Field Station')
  assert(!start.globalDriver&&start.rejectsOutside&&start.rejectsLargeMove&&start.rejectsNaN)
  let sites
  if(layer){
    sites=await page.evaluate(async()=>{
      const station=await window.fieldStation
      const {openSites}=await import('/encounters/sites.mjs')
      const points=await openSites()
      return station.checkSites(points)
    })
    assert.equal(sites.world,pkg.report.id)
    assert(sites.accepted>0&&sites.reloaded>0)
    assert.equal(sites.appeared,sites.accepted+sites.rejected.length)
    assert.equal(sites.duplicate,0)
    assert(sites.maxGroundError<.001&&sites.maxWaterError<.001)
  }
  for(const steps of [0,30,60,90,120]){
    const r=await page.evaluate(async n=>(await window.fieldStation).advance(n),steps)
    const file='station-'+String(steps).padStart(3,'0')+'.png'
    const bytes=await page.locator('#viewport').screenshot({path:join(out,file)})
    samples.push({...r,file,sha256:hash(bytes)})
    save('frames',samples)
    console.log(JSON.stringify({id:r.id,steps,metres:r.metres,foot:r.foot,presented:r.presented,cover:r.cover?.active}))
    assert.equal(r.steps,steps)
    assert.equal(r.id,pkg.report.id)
    assert.equal(r.fov,63)
    assert.equal(r.contacts,steps)
    assert(r.ready&&r.draw.generation===1)
    assert.deepEqual(r.draw.errors,[])
    for(const [a,b] of [[r.eye,r.lens.eye],[r.at,r.lens.aim]])assert(a.every((q,i)=>Math.abs(q-b[i])<.0001))
  }
  const last=samples.at(-1)
  assert(last.metres>3&&last.metres<4)
  assert(last.cover.active>0&&!last.cover.error)
  assert(requests.includes(prefix+'world.js')&&requests.includes(prefix+'head'))
  assert(!requests.includes(prefix+'client.js')&&sendWorld.traffic.detailPages>0)
  assert(requests.every(p=>p.startsWith(prefix)||layer&&p.startsWith('/encounters/')||['/game.js','/field/','/favicon.ico'].includes(p)))
  assert(await page.evaluate(async()=>(await window.fieldStation).close()))
  assert.deepEqual(errors,[])
  const proof={game:'Field Station',world:last.id,renderer:'Thrum WebGPU',browser:browser.version(),
    adapter:last.browserAdapter,controller:hash(controller),sites,package:pkg.report.key,closed:true,traffic:sendWorld.traffic,
    deltaM:last.metres,contacts:last.contacts,foot:last.foot,frames:samples.map(q=>q.sha256)}
  save('proof',proof)
  console.log(JSON.stringify({ok:true,out,adapter:proof.adapter,traffic:proof.traffic}))
}finally{
  save('requests',{errors,requests})
  if(browser)await browser.close()
  server.close();server.closeAllConnections()
}

