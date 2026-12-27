// Only the generated game and verified store are visible on loopback.
import {join,resolve} from 'node:path'
import {mkdirSync,mkdtempSync,writeFileSync} from 'node:fs'
import {loopback,programFiles,maps,openPackage} from './browser-server.mjs'
import {exportBrowser} from './browser-export.mjs'
import {once} from 'node:events'
import {createRequire} from 'node:module'
import sharp from 'sharp'
import assert from 'node:assert/strict'
import {save,fileHash} from './files.mjs'
import {encode} from './film.mjs'
import {residentEstimate} from './browser-fit.mjs'
import {record,labelLive} from './browser-record.mjs'
import {webTiming} from './browser-timing.mjs'
import {packageBrowser} from './browser-pack.mjs'
export async function serveGame(game,port=0){
  const files=new Map()
  for(const name of programFiles(game.report.files))files.set('/'+name,join(game.dir,name))
  if(game.cover)for(const name of Object.keys(game.cover.product.files))
    files.set('/scatter/'+name,join(game.cover.root,name))
  if(game.probe)files.set('/scene.json',game.probe)
  for(const name of maps)if(name!=='water.bin'||game.channel)files.set('/'+name,join(game.source,name))
  return loopback((path,hash,portable)=>{
    const store=portable?game.fallback:game.store
    const file=hash?join(store,'cas',hash.slice(0,2),hash):path==='/head'?join(store,'HEAD'):files.get(path)
    return file?{file}:null
  },port)
}

export async function webTest(game,site,out,mode,flags){
  const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||'playwright')
  const browser=await chromium.launch({channel:process.env.GROVE_BROWSER||'chrome',headless:true,args:['--enable-gpu']})
  const messages=[],errors=[]
  const start=performance.now()
  try{
    const page=await browser.newPage({viewport:{width:1280,height:720}})
    page.on('console',message=>{
      const value=message.text().slice(0,2048)
      if(message.type()==='info')console.log(value.slice(0,1000))
      if(messages.length<150)messages.push({type:message.type(),value})
      if(['error','warning'].includes(message.type())&&messages.length<18)console.error(value.slice(0,456))
    })
    page.on('pageerror',err=>{errors.push(err.stack||String(err));console.error(String(err).slice(0,580))})
    page.on('requestfailed',r=>errors.push(r.url()+' '+r.failure()?.errorText))
    page.on('response',r=>{if(r.status()>=400)errors.push(r.url()+' '+r.status())})
    await page.goto(site.url+'/?capture='+mode,{timeout:60000})
    const meta=await page.evaluate(async()=>{
      let timer
      const cutoff=new Promise((_,bad)=>{timer=setTimeout(()=>bad(Error('Browser startup exceeded six minutes')),360000)})
      const v=await Promise.race([window.valley,cutoff])
      clearTimeout(timer)
      return {startup:v.startup,shots:v.shots,fov:v.fov}
    })
    save(join(out,'startup.json'),meta)
    const {environment,first}=meta.startup
    console.log(JSON.stringify({profile:environment.profile,adapter:first.adapter,first:first.draw,totalMs:meta.startup.total}))
    const images=[]
    const capture=async (action,...values)=>{
      const {image,status,clock}=await page.evaluate(async ([name,args])=>{
        const v=await window.valley;return v[name](...args)
      },[action,values])
      const file=String(images.length).padStart(5,'0')+'.png',dest=join(out,file)
      const data=Buffer.from(image,'base64')
      const stats=mode!=='film'||!images.length?await sharp(data).stats():null
      const {width,height}=await sharp(data).metadata()
      assert.deepEqual([width,height],first.extent)
      if(stats)assert(stats.channels.slice(0,3).some(c=>c.stdev>6),'Empty game capture')
      writeFileSync(dest,data)
      images.push({file,sha256:fileHash(dest),name:action==='view'?meta.shots[values[0]]:action,values,clock,status})
    }
    let timing,recording,hold=0
    if(mode!=='film')await capture('view',0,16)
    if(mode==='film'){
      const frames=(flags.duration||42)*30
      assert(frames>=120&&frames<=3600,'Capture 4–120 seconds')
      await page.evaluate(async()=>{await (await window.valley).view(0,14)})
      hold=Math.min(75,Math.floor(frames*.22))
      for(let i=0;i<frames;i++){
        await capture('record',i===hold)
        if(i%90===0)console.log('Frame '+i+' of '+frames)
      }
    }else if(mode==='measure'){
      const count=flags.benchmark??960
      assert(Number.isSafeInteger(count)&&count>=2&&count<=12000,'Choose 2–12000 callbacks')
      const walk=!!flags.walk
      const run=flags.record?await record(page,count,walk,out):
        await page.evaluate(async ([count,walk])=>(await window.valley).travel(count,!walk),[count,walk])
      recording=run.recording
      assert(!walk||run.pace==='walk','Install a build supporting regular walking speed')
      // The governor reports only adaptive changes. Keep the actual fixed
      // scale and the selected foliage profile with the measured route.
      const {percent,adaptive,detail}=game.report.config
      if(percent!==undefined)run.render={percent,adaptive:!!adaptive,detail:detail?.variant??null}
      save(join(out,'measure.json'),{world:game.report.config.world,renderer:'Thrum / Chrome WebGPU',...run})
      timing=webTiming(run)
      await capture('capture')
    }else{
      await capture('view',0,9)
      for(let i=1;i<meta.shots.length;i++)await capture('view',i,10)
      await capture('manual',['KeyW','KeyD'],29)
      await capture('manual',['KeyW','ArrowRight'],19)
    }
    const last=images.at(-1).status
    const config=game.report.config,profile=environment.profile
    const capacity=Math.max(first.wasmCapacity,timing?.peakWasmCapacity??0,...images.map(s=>s.status.wasmCapacity))
    const textures=residentEstimate(last.draw,config.usage?.[profile])
    const budget={profile,webAssemblyCapacity:capacity,limit:config.textureLimit,meshLimit:config.meshLimit,stagedLimit:config.upload,
      cooker:config.payload[profile],textures,resident:textures.estimate??textures.reported,
      crownTextures:textures.crown,mesh:last.draw.geometryBytes,
      peakCopy:Math.max(...meta.startup.uploads.map(r=>r.bytes),last.draw.maxCopy),peakStaging:last.draw.stagingBytes}
    if(last.cover){
      const cover=last.cover
      budget.cover=cover
      budget.geometryWithCover=budget.mesh+cover.peakBytes+cover.fixedBuffers
      budget.texturePayloadWithCover=budget.cooker+cover.extraTextures
      if(budget.resident!=null)budget.resident+=cover.extraTextures
      budget.peakCopy=Math.max(budget.peakCopy,cover.maxUpload+48)
      assert(cover.maxUpload+48<=config.scatter.reserve)
    }
    const issues=[]
    if(timing?.unsupportedSteps>0||timing?.physics?.unsupportedSteps>0)issues.push('Player lost ground contact')
    if(timing?.physics?.blocked>0)issues.push('Player route was obstructed')
    if(budget.peakCopy>config.upload)issues.push('Peak upload exceeded game allowance')
    if(last.cover?.error)issues.push(last.cover.error)
    if((budget.geometryWithCover??budget.mesh)>config.meshLimit)issues.push('Mesh buffers exceeded game allowance')
    if(Math.max(budget.resident??0,budget.texturePayloadWithCover??0)>config.textureLimit)issues.push('Sampled textures exceeded game allowance')
    if(errors.length||messages.some(m=>m.type==='error'))issues.push('The browser emitted errors')
    if(!last.ready||!last.draw.generation)issues.push('No drawn generation')
    if(/swiftshader|llvmpipe|software/i.test(first.adapter))issues.push('Software device')
    const report={scatter:config.scatter,renderer:'Thrum / Chrome WebGPU',mode,package:game.report.packageId,
      ...(game.probe?{diagnostic:true}:{}),
      standalone:game.report.format==='grove-web-v1'?game.report.key:null,
      version:browser.version(),engine:game.report.webAssembly.revision,startupMs:meta.startup.total,adapter:first.adapter,
      ...(mode==='measure'?{hash:fileHash(join(out,'measure.json'))}:{}),
      budget,issues,traffic:site.traffic,images,timing,recording,elapsedMs:performance.now()-start}
    save(join(out,'receipt.json'),report)
    let video
    if(recording)video=await labelLive(out,config,report,recording)
    if(mode==='film'){
      const pose=images.map(({status:v,clock},i)=>{
        if(i){
          const p=images[i-1]
          assert.equal(v.presented,p.status.presented+1)
          assert(Math.abs(clock-p.clock-1000/30)<.001)
        }
        assert(v.player.grounded)
        return {eye:v.eye,at:v.at,submission:v.presented,simulationUs:Math.round(clock*1000),travelM:v.player.travelM}
      })
      const motion={world:config.world,fov:meta.fov,renderer:report.renderer,mode:'Chrome WebGPU',frames:images.length,
        fps:30,fpsSimulation:60,engineRevision:report.engine,descriptor:report.package,walkFrames:images.length-hold,holdFrames:hold,
        travelM:last.player.travelM,flowFrames:images.filter(v=>v.status.water?.flow).length,source:fileHash(join(out,'receipt.json')),pose}
      save(join(out,'motion.json'),motion)
      const movie=await encode(out,join(out,'video'),config.title)
      video=movie.video
    }
    return {out,video,renderer:report.renderer,version:report.version,adapter:report.adapter,images:images.length,
      profile,budget,issues,measured:timing?.presentIntervals,stops:timing?.physics?.stops,
      travel:timing?.final.player.travelM??last.player.travelM}
  }finally{
    save(join(out,'events.json'),{messages,errors,traffic:site.traffic})
    await browser.close()
  }
}
export async function browserRun(root,id,base,mode,flags){
  assert(['serve','inspect','measure','package','film','export','isolate'].includes(mode),'Choose serve, inspect, measure, isolate, film, package or export')
  assert(mode==='measure'||!flags.record&&!flags.walk,'Use --record and --walk with browser measure')
  assert(mode==='isolate'||!flags.cases,'Use --cases with browser isolate')
  const offline=flags.against?openPackage(resolve(flags.against)):null
  if(offline){
    assert.equal(offline.report.id,id,'Package for another world')
    assert(!flags.settings&&!flags.light&&!flags.views&&!flags['still-air']&&!flags['no-flow-bands']&&!flags.fallback&&!['package','export','isolate'].includes(mode),'A standalone game has fixed settings')
  }
  const game=offline??await packageBrowser(root,id,base,mode,flags)
  if(mode==='isolate'){
    const {isolate}=await import('./browser-lab.mjs')
    return isolate(game,base,flags,serveGame,webTest)
  }
  if(mode==='export')return exportBrowser(game,base)
  if(mode==='package')return {id,dir:game.dir,packageId:game.report.packageId,cost:game.report.config}
  const site=await (offline?game.start(flags.port):serveGame(game,flags.port))
  if(mode==='serve'){
    console.log('Thrum WebGPU '+site.url)
    await once(site.server,'close')
    return {id,stopped:true}
  }
  const folder=join(base,'browser','sessions',game.report.packageId)
  mkdirSync(folder,{recursive:true})
  const out=mkdtempSync(join(folder,mode+'-'))
  console.log('Thrum WebGPU evidence '+out)
  try{return await webTest(game,site,out,mode,flags)}
  finally{site.server.close();site.server.closeAllConnections()}
}
