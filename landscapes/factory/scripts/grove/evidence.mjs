// Optional local capture runner. The offline compiler never needs a browser.
// Supply PLAYWRIGHT_PATH when the package is installed outside Node's search path.
import {createRequire} from 'node:module'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {once} from 'node:events'
import {spawn} from 'node:child_process'
import {mkdirSync,writeFileSync,readFileSync,renameSync,existsSync,readdirSync} from 'node:fs'
import assert from 'node:assert/strict'
import {serve} from './serve.mjs'
import {save,sha,fileHash,repo} from './files.mjs'
import {read} from './read.mjs'
import sharp from 'sharp'

const name=s=>s.toLowerCase().replace(/[^a-z0-9]+/g,'-')
const require=createRequire(import.meta.url)
function stats(values){
  const n=values.length,list=[...values].sort((a,b)=>a-b)
  return Object.fromEntries([['median',.5],['p95',.95],['max',1]].map(([k,q])=>[k,+list[Math.ceil(q*n)-1].toFixed(3)]))
}
const screenshot=async (page,options)=>{
  const {data,info}=await page.evaluate(async opts=>{
    const info=await window.grove.arrive({...opts,sync:true})
    const data=document.querySelector('canvas').toDataURL('image/png').split(',')[1]
    return {data,info}
  },options)
  return {bytes:Buffer.from(data,'base64'),info}
}
async function replay(page,site,out,rate,mode,duration){
  const raw=await page.evaluate(async ([count,mode,duration])=>{
    const rows=[],g=window.grove
    for(let i=0;i<15;i++)await g.arrive({[mode]:i*.05,sync:true,reset:i===0})
    for(let i=0;i<count;i++){
      const before=performance.now()
      const from=g.lib.pages.center
      const s=await g.arrive({[mode]:duration*i/(count-1),sync:true,reset:i===0})
      const ms=performance.now()-before
      rows.push({time:s.seconds,ms,center:g.lib.pages.center,changed:from!==g.lib.pages.center,pose:s.pose,visible:s.visible,shadows:s.cast,swaps:s.swaps,levels:s.levels,passes:s.measures})
    }
    return rows
  },[rate*duration,mode,duration])
  writeFileSync(join(out,mode==='roam'?'roam.json':'walk.json'),JSON.stringify(raw))
  const summary=span=>({
    samples:span.length,waitMs:stats(span.map(r=>r.ms)),visible:stats(span.map(r=>r.visible)),transitions:stats(span.map(r=>r.swaps)),
    passes:Object.fromEntries(['main','reflection','depth'].map(k=>[k,{
      draws:stats(span.map(r=>r.passes[k].calls)),triangles:stats(span.map(r=>r.passes[k].triangles))}]))
  })
  return {description:'Three.js WebGL2. CPU time from placement update to synchronous pixel read, including GPU wait and waiting for newly requested cells on crossings. One shadow, mirror and main pass plus composite per sample. No video encoding or browser presentation included.',
    all:summary(raw),within:summary(raw.filter(r=>!r.changed)),crossings:raw.filter(r=>r.changed).map(({time,ms,center})=>({time,ms,center}))}
}
async function movie(page,out,rate,width,height,mode,duration){
  // A fixed timeline decouples cinematic pacing from encoding and machine load.
  const path=join(out,mode==='roam'?'roam.mp4':'walk.mp4')
  const enc=spawn('ffmpeg',['-hide_banner','-v','error','-y','-f','image2pipe','-c:v','mjpeg','-framerate',String(rate),'-i','pipe:0',
    '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
    '-an','-vcodec','libx264','-threads','3','-preset','fast','-crf','15','-movflags','+faststart',path+'.tmp.mp4'],{stdio:['pipe','ignore','inherit']})
  const done=once(enc,'close')
  try{
    for(let i=0;i<rate*duration;i++){
      const data=await page.evaluate(async ([i,n,mode,duration])=>{
        await window.grove.arrive({[mode]:duration*i/(n-1),reset:i===0})
        return document.querySelector('canvas').toDataURL('image/jpeg',.974).split(',')[1]
      },[i,rate*duration,mode,duration])
      if(!enc.stdin.write(Buffer.from(data,'base64')))await once(enc.stdin,'drain')
    }
    enc.stdin.end()
    assert.equal((await done)[0],0,'ffmpeg did not finish')
    renameSync(path+'.tmp.mp4',path)
    return {renderer:'Three.js WebGL2',width,height,frames:duration*rate,fps:rate,seconds:duration,sha256:fileHash(path)}
  }finally{if(enc.exitCode==null)enc.kill()}
}
async function interactions(page){
  const record=await page.evaluate(async()=>{
    const g=window.grove,{world,layout,state}=g.lib.scene,pages=g.lib.pages
    const canvas=document.querySelector('canvas')
    async function shot(options){
      const f=await g.arrive({t:4,daylight:0,climate:0,breeze:1,sync:true,...options})
      const b=await new Promise(r=>canvas.toBlob(r))
      const code=await crypto.subtle.digest('SHA-256',await b.arrayBuffer())
      const hash=Array.from(new Uint8Array(code),v=>v.toString(16).padStart(2,'0')).join('')
      return {hash,main:f.measures.main,center:pages.center,pose:f.pose}
    }
    const hasLog=!!g.place('windfall')
    const {origin:[x,z],width,length}=world.grid
    const visit=(u,v)=>shot({stand:[x+u*width,z+v*length,33,-7]})
    const trip=async()=>{
      await visit(.8,.19);await visit(.38,.47);await visit(.15,.83)
    }
    const start=await visit(.28,.44)
    await trip()
    const finish=await visit(.28,.44)
    const home=await shot({mark:'Opening',t:0})
    const water=await shot({mark:'Opening',t:1.75})
    const again=await shot({mark:'Opening',t:0})
    let log,cut
    if(hasLog){
      const inspect=()=>shot({mark:'Woodland'})
      const first=await inspect()
      g.toggleLog()
      const hidden=await inspect()
      await trip()
      const returned=await inspect()
      g.toggleLog()
      const restored=await inspect()
      log={first,hidden,returned,restored}
    }
    if(state){
      const p=g.place(state.id)
      const inspect=async()=>{
        const frame=await shot({stand:[p.x-.93,p.z-3.64,163,-3]})
        const [a,b]=state.log.start,[c,d]=state.log.end
        const safe=(x,z)=>g.walkable(x,z,x+.018,z)
        const probes=[safe(p.x+.74,p.z),safe((a+c)/2,(b+d)/2),safe(p.x,p.z)]
        return {...frame,probes}
      }
      const first=await inspect()
      g.toggleCut()
      const hidden=await inspect()
      await trip()
      const returned=await inspect()
      g.toggleCut()
      const restored=await inspect()
      cut={first,hidden,returned,restored}
    }
    return {travel:{start,finish},log,cut,move:water.hash!==home.hash,held:home.hash===again.hash,
      stream:{...pages.metrics,pages:Object.keys(layout.index).length},error:g.study.gl.getError()}
  })
  assert.equal(record.error,0)
  assert(record.move&&record.held,'Frozen or non-repeatable camera')
  assert(record.stream.evicted>0&&record.stream.peak<=25&&!record.stream.failed,'Invalid residency')
  assert.deepEqual(record.travel.start,record.travel.finish)
  for(const key of ['log','cut']){
    const edit=record[key]
    if(!edit)continue
    assert.notEqual(edit.first.hash,edit.hidden.hash,key+' invisible')
    assert.deepEqual(edit.first,edit.restored,key+' undo changed output')
    assert.deepEqual(edit.hidden,edit.returned,key+' did not persist')
  }
  if(record.cut){
    assert.deepEqual(record.cut.first.probes,[false,true,false])
    assert.deepEqual(record.cut.hidden.probes,[true,false,false])
  }
  return record
}
export async function collect(products,id,output,{width=1280,height=720,benchmark=0,video=0,stills=true,scale=1,mode='route',duration=20}={}){
  const lib=read(products,id),out=join(output,id)
  assert(['route','roam'].includes(mode)&&Number.isInteger(duration)&&duration>=1)
  if(mode==='roam'||!lib.scene.walk)assert(lib.scene.roam,'No automatically surveyed path was found')
  mkdirSync(out,{recursive:true})
  const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright')
  const server=serve(products,0)
  await once(server,'listening')
  let browser
  const issues=[]
  try{
    browser=await chromium.launch({channel:process.env.GROVE_BROWSER||'chrome',headless:true,
      args:['--enable-gpu','--disable-background-timer-throttling']})
    const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1})
    page.on('pageerror',e=>issues.push(e.message))
    page.on('console',m=>{if(m.type()==='error')issues.push(m.text())})
    const origin='http://127.0.0.1:'+server.address().port
    const t=performance.now()
    await page.goto(origin+'/?capture&site='+id+'&scale='+scale)
    await page.waitForFunction(()=>window.grove||!document.querySelector('#status').textContent.startsWith('Loading'),null,{timeout:60000})
    const init=await page.evaluate(()=>window.grove?.state||document.querySelector('#status').textContent)
    assert(init?.device,String(init))
    const localStartupMs=Math.round(performance.now()-t)
    const folder=join(repo,'factory/viewers/grove')
    const reviewer=Object.fromEntries(readdirSync(folder).sort().map(f=>[f,fileHash(join(folder,f))]))
    const result={renderer:'Three.js r170, WebGL2',source:lib.descriptor,reviewer,device:init.device,
      browser:browser.version(),hdr:init.hdr,width:init.width,height:init.height,localStartupMs,stills:{}}
    console.log(id,init.device,localStartupMs+' ms to first draw submission')
    result.interactions=await interactions(page)
    result.timeline={mode,duration}
    if(benchmark){
      result.benchmark=await replay(page,id,out,benchmark,mode,duration)
      console.log('Readback ms',result.benchmark.all.waitMs)
    }
    if(stills){
      const shots=lib.scene.views.map(v=>[name(v.name),{mark:v.name}])
      const local=lib.scene.walk?'Trail':'Opening'
      shots.push(['local-day',{mark:local,daylight:1}],['opening-rain',{mark:'Opening',climate:1}],
        ['local-snow',{mark:local,climate:2}],['mid-walk',{[mode]:duration/2}],['end-walk',{[mode]:duration}])
      if(lib.scene.roam)shots.push(['survey-start',{roam:0}],['survey-bank',{roam:14}],['survey-back',{roam:17,reverse:true}])
      if(id==='river-bend')shots.push(['bank-day',{mark:'Bank',daylight:1}],['shingle-day',{mark:'Shingle',daylight:1}])
      for(const [key,camera] of shots){
        const {bytes,info}=await screenshot(page,{daylight:0,climate:0,breeze:1,t:camera.route??camera.roam??3,...camera,reset:true})
        const image=await sharp(bytes).stats()
        assert(image.channels.slice(0,3).some(c=>c.stdev>6),'Blank frame '+key)
        writeFileSync(join(out,key+'.png'),bytes)
        result.stills[key]={...info,sha256:sha(bytes),settings:camera}
      }
    }
    if(video){
      await page.evaluate(m=>window.grove.arrive({daylight:0,climate:0,breeze:1,[m]:0,reset:true}),mode)
      result.video=await movie(page,out,video,init.width,init.height,mode,duration)
    }
    assert.deepEqual(issues,[])
    const report=video&&!stills?'movie.json':benchmark&&!stills?'bench.json':'captures.json'
    save(join(out,report),result)
    return result
  }finally{
    await browser?.close()
    server.close()
  }
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  assert(process.argv.length>=5,'Usage: node evidence.mjs <products> <site> <output> [options-json]')
  await collect(resolve(process.argv[2]),process.argv[3],resolve(process.argv[4]),JSON.parse(process.argv[5]||'{}'))
}

