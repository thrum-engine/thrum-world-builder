// One Chromium driver for motion, speech and soft-body review on the Mac.
// Browse a supplied URL, or open the playground with its clock held.
import {spawn} from 'node:child_process'
import {existsSync,mkdirSync,mkdtempSync,readFileSync,readdirSync,rmSync,writeFileSync} from 'node:fs'
import {homedir,tmpdir} from 'node:os'
import {join,relative} from 'node:path'

function chromium(){
  const home=join(homedir(),'Library/Caches/ms-playwright')
  const shell=existsSync(home)&&readdirSync(home).filter(d=>d.startsWith('chromium_headless_shell-'))
    .sort((a,b)=>a.localeCompare(b,'en',{numeric:true}))
    .map(d=>join(home,d,'chrome-headless-shell-mac-arm64/chrome-headless-shell')).filter(existsSync).at(-1)
  if(!shell)throw Error('Cannot find Playwright’s headless Chromium for Apple silicon')
  return shell
}
export const OUT=process.env.OUT??join(process.cwd(),'shots')
// Others edit files while we film; without the server's own client a page stays as it was opened.
const QUIET='export const createHotContext=()=>({accept(){},acceptExports(){},dispose(){},prune(){},on(){},off(){},send(){},invalidate(){},decline(){},data:{}});export const updateStyle=()=>{};export const removeStyle=()=>{};export const injectQuery=x=>x'
const nap=ms=>new Promise(r=>setTimeout(r,ms))

function address(browser){
  return new Promise((resolve,reject)=>{
    let text=''
    const timer=setTimeout(()=>reject(Error('No answer from Chromium')),15000)
    browser.once('error',error=>{clearTimeout(timer);reject(error)})
    browser.once('exit',()=>{clearTimeout(timer);reject(Error('Chromium exited during startup. '+(text??'').slice(-400)))})
    browser.stderr.on('data',data=>{
      if(text===null)return
      text=(text+data).slice(-4096)
      const found=text.match(/DevTools listening on (ws:\/\/\S+)\s/)
      if(found){clearTimeout(timer);text=null;resolve(found[1])}
    })
  })
}

// The soft-body comparison can substitute earlier versions of selected files under /lab/.
export async function browse({url,ready,w=720,h=960,patience=300,instead='',seeded=false}){
  const shell=chromium()
  const others=new Map()
  if(instead)for(const f of readdirSync(instead,{recursive:true,withFileTypes:true})){
    if(f.isFile()){
      const file=join(f.parentPath,f.name)
      others.set('/lab/'+relative(instead,file),file)
    }
  }
  const dir=mkdtempSync(join(process.env.TMPDIR??tmpdir(),'look-')),browser=spawn(shell,['--headless','--use-angle=metal','--enable-gpu','--ignore-gpu-blocklist','--remote-debugging-port=0','--mute-audio','--hide-scrollbars',`--window-size=${w},${h}`,'--user-data-dir='+dir,'about:blank'],{stdio:['ignore','ignore','pipe']})
  const ended=new Promise(resolve=>browser.once('close',resolve))
  const remove=()=>rmSync(dir,{recursive:true,force:true,maxRetries:5,retryDelay:100})
  const exit=()=>{browser.kill('SIGKILL');remove()}
  const stop=()=>process.exit(1)
  process.once('exit',exit)
  for(const name of ['SIGINT','SIGTERM'])process.once(name,stop)
  let ws,closing
  const close=()=>closing??=(async()=>{
    ws?.close()
    browser.kill()
    const kill=setTimeout(()=>browser.kill('SIGKILL'),3000)
    await ended
    clearTimeout(kill)
    process.off('exit',exit)
    for(const name of ['SIGINT','SIGTERM'])process.off(name,stop)
    remove()
  })()
  try{
    ws=new WebSocket(await address(browser))
    await new Promise((yes,no)=>{ws.onopen=yes;ws.onerror=e=>no(e.error??Error('Cannot connect to Chromium'))})
    return await session({ws,url,ready,w,h,patience,others,seeded,close})
  }catch(error){await close();throw error}
}

async function session({ws,url,ready,w,h,patience,others,seeded,close}){
  let id=0
  const wait=new Map(),errors=[]
  const send=(method,params={},sessionId)=>new Promise((yes,no)=>{
    if(ws.readyState!==WebSocket.OPEN)return no(Error('Chromium disconnected'))
    const k=++id
    wait.set(k,{yes,no,method})
    ws.send(JSON.stringify({id:k,method,params,sessionId}))
  })
  ws.onclose=()=>{
    for(const request of wait.values())request.no(Error('Chromium disconnected during '+request.method))
    wait.clear()
  }
  const override=async({requestId,request},sessionId)=>{
    const path=new URL(request.url).pathname,file=others.get(path)
    if(!file&&path!=='/@vite/client')return send('Fetch.continueRequest',{requestId},sessionId)
    const type=!file||/\.m?js$/.test(file)?'application/javascript':/\.json$/.test(file)?'application/json':'application/octet-stream'
    const body=(file?readFileSync(file):Buffer.from(QUIET)).toString('base64')
    await send('Fetch.fulfillRequest',{requestId,responseCode:200,responseHeaders:[{name:'Content-Type',value:type}],body},sessionId)
  }
  ws.onmessage=e=>{
    const m=JSON.parse(e.data)
    if(m.id){
      const request=wait.get(m.id)
      if(!request)return
      wait.delete(m.id)
      if(m.error)request.no(Error(request.method+': '+m.error.message))
      else request.yes(m.result)
    }else if(m.method==='Fetch.requestPaused')override(m.params,m.sessionId).catch(error=>{errors.push(error.message);ws.close()})
    else if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails.exception?.description??m.params.exceptionDetails.text)
    else if(m.method==='Runtime.consoleAPICalled'&&m.params.type==='error')errors.push(m.params.args.map(a=>a.value??a.description).join(' ').slice(0,600))
  }
  const {targetId}=await send('Target.createTarget',{url:'about:blank'})
  const {sessionId}=await send('Target.attachToTarget',{targetId,flatten:true})
  const S=(m,p)=>send(m,p,sessionId)
  await S('Page.enable')
  await S('Runtime.enable')
  await S('Emulation.setDeviceMetricsOverride',{width:w,height:h,deviceScaleFactor:1,mobile:false})
  await S('Fetch.enable',{patterns:['*/@vite/client*',...[...others.keys()].map(path=>'*'+path+'*')].map(urlPattern=>({urlPattern}))})
  // Replay the same blinks in both runs. The comparison can reset the sequence with luck().
  if(seeded)await S('Page.addScriptToEvaluateOnNewDocument',{source:'{let s=1;window.luck=()=>{s=1};Math.random=()=>{s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296}}'})
  const nav=await S('Page.navigate',{url})
  if(nav.errorText)throw Error(`Could not open ${url} (${nav.errorText})`)
  const run=async(js,ms=120000)=>{
    const expression=js.trimStart().startsWith('{')?`(async()=>${js})()`:js
    const r=await S('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true,timeout:ms})
    if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description??r.exceptionDetails.text)
    return r.result.value
  }
  const until=async(js,s=240)=>{
    const end=Date.now()+s*1000
    while(Date.now()<end&&ws.readyState===WebSocket.OPEN){
      if(await run(js).catch(()=>false))return
      await nap(200)
    }
    throw Error('Could not confirm '+js+'\n'+errors.slice(-4).join('\n'))
  }
  await until(ready,patience)
  const grab=async(quality=88)=>Buffer.from((await S('Page.captureScreenshot',{format:'jpeg',quality,optimizeForSpeed:true})).data,'base64')
  const save=(name,data)=>{mkdirSync(OUT,{recursive:true});const f=join(OUT,name);writeFileSync(f,data);return f}
  return {run,until,errors,send:S,grab,close,save}
}

export async function open({c='',light='Window',only='',page='playground',w=720,h=960,extra='',instead,seeded}={}){
  mkdirSync(OUT,{recursive:true})
  const base='http://127.0.0.1:'+(process.env.THRUM_VIEWER_PORT??5173)
  const query=new URLSearchParams({c,light,keep:1,bare:1,tier:'desk',clock:'held'})
  if(!/[?&]fine=/.test(extra))query.set('fine',process.env.FINE??2)
  if(only)query.set('only',only)
  const url=base+'/lab/'+page+'.html?'+query+extra
  const p=await browse({url,w,h,instead,seeded,ready:`!!(window.play?.stage&&(${page==='playground'?"document.getElementById('load')?.hidden":'true'})&&play.features.list.size&&[...play.features.list.values()].every(f=>!/loading|waiting/.test(f.state)))`})
  try{
    await p.run('play.hold(true)')
    const shot=async(name,quality=88)=>{
      const dressed=await p.run(`{
        const s=play.stage,u=s.uniforms
        return !!(u.suitKept?.value===1||u.suit?.value===1||play.features.list.get('clothing')?.state==='on'||s.body?.geometry.attributes._basewear?.count)
      }`)
      if(!dressed)throw Error('Character needs a base layer before capture')
      return p.save(name,await p.grab(quality))
    }
    return {...p,shot,state:()=>p.run(`[...play.features.list.values()].map(f=>f.topic+':'+f.state+(f.note?' ('+f.note+')':'')).join('  ')`)}
  }catch(error){await p.close();throw error}
}
