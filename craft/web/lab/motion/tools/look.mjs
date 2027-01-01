// Opens pages in the headless Chromium that Playwright left on this Mac, on the graphics card. One at a time; always closed again. After the presence study's tool.
//   const p=await browse({url,ready:'window.ready===true',w,h})        any page
//   const p=await open({c:'ciara-v7',light:'Window'})                   the playground, clock held
import {spawn} from 'node:child_process'
import {existsSync,mkdirSync,mkdtempSync,readdirSync,rmSync,writeFileSync} from 'node:fs'
import {homedir,tmpdir} from 'node:os'
import {join} from 'node:path'

const home=join(homedir(),'Library/Caches/ms-playwright'),shell=readdirSync(home).filter(d=>d.startsWith('chromium_headless_shell')).map(d=>join(home,d,'chrome-headless-shell-mac-arm64/chrome-headless-shell')).filter(existsSync).pop()
export const OUT=process.env.OUT??join(process.cwd(),'shots')
// Others edit files while we film; without the server's own client a page stays as it was opened.
const QUIET='export const createHotContext=()=>({accept(){},acceptExports(){},dispose(){},prune(){},on(){},off(){},send(){},invalidate(){},decline(){},data:{}});export const updateStyle=()=>{};export const removeStyle=()=>{};export const injectQuery=x=>x'
const nap=ms=>new Promise(r=>setTimeout(r,ms))

export async function browse({url,ready,w=720,h=960,patience=300}){
  mkdirSync(OUT,{recursive:true})
  const dir=mkdtempSync(join(process.env.TMPDIR??tmpdir(),'look-')),browser=spawn(shell,['--headless','--use-angle=metal','--enable-gpu','--ignore-gpu-blocklist','--remote-debugging-port=0','--mute-audio','--hide-scrollbars',`--window-size=${w},${h}`,'--user-data-dir='+dir,'about:blank'],{stdio:['ignore','ignore','pipe']})
  const end=()=>{try{browser.kill()}catch{}setTimeout(()=>{try{rmSync(dir,{recursive:true,force:true})}catch{}},300)}
  process.on('exit',end)
  for(const s of ['SIGINT','SIGTERM'])process.on(s,()=>process.exit(1))
  let text='';const port=await new Promise((yes,no)=>{browser.stderr.on('data',d=>{text+=d;const m=text.match(/ws:\/\/[^\s]+/);if(m)yes(m[0])});browser.on('exit',()=>no(new Error('the browser did not start: '+text.slice(0,400))));setTimeout(()=>no(new Error('no answer from the browser')),15000)})
  const ws=new WebSocket(port);await new Promise((yes,no)=>{ws.onopen=yes;ws.onerror=no})
  let id=0;const wait=new Map(),errors=[]
  const send=(method,params={},sessionId)=>new Promise((yes,no)=>{const k=++id;wait.set(k,[yes,no,method]);ws.send(JSON.stringify({id:k,method,params,sessionId}))})
  ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id){const [yes,no,name]=wait.get(m.id)??[];wait.delete(m.id);m.error?no?.(new Error(name+': '+m.error.message)):yes?.(m.result)}
    else if(m.method==='Fetch.requestPaused')send('Fetch.fulfillRequest',{requestId:m.params.requestId,responseCode:200,responseHeaders:[{name:'Content-Type',value:'application/javascript'}],body:Buffer.from(QUIET).toString('base64')},m.sessionId).catch(()=>{})
    else if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails.exception?.description??m.params.exceptionDetails.text)
    else if(m.method==='Runtime.consoleAPICalled'&&m.params.type==='error')errors.push(m.params.args.map(a=>a.value??a.description).join(' ').slice(0,600))}
  const {targetId}=await send('Target.createTarget',{url:'about:blank'}),{sessionId}=await send('Target.attachToTarget',{targetId,flatten:true}),S=(m,p)=>send(m,p,sessionId)
  await S('Page.enable');await S('Runtime.enable');await S('Emulation.setDeviceMetricsOverride',{width:w,height:h,deviceScaleFactor:1,mobile:false})
  await S('Fetch.enable',{patterns:[{urlPattern:'*@vite/client*'}]})
  const nav=await S('Page.navigate',{url})
  if(nav.errorText){ws.close();end();throw new Error(`Could not open ${url} (${nav.errorText})`)}
  // js: an expression, or {…} for the body of an async function
  const run=async(js,ms=120000)=>{const r=await S('Runtime.evaluate',{expression:js.trimStart().startsWith('{')?`(async()=>${js})()`:js,awaitPromise:true,returnByValue:true,timeout:ms});if(r.exceptionDetails)throw new Error(r.exceptionDetails.exception?.description??r.exceptionDetails.text);return r.result.value}
  const until=async(js,s=240)=>{for(let i=0;i<s*5;i++){if(await run(js).catch(()=>false))return;await nap(200)}throw new Error('waited in vain for '+js+'\n'+errors.slice(-4).join('\n'))}
  const close=async()=>{try{ws.close()}catch{}end();await nap(400)}
  try{await until(ready,patience)}catch(e){await close();throw e}
  const grab=async(quality=88)=>Buffer.from((await S('Page.captureScreenshot',{format:'jpeg',quality,optimizeForSpeed:true})).data,'base64')
  return {run,until,errors,send:S,grab,close,save:(name,data)=>{const f=join(OUT,name);writeFileSync(f,data);return f}}
}

export async function open({c='ciara-v7',light='Window',only='',page='playground',w=720,h=960,extra=''}={}){
  const url=`http://127.0.0.1:${process.env.THRUM_VIEWER_PORT??5173}/lab/${page}.html?c=${c}&light=${light}&keep=1&bare=1&tier=desk&clock=held${/fine=/.test(extra)?'':'&fine='+(process.env.FINE??2)}${only?'&only='+only:''}${extra}`
  const p=await browse({url,w,h,ready:`!!(window.play?.stage&&(${page==='playground'?"document.getElementById('load')?.hidden":'true'})&&[...play.features.list.values()].length&&[...play.features.list.values()].every(f=>!/loading|waiting/.test(f.state)))`})
  // Nobody is photographed undressed: underwear in the body itself, or the stage's suit, or clothes.
  const dressed=()=>p.run(`(()=>{const u=play.stage.uniforms,l=play.features.list;return !!(u.suitKept?.value===1||u.suit?.value===1||l.get('clothing')?.state==='on')})()`)
  await p.run('play.hold(true)')
  const shot=async(name,quality=88)=>{if(!await dressed())throw new Error('not dressed: no picture');return p.save(name,await p.grab(quality))}
  return {...p,shot,state:()=>p.run(`[...play.features.list.values()].map(f=>f.topic+':'+f.state+(f.note?' ('+f.note+')':'')).join('  ')`)}
}
