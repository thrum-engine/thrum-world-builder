// Do the lips meet when the recording says so? Runs every line of a character frame by frame on the shared page, with teeth, contacts and moods on, and measures
// the drawn face. No picture is taken. Needs the page's server on 5173 and Playwright's headless Chromium; two to three minutes, 2 GB.
//   node web/lab/speech/check.mjs ciara-v8 [voice]     ends with 1 if a sound that shuts the lips leaves them open, if the lower lip stays LOOSE of the teeth, or if the page has errors

import {spawn} from 'node:child_process'
import {existsSync,mkdtempSync,readdirSync,rmSync} from 'node:fs'
import {homedir,tmpdir} from 'node:os'
import {join} from 'node:path'

const [id='ciara-v8',voice='']=process.argv.slice(2),home=join(homedir(),'Library/Caches/ms-playwright'),nap=ms=>new Promise(r=>setTimeout(r,ms))
const shell=readdirSync(home).filter(d=>d.startsWith('chromium_headless_shell')).map(d=>join(home,d,'chrome-headless-shell-mac-arm64/chrome-headless-shell')).filter(existsSync).pop()
const dir=mkdtempSync(join(tmpdir(),'lips-')),browser=spawn(shell,['--headless','--use-angle=metal','--enable-gpu','--ignore-gpu-blocklist','--remote-debugging-port=0','--mute-audio','--window-size=320,320','--user-data-dir='+dir,'about:blank'],{stdio:['ignore','ignore','pipe']})
process.on('exit',()=>{try{browser.kill()}catch{}try{rmSync(dir,{recursive:true,force:true,maxRetries:5,retryDelay:100})}catch{}})
for(const s of ['SIGINT','SIGTERM'])process.on(s,()=>process.exit(1))

let heard='',n=0;const waits=new Map(),errors=[]
const address=await new Promise((yes,no)=>{browser.stderr.on('data',d=>{heard+=d;const m=heard.match(/ws:\/\/\S+/);if(m)yes(m[0])});setTimeout(()=>no(new Error('The browser did not start.')),20000)})
const ws=new WebSocket(address);await new Promise(r=>{ws.onopen=r})
const send=(method,params={},sessionId)=>new Promise((yes,no)=>{waits.set(++n,[yes,no]);ws.send(JSON.stringify({id:n,method,params,sessionId}))})
ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id){const [yes,no]=waits.get(m.id)??[];waits.delete(m.id);m.error?no?.(new Error(m.error.message)):yes?.(m.result)}else if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails.exception?.description??m.params.exceptionDetails.text)}
const {targetId}=await send('Target.createTarget',{url:'about:blank'}),{sessionId}=await send('Target.attachToTarget',{targetId,flatten:true})
await send('Runtime.enable',{},sessionId);await send('Page.enable',{},sessionId)
await send('Page.navigate',{url:`http://127.0.0.1:5173/lab/playground.html?c=${id}&keep=1&bare=1&tier=desk&only=mouth,expressions,speech`},sessionId)
const run=async expression=>{const r=await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true,timeout:600000},sessionId);if(r.exceptionDetails)throw new Error(r.exceptionDetails.exception?.description??r.exceptionDetails.text);return r.result.value}

const LOOSE=1.5 // mm at f and v; on 30 December the worst of Ciara's 52 was .8
let bad=0
try{
  const ready=`(()=>{const l=[...window.play?.features?.list?.values()??[]];return l.length&&l.every(f=>!/loading|waiting/.test(f.state))?l.map(f=>f.topic+' '+f.state+(f.note?': '+f.note:'')):null})()`
  let state=null;for(let i=0;i<450&&!state;i++){await nap(200);state=await run(ready).catch(()=>null)}
  const off=['mouth','expressions','speech'].filter(t=>!state?.some(s=>s.startsWith(t+' on')))
  if(off.length)throw new Error(`Cannot check: ${off.map(t=>state?.find(s=>s.startsWith(t))??t+' did not load').join(' · ')}`)
  const {sum,shut,tuck}=await run(`(async()=>{const {audit}=await import('/lab/speech/measure.js'),takes=play.stage.others.speech.takes;return audit(play,{takes:${voice?`takes.filter(t=>t.voice==='${voice}')`:'null'}})})()`),of=l=>l.join(' / ')
  bad=sum.closures-sum.met+tuck.filter(t=>t.least>LOOSE).length
  console.log(`${id}: ${sum.met} of ${sum.closures} times m, b, p shut the lips · gap while the recording says shut: half, 95%, worst ${of(sum.worst_inside_mm)} mm`)
  console.log(`  shut before the sound does ${of(sum.early_ms)} ms, open after it ${of(sum.late_ms)} ms (5%, half, 95%) · f and v, ${sum.fv} times: lower lip to upper teeth, half, 95%, worst ${of(sum.tooth_mm)} mm`)
  for(const s of shut)if(!s.met)console.log(`  OPEN ${s.take} ${s.sounds} at ${s.at.toFixed(2)} s, ${s.least.toFixed(2)} mm`)
  for(const t of tuck)if(t.least>1)console.log(`  loose ${t.take} ${t.sound} at ${t.at.toFixed(2)} s, ${t.least.toFixed(2)} mm from the teeth`)
}catch(e){bad=1;console.log(id+': '+e.message)}
if(errors.length)console.log('  errors on the page: '+errors.slice(0,3).join(' | ').slice(0,900))
process.exit(bad||errors.length?1:0)
