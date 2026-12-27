// Observe the visible game's own WebGPU canvas via a live MediaStream.
// This never records a desktop, microphone or other tab. Buffer locally
// until movement ends so test traffic and encoding stay distinguishable.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {execFileSync} from 'node:child_process'
import {mkdirSync,writeFileSync} from 'node:fs'
import {fileHash,save} from './files.mjs'
import {labelFrame} from './film.mjs'

export async function record(page,count,walk,out){
  const {run,info}=await page.evaluate(async ({count,walk})=>{
    const game=await window.valley
    const canvas=document.querySelector('canvas')
    if(!canvas?.captureStream||!window.MediaRecorder)throw Error('Live canvas recording unavailable')
    const mimeType=['video/webm;codecs=vp8','video/webm;codecs=vp9'].find(t=>MediaRecorder.isTypeSupported(t))
    if(!mimeType)throw Error('No WebM encoder available')
    const stream=canvas.captureStream(60)
    const recorder=new MediaRecorder(stream,{mimeType,videoBitsPerSecond:14_000_000})
    const parts=[]
    recorder.ondataavailable=e=>{if(e.data.size)parts.push(e.data)}
    const finished=new Promise((ok,fail)=>{
      recorder.onstop=ok
      recorder.onerror=e=>fail(e.error||Error('Live capture failed'))
    })
    let run
    const start=performance.now()
    recorder.start(1000)
    try{
      run=await game.travel(count,!walk)
      recorder.stop()
      await finished
    }finally{
      for(const track of stream.getTracks())track.stop()
    }
    const file=new Blob(parts,{type:mimeType})
    window.recording=file
    return {run,info:{mimeType,bytes:file.size,elapsedMs:performance.now()-start,walk}}
  },{count,walk})
  assert(info.bytes>0&&info.bytes<1024**3,'Unexpected size of live canvas movie')
  const src=join(out,'canvas.webm'),length=1<<20
  for(let i=0;i<info.bytes;i+=length){
    const part=await page.evaluate(async ([offset,n])=>new Promise((resolve,reject)=>{
      const f=new FileReader()
      f.onload=()=>resolve(f.result.split(',')[1])
      f.onerror=()=>reject(f.error)
      f.readAsDataURL(window.recording.slice(offset,offset+n))
    }),[i,length])
    writeFileSync(src,Buffer.from(part,'base64'),{flag:i?'a':'wx'})
  }
  await page.evaluate(()=>{delete window.recording})
  return {...run,recording:info}
}

function times(file){
  const frames=JSON.parse(execFileSync('ffprobe',['-v','error','-select_streams','v:0','-show_entries',
    'frame=best_effort_timestamp_time','-of','json',file],{maxBuffer:8<<20})).frames
  const pts=frames.map(f=>Math.round(Number(f.best_effort_timestamp_time)*1000))
  assert(pts.length>1&&pts.every((p,i)=>Number.isFinite(p)&&(!i||p>pts[i-1])),'Invalid live frame times')
  return pts.map(p=>p-pts[0])
}

export async function labelLive(out,config,report,recording){
  const dir=join(out,'video'),[w,h]=report.images[0].status.extent
  mkdirSync(dir,{recursive:true})
  const src=join(out,'canvas.webm'),label=join(dir,'live.png'),file=join(dir,'live.mp4')
  const source=times(src)
  await labelFrame(label,w,h,config.title,'THRUM  /  CHROME WEBGPU  ·  LIVE')
  execFileSync('ffmpeg',['-hide_banner','-loglevel','error','-y','-i',src,'-i',label,'-filter_complex',
    '[0:v][1:v]overlay=0:0:format=auto,format=yuv420p','-fps_mode','passthrough',
    '-enc_time_base','1:1000','-c:v','libx264','-threads','4','-preset','fast','-crf','16','-movflags','+faststart',file])
  const result=times(file)
  assert.equal(result.length,source.length,'Frame count changed during labeling')
  const maxChange=Math.max(...source.map((t,i)=>Math.abs(t-result[i])))
  assert(maxChange<=1,'Live frame times changed during labeling')
  const evidence={world:config.world,renderer:report.renderer,version:report.version,engine:report.engine,
    presentation:'Live canvas, variable frame rate, recording overhead included',recording,
    source:fileHash(src),video:fileHash(file),frames:result.length,spanMs:result.at(-1),maxChangeMs:maxChange,
    submitted:report.timing.submitted,submittedHz:report.timing.submittedHz,
    travelM:report.timing.final.player.travelM,ptsMs:source}
  save(join(dir,'live.json'),evidence)
  return {file,frames:evidence.frames,spanMs:evidence.spanMs,recording:true}
}
