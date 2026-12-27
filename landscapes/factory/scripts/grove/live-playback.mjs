// Follow a recorded play session without imposing a fixed frame rate.
// Work from the actual canvas or sampled Metal images, independently
// of telemetry. A recording can omit or repeat a submitted image.
import assert from 'node:assert/strict'
import {existsSync,mkdirSync} from 'node:fs'
import {join} from 'node:path'
import {spawn,execFileSync} from 'node:child_process'
import sharp from 'sharp'
import {json,fileHash,save} from './files.mjs'
import {distribution} from './browser-timing.mjs'

const width=416
const round=n=>+n.toFixed(3)
const safe=s=>s.replace(/[^\w /·.\-]/g,'')
const close=(a,b)=>a.length===b.length&&a.every((t,i)=>Math.abs(t-b[i])<=1)

function source(dir){
  const folder=join(dir,'video')
  const browser=existsSync(join(folder,'live.json'))
  const evidence=join(folder,browser?'live.json':'evidence.json'),r=json(evidence)
  const file=join(folder,'live.mp4'),hash=fileHash(file)
  assert.equal(hash,browser?r.video:r.hash,'Changed live recording')
  const ms=browser?r.ptsMs:r.ms
  assert(ms.length>=3&&ms.every((n,i)=>Number.isInteger(n)&&(i?n>ms[i-1]:n===0)),'Missing frame times')
  const data=browser?join(dir,'canvas.webm'):file
  if(browser)assert.equal(fileHash(data),r.source,'Changed original canvas')
  const probe=JSON.parse(execFileSync('ffprobe',['-v','error','-select_streams','v:0','-show_entries',
    'stream=width,height:frame=best_effort_timestamp_time','-of','json',data],{maxBuffer:12<<20}))
  const times=probe.frames.map(q=>Math.round(Number(q.best_effort_timestamp_time)*1000))
  assert(close(ms,times.map(v=>v-times[0])),'Recorded times differ from evidence')
  const {width:w,height:h}=probe.streams[0]
  assert(w>0&&h>0&&w<16384&&h<16384&&h/w<=3)
  return {evidence,hash,data,ms,world:r.world??r.title,renderer:r.renderer,
    method:browser?'Chrome WebGPU canvas':'Metal window samples',
    size:[w,h],height:2*Math.round(width*h/w/2)}
}

// Two passes with bounded memory. The first finds suspicious times and
// the second reads just enough for the overview and local comparisons.
async function scan(meta,visit){
  const {height:h,data,ms}=meta
  const p=spawn('ffmpeg',['-hide_banner','-loglevel','error','-threads','2','-i',data,
    '-vf','scale='+width+':'+h+':flags=area','-fps_mode','passthrough',
    '-an','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],{stdio:['ignore','pipe','inherit']})
  // Resolve on both paths. A missing decoder can fail before stdout closes.
  const done=new Promise(resolve=>{
    p.once('error',error=>resolve({error}))
    p.once('close',code=>resolve({code}))
  })
  const length=3*width*h
  let frame=Buffer.allocUnsafe(length),used=0,n=0
  try{
    for await(const buf of p.stdout){
      let start=0
      while(start<buf.length){
        const bytes=Math.min(length-used,buf.length-start)
        buf.copy(frame,used,start,start+bytes)
        used+=bytes;start+=bytes
        if(used===length){
          visit(n++,frame)
          frame=Buffer.allocUnsafe(length);used=0
        }
      }
    }
    const {code,error}=await done
    if(error)throw error
    assert(code===0&&n===ms.length&&!used,'Incomplete live recording')
  }finally{if(p.exitCode===null)p.kill()}
}
function grey(bytes){
  const out=new Uint8Array(bytes.length/3)
  for(let i=0;i<out.length;i++)out[i]=(bytes[i*3]*3+bytes[i*3+1]*6+bytes[i*3+2])/10
  return out
}

// Compare small patches with the best nearby translation. This suppresses
// ordinary motion while allowing a persistent new feature to stand out.
// Disocclusions, close passes and camera turns can give the same response.
function closest(a,b,x,y,w){
  let cost=Infinity,u=0,v=0
  function trial(dx,dy){
    const shift=dy*w+dx
    let d=0
    for(let j=-5;j<=5;j+=2){
      const offset=(y+j)*w+x
      for(let k=-5;k<=5;k+=2){
        const t=offset+k
        d+=Math.abs(a[t]-b[t+shift])
      }
      if(d>=cost)return
    }
    if(d<cost){u=dx;v=dy;cost=d}
  }
  trial(0,0)
  if(cost>36){
    for(let j=-12;j<=12;j+=4)for(let k=-16;k<=16;k+=4)trial(k,j)
    const m=u,n=v
    for(let j=n-2;j<=n+2;j++)for(let k=m-2;k<=m+2;k++)trial(k,j)
  }
  return {dx:u,dy:v,error:round(cost/36)}
}
export function localChange(a,b,c,w,h){
  assert(a.length===w*h&&b.length===a.length&&c.length===b.length)
  let strongest=0,peak=null,mismatch=0,blocks=0
  for(let y=21;y<h-21;y+=11)for(let x=24;x<w-24;x+=11){
    const back=closest(b,a,x,y,w),next=closest(b,c,x,y,w)
    const score=Math.abs(back.error-next.error)
    mismatch+=score;blocks++
    if(score>strongest){
      strongest=score
      peak={x,y,back,next,direction:back.error>next.error?'arriving':'leaving'}
    }
  }
  return {signal:round(strongest),mean:round(mismatch/Math.max(1,blocks)),peak}
}
export function selectPeaks(rows,field,gap=800,limit=5){
  assert(Number.isFinite(gap)&&gap>=0&&Number.isInteger(limit)&&limit>0)
  const byScore=rows.filter(q=>q[field]>0).sort((a,b)=>b[field]-a[field]||a.i-b.i)
  const selected=[]
  for(const q of byScore){
    if(selected.every(s=>Math.abs(s.ms-q.ms)>gap))selected.push(q)
    if(selected.length>=limit)break
  }
  return selected.sort((a,b)=>a.i-b.i)
}


const nearest=(ms,t)=>ms.reduce((j,s,k)=>Math.abs(s-t)<Math.abs(ms[j]-t)?k:j,0)
async function board(meta,shots,images,file,zoom){
  if(!shots.length)return
  const w=zoom?320:360,h=Math.round(w*meta.height/width)
  const tiles=[],stride=h+26
  for(const [k,{i,point,caption}] of shots.entries()){
    const top=Math.floor(k/3)*stride,left=k%3*(w+2)
    const raw={width,height:meta.height,channels:3}
    let image=sharp(images.get(i),{raw})
    if(zoom){
      const size=Math.round(width*.37),height=Math.round(meta.height*.37)
      const clamp=(n,limit)=>Math.max(0,Math.min(limit,Math.round(n)))
      image=image.extract({top:clamp(point.y-height/2,meta.height-height),left:clamp(point.x-size/2,width-size),width:size,height})
    }
    const input=await image.resize(w,h).png().toBuffer()
    const label=safe(caption)+'  ·  '+(meta.ms[i]*.001).toFixed(3)+' s  ·  '+i
    const text='<svg width="'+w+'" height="26"><text x="8" y="17" font-family="Helvetica,DejaVu Sans,sans-serif" font-size="12" fill="#efe9d7">'+label+'</text></svg>'
    tiles.push({input,top,left},{input:Buffer.from(text),top:top+h,left})
  }
  await sharp({create:{width:(w+2)*3,height:stride*Math.ceil(shots.length/3),channels:3,background:'#131718'}})
    .composite(tiles).jpeg({quality:95,chromaSubsampling:'4:4:4'}).toFile(file)
}

export async function inspectLive(dir,out=join(dir,'review')){
  const meta=source(dir),{world,renderer,ms,method,size,height}=meta
  let prev,before
  const rows=[]
  await scan(meta,(i,data)=>{
    const g=grey(data)
    if(i>=2)rows.push({i:i-1,ms:ms[i-1],...localChange(before,prev,g,width,height)})
    before=prev;prev=g
  })
  const peaks=selectPeaks(rows,'signal')
  const overview=Array.from({length:12},(_,i)=>({i:nearest(ms,i*ms.at(-1)/11),caption:method+' / '+world}))
  const shots=peaks.flatMap(q=>[-1,0,1].map(j=>({i:q.i+j,point:q.peak,
    caption:method+' / '+(j?j<0?'before':'after':q.peak.direction)})))
  const wanted=new Set([...overview,...shots].map(s=>s.i)),images=new Map()
  await scan(meta,(i,raw)=>{if(wanted.has(i))images.set(i,raw)})
  mkdirSync(out,{recursive:true})
  const walk=join(out,'walk.jpg'),attention=shots.length?join(out,'attention.jpg'):undefined
  await board(meta,overview,images,walk,false)
  if(attention)await board(meta,shots,images,attention,true)
  const summary={world,renderer,method,size,source:fileHash(meta.evidence),movie:meta.hash,
    frames:ms.length,spanMs:ms.at(-1),intervals:distribution(ms.slice(1).map((t,i)=>t-ms[i])),
    shots:peaks.map(({i,ms,signal,peak})=>({i,ms,signal,x:round(peak.x/width),y:round(peak.y/height),direction:peak.direction}))}
  save(join(out,'playback.json'),{...summary,sampled:[width,height],rows,
    units:'Recorded frame times in ms. A high score is a local luma change that is harder to match on one side of the frame than on the other. Inspect the marked area for camera parallax, occlusion, lighting, encoding or a detail switch. These are review suggestions, not detected defects or live frame time.'})
  return {...summary,walk,attention}
}
