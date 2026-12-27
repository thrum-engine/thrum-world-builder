// Mac display records arrive from the Thrum window host. A callback is
// an observation of presentation, not a sensor on the physical display.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {execFileSync} from 'node:child_process'
import {mkdirSync,writeFileSync} from 'node:fs'
import {fileHash,save} from './files.mjs'
import {distribution} from './browser-timing.mjs'
import {labelFrame} from './film.mjs'

const intervals=(a,key)=>a.slice(1).map((q,i)=>(q[key]-a[i][key])/1000)
// Exclude a stationary tail only at the destination. A stalled controller
// or a turn in place still counts against time throughout the walk.
export function movingWindow(r){
  const frames=r.frames.filter(q=>q.playing)
  const end=frames.at(-1)?.move
  if(end?.leg!==end?.knots-1||end?.blocked>0)return frames
  const stop=frames.findIndex(q=>q.move.leg===end.leg&&q.move.travelM>=end.travelM-.002)
  return stop>=3?frames.slice(0,stop+1):frames
}
export function windowStats(r,requested){
  assert(!r.error,r.error)
  assert.equal(r.frames.length,requested,'Check the number of present notifications')
  const ready=r.frames.filter(q=>q.playing)
  assert(ready.length>3,'Warmup occupied the whole run')
  assert(ready.every((q,i)=>(!i||q.submission>ready[i-1].submission)&&q.move.grounded&&!q.cover?.error))
  const span=ready.at(-1).presentUs-ready[0].presentUs
  assert(span>0&&ready.at(-1).move.travelM>0,'Expected player movement')
  const ids=new Set(ready.map(q=>q.submission))
  const active=r.samples.filter(q=>q.presented&&ids.has(q.submission)).sort((a,b)=>a.submission-b.submission)
  const size={},states={}
  for(const s of active){
    const tag=s.render.join('×')
    size[tag]=(size[tag]??0)+1
    if(s.governor)states[s.governor]=(states[s.governor]??0)+1
  }
  const done=active.filter(s=>s.timed).length
  const progress=movingWindow(r)
  const pathTime=(progress.at(-1).presentUs-progress[0].presentUs)/1e6
  const moving={frames:progress.length,seconds:pathTime,fps:(progress.length-1)/pathTime,
    intervals:distribution(intervals(progress,'presentUs')),travelM:progress.at(-1).move.travelM}
  return {renderer:r.renderer,recipe:r.recipe,moving,kind:'Mac surface present callbacks during the scripted walk',
    requested,ready:ready.length,warmup:requested-ready.length,recording:r.record,images:r.pictures.length,
    fps:1e6*(ready.length-1)/span,seconds:span/1e6,intervals:distribution(intervals(ready,'presentUs')),
    observation:distribution(intervals(active,'observationUs')),cpu:distribution(active.map(s=>s.renderUs/1000)),
    matched:active.length,timed:done,faults:r.samples.filter(s=>s.fault).length,output:ready[0].output,
    render:size,governor:states,finish:ready.at(-1).move,lastCover:ready.at(-1).cover,
    misses:ready.filter(q=>q.cover?.missing>0).length}
}
export async function windowFilm(out,title,r){
  const dir=join(out,'video')
  mkdirSync(dir,{recursive:true})
  const playing=movingWindow(r)
  const end=playing.at(-1).submission
  const frames=r.pictures.filter(f=>f.submission<=end),label=join(dir,'live.png'),file=join(dir,'live.mp4')
  assert(frames.length>2,'Need at least three returned submissions')
  const [w,h]=frames[0].extent
  const lines=['ffconcat version 1.0']
  const ms=frames.map(q=>Math.round((q.submittedUs-frames[0].submittedUs)/1000))
  const digests=[]
  for(const [i,p] of frames.entries()){
    assert.deepEqual(p.extent,[w,h])
    assert(/^\d{5}\.png$/.test(p.file)&&(!i||ms[i]>ms[i-1]&&p.submission>frames[i-1].submission))
    lines.push('file '+p.file,'option framerate 1000')
    if(i+1<frames.length)lines.push('duration '+((ms[i+1]-ms[i])/1000).toFixed(3))
    digests.push(fileHash(join(out,p.file)))
  }
  const plan=join(out,'walk.ffconcat')
  writeFileSync(plan,lines.join('\n')+'\n')
  await labelFrame(label,w,h,title,'THRUM  /  METAL WINDOW  ·  SAMPLED LIVE')
  execFileSync('ffmpeg',['-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',plan,'-i',label,
    '-filter_complex','[0:v][1:v]overlay=0:0:format=auto,format=yuv420p','-fps_mode','passthrough',
    '-enc_time_base','1:1000','-c:v','libx264','-threads','4','-preset','fast','-crf','16','-movflags','+faststart',file])
  const stamps=JSON.parse(execFileSync('ffprobe',['-v','error','-select_streams','v','-show_entries','frame=pts_time',
    '-of','json',file],{encoding:'utf8'})).frames.map(q=>Math.round(Number(q.pts_time)*1000))
  assert.equal(stamps.length,frames.length)
  assert(stamps.every((n,i)=>Math.abs(n-ms[i])<=1),'Hold each sampled image for its recorded interval')
  save(join(dir,'evidence.json'),{title,renderer:r.renderer,method:'Submitted game pixels, sampled with readback overhead. Timestamps from queue submission.',
    digests,ms,hash:fileHash(file)})
  return {file:join('video','live.mp4'),pictures:frames.length,spanMs:ms.at(-1)}
}
