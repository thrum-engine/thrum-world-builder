// Label a deterministic capture, never its frame timing. Keep unedited camera evidence.
import {join,resolve,basename} from 'node:path'
import {fileURLToPath} from 'node:url'
import {existsSync,mkdirSync,copyFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {json,fileHash,save} from './files.mjs'
const escape=value=>String(value).replace(/[&<>"']/g,x=>'&#'+x.charCodeAt(0)+';')
export async function labelFrame(label,w,h,title,line){
  const unit=Math.max(1,w/1280)
  const tag='<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'"><g transform="scale('+unit+')" font-family="Helvetica,DejaVu Sans,sans-serif"><rect x="22" y="21" width="254" height="54" rx="4" fill="#101819" opacity=".70"/><path d="M22,23v50" stroke="#fddaa0" stroke-width="2"/><text x="36" y="45" font-weight="600" font-size="18" fill="#ffffff">'+escape(title)+'</text><text x="36" y="62" font-weight="500" letter-spacing=".85" font-size="9" fill="#ffe5c3">'+escape(line)+'</text></g></svg>'
  await sharp(Buffer.from(tag)).png().toFile(label)
}
export async function encode(folder,out,name){
  mkdirSync(out,{recursive:true})
  const src=join(folder,'motion.json'),report=json(src)
  const {world,fps,frames,mode,renderer,pose}=report
  assert(/^[-a-z0-9]+$/.test(world)&&fps===30&&frames===pose.length&&frames>=120)
  const frame=i=>join(folder,String(i).padStart(5,'0')+'.png')
  for(let i=0;i<frames;i++)assert(existsSync(frame(i)),'Missing frame '+i)
  const {width:w,height:h}=await sharp(frame(0)).metadata()
  const label=join(out,world+'-label.png')
  const title=name||({'river-bend':'River Bend',cinder:'Cinder Reach',delta:'Delta Circuit'}[world]||world)
  const version=renderer.match(/^(Godot [\d.]+|Thrum)/)?.[0]
  assert(version,'Give the film a supported native renderer')
  const line=(version+'   /   '+mode+'   ·   REPLAY').toUpperCase()
  await labelFrame(label,w,h,title,line)
  const movie=join(out,world+'.mp4')
  execFileSync('ffmpeg',['-hide_banner','-loglevel','error','-y','-framerate',String(fps),'-i',join(folder,'%05d.png'),'-i',label,
    '-filter_complex','[0:v][1:v]overlay=0:0:format=rgb,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
    '-frames:v',String(frames),'-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-c:v','libx264','-threads','4','-preset','medium','-crf','16','-movflags','+faststart',movie],{stdio:'inherit'})
  const video=JSON.parse(execFileSync('ffprobe',['-v','error','-select_streams','v','-of','json','-show_entries','stream=codec_name,width,height,nb_frames,duration,r_frame_rate',movie])).streams[0]
  assert.equal(Number(video.nb_frames),frames)
  const keyframes=[...new Set([0,119,120,Math.floor(frames*.6),frames-1].filter(i=>i<frames))]
  const stills={}
  for(const i of keyframes){
    const dest=join(out,world+'-'+i+'.jpg')
    await sharp(frame(i)).composite([{input:label}]).jpeg({quality:95,chromaSubsampling:'4:4:4'}).toFile(dest)
    stills[basename(dest)]=fileHash(dest)
  }
  copyFileSync(src,join(out,world+'-motion.json'))
  const {pose:_,...info}=report
  const receipt={...info,video,stills,movie:fileHash(movie),motion:fileHash(src),sourceFrames:keyframes.map(i=>[i,fileHash(frame(i))])}
  save(join(out,world+'-film.json'),receipt)
  return receipt
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  assert(process.argv.length>=4,'node film.mjs <frame directory> <out> [title]')
  const r=await encode(...process.argv.slice(2))
  console.log(r.world,r.renderer,r.video,r.movie)
}
