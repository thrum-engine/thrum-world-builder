// Films a movement that is known exactly.  node known.mjs <movement.json> <out.mp4>
// movement.json: {who, size:[w,h], fps, camera:{position,right,up,back,fov_y}, names:[…], frames:[{q:[…],at:[x,y,z],ground:[x,z]},…]}
import {readFileSync} from 'node:fs'
import {once} from 'node:events'
import {spawn} from 'node:child_process'
import {browse} from './look.mjs'
import {inViewer,checkActor} from './viewer.mjs'
const [file,out]=process.argv.slice(2),d=JSON.parse(readFileSync(file)),[w,h]=d.size
await checkActor(d.who)
await inViewer(async base=>{
  const url=`${base}/lab/motion/known.html?c=${encodeURIComponent(d.who)}&w=${w}&h=${h}`
  const p=await browse({url,ready:'window.ready===true',w,h,patience:90})
  try{
    await p.run(`{known.aim(${JSON.stringify(d.camera)});return 1}`)
    const ff=spawn('ffmpeg',['-y','-v','error','-f','image2pipe','-framerate',String(d.fps),'-c:v','mjpeg','-i','-','-c:v','libx264','-crf','14','-pix_fmt','yuv420p',out],{stdio:['pipe','inherit','inherit']})
    const closed=once(ff,'close')
    try{
      for(const f of d.frames){
        await p.run(`{known.frame(${JSON.stringify(d.names)},${JSON.stringify(f.q)},${JSON.stringify(f.at)},${JSON.stringify(f.ground)});return 1}`)
        if(!ff.stdin.write(await p.grab(95)))await once(ff.stdin,'drain')
      }
    }finally{
      ff.stdin.end()
      const [code]=await closed
      if(code!==0)throw new Error(`ffmpeg failed (${code})`)
    }
    if(p.errors.length)throw new Error(p.errors.slice(0,3).join('\n'))
  }finally{await p.close()}
})
