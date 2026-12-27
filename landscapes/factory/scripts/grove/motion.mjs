// Temporal evidence for a held camera. Count *where* the frames change,
// including a static control and residual TAA activity. Compare two runs of
// the same game at matching poses. A moving pixel by itself proves no cause.
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {json,fileHash,save} from './files.mjs'
const stats=v=>{
  const ordered=[...v].sort((a,b)=>a-b)
  return {mean:v.reduce((a,b)=>a+b)/v.length,p95:ordered[Math.floor(v.length*.95)],max:ordered.at(-1)}
}
export async function inspectMotion(dir,regions,lag=5){
  const thrum=json(join(dir,'thrum.json'))
  const {shots,extent:[width,height]}=thrum
  assert(shots.length>lag&&Number.isInteger(lag)&&lag>=1)
  const data={}
  for(const [name,rect] of Object.entries(regions)){
    const [x,y,w,h]=rect
    assert(rect.length===4&&rect.every(Number.isInteger)&&x>=0&&y>=0&&w>0&&h>0&&x+w<=width&&y+h<=height)
    data[name]={rect,mean:[],moving:[],still:0}
  }
  const history=[],first=shots[0]
  for(const [i,s] of shots.entries()){
    assert.equal(s.frame,i)
    assert.equal(first.fov,s.fov)
    assert.deepEqual(s.eye,first.eye,'Use a locked camera for a motion test')
    assert.deepEqual(s.at,first.at)
    assert.equal(s.submission-first.submission,i)
    assert(Math.abs(s.simulationUs-first.simulationUs-i*1e6/30)<2)
    const b=await sharp(join(dir,s.file)).greyscale().raw().toBuffer()
    assert.equal(b.length,width*height)
    if(i>=lag)for(const r of Object.values(data)){
      const [x,y,w,h]=r.rect
      const old=history[i%lag]
      let count=0,total=0
      for(let j=y;j<y+h;j++){
        const end=j*width+x+w
        for(let k=j*width+x;k<end;k++){
          const delta=Math.abs(b[k]-old[k])
          total+=delta
          if(delta>=5)count++
        }
      }
      r.mean.push(total/(w*h));r.moving.push(count/(w*h))
      if(total===0)r.still++
    }
    history[i%lag]=b
  }
  const result={renderer:thrum.renderer,source:fileHash(join(dir,'thrum.json')),
    frames:shots.length,flowFrames:shots.filter(s=>s.water?.flow).length,eye:first.eye,at:first.at,
    width,height,lag,definition:'Luma difference on raw eight-bit frames at the specified lag. Active fraction uses a difference of at least five.',
    areas:Object.fromEntries(Object.entries(data).map(([k,d])=>[k,{rect:d.rect,luma:stats(d.mean),active:stats(d.moving),still:d.still}]))}
  save(join(dir,'changes.json'),result)
  return result
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [dir,region,lag='5']=process.argv.slice(2)
  const m=await inspectMotion(dir,json(region),Number(lag))
  console.log(dir,m.flowFrames,'flow,',m.frames,'frames')
  for(const [k,d] of Object.entries(m.areas))console.log(k,d.luma.mean.toFixed(3),(100*d.active.mean).toFixed(2)+'%',d.still)
}

// Preserve the timing of both locked-camera submissions. Only crop, label
// and pair the actual pixels. A static side makes temporal noise apparent.
export async function compareMotion(pairs,out,headline='Wind response'){
  const {execFileSync}=await import('node:child_process')
  const {mkdirSync}=await import('node:fs')
  mkdirSync(out,{recursive:true})
  const filters=[],inputs=[],checks=[]
  let total=0
  for(const [i,pair] of pairs.entries()){
    const {off,on,crop:[x,y,w,h]}=pair
    const a=json(join(off,'thrum.json')),b=json(join(on,'thrum.json'))
    assert(a.renderer==='Thrum offscreen'&&b.renderer===a.renderer)
    assert.equal(a.shots.length,b.shots.length)
    const n=a.shots.length
    const delta=b.shots[0].simulationUs-a.shots[0].simulationUs
    for(let k=0;k<n;k++){
      const left=a.shots[k],right=b.shots[k]
      assert.deepEqual(left.eye,right.eye);assert.deepEqual(left.at,right.at)
      assert.equal(left.fov,right.fov)
      assert(Math.abs(right.simulationUs-left.simulationUs-delta)<=1)
    }
    const meta={name:a.shots[0].name,first:total,count:n,crop:pair.crop,offsetUs:delta,
      inputs:[off,on].map(f=>fileHash(join(f,'thrum.json')))}
    checks.push(meta);total+=n
    for(const [j,dir] of [off,on].entries()){
      const q=2*i+j
      inputs.push('-framerate','30','-i',join(dir,'%05d.png'))
      filters.push('['+q+':v]trim=end_frame='+n+',setpts=PTS-STARTPTS,crop='+[w,h,x,y].join(':')+',scale=640:608,setsar=1[c'+q+']')
    }
    filters.push('[c'+2*i+'][c'+(2*i+1)+']hstack=inputs=2[row'+i+']')
  }
  assert(/^[a-zA-Z0-9 .-]+$/.test(headline))
  const label=join(out,'conditions.png')
  const svg='<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720"><rect width="1280" height="112" fill="#121d1d"/><path stroke="#f4dc9d" stroke-width="1" opacity=".8" d="M640 56V720M24 50H1256"/><g fill="#eaf3f1" font-family="Helvetica,DejaVu Sans,sans-serif"><text x="24" y="32" fill="#f3d9a7" letter-spacing="2.1" font-size="15">THRUM  /  RIVER BEND     ·     METAL    /    FIXED CAMERA</text><text x="1256" y="32" text-anchor="end" font-size="16">'+headline+'</text><g font-size="24" font-weight="600"><text x="24" y="90">Still air</text><text x="664" y="90">Breeze</text></g></g></svg>'
  await sharp(Buffer.from(svg)).png().toFile(label)
  filters.push(pairs.map((_,i)=>'[row'+i+']').join('')+'concat=n='+pairs.length+':v=1:a=0,pad=1280:720:0:112[film]')
  filters.push('[film]['+pairs.length*2+':v]overlay=0:0:format=rgb,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p')
  const film=join(out,'comparison.mp4')
  execFileSync('ffmpeg',['-hide_banner','-loglevel','error','-y',...inputs,'-i',label,'-filter_complex',filters.join(';'),
    '-frames:v',String(total),'-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-c:v','libx264','-threads','4','-preset','medium','-crf','15','-movflags','+faststart',film],{stdio:'inherit'})
  const count=Number(execFileSync('ffprobe',['-v','error','-select_streams','v','-of','csv=p=0','-show_entries','stream=nb_frames',film]))
  assert.equal(count,total)
  save(join(out,'comparison.json'),{frames:count,fps:30,checks,hash:fileHash(film)})
}

