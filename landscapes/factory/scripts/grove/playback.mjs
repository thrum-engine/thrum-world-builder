// Triage genuine submitted frames before inspecting motion in the native
// replay. Camera turns, passing shade and legitimate silhouettes can all
// trigger these signals. They are places to look, never pass/fail thresholds.
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {mkdirSync,existsSync} from 'node:fs'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {json,fileHash,save} from './files.mjs'
import {darkRegions} from './pixels.mjs'

const degrees=180/Math.PI
function camera(p){
  if(Array.isArray(p))return {eye:p.slice(0,3),yaw:-p[3],pitch:p[4]}
  const [x,y,z]=p.at.map((v,k)=>v-p.eye[k])
  return {...p,yaw:Math.atan2(x,-z),pitch:Math.atan2(y,Math.hypot(x,z))}
}
const frame=(dir,i)=>join(dir,String(i).padStart(5,'0')+'.png')
const round=x=>Math.round(x*1e4)/1e4
const diff=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]))

export function movement(poses){
  return poses.map(camera).map((p,i,all)=>{
    const prev=all[Math.max(i-1,0)]
    const delta=p.yaw-prev.yaw
    const turn=Math.hypot(Math.atan2(Math.sin(delta),Math.cos(delta)),p.pitch-prev.pitch)*degrees
    return {i,turn:round(turn),metres:round(diff(p.eye,prev.eye)),eye:p.eye.map(round)}
  })
}

export function pixels(data,w,h,step=4){
  const n=Math.floor(w/step),m=Math.floor(h/step)
  const luma=new Uint8Array(n*m)
  for(let y=0;y<m;y++)for(let x=0;x<n;x++){
    let sum=0
    for(let j=0;j<step;j++){
      const left=((y*step+j)*w+x*step)*3
      for(let k=left;k<left+step*3;k+=3)sum+=data[k]*3+data[k+1]*6+data[k+2]
    }
    luma[y*n+x]=sum/(10*step*step)
  }
  return luma
}
export function transition(a,b,c){
  let delta=0,isolated=0,total=0
  if(b)for(let k=0;k<a.length;k++){
    const d=Math.abs(a[k]-b[k])
    delta+=d
    if(d>=32)total++
    if(c&&d>=32&&Math.abs(c[k]-a[k])<12&&Math.abs(c[k]-b[k])>=32)isolated++
  }
  return {change:round(delta/a.length),large:round(total*100/a.length),flash:round(isolated*100/a.length)}
}
function distinct(rows,property,gap,selected,max=2){
  let count=0
  for(const entry of [...rows].sort((a,b)=>b[property]-a[property])){
    if(!entry[property])break
    if(selected.some(q=>Math.abs(q.i-entry.i)<gap))continue
    selected.push({reason:property,i:entry.i,value:entry[property]})
    if(++count>=max)break
  }
}
async function sheet(dir,indices,cols,dest,fps,w=396,h=223){
  const tiles=[]
  for(const [k,{i,reason}] of indices.entries()){
    const top=Math.floor(k/cols)*(h+28),left=(k%cols)*(w+2)
    const input=await sharp(frame(dir,i)).resize(w,h,{fit:'contain'}).toBuffer()
    const label='<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="26"><text x="10" y="18" font-family="Helvetica,DejaVu Sans,sans-serif" font-size="13" fill="#e1dfd0">'+reason+'   /   '+(i/fps).toFixed(2)+' s   /   '+i+'</text></svg>'
    tiles.push({top,left,input},{top:top+h,left,input:Buffer.from(label)})
  }
  if(tiles.length)await sharp({create:{width:(w+2)*cols,height:(h+28)*Math.ceil(indices.length/cols),channels:3,background:'#131718'}})
    .composite(tiles).jpeg({quality:94,chromaSubsampling:'4:4:4'}).toFile(dest)
}
export async function inspectReplay(dir,out=join(dir,'review')){
  if(existsSync(join(dir,'video/live.json'))||existsSync(join(dir,'video/evidence.json'))){
    const {inspectLive}=await import('./live-playback.mjs')
    return inspectLive(dir,out)
  }
  const file=join(dir,'motion.json'),report=json(file)
  const {world,renderer,pose,frames,fps}=report
  assert(frames===pose.length&&frames>=3&&fps>0)
  assert(/^Thrum|^Godot/.test(renderer))
  const rows=movement(pose),shots=[]
  let prev,before,width,height
  mkdirSync(out,{recursive:true})
  for(const row of rows){
    const {i}=row
    const {data,info}=await sharp(frame(dir,i)).removeAlpha().raw().toBuffer({resolveWithObject:true})
    if(!i){width=info.width;height=info.height}
    assert(info.width===width&&info.height===height&&info.channels===3)
    const voids=darkRegions(data,width,height)
    row.black=voids.total
    row.region=voids.largest[0]?.count??0
    if(row.region>16)row.box=voids.largest[0].box
    const current=pixels(data,width,height)
    const {change,large,flash}=transition(current,prev,before)
    row.change=change;row.large=large;row.flash=0
    if(before)rows[i-1].flash=flash
    before=prev;prev=current
  }
  for(const field of ['region','flash','large','turn','change'])distinct(rows,field,Math.ceil(fps*.7),shots)
  const signature=key=>[...rows].sort((a,b)=>b[key]-a[key])[0]
  const maxima=Object.fromEntries(['region','turn','change','flash','metres'].map(k=>{
    const row=signature(k);return [k,{i:row.i,value:row[k]}]
  }))
  const peaks=shots.sort((a,b)=>a.i-b.i).flatMap(({i,reason})=>[-2,0,2].map(j=>({i:Math.min(frames-1,Math.max(i+j,0)),reason})))
  const name=renderer.split(' ')[0]
  const overview=Array.from({length:15},(_,j)=>({i:Math.floor(j*(frames-1)/14),reason:name+'  /  '+world.replace(/[^a-z0-9-]/g,'')}))
  await sheet(dir,overview,3,join(out,'walk.jpg'),fps)
  await sheet(dir,peaks.map(p=>({...p,reason:name+'  /  '+p.reason})),3,join(out,'attention.jpg'),fps,320,180)
  const summary={world,renderer,source:fileHash(file),width,height,fps,frames,maxima,shots,
    still:rows.filter(r=>r.i&&r.change===0).length,
    jumps:rows.filter(r=>r.metres>.4||r.turn>12).map(r=>r.i)}
  save(join(out,'playback.json'),{...summary,units:'Turn in degrees. Metres per frame. Region is the largest connected full-black patch over five pixels. Change is mean absolute 8-bit luma delta at quarter resolution. Flash and large are percentages with a delta of at least 32. Flash requires both neighbours to agree within 12.',rows})
  return summary
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  console.log(JSON.stringify(await inspectReplay(...process.argv.slice(2))))
}
