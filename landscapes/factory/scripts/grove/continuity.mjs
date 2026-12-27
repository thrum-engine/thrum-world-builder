// Replay the game's actual camera path and render extents, independently
// of page residency. A plant can be in memory and still turn on as a whole.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {existsSync,mkdirSync,readFileSync} from 'node:fs'
import {json,fileHash,stamp,save} from './files.mjs'
import {retainedScene} from './lens.mjs'
import {referenceFocal,tierIndex,projected,coverage} from './foliage-detail.mjs'
import {requireValue} from './problems.mjs'

const rad=Math.PI/180
const round=n=>Math.round(n*1e4)/1e4
const pct={Native:100,Percent85:85,Percent75:75,Percent67:67,Half:50}
export function cameraPath(trip,scene,percent=scene.capture?.percent??100){
  const [w,h]=scene.extent,rows=trip.rows??trip.samples??trip.pose
  assert(rows?.length>1,'Use a browser or native movement recording')
  const result=[]
  for(const [frame,v] of rows.entries()){
    if(trip.rows&&frame&&v.presented===rows[frame-1].presented)continue
    const [x,y,z]=v.eye,dx=v.at[0]-x,dy=v.at[1]-y,dz=v.at[2]-z
    const m=Math.hypot(dx,dy,dz),r=Math.hypot(dx,dz)
    const fx=dx/m,fy=dy/m,fz=dz/m
    const rightX=-dz/r,rightZ=dx/r
    const upX=-rightZ*fy,upY=rightZ*fx-rightX*fz,upZ=rightX*fy
    const degrees=v.fov??trip.fov??scene.shots?.[0]?.fov
    const focal=h*.5/Math.tan(degrees*.5*rad)
    const height=v.height??Math.round(h*(v.quality?.scale?pct[v.quality.scale]:percent)/100)
    assert(r>1.e-6&&focal>0&&height>0,'Need a valid perspective and render size')
    const second=trip.rows?(v.clock-rows[0].clock+rows[0].delta)*.001:
      trip.pose?frame/trip.fps:frame/(trip.fps??30)
    result.push({frame,second,height,x,y,z,fx,fy,fz,rightX,rightZ,upX,upY,upZ,
      focal,referenceFocal:referenceFocal(degrees),adjust:360/(Math.tan(29*rad)*focal)*(h/height)})
  }
  assert(result.length>1,'At least two frames must have been submitted')
  return result
}

export function inspectBands(draws,buffer,path,extent,options={}){
  const {border=.06,reach=32,scene}=options
  assert(buffer.length%28===0&&border>=0&&border<.5&&reach>0&&path.length>1)
  const [width,height]=extent,limitX=(.5-border)*width,limitY=(.5-border)*height
  const groups=new Map(),tiers=scene&&tierIndex(scene,buffer),cover={}
  // Count an individual once, including plants with multiple materials.
  for(const d of draws){
    if(!d.bank||!d.band)continue
    const [start,n]=d.bank,[size,pivot,low,high]=d.band
    assert(Number.isSafeInteger(start)&&Number.isSafeInteger(n)&&start>=0&&n>=1&&(start+n)*28<=buffer.length)
    const family=/^mesh-([a-z0-9]+)-/.exec(d.mesh)?.[1]??'other'
    const g=groups.get(start)??{start,family,size,pivot,levels:[],count:n}
    assert(g.family===family&&g.size===size&&g.pivot===pivot&&low>=0&&low<high)
    if(!g.levels.some(e=>e.low===low&&e.high===high&&e.n===n))g.levels.push({low,high,n,rules:tiers?.index.get(d)})
    g.count=Math.max(g.count,n)
    groups.set(start,g)
  }
  if(tiers)for(const d of scene.impostors??[]){
    const [start,n]=d.bank
    const group=groups.get(start)??{start,family:d.species.split('-')[0],count:0,levels:[],
      size:Math.max(...d.table.views.map(v=>v.extent_m[1])),pivot:d.table.pivot_m[1]}
    group.levels.push({low:Infinity,high:Infinity,n,rules:tiers.index.get(d)})
    group.count=Math.max(group.count,n)
    groups.set(start,group)
  }
  const byFamily={},events=[],timeline=path.map(s=>({frame:s.frame,second:round(s.second),height:s.height,visible:0,enter:0,leave:0,switches:0,largeSwaps:0,scaleOnly:0,area:0}))
  const candidate=(a,b)=>a.pixels-b.pixels
  for(const {start,count,family,size,pivot,levels} of groups.values()){
    const out=byFamily[family]??={records:0,enter:0,leave:0,switches:0,over12:0,over24:0,largeSwaps:0,rescale:0,scaleOnly:0,peakPx:0}
    out.records+=count
    levels.sort((a,b)=>a.low-b.low)
    for(let i=0;i<count;i++){
      const offset=28*(start+i)
      const x=buffer.readFloatLE(offset+8),z=buffer.readFloatLE(offset+16)
      const scale=buffer.readFloatLE(offset+20),y=buffer.readFloatLE(offset+12)+pivot*scale
      function choose(distance){
        for(let l=0;l<levels.length;l++){
          const band=levels[l]
          if(i<band.n&&distance>band.low&&distance<=band.high)return l
        }
        return -1
      }
      let previous=-2,priorPixels=0
      for(let j=0;j<path.length;j++){
        const s=path[j],dx=x-s.x,dz=z-s.z
        if(dx*dx+dz*dz>reach*reach){previous=-2;continue}
        const dy=y-s.y,depth=s.fx*dx+s.fy*dy+s.fz*dz
        if(depth<=.05){previous=-2;continue}
        const mag=s.focal/depth,u=mag*(s.rightX*dx+s.rightZ*dz),v=-mag*(s.upX*dx+s.upY*dy+s.upZ*dz)
        if(Math.abs(u)>limitX||Math.abs(v)>limitY){previous=-2;continue}
        const distance=depth*s.adjust/scale
        let pixels=mag*size*scale,now=-1
        if(tiers){
          const px=projected(s.referenceFocal,dx,dy,dz,size,scale)
          let best=0,sink=1
          for(let l=0;l<levels.length;l++){
            const r=levels[l].rules[i]
            if(!r||!coverage(r,start+i,px,tiers.cutoffs,cover))continue
            const weight=(cover.hi-cover.lo)*cover.sink
            if(weight>best){best=weight;now=l;sink=cover.sink}
          }
          pixels*=sink
        }else now=choose(distance)
        const t=timeline[j]
        if(now!==-1)t.visible++
        if(previous!==-2&&previous!==now){
          const kind=previous===-1?'enter':now===-1?'leave':'switches'
          t[kind]++;out[kind]++
          const rescale=s.height!==path[j-1].height
          const scaleOnly=!tiers&&rescale&&choose(distance*s.height/path[j-1].height)===previous
          if(rescale)out.rescale++
          if(scaleOnly){t.scaleOnly++;out.scaleOnly++}
          if(kind==='switches'){
            if(pixels>=24){t.largeSwaps++;out.largeSwaps++}
          }else{
            const px=now===-1?priorPixels:pixels
            t.area+=px*px
            if(px>=12)out.over12++
            if(px>=24)out.over24++
            out.peakPx=Math.max(out.peakPx,round(px))
            events.push({family,kind,frame:s.frame,second:t.second,rescale,scaleOnly,x,z,key:buffer.readBigUInt64LE(offset).toString(),
              u:round(.5+u/width),v:round(.5+v/height),depth:round(depth),pixels:round(px)})
          }
        }
        previous=now;priorPixels=pixels
      }
    }
  }
  events.sort((a,b)=>candidate(b,a))
  const changes=events.length
  const filter=(a,b)=>Math.abs(a.second-b.second)>.32
  const worst=[]
  for(const e of timeline.slice().sort((a,b)=>b.area-a.area))if(e.area>0&&worst.length<12&&worst.every(a=>filter(a,e)))worst.push(e)
  return {frames:timeline.length,changes,over12:events.filter(e=>e.pixels>=12).length,over24:events.filter(e=>e.pixels>=24).length,
    rescale:events.filter(e=>e.rescale).length,scaleOnly:events.filter(e=>e.scaleOnly).length,
    largeSwaps:timeline.reduce((n,t)=>n+t.largeSwaps,0),byFamily,events,timeline,worst,reach,border}
}
export function replayTarget(base,world,against){
  if(typeof against==='function')return against(world)
  const receipt=json(join(against,'receipt.json'))
  return {...retainedScene(base,against,receipt,world),manifest:receipt.package??receipt.manifest}
}
// Frame numbers always refer to the original recording. In a browser
// several callbacks can share one submission. Use its actual predecessor,
// even if that falls before the requested interval.
export function frameWindow(path,frames){
  if(frames===undefined)return {path}
  const pair=/^(\d+)(?:-(\d+))?$/.exec(frames)
  const from=Number(pair?.[1]),to=Number(pair?.[2]??pair?.[1]),end=path.at(-1).frame
  requireValue(Number.isSafeInteger(from)&&Number.isSafeInteger(to)&&from<=to&&to<=end,
    'Invalid source frame range','INVALID_ARGUMENT','--frames',frames,[0,end],
    'Use a frame number or an inclusive range such as 120-167 from the original recording.')
  const start=path.findIndex((s,i)=>i>0&&s.frame>=from)
  requireValue(start>=1&&path[start].frame<=to,'No new submission to compare in this range',
    'NO_FRAME_PAIR','--frames',frames,[path[1].frame,end],
    'Include a submitted frame with a predecessor. The first frame and skipped callbacks have no change to measure.')
  const stop=path.findLastIndex(s=>s.frame<=to)
  return {path:path.slice(start-1,stop+1),selection:{from,to,previous:path[start-1].frame,
    first:path[start].frame,last:path[stop].frame,pairs:stop-start+1}}
}

export function recordedPath(base,dir,against,frames){
  const receipt=json(join(dir,'receipt.json'))
  const source=join(dir,existsSync(join(dir,'motion.json'))?'motion.json':'measure.json')
  const trip=json(source),world=trip.world??receipt.delivery?.id
  const reference=retainedScene(base,dir,receipt,world)
  const take=against?replayTarget(base,world,against):reference
  const {scene}=take
  assert.deepEqual(scene.extent,reference.scene.extent,'Match output dimensions for this replay')
  assert(!scene.review?.hold&&!scene.review?.detailProbe&&!scene.review?.cutaway,'Choose a normal delivery without inspection overrides')
  // Re-run the exact recorded camera and resolution sequence. Holding this
  // schedule fixed separates a content edit from a change of device speed.
  const percent=receipt.package?json(join(reference.folder,'product.json')).config.percent:undefined
  const path=cameraPath(trip,reference.scene,percent)
  const id=receipt.package??receipt.manifest
  const delivery={source:id,examined:against?take.manifest:id,...(take.edition&&{edition:take.edition})}
  return {world,delivery,take,...frameWindow(path,frames),source,recording:fileHash(source)}
}

export function continuity(base,dir,against,frames){
  const {world,delivery,take:{scene,folder,projection,build},path,source,recording,selection}=recordedPath(base,dir,against,frames)
  const records=readFileSync(join(folder,'plants.bin'))
  const data=inspectBands(scene.draws,records,path,scene.extent,{scene})
  if(selection)data.selection=selection
  data.foliageReplay=scene.foliageReplay??'planar'
  const {events,timeline,...summary}=data
  const out=join(base,'checks',world,'continuity-'+stamp([projection,recording,delivery,summary]))
  mkdirSync(out,{recursive:true})
  const method='Estimated whole-instance entries and exits in resident foliage at rest. Both projected pivots must lie inside the image margin. Size is reference height at output resolution. Excludes ground streaming, occlusion, shadows, wind, dither and the number of pixels actually shaded.'+
    (scene.foliageReplay?' A switch counts a change in the dominant radial tier during its blend. Final exits account for the per-plant fade.':' Uses legacy planar selection.')
  const retain=events.slice(0,40)
  for(const row of summary.worst){
    const e=events.find(p=>p.frame===row.frame)
    if(e&&!retain.includes(e))retain.push(e)
  }
  save(join(out,'audit.json'),{world,projection,build,method,recording,delivery,...summary,events:retain,timeline})
  const retakes=[...new Set(summary.worst.flatMap(s=>{const j=path.findIndex(t=>t.frame===s.frame);return [path[j-1].frame,s.frame]}))]
  if(retakes.length)save(join(out,'views.json'),{world,motion:resolve(source),frames:retakes})
  return {out,world,method,delivery,...summary}
}
