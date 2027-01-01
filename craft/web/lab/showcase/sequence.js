// The recording has one decoded frame per original exposure. A stage clip
// can start part-way through, loop a fractional cut, hold or go backwards.
export function validViews(row,front=true){
  if(row.views==null)return row.size==null
  const {size,views}=row
  return Array.isArray(size)&&size.length===2&&size.every(v=>Number.isInteger(v)&&v>0)&&
    Array.isArray(views)&&views.length>0&&(!front||views[0]?.yaw===0)&&views.every((v,i)=>{
      if(!Number.isFinite(v?.yaw)||Math.abs(v.yaw)>180||!Array.isArray(v.panel)||v.panel.length!==4||
        !v.panel.every(Number.isInteger))return false
      const [x,y,w,h]=v.panel
      if(x<0||y<0||w<1||h<1||x+w>size[0]||y+h>size[1])return false
      return !views.slice(0,i).some(other=>{
        const [u,t,a,b]=other.panel
        return other.yaw===v.yaw||x<u+a&&u<x+w&&y<t+b&&t<y+h
      })
    })
}

export function motionBook(rows,clips){
  const found=new Map()
  for(const [name,r] of Object.entries(rows??{})){
    const row=clips?.get(name)?.row
    if(!row||!r||row.file!==r.clip||row.body!==r.body||row.source?.track_sha256!==r.track||
      !/^[a-f0-9]{64}$/.test(r.track)||r.file!==r.track.slice(0,16)+'.mp4'||
      row.fps!==r.hz||row.loop!==r.loop||!Number.isFinite(r.fps)||r.fps<=0||
      !validViews(r,false)||!(r.views?.length>=2)||!r.views.every(v=>Number.isFinite(v.bearing)&&(
        v.floor==null&&v.field==null||Array.isArray(v.floor)&&v.floor.length===2&&
        v.floor.every(Number.isFinite)&&Number.isFinite(v.field)&&v.field>0)))continue
    const {path,ticks,fps}=r
    if(!Array.isArray(ticks)||ticks.length<2||ticks[0]!==0||ticks.at(-1)!==ticks.length-1||
       !ticks.every((v,i)=>Number.isInteger(v)&&(!i||v>=ticks[i-1]&&v<=ticks[i-1]+2))||
       !Array.isArray(path)||path.length!==row.samples+Number(r.loop)||path[0]<0||
       !(path.at(-1)>path[0]&&path.at(-1)<=ticks.at(-1))||
       !path.every((v,i)=>Number.isFinite(v)&&(!i||v>=path[i-1])))continue
    // Keep decode indices, including duplicates. Never invent a missing exposure.
    found.set(name,{...r,name,clock:ticks.map((t,i)=>[t,i/fps])})
  }
  return found
}

export function matchedView(row,yaw,heading){
  const score=v=>Math.cos(yaw-heading-v.bearing)
  return row.views.reduce((best,v)=>score(v)>score(best)?v:best)
}

export function motionFrame({ticks,path,hz,fps},seconds,speed=1){
  const last=path.length-1,x=Math.max(0,Math.min(last,seconds*hz))
  const a=Math.min(last-1,Math.floor(x)),slope=path[a+1]-path[a]
  const tick=path[a]+slope*(x-a)
  let lo=0,hi=ticks.length-1
  while(lo<hi){
    const mid=(lo+hi)>>1
    if(ticks[mid]<tick)lo=mid+1
    else hi=mid
  }
  let index=lo
  if(lo&&tick-ticks[lo-1]<ticks[lo]-tick)index--
  while(index&&ticks[index-1]===ticks[index])index--
  return {index,target:index/fps,rate:x===last?0:speed*slope*hz/fps}
}
