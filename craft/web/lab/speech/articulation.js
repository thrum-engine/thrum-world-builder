// The camera fixes the times of the visible lips, gaze and jaw. A phone
// recogniser can place a whole consonant on the next vowel. Where we can
// identify the same labial stop in both streams, sample just the unseen
// tongue gesture on the corresponding part of the sound track.
import {TOUCH_MM} from '../mouth/capture.js'

const NEAR=.18 // matching window used for film closures in speech/perform.py
const mean=(a,b)=>(a+b)/2
function closures(rows){
  const events=[]
  let start=null,last=null
  for(const d of rows){
    if(!d||!Number.isFinite(d[0])||!(d[0]>(last??-Infinity)))return []
    const open=Math.max(d[25],d[26],d[27]),enamel=Math.max(d[5],d[7])
    if(!Number.isFinite(open+enamel))return []
    if(open<TOUCH_MM&&enamel<.5){
      if(start===null)start=last===null?-Infinity:mean(last,d[0])
    }else if(start!==null){
      const end=mean(last,d[0])
      // A boundary cut by the film or a long rest cannot time a stop.
      if(Number.isFinite(start)&&end-start<2*NEAR)
        events.push({start,end,mid:mean(start,end),dt:d[0]-last})
      start=null
    }
    last=d[0]
  }
  return events
}

// Each pair must be unambiguous in both directions. If two candidates
// are within a shutter interval, neither gets to move a gesture.
function nearest(t,list,dt){
  let hit=null,best=Infinity,next=Infinity
  for(const candidate of list){
    const d=Math.abs(candidate.mid-t)
    if(d<best){next=best;hit=candidate;best=d}
    else if(d<next)next=d
  }
  return best<NEAR&&next-best>(dt??hit.dt)?hit:null
}

export function articulation(take,pauses=[]){
  const {face,shut}=take
  if(face?.capture?.clock!=='camera'||face.capture.detail===false||!face.mouth?.length||!shut?.length)return null
  const seen=closures(face.mouth)
  if(!seen.length)return null
  const stops=shut.filter(q=>!q.final&&!q.rested&&q.shut<q.open)
    .map(q=>({start:q.shut,end:q.open,mid:mean(q.shut,q.open)}))
  const pairs=[]
  for(const stop of stops){
    const event=nearest(stop.mid,seen)
    if(!event||nearest(event.mid,stops,event.dt)!==stop)continue
    if(pairs.length&&(event.start<=pairs.at(-1)[0]||stop.start<=pairs.at(-1)[1]))continue
    pairs.push([event.start,stop.start],[event.end,stop.end])
  }
  if(!pairs.length)return null
  // Return to sound time in the middle of unvoiced pauses. A filmed
  // gesture is never pushed into a different sentence.
  for(const [a,b] of pauses){
    const t=mean(a,b)
    if(pairs.every(([u,v])=>(t-u)*(t-v)>0))pairs.push([t,t])
  }
  pairs.sort(([a],[b])=>a-b)
  const read=t=>{
    let lo=0,hi=pairs.length-1
    if(t<=pairs[0][0])return t+pairs[0][1]-pairs[0][0]
    if(t>=pairs[hi][0])return t+pairs[hi][1]-pairs[hi][0]
    while(hi>lo+1){
      const i=(hi+lo)>>1
      if(pairs[i][0]>t)hi=i
      else lo=i
    }
    const [a,b]=pairs[lo],[c,d]=pairs[hi]
    return a===b&&c===d?t:b+(d-b)*(t-a)/(c-a)
  }
  return read
}

// The visible lower blade rules out contact at the upper teeth or the
// alveolar ridge. Allow the same approach time as a phone gesture on
// each side of a measured interval. The back is free to form a /k/.
export function tipLimit(face,reach,spans=face?.tongueLow){
  if(!Array.isArray(spans)||!spans.length||face?.capture?.clock!=='camera'||face.capture.detail===false)return null
  let last=-Infinity
  for(const span of spans){
    if(!Array.isArray(span)||span.length!==2)return null
    const [a,b]=span
    if(!(Number.isFinite(a)&&Number.isFinite(b)&&a<b&&a>last))return null
    last=b
  }
  return t=>{
    let near=reach
    for(const [start,end] of spans){
      if(t<start){near=Math.min(near,start-t);break}
      if(t<=end)return 0
      near=Math.min(near,t-end)
    }
    const f=near/reach
    return f*f*(3-2*f)
  }
}

// Heights refer to the open strip between the two incisal edges. They
// carry no weight outside a sighting except for the approach and release
// controlled by tipLimit. Hold the nearest endpoint over those ramps.
// Bridge short gaps smoothly when two ramps overlap.
export function bladeAt(face,reach){
  const rows=face?.tongueBlade
  if(!Array.isArray(rows)||!rows.length||!tipLimit(face,reach))return null
  let i=0,last=-Infinity
  const ends=new Set()
  for(const [a,b] of face.tongueLow){
    if(rows[i]?.[0]!==a)return null
    while(i<rows.length){
      const row=rows[i++]
      if(!Array.isArray(row)||row.length!==2)return null
      const [t,h]=row
      if(!(Number.isFinite(t)&&t>last&&t<=b&&h>0&&h<=1&&Number.isFinite(h)))return null
      last=t
      if(t===b)break
    }
    if(last!==b)return null
    ends.add(i)
  }
  if(i!==rows.length)return null
  return t=>{
    if(t<=rows[0][0])return rows[0][1]
    for(let i=1;i<rows.length;i++){
      const [b,v]=rows[i]
      if(t<=b){
        const [a,u]=rows[i-1]
        let f=(t-a)/(b-a)
        if(ends.has(i)){
          if(b-a>=2*reach)return f<.5?u:v
          f=f*f*(3-2*f)
        }
        return u+(v-u)*f
      }
    }
    return rows[rows.length-1][1]
  }
}
